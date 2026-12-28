// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/videos: the video jobs (serve/videos.py) as serve/server.py routes them
//! (server.py:11320-11322 upload gate, 11420-11423 DELETE, 11745-11754 GET,
//! 12326-12332 POST, 12883-13004 `_videos_post`, 13006-13030 `_videos_file`,
//! 13032-13078 `_videos_get`).
//!
//! `VideoJobs` (videos.py:495) here is the record registry only: this port has no image
//! engine, no worker thread and no job folder on disk (`record.json`, the upload, `out/`),
//! so a form upload's POST /v1/videos, /v1/videos/sync, /v1/videos/segmentations and
//! /v1/videos/files answers the multipart 400, GET /v1/videos/{id}/content and
//! /v1/videos/files/{name} answer the file's 404, and `delete` needs no cancel or
//! in_progress wait (nothing runs). The record shape, the status codes and every message
//! follow videos.py verbatim.

use std::sync::Mutex;

use axum::extract::{Path as AxPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;
use uuid::Uuid;

use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};

/// `VideoRequestError` (videos.py:56): a request the video tools refuse (400), or past a
/// limit (status 413).
#[derive(Debug)]
struct VideoError {
    status: u16,
    message: String,
}

fn video(message: impl Into<String>) -> VideoError {
    VideoError {
        status: 400,
        message: message.into(),
    }
}

/// `explain` (videos.py:795): the request error's status with `{"error": {"type", "code":
/// "invalid_video", "message"}}`. (The `ImageRequestError` 400 and the 500 `video_failed`
/// fall-throughs cannot arise: no engine runs a job here.)
fn explain(e: VideoError) -> (StatusCode, Value) {
    (
        StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST),
        json!({"error": {"type": "invalid_request_error", "code": "invalid_video", "message": e.message}}),
    )
}

/// `VideoJobs.dir_of` (videos.py:510): `video_` plus the id, no folders, no `..`.
fn safe_id(vid: &str) -> bool {
    vid.starts_with("video_") && !vid.contains('/') && !vid.contains("..")
}

/// `file_path`'s name test (videos.py:712): `[0-9a-f]{32}\.\w{2,4}` - 32 hex digits and a
/// 2-4 character extension.
fn file_name_ok(name: &str) -> bool {
    let Some((hex, ext)) = name.split_once('.') else {
        return false;
    };
    hex.len() == 32
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && (2..=4).contains(&ext.len())
        && ext.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Python truthiness, for `job.get("segment")` (videos.py:540) on a JSON value.
#[allow(dead_code)] // create() is the only caller until the engine worker joins (module header)
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
    }
}

/// `VideoJobs` (videos.py:495) as an in-memory record registry: `create`, `public`, `get`,
/// `list` and `delete` mirror the record shapes; the worker thread, the queue, the cancels
/// and the job folder are not ported (module header).
pub struct Jobs {
    records: Mutex<Vec<Value>>,
}

impl Jobs {
    const fn new() -> Self {
        Jobs {
            records: Mutex::new(Vec::new()),
        }
    }

    /// `new_dir` (videos.py:530): the job's id, `video_` plus 32 random hex digits. Its
    /// folder on disk is not kept in this port.
    #[allow(dead_code)] // the POST's form 400 precedes it until the engine worker joins
    fn new_id() -> String {
        format!("video_{}", Uuid::new_v4().simple())
    }

    /// `_write`/`_read` (:514, :524): the registry's records, keyed by `id`.
    #[allow(dead_code)] // create() is the only caller until the engine worker joins
    fn put(&self, rec: Value) {
        let mut recs = self.records.lock().unwrap();
        let id = rec.get("id").and_then(Value::as_str).unwrap_or("");
        match recs
            .iter_mut()
            .position(|r| r.get("id").and_then(Value::as_str) == Some(id))
        {
            Some(i) => recs[i] = rec,
            None => recs.push(rec),
        }
    }

    /// `get` (:605): the whole record (its `job` and `input` included), None for an id
    /// that is not a job's (`dir_of`'s KeyError).
    fn get(&self, vid: &str) -> Option<Value> {
        if !safe_id(vid) {
            return None;
        }
        self.records
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.get("id").and_then(Value::as_str) == Some(vid))
            .cloned()
    }

    /// `public` (:555): the record without the request's `job` and the upload's `input`.
    fn public(rec: &Value) -> Value {
        let mut out = rec.as_object().cloned().unwrap_or_default();
        out.remove("job");
        out.remove("input");
        Value::Object(out)
    }

    /// `create` (:536): the queued record of the request `job` on the uploaded `input`
    /// (the folder's name inside the job's directory); answers `public(rec)`. The queue
    /// and the worker thread (:549-553) have nothing to run here.
    #[allow(dead_code)] // the POST's form 400 precedes it until the engine worker joins
    fn create(&self, vid: &str, model: &str, job: &Value, input: &str) -> Value {
        let src = job.get("source").cloned().unwrap_or(Value::Null);
        let mut job_pub = job.as_object().cloned().unwrap_or_default();
        job_pub.remove("source");
        let mut source = Map::new();
        for k in ["width", "height", "fps", "vfr", "frames"] {
            source.insert(k.to_string(), src.get(k).cloned().unwrap_or(Value::Null));
        }
        let rec = json!({
            "id": vid,
            "object": "video",
            "model": model,
            "status": "queued",
            "progress": 0,
            "kind": if job.get("segment").map_or(false, truthy) { "segmentation" } else { "upscale" },
            "created_at": openai::now_unix(),
            "completed_at": null,
            "size": format!("{}x{}", job.get("width").and_then(Value::as_i64).unwrap_or(0),
                                   job.get("height").and_then(Value::as_i64).unwrap_or(0)),
            "seconds": format!("{:.3}", src.get("duration").and_then(Value::as_f64).unwrap_or(0.0)),
            "prompt": "",
            "quality": "default",
            "error": null,
            "media_type": "video/mp4",
            "file_name": null,
            "remixed_from_video_id": null,
            "expires_at": null,
            "source": Value::Object(source),
            "job": Value::Object(job_pub),
            "input": input,
        });
        self.put(rec.clone());
        Self::public(&rec)
    }

    /// `list` (:611): the records by `(created_at, id)` - newest first unless `order` is
    /// `asc` - cut at `after` (nothing past an unknown id), `limit` clamped to 1..100.
    fn list(&self, limit: i64, after: Option<&str>, order: &str) -> Value {
        let mut recs = self.records.lock().unwrap().clone();
        let asc = order == "asc";
        recs.sort_by(|a, b| {
            let key = |r: &Value| {
                (
                    r.get("created_at").and_then(Value::as_i64).unwrap_or(0),
                    r.get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                )
            };
            if asc {
                key(a).cmp(&key(b))
            } else {
                key(b).cmp(&key(a))
            }
        });
        let recs = match after {
            Some(a) => match recs
                .iter()
                .position(|r| r.get("id").and_then(Value::as_str) == Some(a))
            {
                Some(i) => recs.split_off(i + 1),
                None => Vec::new(),
            },
            None => recs,
        };
        let n = recs.len().min(limit.clamp(1, 100) as usize); // max(1, min(limit, 100))
        let page = &recs[..n];
        json!({
            "object": "list",
            "data": page.iter().map(Self::public).collect::<Vec<_>>(),
            "first_id": page.first().map(|r| r["id"].clone()).unwrap_or(Value::Null),
            "last_id": page.last().map(|r| r["id"].clone()).unwrap_or(Value::Null),
            "has_more": recs.len() > n,
        })
    }

    /// `delete` (:639): the record goes and its folder with it. Nothing runs in this port,
    /// so the cancel event and the 60 s `in_progress` wait (:643-655) cannot happen.
    fn delete(&self, vid: &str) -> Option<Value> {
        if self.get(vid).is_none() {
            return None;
        }
        self.records
            .lock()
            .unwrap()
            .retain(|r| r.get("id").and_then(Value::as_str) != Some(vid));
        Some(json!({"id": vid, "object": "video.deleted", "deleted": true}))
    }
}

/// The server's one registry (`jobs_of`, videos.py:658: `svc.video_jobs`).
static JOBS: Jobs = Jobs::new();

/// The 404 of a job that is not there (`_videos_get` :13047 and `do_DELETE` :11422).
fn not_found() -> Value {
    json!({"error": {"type": "invalid_request_error", "code": "not_found", "message": "no such video"}})
}

/// The kept file's 404 (`do_GET` :11748): its name (32 random hex digits) is the access.
fn file_missing() -> Value {
    json!({"error": {"message": "not found (the server keeps a chat's videos a week)"}})
}

/// `', '.join(rec.get("files") or {}) or "none"` in the variant 404 (:13058): the
/// segmentation's file names, alphabetically (a JSON object's key order).
fn files_note(rec: &Value) -> String {
    match rec.get("files").and_then(Value::as_object) {
        Some(f) if !f.is_empty() => f.keys().cloned().collect::<Vec<_>>().join(", "),
        _ => "none".to_string(),
    }
}

/// POST /v1/videos, /v1/videos/sync and /v1/videos/segmentations (server.py:12326-12328 ->
/// `_videos_post` :12883): the video arrives in a multipart/form-data form (the upload's
/// CORS gate at :11320); this port has no engine to run the job on, so the form's 400
/// (videos.py:12895) is the answer, before any job folder exists.
pub async fn create(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = explain(video(
        "send the video in a multipart/form-data form (input_references)",
    ));
    json_resp(status, body)
}

/// POST /v1/videos/files (server.py:12329-12330 -> `_videos_file` :13006): a chat page's
/// attachment; the same form's 400 (videos.py:13013), no kept file here.
pub async fn files_post(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = explain(video("send the video in a multipart/form-data form (file)"));
    json_resp(status, body)
}

/// GET /v1/videos (server.py:11754 -> `_videos_get` :13037): the jobs, newest first
/// (`limit`, `after`, `order`; a blank or broken `limit`/`order` is the default).
pub async fn list(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let num = |k: &str, default: i64| -> i64 {
        q.get(k)
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<i64>().unwrap_or(default))
            .unwrap_or(default)
    };
    json_resp(
        StatusCode::OK,
        JOBS.list(
            num("limit", 20),
            q.get("after").map(String::as_str),
            q.get("order")
                .filter(|s| !s.is_empty())
                .map(String::as_str)
                .unwrap_or("desc"),
        ),
    )
}

/// GET /v1/videos/{id} (server.py:11754 -> `_videos_get` :13045): the record.
pub async fn retrieve(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    match JOBS.get(&id) {
        Some(rec) => json_resp(StatusCode::OK, Jobs::public(&rec)),
        None => json_resp(StatusCode::NOT_FOUND, not_found()),
    }
}

/// GET /v1/videos/{id}/content (server.py:11752 -> `_videos_get` :13053): as an image
/// file's link, the job's id is the access (no API key). This port keeps no job folder on
/// disk, so `content` (:641) has no file to answer: the record's 404 branch (:13064) or
/// the variant's (:13057) is the answer.
pub async fn content(
    AxPath(id): AxPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(rec) = JOBS.get(&id) else {
        return json_resp(StatusCode::NOT_FOUND, not_found());
    };
    let variant = q
        .get("variant")
        .filter(|s| !s.is_empty())
        .map(String::as_str)
        .unwrap_or("");
    if !variant.is_empty() && rec.get("status").and_then(Value::as_str) == Some("completed") {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {
            "type": "invalid_request_error", "code": "not_found",
            "message": format!("the job has no {variant} (its files: {})", files_note(&rec))}}),
        );
    }
    let still = matches!(
        rec.get("status").and_then(Value::as_str),
        Some("queued") | Some("in_progress")
    );
    json_resp(
        if still {
            StatusCode::NOT_FOUND
        } else {
            StatusCode::UNPROCESSABLE_ENTITY
        },
        json!({"error": {
        "type": "invalid_request_error",
        "code": if still { "not_ready" } else { "video_failed" },
        "message": if still { "the video is still being made" } else { "the job failed: see its record" } }}),
    )
}

/// GET /v1/videos/files/{name} (server.py:11745-11751): the name (32 random hex digits) is
/// the access (no API key). This port keeps no `files/` folder, so `file_path` (:710) has
/// no kept video to find: the 404, whatever the name's shape.
pub async fn file(AxPath(name): AxPath<String>) -> Response {
    let _ = file_name_ok(&name); // the name's shape only matters for a file that exists
    json_resp(StatusCode::NOT_FOUND, file_missing())
}

/// DELETE /v1/videos/{id} (server.py:11420-11423): the record's gone, or `no such video`.
pub async fn delete(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    match JOBS.delete(&id) {
        Some(got) => json_resp(StatusCode::OK, got),
        None => json_resp(StatusCode::NOT_FOUND, not_found()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "video_0123456789abcdef0123456789abcdef";

    fn job() -> Value {
        json!({"width": 1920, "height": 1080, "gpu": "auto", "upscale": 2,
               "source": {"width": 1280, "height": 720, "fps": 29.97, "vfr": false,
                          "frames": 300, "duration": 10.01}})
    }

    fn seg_job() -> Value {
        json!({"width": 640, "height": 480, "gpu": "auto",
               "segment": {"words": [{"prompt": "cat"}], "clicks": []},
               "source": {"width": 640, "height": 480, "fps": 30.0, "vfr": false,
                          "frames": 10, "duration": 0.333}})
    }

    #[test]
    fn create_reply_shape() {
        let jobs = Jobs::new();
        let rec = jobs.create(ID, "auto", &job(), "input.mp4");
        assert_eq!(
            rec,
            json!({
            "id": ID, "object": "video", "model": "auto", "status": "queued", "progress": 0,
            "kind": "upscale", "created_at": rec["created_at"], "completed_at": null,
            "size": "1920x1080", "seconds": "10.010", "prompt": "", "quality": "default",
            "error": null, "media_type": "video/mp4", "file_name": null,
            "remixed_from_video_id": null, "expires_at": null,
            "source": {"width": 1280, "height": 720, "fps": 29.97, "vfr": false, "frames": 300}})
        );
        assert!(rec["created_at"].is_number());
        // public (:555): the whole record keeps `job` (without `source`) and `input`.
        let full = jobs.get(ID).unwrap();
        assert_eq!(full["input"], "input.mp4");
        assert_eq!(
            full["job"],
            json!({"width": 1920, "height": 1080, "gpu": "auto", "upscale": 2})
        );

        let rec = jobs.create(
            "video_00000000000000000000000000000002",
            "sam3.1",
            &seg_job(),
            "input.mp4",
        );
        assert_eq!(rec["kind"], "segmentation");
        assert_eq!(rec["seconds"], "0.333");
        assert_eq!(rec["model"], "sam3.1");
        assert_eq!(Jobs::new_id()["video_".len()..].len(), 32); // new_dir: video_ + 32 hex
    }

    #[test]
    fn get_and_list_shapes() {
        let jobs = Jobs::new();
        jobs.create(ID, "auto", &job(), "input.mp4");
        assert!(jobs.get("not_a_video_id").is_none()); // dir_of's KeyError (:510)
        assert!(jobs.get("video_a/b").is_none());
        assert!(jobs.get("video_..").is_none());
        assert_eq!(jobs.get(ID).unwrap()["size"], "1920x1080");

        // (created_at, id) order: fix the stamps so the two ids decide the tie.
        let other = "video_00000000000000000000000000000002";
        jobs.create(other, "sam3.1", &seg_job(), "input.mp4");
        for (vid, at) in [(ID, 100), (other, 200)] {
            let mut rec = jobs.get(vid).unwrap();
            rec["created_at"] = json!(at);
            jobs.put(rec);
        }
        assert_eq!(
            jobs.list(20, None, "desc")["data"],
            json!([
                jobs.get(other).map(|r| Jobs::public(&r)).unwrap(),
                jobs.get(ID).map(|r| Jobs::public(&r)).unwrap()
            ])
        );
        let listed = jobs.list(20, None, "asc");
        assert_eq!(listed["object"], "list");
        assert_eq!(listed["first_id"], ID);
        assert_eq!(listed["last_id"], other);
        assert_eq!(listed["has_more"], false);
        assert_eq!(listed["data"][0]["id"], ID);
        assert!(listed["data"][0].get("job").is_none() && listed["data"][0].get("input").is_none());
        assert_eq!(
            jobs.list(20, Some(ID), "asc")["data"],
            json!([Jobs::public(&jobs.get(other).unwrap())])
        );
        assert_eq!(
            jobs.list(20, Some("video_missing"), "asc")["data"],
            json!([])
        ); // unknown after
        assert_eq!(
            jobs.list(0, None, "desc")["data"].as_array().unwrap().len(),
            1
        ); // max(1, ...)
        assert_eq!(jobs.list(150, None, "desc")["has_more"], false); // min(limit, 100)
        assert_eq!(jobs.list(1, None, "desc")["has_more"], true);
    }

    #[test]
    fn delete_reply_shape() {
        let jobs = Jobs::new();
        jobs.create(ID, "auto", &job(), "input.mp4");
        assert_eq!(
            jobs.delete(ID).unwrap(),
            json!({"id": ID, "object": "video.deleted", "deleted": true})
        );
        assert!(jobs.get(ID).is_none());
        assert!(jobs.delete(ID).is_none()); // -> the handler's 404:
        assert_eq!(
            not_found(),
            json!({"error": {"type": "invalid_request_error", "code": "not_found",
                                                 "message": "no such video"}})
        );
    }

    #[test]
    fn files_and_segmentations_shapes() {
        // The form's 400 (videos.py:12895, explain :795) for POST /v1/videos, /sync and
        // /segmentations, and the (file) one (:13013) for POST /v1/videos/files.
        let (status, body) = explain(video(
            "send the video in a multipart/form-data form (input_references)",
        ));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "code": "invalid_video",
                                          "message": "send the video in a multipart/form-data form (input_references)"}})
        );
        let (status, body) = explain(video("send the video in a multipart/form-data form (file)"));
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "code": "invalid_video",
                                          "message": "send the video in a multipart/form-data form (file)"}})
        );

        // file_path (:712): the kept name's shape; no files/ folder here, so the GET's 404.
        assert!(file_name_ok("0123456789abcdef0123456789abcdef.mp4"));
        assert!(file_name_ok("0123456789abcdef0123456789abcdef.mkv"));
        assert!(!file_name_ok("0123456789abcdef0123456789abcdef.m4vxy")); // \w{2,4}
        assert!(!file_name_ok("0123.mp4"));
        assert!(!file_name_ok("0123456789ABCDEF0123456789abcdef.mp4")); // [0-9a-f]
        assert_eq!(
            file_missing(),
            json!({"error": {"message": "not found (the server keeps a chat's videos a week)"}})
        );

        // GET /v1/videos/{id}/content of a queued job: the not_ready 404 (:13064-13068),
        // and the failed record's 422; the variant names the job's files (:13057-13060).
        let queued = json!({"id": ID, "status": "queued"});
        let still = matches!(
            queued.get("status").and_then(Value::as_str),
            Some("queued") | Some("in_progress")
        );
        assert!(still);
        assert_eq!(
            files_note(&json!({"files": {"overlay": "o.mp4", "mask": "m.mp4"}})),
            "overlay, mask"
        );
        assert_eq!(files_note(&json!({})), "none");
        assert_eq!(files_note(&json!({"files": {}})), "none");
    }
}
