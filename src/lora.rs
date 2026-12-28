// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/lora: the LoRA training jobs (serve/lora_train.py) as serve/server.py routes them
//! (server.py:11321-11322, 11403-11416, 11431-11441, 12776-12815, 12818-12871).
//!
//! `TrainJobs` (:439) here is the record registry only: this port has no image engine, no
//! worker thread, no trainer process and no job folder on disk (`record.json`, `images/`,
//! `out/`, `samples/`), so a draft's multipart creation (POST /v1/lora/jobs and
//! /v1/lora/jobs/{id}/images) answers the form's 400, a picture's GET answers the file's 404,
//! `register` writes the registry's `registered` without a LoRA folder, and `delete` needs no
//! cancel wait (nothing runs). The record shape, the status codes and every message follow
//! lora_train.py verbatim.

use std::sync::Mutex;

use crate::jsonbody::JiterJson;
use axum::extract::{Path as AxPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};

use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};
use std::sync::Arc;

const MAX_CAPTION: usize = 2000; // lora_train.py:66

/// `TrainError` (lora_train.py:165): a training request that cannot run, `status` default 400.
#[derive(Debug)]
struct TrainError {
    status: u16,
    message: String,
}

/// What the handlers raise: a `TrainError`, or a bare `ValueError` (a body of the wrong shape).
#[derive(Debug)]
enum JobError {
    Train(TrainError),
    Value(String),
}

fn train(message: impl Into<String>) -> JobError {
    JobError::Train(TrainError {
        status: 400,
        message: message.into(),
    })
}

fn train_status(status: u16, message: impl Into<String>) -> JobError {
    JobError::Train(TrainError {
        status,
        message: message.into(),
    })
}

fn value_error(message: impl Into<String>) -> JobError {
    JobError::Value(message.into())
}

/// `explain` (lora_train.py:1492): a `TrainError` answers its status with
/// `{"error": {"type", "code": "invalid_training", "message"}}`; a plain `ValueError` falls
/// through to 500 `train_failed`. (`lora_api.LoraError` cannot arise: no LoRA folders here.)
fn explain(e: JobError) -> (StatusCode, Value) {
    match e {
        JobError::Train(TrainError { status, message }) => (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
            json!({"error": {"type": "invalid_request_error", "code": "invalid_training", "message": message}}),
        ),
        JobError::Value(message) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"error": {"type": "server_error", "code": "train_failed", "message": message}}),
        ),
    }
}

/// `{fname!r}` in a message: Python's repr of a plain string (single quotes).
fn py_repr(s: &str) -> String {
    let mut out = String::from('\'');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// `check_name` (lora_train.py:275): the LoRA's file stem - no folders, unsafe runs become `_`,
/// stripped of ` ._-` edges, 120 characters.
fn check_name(name: &str) -> Result<String, JobError> {
    let base = name
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    let sub: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ' ' | '+' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let stem: String = sub
        .trim_matches(|c| c == ' ' || c == '.' || c == '_')
        .chars()
        .take(120)
        .collect();
    if stem.is_empty() {
        return Err(train(
            "name: the LoRA needs a name (letters, digits, spaces, . _ + -)",
        ));
    }
    Ok(stem)
}

/// `check_caption` (lora_train.py:346): one line (newlines fold to spaces), up to 2000 characters.
fn check_caption(text: &str) -> Result<String, JobError> {
    let t = text.trim();
    let t = if t.contains('\n') {
        t.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        t.to_string()
    };
    if t.chars().count() > MAX_CAPTION {
        return Err(train(format!(
            "caption: one line, up to {MAX_CAPTION} characters"
        )));
    }
    Ok(t)
}

/// `_safe_id` (lora_train.py:435): `lora_` plus 32 hex digits - the job's access.
fn safe_id(jid: &str) -> bool {
    let Some(hex) = jid.strip_prefix("lora_") else {
        return false;
    };
    hex.len() == 32
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `TrainJobs` (lora_train.py:439) as an in-memory record registry: `get`, `list_jobs`,
/// `set_captions`, `delete` and `register` mirror the record shapes and the `TrainError`s;
/// the worker thread, the trainer process and the job folder are not ported (module header).
pub struct Jobs {
    records: Mutex<Vec<Value>>,
}

impl Jobs {
    const fn new() -> Self {
        Jobs {
            records: Mutex::new(Vec::new()),
        }
    }

    /// `_read`/`get` (lora_train.py:534): the record, None for an id that is not a job's.
    fn get(&self, jid: &str) -> Option<Value> {
        if !safe_id(jid) {
            return None;
        }
        self.records
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.get("id").and_then(Value::as_str) == Some(jid))
            .cloned()
    }

    /// `_write` (lora_train.py:524): replace the record of `rec["id"]`, or add it.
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

    /// `list_jobs` (lora_train.py:540): every record, newest `created_at` first.
    fn list_jobs(&self) -> Vec<Value> {
        let mut recs: Vec<Value> = self.records.lock().unwrap().clone();
        recs.sort_by_key(|r| {
            std::cmp::Reverse(r.get("created_at").and_then(Value::as_i64).unwrap_or(0))
        });
        recs
    }

    /// `_need` (lora_train.py:596): the job, or `{jid}: no such job` (404) /
    /// `{jid}: the job is {status}, not {a or b}` (400).
    fn need(&self, jid: &str, statuses: &[&str]) -> Result<Value, JobError> {
        let Some(rec) = self.get(jid) else {
            return Err(train_status(404, format!("{jid}: no such job")));
        };
        let st = rec.get("status").and_then(Value::as_str).unwrap_or("");
        if !statuses.contains(&st) {
            return Err(train(format!(
                "{jid}: the job is {st}, not {}",
                statuses.join(" or ")
            )));
        }
        Ok(rec)
    }

    /// `set_captions` (lora_train.py:689): a draft's images take their `caption` and `note`
    /// (the `images/{stem}.txt|.json` files of the job folder are not ported).
    fn set_captions(&self, jid: &str, captions: &Value) -> Result<Value, JobError> {
        let mut rec = self.need(jid, &["draft"])?;
        let obj = captions.as_object().ok_or_else(|| {
            value_error("send a JSON object of image file name -> {caption, note}")
        })?;
        let mut checked: Vec<(usize, String, String)> = Vec::new();
        {
            let images = rec["images"].as_array().unwrap_or_else(|| unreachable!());
            for (fname, fields) in obj {
                let Some(pos) = images
                    .iter()
                    .position(|i| i.get("file").and_then(Value::as_str) == Some(fname))
                else {
                    return Err(train(format!(
                        "captions: {} is not one of this job's images",
                        py_repr(fname)
                    )));
                };
                let caption = fields.get("caption").and_then(Value::as_str);
                let note = fields.get("note").and_then(Value::as_str);
                if !fields.is_object() || caption.is_none() || note.is_none() {
                    return Err(train("captions: each image needs caption and note strings"));
                }
                checked.push((
                    pos,
                    check_caption(caption.unwrap())?,
                    check_caption(note.unwrap())?,
                ));
            }
        }
        let images = rec["images"].as_array_mut().unwrap();
        for (pos, caption, note) in checked {
            images[pos]["caption"] = json!(caption);
            images[pos]["note"] = json!(note);
        }
        self.put(rec.clone());
        Ok(rec)
    }

    /// `delete` (lora_train.py:884): the job is gone. Nothing runs in this port, so the
    /// cancel wait and its 409 "the job is still stopping; try deleting it again" cannot happen.
    fn delete(&self, jid: &str) -> Result<Value, JobError> {
        if self.get(jid).is_none() {
            return Err(train_status(404, format!("{jid}: no such job")));
        }
        self.records
            .lock()
            .unwrap()
            .retain(|r| r.get("id").and_then(Value::as_str) != Some(jid));
        Ok(json!({"id": jid, "deleted": true}))
    }

    /// `register` (lora_train.py:927): the job's last (or `step`'s) version becomes the
    /// LoRA's `registered` {step, name, path} and the record `completed`. `lora_api.staging`
    /// and `add` (serve/loras.py:1080, 1095) have no folders to write in here, so the file's
    /// name is its path and the "the version's file is gone" 404 cannot happen.
    fn register(
        &self,
        jid: &str,
        step: Option<i64>,
        name: Option<&str>,
    ) -> Result<Value, JobError> {
        let mut rec = self.need(
            jid,
            &[
                "awaiting_choice",
                "cancelled",
                "interrupted",
                "completed",
                "failed",
            ],
        )?;
        let versions = rec["versions"].as_array().unwrap_or_else(|| unreachable!());
        if versions.is_empty() {
            return Err(train("versions: none saved yet"));
        }
        let pos = match step {
            Some(s) => versions
                .iter()
                .position(|v| v.get("step").and_then(Value::as_i64) == Some(s)),
            None => Some(versions.len() - 1),
        };
        let Some(pos) = pos else {
            return Err(train_status(
                404,
                format!("versions: step {} is not one of this job's", step.unwrap()),
            ));
        };
        if versions[pos]
            .get("registered")
            .map(|v| !v.is_null())
            .unwrap_or(false)
        {
            return Err(train("that version is registered already"));
        }
        let given = name.filter(|s| !s.is_empty());
        let stem = check_name(given.unwrap_or(rec["name"].as_str().unwrap_or("")))?;
        let added_name = format!("{stem}.safetensors");
        let step = versions[pos]["step"].clone();
        let versions = rec["versions"].as_array_mut().unwrap();
        versions[pos]["registered"] = json!(added_name);
        rec["registered"] = json!({"step": step, "name": added_name, "path": added_name});
        rec["status"] = json!("completed");
        rec["completed_at"] = json!(openai::now_unix());
        self.put(rec.clone());
        Ok(rec)
    }
}

/// The server's one registry (`jobs_of`, lora_train.py:1472: `svc.lora_jobs`).
static JOBS: Jobs = Jobs::new();

/// `model_rows` (lora_train.py:233): the installed image models a trainer exists for. This
/// port has no image engine (`svc.images is None`), so the list is empty - the shape of a row
/// (`model`, `family`, `name`, `presets`, `can_train`, `why`) appears once an engine joins.
fn model_rows() -> Vec<Value> {
    Vec::new()
}

/// GET /v1/lora/models (server.py:12780): the trainable models.
pub async fn models(State(_st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&_st, &headers) {
        return deny();
    }
    json_resp(StatusCode::OK, json!({"models": model_rows()}))
}

/// POST /v1/lora/models: `_post_dispatch` (server.py:12323) only routes /v1/lora/jobs*, so the
/// models path falls through to the generic 404 (server.py:12509).
pub async fn models_post(
    State(_st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(_body): JiterJson,
) -> Response {
    if !authorized(&_st, &headers) {
        return deny();
    }
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(
            404,
            "Invalid URL (POST /v1/lora/models)",
            Some("invalid_request_error"),
            None,
            None,
        ),
    )
}

/// GET /v1/lora/jobs (server.py:12785): the job records, newest first.
pub async fn list(State(_st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&_st, &headers) {
        return deny();
    }
    json_resp(StatusCode::OK, json!({"jobs": JOBS.list_jobs()}))
}

/// POST /v1/lora/jobs (server.py:12827-12840): the draft's images arrive in a
/// multipart/form-data form (the CORS gate at :11321); this port speaks JSON, so the form's
/// 400 is the answer.
pub async fn create(State(_st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&_st, &headers) {
        return deny();
    }
    let (status, body) = explain(multipart_error());
    json_resp(status, body)
}

/// POST /v1/lora/jobs/{id}/images (server.py:12827, the gate at :11322): more images for a
/// draft - the same form's 400, before the job's own 404.
pub async fn add_images(
    State(_st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(_id): AxPath<String>,
) -> Response {
    if !authorized(&_st, &headers) {
        return deny();
    }
    let (status, body) = explain(multipart_error());
    json_resp(status, body)
}

fn multipart_error() -> JobError {
    train("send the images in a multipart/form-data form (images)")
}

/// GET /v1/lora/jobs/{id} (server.py:12789-12797): the record. The 404 comes before the API
/// key check, as `_lora_get` reads the record first (the id is the access).
pub async fn retrieve(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    let Some(rec) = JOBS.get(&id) else {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {"type": "invalid_request_error", "code": "not_found",
                                          "message": "no such training job"}}),
        );
    };
    if !authorized(&st, &headers) {
        return deny();
    }
    json_resp(StatusCode::OK, rec)
}

/// GET /v1/lora/jobs/{id}/images|samples/{file} (server.py:12798-12812): the picture. This
/// port keeps no job folder on disk, so the file is never there - the same 404 as a missing
/// file, with the id still the access (no API key).
pub async fn image(
    State(_st): State<Arc<AppState>>,
    AxPath((id, kind, name)): AxPath<(String, String, String)>,
) -> Response {
    let _ = (
        safe_id(&id),
        matches!(kind.as_str(), "images" | "samples"),
        name,
    );
    json_resp(
        StatusCode::NOT_FOUND,
        json!({"error": {"type": "invalid_request_error", "code": "not_found", "message": "not found"}}),
    )
}

/// DELETE /v1/lora/jobs/{id} (server.py:11403-11406): `{"id", "deleted": true}`.
pub async fn delete(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    match JOBS.delete(&id) {
        Ok(rec) => json_resp(StatusCode::OK, rec),
        Err(e) => {
            let (status, body) = explain(e);
            json_resp(status, body)
        }
    }
}

/// PUT /v1/lora/jobs/{id}/captions (server.py:11431-11441): the draft images' captions.
pub async fn captions(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
    JiterJson(body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if !body.is_object() {
        let (status, ebody) = explain(value_error(
            "send a JSON object of image file name -> {caption, note}",
        ));
        return json_resp(status, ebody);
    }
    match JOBS.set_captions(&id, &body) {
        Ok(rec) => json_resp(StatusCode::OK, rec),
        Err(e) => {
            let (status, ebody) = explain(e);
            json_resp(status, ebody)
        }
    }
}

/// POST /v1/lora/jobs/{id}/register (server.py:12861-12868): the chosen version's `step`
/// (`int(step)`, the last when absent) and `name`.
pub async fn register(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
    JiterJson(body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if !body.is_object() {
        let (status, ebody) = explain(value_error("send a JSON object"));
        return json_resp(status, ebody);
    }
    let step = match body.get("step") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(i64::from(*b)),
        Some(Value::Number(n)) => Some(
            n.as_i64()
                .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        ),
        Some(Value::String(s)) => match s.parse::<i64>() {
            Ok(v) => Some(v),
            Err(_) => {
                let (status, ebody) = explain(value_error(format!(
                    "invalid literal for int() with base 10: {s:?}"
                )));
                return json_resp(status, ebody);
            }
        },
        Some(other) => {
            let kind = match other {
                Value::Array(_) => "list",
                _ => "dict",
            };
            let (status, ebody) = explain(value_error(format!(
                "int() argument must be a string, a bytes-like object or a real number, not '{kind}'")));
            return json_resp(status, ebody);
        }
    };
    let name = body.get("name").and_then(Value::as_str);
    match JOBS.register(&id, step, name) {
        Ok(rec) => json_resp(StatusCode::OK, rec),
        Err(e) => {
            let (status, ebody) = explain(e);
            json_resp(status, ebody)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: &str = "lora_0123456789abcdef0123456789abcdef";

    fn draft(status: &str, versions: Value) -> Value {
        json!({"id": ID, "status": status, "stage": null, "model": "qwen-image", "family": "qwen-image",
               "kind": "character", "name": "my cat", "trigger": "catt", "style_words": "", "settings": null,
               "images": [{"file": "001.png", "stem": "001", "bytes": 10, "caption": "", "note": ""}],
               "versions": versions, "progress": null, "place": null, "error": null,
               "created_at": 100, "started_at": null, "completed_at": null,
               "pid": null, "pid_start": null, "registered": null,
               "requested_model": "qwen-image", "model_switched": false})
    }

    fn jobs_with(status: &str, versions: Value) -> Jobs {
        let jobs = Jobs::new();
        jobs.put(draft(status, versions));
        jobs
    }

    const VERSIONS: &str =
        r#"[{"step": 100, "file": "step-100.safetensors", "samples": [], "registered": null}]"#;

    fn versions() -> Value {
        serde_json::from_str(VERSIONS).unwrap()
    }

    #[test]
    fn register_reply_shape() {
        let jobs = jobs_with("completed", versions());
        let rec = jobs.register(ID, None, Some("my cat")).unwrap();
        assert_eq!(rec["status"], "completed");
        assert_eq!(
            rec["registered"],
            json!({"step": 100, "name": "my cat.safetensors",
                                             "path": "my cat.safetensors"})
        );
        assert_eq!(rec["versions"][0]["registered"], "my cat.safetensors");
        assert!(rec["completed_at"].is_number());
        assert_eq!(
            jobs.get(ID).unwrap()["registered"]["name"],
            "my cat.safetensors"
        );
    }

    #[test]
    fn register_errors() {
        let jobs = Jobs::new();
        let (status, body) = explain(jobs.register(ID, None, None).unwrap_err());
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "code": "invalid_training",
                                          "message": format!("{ID}: no such job")}})
        );

        let jobs = jobs_with("draft", versions());
        let (status, body) = explain(jobs.register(ID, None, None).unwrap_err());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["error"]["message"],
            format!(
                "{ID}: the job is draft, not awaiting_choice or cancelled or interrupted \
                            or completed or failed"
            )
        );

        let jobs = jobs_with("completed", json!([]));
        let (status, body) = explain(jobs.register(ID, None, None).unwrap_err());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["message"], "versions: none saved yet");

        let jobs = jobs_with("completed", versions());
        let (status, body) = explain(jobs.register(ID, Some(5), None).unwrap_err());
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body["error"]["message"],
            "versions: step 5 is not one of this job's"
        );

        let jobs = jobs_with(
            "completed",
            json!([{"step": 100, "file": "f", "samples": [],
                                                  "registered": "cat.safetensors"}]),
        );
        let (_, body) = explain(jobs.register(ID, Some(100), None).unwrap_err());
        assert_eq!(
            body["error"]["message"],
            "that version is registered already"
        );

        // check_name (lora_train.py:275): an empty name is the 400 every register path can hit.
        let (status, body) = explain(check_name("///").unwrap_err());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["error"]["message"],
            "name: the LoRA needs a name (letters, digits, spaces, . _ + -)"
        );
        assert_eq!(check_name("  my..cat!!  ").unwrap(), "my..cat");
    }

    #[test]
    fn delete_reply_shape() {
        let jobs = jobs_with("draft", versions());
        assert_eq!(jobs.delete(ID).unwrap(), json!({"id": ID, "deleted": true}));
        assert!(jobs.get(ID).is_none());
        let (status, body) = explain(jobs.delete(ID).unwrap_err());
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "code": "invalid_training",
                                          "message": format!("{ID}: no such job")}})
        );
    }

    #[test]
    fn captions_reply_shape() {
        let jobs = jobs_with("draft", versions());
        let rec = jobs
            .set_captions(
                ID,
                &json!({"001.png": {"caption": "a cat\nsitting", "note": " n "}}),
            )
            .unwrap();
        assert_eq!(rec["images"][0]["caption"], "a cat sitting"); // check_caption folds newlines
        assert_eq!(rec["images"][0]["note"], "n");
        assert_eq!(rec["status"], "draft");

        let (status, body) = explain(
            jobs.set_captions(ID, &json!({"x.png": {"caption": "", "note": ""}}))
                .unwrap_err(),
        );
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body["error"]["message"],
            "captions: 'x.png' is not one of this job's images"
        );

        let (_, body) = explain(
            jobs.set_captions(ID, &json!({"001.png": {"caption": "x"}}))
                .unwrap_err(),
        );
        assert_eq!(
            body["error"]["message"],
            "captions: each image needs caption and note strings"
        );

        let jobs = jobs_with("completed", versions());
        let (_, body) = explain(jobs.set_captions(ID, &json!({})).unwrap_err());
        assert_eq!(
            body["error"]["message"],
            format!("{ID}: the job is completed, not draft")
        );

        // A body that is not an object is the bare ValueError -> 500 train_failed (explain :1492).
        let (status, body) = explain(value_error(
            "send a JSON object of image file name -> {caption, note}",
        ));
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            body,
            json!({"error": {"type": "server_error", "code": "train_failed",
                                          "message": "send a JSON object of image file name -> {caption, note}"}})
        );
    }

    #[test]
    fn validation_400_shapes() {
        // The multipart draft's 400 (server.py:12831) for POST /v1/lora/jobs and .../images.
        let (status, body) = explain(multipart_error());
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "code": "invalid_training",
                                          "message": "send the images in a multipart/form-data form (images)"}})
        );
        let (_, body) = explain(check_caption(&"x".repeat(MAX_CAPTION + 1)).unwrap_err());
        assert_eq!(
            body["error"]["message"],
            "caption: one line, up to 2000 characters"
        );
    }

    #[test]
    fn get_and_list_shapes() {
        let jobs = jobs_with("draft", versions());
        assert!(jobs.get("lora_short").is_none()); // _safe_id: not an id
        assert_eq!(jobs.get(ID).unwrap()["name"], "my cat");
        assert_eq!(jobs.list_jobs(), vec![draft("draft", versions())]); // created_at order
        assert_eq!(json!({"models": model_rows()}), json!({"models": []}));
    }
}
