// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `GET /api/requests` (serve/server.py:11619-11629): the API monitor's recorded requests
//! (#332), their list rows and one request's detail, plus the model cards `monitor_models()`
//! (server.py:7106) that go with the list.
//!
//! The store is `Service.api_requests` (server.py:6006): a ring of the last 100 records
//! (`collections.deque(maxlen=100)`), each begun by `begin_request()` (:7010) with the exact
//! key set below.  `request_records()` (:7086) projects it two ways - the list row (no
//! `input`/`output`/`reasoning`/`response`, no `_`-keys, plus `kind` and `wallclock_s`) and the
//! detail record (only the `_`-keys dropped).
//!
//! Not ported here, and why:
//! - no producer: `begin_request()` runs in the chat/completions handlers (`chat.rs`,
//!   `anthropic.rs`, `responses.rs`, `gen.rs` - not this module), so live the ring stays empty
//!   and the list is `[]`, as Python's is before its first API request.  `begin()` is the port
//!   of `begin_request()` for that follow-up; the ring's shapes are unit-tested against it.
//! - `images.recent()` (:7091) and `image_request_row()` (:7071): the image jobs' rows in the
//!   same list; `images.rs` keeps no finished-job history, so no `kind: "image"` rows appear.
//! - `svc.api_monitor` (:6004, `api_monitor_of` :15297): the config's `"api_monitor": false`
//!   switch; `main.rs` has no such flag, so the port is always on (Python's default) and
//!   `/api-monitor` serves its page.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::metrics;
use crate::routes::{authorized, deny, json_resp, AppState};

/// `collections.deque(maxlen=100)` (server.py:6006) and the list body's `"retention"` (:11626).
pub const RETENTION: usize = 100;

/// `raw[:262144]` / `len(raw) > 262144` (server.py:7015): the record's `input` cap.
const INPUT_CAP: usize = 262144;

/// Python's `s[:n]` cuts at a code point, never mid-char; a Rust `&str[n..]`/`[..n]` slice
/// panics when `n` lands inside a multi-byte character (the 13:35 panic: byte 262144 inside
/// '–'). Round the cut down to a char boundary (`str::floor_char_boundary` is still unstable).
fn cap(s: &str, n: usize) -> &str {
    let mut i = n.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    &s[..i]
}

/// The ring: `Service.api_requests`, oldest at the front (Python's `append` + `maxlen`).
static RING: Mutex<VecDeque<Map<String, Value>>> = Mutex::new(VecDeque::new());

/// `time.perf_counter()`' clock base, for the record's `_clock` and the row's `wallclock_s`.
static CLOCK: LazyLock<Instant> = LazyLock::new(Instant::now);

fn clock_secs() -> f64 {
    Instant::now().duration_since(*CLOCK).as_secs_f64()
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `round(x, 3)` (server.py:7100) for `wallclock_s`.
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// `uuid.uuid4().hex[:12]` (server.py:7012): the record's id.
pub(crate) fn record_id() -> String {
    Uuid::new_v4().simple().to_string()[..12].to_string()
}

/// `json.dumps(req, ensure_ascii=False, indent=2)` (server.py:7011): the request body as text.
/// `serde_json` carries `preserve_order`, so the map keeps the request's own key order exactly
/// like Python's `json.dumps`.
fn dump_indent2(req: &Value) -> String {
    serde_json::to_string_pretty(req).unwrap_or_default()
}

/// `Service.begin_request()`' record (server.py:7012-7022): the pure builder, so the exact key
/// set is unit-testable without the process-wide ring.  `state` starts `"queued"`; the
/// handler's `finally` (:12590) later sets `wallclock_s`, `finished_at` and the final `state`.
fn begin_record(
    path: &str,
    default_model: &str,
    req: &Value,
    started_at: f64,
    clock: f64,
) -> Map<String, Value> {
    let raw = dump_indent2(req);
    let mut rec = Map::new();
    rec.insert("id".into(), json!(record_id()));
    rec.insert("path".into(), json!(path));
    // `req.get("model") or self.model`: an empty or absent body model falls back to the server's
    rec.insert(
        "model".into(),
        match req.get("model") {
            Some(v) if v.as_str().is_some_and(|s| !s.is_empty()) => v.clone(),
            _ => json!(default_model),
        },
    );
    rec.insert("started_at".into(), json!(started_at));
    rec.insert("state".into(), json!("queued"));
    rec.insert(
        "stream".into(),
        json!(req.get("stream").and_then(Value::as_bool).unwrap_or(false)),
    );
    // `(req.get("response_format") or {}).get("type") if isinstance(..., dict) else None`
    rec.insert(
        "response_format".into(),
        req.get("response_format")
            .and_then(Value::as_object)
            .and_then(|o| o.get("type"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    rec.insert("input".into(), json!(cap(&raw, INPUT_CAP)));
    rec.insert("input_truncated".into(), json!(raw.len() > INPUT_CAP));
    rec.insert("output".into(), json!(""));
    rec.insert("reasoning".into(), json!(""));
    rec.insert("output_truncated".into(), json!(false));
    rec.insert("reasoning_truncated".into(), json!(false));
    rec.insert("queue_s".into(), json!(0.0));
    rec.insert("load_s".into(), json!(0.0));
    rec.insert("first_token_s".into(), Value::Null);
    rec.insert("_clock".into(), json!(clock));
    rec
}

/// `Service.begin_request()` (server.py:7010): append one record to the ring (the oldest falls
/// off past `RETENTION`); its id.
pub fn begin(path: &str, default_model: &str, req: &Value) -> String {
    let rec = begin_record(path, default_model, req, now_secs(), clock_secs());
    let id = rec["id"].as_str().unwrap_or_default().to_string();
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    ring.push_back(rec);
    while ring.len() > RETENTION {
        ring.pop_front();
    }
    id
}
/// `record[key] = value` under the service lock (:14785): one key of the running record.
/// A no-op once the record has fallen off the ring.
pub fn note(id: &str, key: &str, value: Value) {
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rec) = ring
        .iter_mut()
        .find(|r| r.get("id").and_then(Value::as_str) == Some(id))
    {
        rec.insert(key.into(), value);
    }
}

/// `combined = rec[name] + value; rec[name] = combined[:262144];
/// rec[name + "_truncated"] |= len(combined) > 262144` (server.py:14788-14790): the streamed
/// `output`/`reasoning` text appended as it arrives, capped like the `input`.
pub fn append_text(id: &str, name: &str, value: &str) {
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rec) = ring
        .iter_mut()
        .find(|r| r.get("id").and_then(Value::as_str) == Some(id))
    {
        let combined = [
            rec.get(name).and_then(Value::as_str).unwrap_or_default(),
            value,
        ]
        .concat();
        rec.insert(name.into(), json!(cap(&combined, INPUT_CAP)));
        let tkey = format!("{name}_truncated");
        let truncated =
            rec.get(&tkey).and_then(Value::as_bool).unwrap_or(false) || combined.len() > INPUT_CAP;
        rec.insert(format!("{name}_truncated"), json!(truncated));
    }
}

/// `Service._json()`' record update (server.py:12354-12366): `http_status`, the response body
/// as `json.dumps(obj, indent=2)` capped to `response[:262144]` + `response_truncated`, and
/// the `error`/`usage`/`timings` keys copied from the body when it carries them.
pub fn set_response(id: &str, status: u16, obj: &Value) {
    let raw = dump_indent2(obj);
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rec) = ring
        .iter_mut()
        .find(|r| r.get("id").and_then(Value::as_str) == Some(id))
    {
        rec.insert("http_status".into(), json!(status));
        rec.insert("response".into(), json!(cap(&raw, INPUT_CAP)));
        rec.insert("response_truncated".into(), json!(raw.len() > INPUT_CAP));
        for key in ["error", "usage", "timings"] {
            if let Some(v) = obj.get(key) {
                rec.insert(key.into(), v.clone());
            }
        }
    }
}

/// The handler's `finally` (server.py:13487-13493): `wallclock_s` from the record's `_clock`,
/// `finished_at`, and `state` - "error" when the record holds an `error`, else the `outcome`
/// the handler noted ("completed" by default).
pub struct Guard {
    id: String,
}

impl Guard {
    pub fn new(id: &str) -> Self {
        Guard { id: id.to_string() }
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(rec) = ring
            .iter_mut()
            .find(|r| r.get("id").and_then(Value::as_str) == Some(self.id.as_str()))
        {
            let clock = rec.get("_clock").and_then(Value::as_f64).unwrap_or(0.0);
            rec.insert("wallclock_s".into(), json!(round3(clock_secs() - clock)));
            rec.insert("finished_at".into(), json!(now_secs()));
            let state = if rec.contains_key("error") {
                "error"
            } else {
                rec.get("outcome")
                    .and_then(Value::as_str)
                    .unwrap_or("completed")
            };
            rec.insert("state".into(), json!(state));
        }
    }
}

/// `k not in ("input", "output", "reasoning", "response") and not k.startswith("_")`
/// (server.py:7097-7100): the list row, plus `kind` and `wallclock_s` (the running request's
/// seconds so far from `_clock`, or the finished record's stored value).
fn list_row(rec: &Map<String, Value>) -> Value {
    let mut row = Map::new();
    for (k, v) in rec {
        if k.starts_with('_') || matches!(k.as_str(), "input" | "output" | "reasoning" | "response")
        {
            continue;
        }
        row.insert(k.clone(), v.clone());
    }
    let wallclock = match row.get("wallclock_s") {
        Some(v) => v.clone(),
        None => json!(round3(
            clock_secs() - rec.get("_clock").and_then(Value::as_f64).unwrap_or(0.0)
        )),
    };
    row.insert("kind".into(), json!("text"));
    row.insert("wallclock_s".into(), wallclock);
    Value::Object(row)
}

/// The record without its `_`-keys (server.py:7095): one request's detail.
fn detail_row(rec: &Map<String, Value>) -> Value {
    Value::Object(
        rec.iter()
            .filter(|(k, _)| !k.starts_with('_'))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    )
}

/// `Service.request_records()` (server.py:7086) over `records`: every record as a list row,
/// newest first (`sort(key=started_at, reverse=True)`; Python's image jobs would join here),
/// or one record's detail for `id` - `None` when no record holds it (the route's 404).
pub fn records_from(records: &[Map<String, Value>], id: Option<&str>) -> Option<Value> {
    if let Some(id) = id {
        return records
            .iter()
            .find(|r| r.get("id").and_then(Value::as_str) == Some(id))
            .map(detail_row);
    }
    let mut rows: Vec<Value> = records.iter().map(list_row).collect();
    rows.sort_by(|a, b| {
        b.get("started_at")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .partial_cmp(&a.get("started_at").and_then(Value::as_f64).unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Some(Value::Array(rows))
}

/// `Service.request_records()` (server.py:7086) over the process-wide ring.
pub fn request_records(id: Option<&str>) -> Option<Value> {
    let ring: Vec<Map<String, Value>> = RING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .cloned()
        .collect();
    records_from(&ring, id)
}

/// `Service.monitor_models()` (server.py:7106): one card per model this server serves.  The
/// port serves the one text engine, so the list is the text card alone - no `images.gens`
/// cards; `auto_load` is `hasattr(engine, "restart")` (:7115), false without an engine restart.
pub fn monitor_models(model: &str, context: i64, busy: bool, since: f64) -> Value {
    json!([{
        "kind": "text",
        "id": model,
        "aliases": [],
        "loaded": true,
        "auto_load": false,
        "loading": Value::Null,
        "in_flight": busy as i64,
        "queued": 0,
        "slots": 1,
        "context": context,
        "totals": metrics::totals_body(since),
        "error": Value::Null,
    }])
}

/// `GET /api/requests` (server.py:11619): the list body, or `?id=<id>`'s one record.
/// `parse_qs(...).get("id", [None])[0]`: an empty `?id=` keeps the list view.
pub async fn requests(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let id = q.get("id").filter(|s| !s.is_empty()).map(|s| s.as_str());
    match request_records(id) {
        Some(records) if id.is_some() => json_resp(StatusCode::OK, records),
        Some(records) => json_resp(
            StatusCode::OK,
            json!({
                "requests": records,
                "models": monitor_models(
                    &st.model,
                    st.context,
                    st.busy.load(std::sync::atomic::Ordering::Relaxed),
                    st.started as f64,
                ),
                "retention": RETENTION,
                "persistent": false,
                "loaded": true,
                "auto_load": false,
            }),
        ),
        None => json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {"message": "request no longer retained"}}),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The global `RING` is shared across tests, so the ones that insert into it serialize.
    static TEST_RING_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The 13:35 panic: `raw[..262144]` when byte 262144 sits inside a '–' (U+2013).
    #[test]
    fn cap_rounds_down_to_char_boundary() {
        // '–' at bytes 262143..262146 (the journal's exact offsets): index 262144 is
        // mid-char, so `&s[..262144]` panics; `cap` cuts at the boundary 262143.
        let s = "a".repeat(262143) + "\u{2013}tail";
        assert_eq!(cap(&s, 262144), "a".repeat(262143));
        assert_eq!(cap(&s, 2), "aa"); // n < len: plain prefix at a boundary
        assert_eq!(cap(&s, s.len() + 7), s); // n > len: the whole string
        assert_eq!(cap("\u{2013}x", 1), ""); // n mid leading char: round down to 0
    }

    /// The `set_response` cap has the same mid-char panic as `begin_record`/`append_text`.
    #[test]
    fn set_response_caps_at_char_boundary() {
        let _guard = TEST_RING_LOCK.lock().unwrap();
        let id = begin("/v1/chat/completions", "m", &json!({}));
        // `dump_indent2({"text": s})` has a 13-byte prefix; '–' starts at byte
        // 13 + 262130 = 262143, so byte 262144 lands inside it.
        let s = "a".repeat(262130) + "\u{2013}b";
        let raw = dump_indent2(&json!({"text": s}));
        assert!(!raw.is_char_boundary(INPUT_CAP));
        set_response(&id, 200, &json!({"text": s}));
        let rec = request_records(Some(&id)).unwrap();
        assert_eq!(rec["response"], json!(cap(&raw, INPUT_CAP)));
        assert_eq!(rec["response_truncated"], json!(true));
    }

    /// `begin_record()`' record: the exact initial key set of `begin_request()`
    /// (server.py:7012-7022), and the detail's (`_clock` dropped, :7095).
    #[test]
    fn begin_record_shape() {
        let rec = begin_record(
            "/v1/chat/completions",
            "stub",
            &json!({"model": "m", "stream": true, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "hi"}]}),
            1000.5,
            12.0,
        );
        let detail = detail_row(&rec);
        let obj = detail.as_object().unwrap();
        let mut keys: Vec<&str> = obj.keys().map(|k| k.as_str()).collect();
        keys.sort();
        let mut want = vec![
            "first_token_s",
            "id",
            "input",
            "input_truncated",
            "load_s",
            "model",
            "output",
            "output_truncated",
            "path",
            "queue_s",
            "reasoning",
            "reasoning_truncated",
            "response_format",
            "started_at",
            "state",
            "stream",
        ];
        want.sort();
        assert_eq!(keys, want); // no `_clock` in the detail (:7095)
        assert!(rec.contains_key("_clock")); // ... though the record holds it
        assert_eq!(obj["id"], rec["id"]);
        assert_eq!(obj["path"], "/v1/chat/completions");
        assert_eq!(obj["model"], "m");
        assert_eq!(obj["started_at"], 1000.5);
        assert_eq!(obj["state"], "queued");
        assert_eq!(obj["stream"], true);
        assert_eq!(obj["response_format"], "json_object");
        assert_eq!(obj["input"], "{\n  \"model\": \"m\",\n  \"stream\": true,\n  \"response_format\": {\n    \"type\": \"json_object\"\n  },\n  \"messages\": [\n    {\n      \"role\": \"user\",\n      \"content\": \"hi\"\n    }\n  ]\n}"); // indent=2, serde's key order (insertion, with `preserve_order`)
        assert_eq!(obj["input_truncated"], false);
        assert_eq!(obj["output"], "");
        assert_eq!(obj["reasoning"], "");
        assert_eq!(obj["output_truncated"], false);
        assert_eq!(obj["reasoning_truncated"], false);
        assert_eq!(obj["queue_s"], 0.0);
        assert_eq!(obj["load_s"], 0.0);
        assert_eq!(obj["first_token_s"], Value::Null);
        assert_eq!(obj["state"], "queued");
    }

    /// `req.get("model") or self.model` and the non-dict `response_format` guard (:7013-7016).
    #[test]
    fn begin_defaults() {
        let rec = begin_record(
            "/v1/completions",
            "server-model",
            &json!({"model": "", "response_format": "text"}),
            1.0,
            2.0,
        );
        assert_eq!(rec["model"], "server-model"); // empty string is falsy
        assert_eq!(rec["response_format"], Value::Null); // not a dict
        assert_eq!(rec["stream"], false); // absent
    }

    /// The list row (server.py:7097-7100): the body keys dropped, `kind` and `wallclock_s`
    /// added, and the `sort(key=started_at, reverse=True)` order.
    #[test]
    fn list_row_shape_and_order() {
        let a = begin_record(
            "/v1/chat/completions",
            "m",
            &json!({"messages": []}),
            1.0,
            clock_secs(),
        );
        let b = begin_record(
            "/v1/messages",
            "m",
            &json!({"messages": []}),
            2.0,
            clock_secs(),
        );
        let rows = records_from(&[a.clone(), b.clone()], None).unwrap();
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["id"], b["id"]); // started_at 2.0 first
        assert_eq!(rows[1]["id"], a["id"]);
        for r in rows {
            let obj = r.as_object().unwrap();
            for k in ["input", "output", "reasoning", "response", "_clock"] {
                assert!(!obj.contains_key(k), "{k} must not reach the row");
            }
            assert_eq!(obj["kind"], "text");
            assert_eq!(obj["stream"], false);
            assert_eq!(obj["state"], "queued");
            assert!(obj["wallclock_s"].as_f64().unwrap() >= 0.0); // perf_counter - _clock
            assert!(obj["wallclock_s"].as_f64().unwrap() < 60.0);
        }
        // the finished record keeps its own `wallclock_s` (:7100)
        let done = {
            let mut r = a.clone();
            r.insert("wallclock_s".into(), json!(4.5));
            r.insert("state".into(), json!("completed"));
            r
        };
        let row = records_from(&[done], None).unwrap()[0].clone();
        assert_eq!(row["wallclock_s"], 4.5);
        assert_eq!(row["state"], "completed");
        // `?id=` reads the same record's detail (:7095)
        let detail = records_from(&[a, b.clone()], Some(b["id"].as_str().unwrap())).unwrap();
        assert_eq!(detail["path"], "/v1/messages");
        assert!(!detail.as_object().unwrap().contains_key("_clock"));
    }

    /// `records is None` for an id the ring no longer holds: the route's 404 body (:11624).
    #[test]
    fn detail_missing_is_none() {
        assert!(records_from(&[], Some("deadbeefcafe")).is_none());
    }

    /// The ring keeps the last 100 records (`maxlen=100`, :6006), the oldest dropping off.
    #[test]
    fn ring_retention() {
        let _guard = TEST_RING_LOCK.lock().unwrap();
        for _ in 0..(RETENTION + 5) {
            begin("/v1/completions", "m", &json!({}));
        }
        let rows = request_records(None).unwrap();
        assert_eq!(rows.as_array().unwrap().len(), RETENTION);
    }

    /// The text card (server.py:7112-7117): `auto_load` false (no engine restart), `slots` 1
    /// (batch 0), the zero totals beside the model's id and context.
    #[test]
    fn monitor_models_text_card() {
        let cards = monitor_models("xestrata-iq3_s", 4096, true, 100.0);
        let cards = cards.as_array().unwrap();
        assert_eq!(cards.len(), 1);
        let c = &cards[0];
        let mut keys: Vec<&str> = c.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "aliases",
                "auto_load",
                "context",
                "error",
                "id",
                "in_flight",
                "kind",
                "loaded",
                "loading",
                "queued",
                "slots",
                "totals"
            ]
        );
        assert_eq!(c["kind"], "text");
        assert_eq!(c["id"], "xestrata-iq3_s");
        assert_eq!(c["aliases"], json!([]));
        assert_eq!(c["loaded"], true);
        assert_eq!(c["auto_load"], false); // hasattr(engine, "restart") is false here
        assert_eq!(c["loading"], Value::Null);
        assert_eq!(c["in_flight"], 1); // busy
        assert_eq!(c["queued"], 0);
        assert_eq!(c["slots"], 1); // max(1, batch 0)
        assert_eq!(c["context"], 4096);
        assert_eq!(c["totals"]["since"], 100.0);
        assert_eq!(c["totals"]["requests"], 0);
        assert_eq!(c["error"], Value::Null);
    }
}
