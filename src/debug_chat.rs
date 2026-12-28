// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `POST /v1/xestrata/debug/chat` (serve/server.py:12218-12230): the web page's chat record for
//! the debug chat log (`serve/debuglog.py::DebugLog.chat`, which writes `chats/<id>.json`).
//!
//! Not ported, and why: `main.rs` has no debug-log flag or config key, so `svc.debug_log` is
//! always `None` in this port and Python's first gate answers the 404 (the same absent-
//! subsystem call as `cache.rs`'s `exchange` for the unflagged `/v1/exchange`).  Everything
//! behind that gate - `json.loads(self._body() or b"{}")`, the `CHAT_ID` guard
//! (`^[A-Za-z0-9_-]{1,80}$`, debuglog.py:20), the atomic `chats/<id>.json` write of
//! `json.dumps(scrub(record), ensure_ascii=False, default=str)` (:119-135) and the 400 body
//! `{"error": {"type": "invalid_request_error", "message": "send a chat with its id"}}` - waits
//! for the flag; the gate answers before any body is read, exactly like Python's.

use axum::http::StatusCode;
use axum::response::Response;
use serde_json::json;

use crate::routes::json_resp;

/// `svc.debug_log is None` (server.py:12219): the log is off, so the record is not saved.
pub async fn chat() -> Response {
    json_resp(
        StatusCode::NOT_FOUND,
        json!({"error": {"message": "the debug chat log is off"}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    /// The gate's answer (server.py:12220): the exact 404 body, no auth and no body read.
    #[tokio::test]
    async fn chat_gate_404() {
        let res = chat().await;
        assert_eq!(res.status(), StatusCode::NOT_FOUND);
        let body = to_bytes(res.into_body(), 1024).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"error": {"message": "the debug chat log is off"}})
        );
    }
}
