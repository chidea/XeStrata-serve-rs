// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/completions: prompt string | string[] | token-id[] -> the text_completion body
//! (server.py:10225), with `cut` applying stop strings to the accumulated text (server.py:2200).

use std::sync::Arc;

use crate::jsonbody::JiterJson;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};

use crate::engine::{self, sampling_keys};
use crate::gen::{run_gen, GenMsg};
use crate::openai;
use crate::routes::{authorized, deny, json_resp, sidecar, AppState};

/// `completion_prompt`: a list of token ids; text prompts are encoded by the sidecar below.
fn prompt_ids(req: &Value) -> Option<Vec<u32>> {
    match req.get("prompt") {
        Some(Value::Array(a)) if a.iter().all(|v| v.is_i64()) => {
            Some(a.iter().map(|v| v.as_i64().unwrap() as u32).collect())
        }
        _ => None,
    }
}

fn prompt_text(req: &Value) -> Option<String> {
    match req.get("prompt") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(a)) if a.iter().all(|v| v.is_string()) => Some(
            a.iter()
                .map(|v| v.as_str().unwrap())
                .collect::<Vec<_>>()
                .join(""),
        ),
        _ => None,
    }
}

fn ids_of(reply: &Value) -> Vec<u32> {
    reply
        .get("ids")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as u32)
                .collect()
        })
        .unwrap_or_default()
}

pub async fn completions(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // `Service.begin_request()` after the guard (:13473-13477): the `/api-monitor` row.
    let rec = crate::api_monitor::begin("/v1/completions", &st.model, &req);
    let _guard = crate::api_monitor::Guard::new(&rec);
    if let Err(msg) = openai::n_only_one(&req) {
        let body = openai::error_body(400, &msg, None, Some("n"), None);
        crate::api_monitor::set_response(&rec, 400, &body);
        return json_resp(StatusCode::BAD_REQUEST, body);
    }
    let ids = match prompt_ids(&req) {
        Some(ids) => ids,
        None => match prompt_text(&req) {
            Some(text) => match sidecar(
                &st.kit,
                &json!({"op": "encode", "text": text, "parse_special": true}),
            )
            .await
            {
                Ok(r) => ids_of(&r),
                Err(e) => {
                    crate::api_monitor::set_response(&rec, e.0.as_u16(), &e.1);
                    return json_resp(e.0, e.1);
                }
            },
            None => {
                let body = openai::error_body(
                    400,
                    "prompt must be a string, a list of strings or a list of token ids",
                    None,
                    Some("prompt"),
                    None,
                );
                crate::api_monitor::set_response(&rec, 400, &body);
                return json_resp(StatusCode::BAD_REQUEST, body);
            }
        },
    };
    let stop = match openai::stop_strings(&req) {
        Ok(s) => s,
        Err(msg) => {
            let body = openai::error_body(400, &msg, None, Some("stop"), None);
            crate::api_monitor::set_response(&rec, 400, &body);
            return json_resp(StatusCode::BAD_REQUEST, body);
        }
    };
    // The Python `/v1/completions` never opens a parse session (`generate(ids, ...)`
    // server.py:10011): no tools, so no `tool_args` text can leak into the completion.
    let rx = match run_gen(
        &st,
        &req,
        None,
        &ids,
        &sampling_keys(&req),
        openai::max_new(&req),
        None,
    )
    .await
    {
        Ok(rx) => rx,
        Err(e) => {
            let body = e.openai_body();
            crate::api_monitor::set_response(&rec, e.status().as_u16(), &body);
            return json_resp(e.status(), body);
        }
    };
    // completions decode text deltas; stop cuts the accumulated text (server.py:2200).
    let mut text = String::new();
    let mut lp_lines: Vec<(Option<u32>, String)> = Vec::new();
    let mut finish = "stop".to_string();
    let (mut prompt_tokens, mut generated) = (0i64, 0i64);
    let mut err: Option<String> = None;
    let mut rx = rx;
    while let Some(msg) = rx.recv().await {
        match msg {
            GenMsg::Events(events) => {
                for e in events.as_array().into_iter().flatten() {
                    text.push_str(e.get("text").and_then(|v| v.as_str()).unwrap_or(""));
                }
            }
            // `legacy_chunks` (:11349-11360) has no logprobs wrapper; the drive's per-token
            // logprob pairs ride past unobserved.
            GenMsg::LpDelta(_) => {}
            GenMsg::Progress => {}
            // `rejected` is not projected here: the oracle surfaces it on
            // /v1/chat/completions only (server.py:11440, 11574).
            GenMsg::Finish {
                finish: f,
                events,
                prompt_tokens: pt,
                generated: g,
                lp,
                ..
            } => {
                for e in events.as_array().into_iter().flatten() {
                    text.push_str(e.get("text").and_then(|v| v.as_str()).unwrap_or(""));
                }
                finish = f;
                prompt_tokens = pt;
                generated = g;
                lp_lines = lp;
            }
            GenMsg::Error(msg) => err = Some(msg),
        }
    }
    if let Some(msg) = err {
        let body = openai::error_body(500, &msg, None, None, None);
        crate::api_monitor::set_response(&rec, 500, &body);
        return json_resp(StatusCode::INTERNAL_SERVER_ERROR, body);
    }
    let (cut, stopped) = openai::cut(&text, &stop);
    if stopped {
        finish = "stop".to_string();
    }
    // `LogprobEntries.take()` (server.py:11186-11213): a completion opens no parse session
    // and has no thinking, so every entry lands under "content" (the oracle's legacy
    // completions lists, :11068-11101, are not ported; this keeps the entry object).
    let logprobs = if engine::top_logprobs(&req).is_some() {
        let mut kit = st.kit.clone().lock_owned().await;
        let mut lps = engine::LogprobEntries::new(
            &mut kit,
            &st.stop_ids,
            engine::allowed_ids(&req),
            lp_lines,
        );
        json!({"content": lps.take()})
    } else {
        Value::Null
    };
    let body = json!({"id": openai::new_id("cmpl"), "object": "text_completion",
                                     "created": openai::now_unix(), "model": st.model,
                                     "system_fingerprint": st.fingerprint(),
                                     "choices": [{"index": 0, "text": cut, "finish_reason": finish, "logprobs": logprobs}],
                                     "usage": openai::usage(prompt_tokens, generated)});
    crate::api_monitor::set_response(&rec, 200, &body);
    json_resp(StatusCode::OK, body)
}
