// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/chat/completions: the role chunk before the first data (server.py:10471), keep-alive
//! comments on `PP`, `data: [DONE]` last, and the non-stream chat.completion body.
//! `n` above 1 runs the choices one after another (`openai_choices`, server.py:10564): every
//! chunk carries the first choice's id/created under its own index, and the aggregated usage
//! rides the last choice's finishing chunk.

use std::convert::Infallible;
use std::sync::Arc;

use crate::jsonbody::JiterJson;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::sampling_keys;
use crate::gen::{collect, run_gen, CallStream, GenMsg};
use crate::openai::{self, ChunkIds};
use crate::routes::{authorized, deny, json_resp, sidecar, sidecar_error, AppState, LastPrompt};

fn sse_data(v: &Value) -> SseEvent {
    SseEvent::default().data(serde_json::to_string(v).unwrap())
}

/// `openai_choices` usage aggregation (server.py:10581-10591): the prompt of the first choice,
/// every choice's completion tokens summed, `total_tokens = prompt + done`.
fn add_usage(total: &mut Option<Value>, u: Value) {
    match total.as_mut() {
        None => *total = Some(u),
        Some(t) => {
            let done = t
                .get("completion_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(0)
                + u.get("completion_tokens")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
            let prompt = t.get("prompt_tokens").and_then(|v| v.as_i64()).unwrap_or(0);
            t["completion_tokens"] = json!(done);
            t["total_tokens"] = json!(prompt + done);
        }
    }
}

pub async fn chat(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // `Service.begin_request()` after the guard (:13473-13477): the `/api-monitor` row.
    let rec = crate::api_monitor::begin("/v1/chat/completions", &st.model, &req);
    // the handler's `finally` (:13487-13493): for a stream the record closes when the stream
    // task ends (Python's generator finishes inside `run()` before its `finally`), so the
    // `Guard` lives in the task; for a non-stream reply it closes when the handler returns.
    let _guard = if req.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        None
    } else {
        Some(crate::api_monitor::Guard::new(&rec))
    };
    let n = match openai::n_value(&req) {
        Ok(n) => n,
        Err(msg) => {
            let body = openai::error_body(400, &msg, None, Some("n"), None);
            crate::api_monitor::set_response(&rec, 400, &body);
            return json_resp(StatusCode::BAD_REQUEST, body);
        }
    };
    let render = match sidecar(&st.kit, &json!({"op": "render",
                                                "messages": req.get("messages").cloned().unwrap_or_else(|| json!([])),
                                                "tools": req.get("tools").cloned(),
                                                "chat_template_kwargs": req.get("chat_template_kwargs").cloned()})).await {
        Ok(r) => r,
        Err(e) => {
            crate::api_monitor::set_response(&rec, e.0.as_u16(), &e.1);
            return json_resp(e.0, e.1);
        }
    };
    if render.get("error").is_some() {
        let (status, body) = sidecar_error(render);
        crate::api_monitor::set_response(&rec, status.as_u16(), &body);
        return json_resp(status, body);
    }
    let prompt = render
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let enc = match sidecar(
        &st.kit,
        &json!({"op": "encode", "text": prompt, "parse_special": true}),
    )
    .await
    {
        Ok(r) => r,
        Err(e) => {
            crate::api_monitor::set_response(&rec, e.0.as_u16(), &e.1);
            return json_resp(e.0, e.1);
        }
    };
    let ids: Vec<u32> = enc
        .get("ids")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as u32)
                .collect()
        })
        .unwrap_or_default();
    // Service.last_prompt (server.py:5937, 2444b98e4): the resolved tuple row_offsets() reads.
    if let Ok(mut g) = st.last_request.try_lock() {
        *g = Some(LastPrompt {
            messages: render.get("messages").cloned().unwrap_or_else(|| json!([])),
            tools: render.get("tools").cloned().unwrap_or(Value::Null),
            kwargs: render.get("kwargs").cloned().unwrap_or_else(|| json!({})),
            ids: ids.clone(),
        });
    }
    let keys = sampling_keys(&req);
    let max_new = openai::max_new(&req);
    let render_tools = render.get("tools").cloned();
    let rx = match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new).await {
        Ok(rx) => rx,
        Err(e) => {
            let body = e.openai_body();
            crate::api_monitor::set_response(&rec, e.status().as_u16(), &body);
            return json_resp(e.status(), body);
        }
    };
    let fp = st.fingerprint();
    if req.get("stream").and_then(|v| v.as_bool()) == Some(true) {
        let model = st.model.clone();
        let req = req.clone(); // the n>1 choices re-run the same request after the spawn
        let render_tools = render_tools.clone();
        let (tx, out) = tokio::sync::mpsc::channel::<Result<SseEvent, Infallible>>(64);
        tokio::spawn(async move {
            let _guard = crate::api_monitor::Guard::new(&rec);
            let ck = ChunkIds::new(&model, &fp);
            let mut total: Option<Value> = None;
            let mut rx = Some(rx);
            // the record's `output`/`reasoning` append (:14788-14790) and `ttft_ms`
            // (:14772) as the deltas arrive
            let began = std::time::Instant::now();
            let mut ttft_noted = false;
            for k in 0..n {
                // choices 2..n: the same rendered prompt, one generation after another
                let mut rxs = match rx.take() {
                    Some(r) => r,
                    None => match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new)
                        .await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = tx.send(Ok(sse_data(&e.openai_body()))).await;
                            return; // a choice that fails ends the whole request
                        }
                    },
                };
                let mut sent_role = false;
                let mut last_finish: Option<(String, i64, i64)> = None;
                let mut cs = CallStream::default();
                while let Some(msg) = rxs.recv().await {
                    let mut items: Vec<SseEvent> = Vec::new();
                    match msg {
                        GenMsg::Events(events) => {
                            for e in events.as_array().into_iter().flatten() {
                                if !ttft_noted {
                                    ttft_noted = true;
                                    crate::api_monitor::note(
                                        &rec,
                                        "timings",
                                        json!({"ttft_ms": (began.elapsed().as_secs_f64() * 1000.0).round()}),
                                    );
                                }
                                if let Some(d) = cs.delta(&e) {
                                    if !sent_role {
                                        sent_role = true;
                                        items.push(sse_data(&ck.chunk_at(
                                            json!({"role": "assistant", "content": ""}),
                                            None,
                                            k,
                                        )));
                                    }
                                    if let Some(t) = d.get("content").and_then(Value::as_str) {
                                        crate::api_monitor::append_text(&rec, "output", t);
                                    }
                                    if let Some(t) =
                                        d.get("reasoning_content").and_then(Value::as_str)
                                    {
                                        crate::api_monitor::append_text(&rec, "reasoning", t);
                                    }
                                    items.push(sse_data(&ck.chunk_at(d, None, k)));
                                }
                            }
                        }
                        GenMsg::Progress => items.push(SseEvent::default().comment("keep-alive")),
                        GenMsg::Finish {
                            finish,
                            events,
                            prompt_tokens,
                            generated,
                        } => {
                            for e in events.as_array().into_iter().flatten() {
                                if let Some(d) = cs.delta(&e) {
                                    if !sent_role {
                                        sent_role = true;
                                        items.push(sse_data(&ck.chunk_at(
                                            json!({"role": "assistant", "content": ""}),
                                            None,
                                            k,
                                        )));
                                    }
                                    items.push(sse_data(&ck.chunk_at(d, None, k)));
                                }
                            }
                            add_usage(&mut total, openai::usage(prompt_tokens, generated));
                            // `:10542-10545`: only a whole streamed call set turns "stop"
                            // into "tool_calls" (a call the output ended inside stays "stop").
                            last_finish =
                                Some((cs.finish_reason(&finish), prompt_tokens, generated));
                        }
                        GenMsg::Error(msg) => {
                            crate::api_monitor::note(&rec, "error", json!(msg));
                            items.push(sse_data(&openai::error_body(500, &msg, None, None, None)))
                        }
                    }
                    for it in items {
                        if tx.send(Ok(it)).await.is_err() {
                            // `outcome = "cancelled"` (server.py:13484): the client hung up
                            crate::api_monitor::note(&rec, "outcome", json!("cancelled"));
                            return; // client disconnected; run_gen already saw the closed sender and STOPped
                        }
                    }
                    if let Some((finish, _, _)) = &last_finish {
                        let mut chunk = ck.chunk_at(json!({}), Some(finish), k);
                        if k == n - 1 {
                            // openai_choices: the usage rides only the last choice's finishing chunk
                            chunk["usage"] = total.take().unwrap_or_else(|| json!({}));
                        }
                        let _ = tx.send(Ok(sse_data(&chunk))).await;
                        break;
                    }
                }
                if last_finish.is_none() {
                    // the choice errored mid-stream: the error chunk is not a completion
                    // event, so close with an explicit "stop" finish + [DONE] — a stream
                    // that ends without one reads as "upstream stream ended before a
                    // completion event" (500) at the client.
                    let mut chunk = ck.chunk_at(json!({}), Some("stop"), k);
                    if k == n - 1 {
                        chunk["usage"] = total.take().unwrap_or_else(|| json!({}));
                    }
                    let _ = tx.send(Ok(sse_data(&chunk))).await;
                    break;
                }
            }
            let _ = tx.send(Ok(SseEvent::default().data("[DONE]"))).await;
        });
        Sse::new(ReceiverStream::new(out))
            .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(10)))
            .into_response()
    } else {
        let mut choices = Vec::new();
        let mut total: Option<Value> = None;
        let mut first_rx = Some(rx);
        for k in 0..n {
            let mut rxs = match first_rx.take() {
                Some(r) => r,
                None => match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new).await
                {
                    Ok(r) => r,
                    Err(e) => return json_resp(e.status(), e.openai_body()),
                },
            };
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut calls = Vec::<Value>::new();
            let mut finish = "stop".to_string();
            let (mut prompt_tokens, mut generated) = (0i64, 0i64);
            let mut err: Option<String> = None;
            let mut cs = CallStream::default();
            while let Some(msg) = rxs.recv().await {
                match msg {
                    GenMsg::Events(events) => {
                        collect(events, &mut cs, &mut content, &mut reasoning, &mut calls)
                    }
                    GenMsg::Progress => {}
                    GenMsg::Finish {
                        finish: f,
                        events,
                        prompt_tokens: pt,
                        generated: g,
                    } => {
                        collect(events, &mut cs, &mut content, &mut reasoning, &mut calls);
                        finish = cs.finish_reason(&f);
                        prompt_tokens = pt;
                        generated = g;
                    }
                    GenMsg::Error(msg) => err = Some(msg),
                }
            }
            if let Some(msg) = err {
                // "A choice that fails ends the whole request" (openai_choices docstring)
                let body = openai::error_body(500, &msg, None, None, None);
                crate::api_monitor::set_response(&rec, 500, &body);
                return json_resp(StatusCode::INTERNAL_SERVER_ERROR, body);
            }
            add_usage(&mut total, openai::usage(prompt_tokens, generated));
            // `:10664-10667`: a call the output ended inside (arguments not whole JSON)
            // is dropped unless the round finished on "tool_calls"; content "" -> null.
            if finish != "tool_calls" {
                calls.retain(|c| {
                    serde_json::from_str::<Value>(c["function"]["arguments"].as_str().unwrap_or(""))
                        .is_ok()
                });
            }
            let mut message = json!({"role": "assistant",
                                     "content": if content.is_empty() { Value::Null } else { json!(content) }});
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning);
                message["reasoning"] = json!(reasoning);
            }
            if !calls.is_empty() {
                message["tool_calls"] = Value::Array(calls);
            }
            choices.push(
                json!({"index": k, "message": message, "finish_reason": finish, "logprobs": null}),
            );
        }
        let body = json!({"id": openai::new_id("chatcmpl"), "object": "chat.completion",
                                         "created": openai::now_unix(), "model": st.model, "system_fingerprint": fp,
                                         "choices": choices,
                                         "usage": total.unwrap_or_else(|| json!({}))});
        crate::api_monitor::set_response(&rec, 200, &body);
        json_resp(StatusCode::OK, body)
    }
}
