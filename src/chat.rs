// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/chat/completions: the role chunk before the first data (server.py:10471), keep-alive
//! comments on `PP`, `data: [DONE]` last, and the non-stream chat.completion body.
//! `n` above 1 runs the choices one after another (`openai_choices`, server.py:10564): every
//! chunk carries the first choice's id/created under its own index, and the aggregated usage
//! rides the last choice's finishing chunk.

use std::convert::Infallible;
use std::io::Write as _;
use std::sync::Arc;

use crate::jsonbody::JiterJson;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tokio_stream::wrappers::ReceiverStream;

use crate::engine::{self, sampling_keys};
use crate::gen::{collect, run_gen, CallStream, GenMsg};
use crate::openai::{self, ChunkIds};
use crate::routes::{authorized, deny, json_resp, sidecar, sidecar_error, AppState, LastPrompt};
use crate::vision;

fn sse_data(v: &Value) -> SseEvent {
    SseEvent::default().data(serde_json::to_string(v).unwrap())
}

/// `spell()` (server.py:11149-11171) over the entries a streaming drive queued: the ones
/// whose token texts spell `text` (both ends on an entry boundary), drained from the queue;
/// when no such range exists, everything queued is flushed whole (:11171), so a piece the
/// parser rewrites still accounts for every entry.
fn spell_pending(pending: &mut Vec<Value>, text: &str) -> Vec<Value> {
    let joined: String = pending
        .iter()
        .map(|e| e["token"].as_str().unwrap_or(""))
        .collect();
    let mut at: Vec<usize> = Vec::with_capacity(pending.len() + 1);
    at.push(0);
    for e in pending.iter() {
        at.push(at[at.len() - 1] + e["token"].as_str().unwrap_or("").len());
    }
    let mut i = joined.find(text);
    while let Some(pos) = i {
        if text.is_empty() {
            break; // `while i >= 0 and text:` (:11157)
        }
        if let Some(a) = at.iter().position(|&x| x == pos) {
            let end = pos + text.len();
            if let Some(b) = (a + 1..at.len()).find(|&j| at[j] == end) {
                return pending.drain(a..b).collect();
            }
        }
        i = joined[pos + 1..].find(text).map(|j| pos + 1 + j);
    }
    std::mem::take(pending)
}

/// `openai_chunks` (:11287-11295): for one chunk's delta, the queued entries that spell its
/// `reasoning_content` or `content` text, as `{"reasoning_content": [...], "content": [...]}`;
/// `None` when neither key spells anything (the choice keeps no `logprobs` key).
fn choice_logprobs(pending: &mut Vec<Value>, d: &Value) -> Option<Value> {
    let mut o = serde_json::Map::new();
    for key in ["reasoning_content", "content"] {
        if let Some(t) = d.get(key).and_then(Value::as_str) {
            // `if d.get(key):` (:11290): an empty piece spells nothing.
            if t.is_empty() {
                continue;
            }
            let got = spell_pending(pending, t);
            if !got.is_empty() {
                o.insert(key.to_string(), json!(got));
            }
        }
    }
    (!o.is_empty()).then(|| Value::Object(o))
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
    let mut ids: Vec<u32> = enc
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
    // `Service._prepare`'s image path (server.py:8432-8520): every `image_url` part of the
    // normalized messages goes through `Vision` and becomes one combined `.sve` file, written
    // after the render/encode 400 gates (the 529/overflow gates live in `run_gen`, which
    // unlinks the file on those paths — `drop_embeddings`, server.py:8682-8689); the GEN
    // line then reads `GENI {max_new}{keys} {path}` (server.py:3427) and
    // `strata_img_keys: stems` (server.py:9180-9181) makes `sampling_keys` emit
    // `img_keys=stem,stem` (server.py:2285-2289).
    let images = render
        .get("messages")
        .and_then(Value::as_array)
        .map(|a| crate::messages::images_of(a))
        .unwrap_or_default();
    let mut img_keys: Option<Vec<String>> = None;
    let mut embeddings: Option<std::path::PathBuf> = None;
    if !images.is_empty() {
        let refuse = |status: u16, msg: &str| -> Response {
            let body = openai::error_body(status, msg, Some("invalid_request_error"), None, None);
            crate::api_monitor::set_response(&rec, status, &body);
            json_resp(StatusCode::from_u16(status).unwrap(), body)
        };
        let Some(lock) = st.vision.as_ref() else {
            // `:8346-8353`: no `vision` section (and no `--device cpu` reason) is the
            // setup sentence; the `text_only` gate above it is the CPU sentence.
            if let Some(reason) = &st.text_only {
                return refuse(400, &format!("images are not available: {reason}"));
            }
            return refuse(
                400,
                "this server was started without the vision encoder (run setup again and choose 'vision'), so it cannot read images",
            );
        };
        let mut v = lock.lock().await;
        let dir = v.dir.clone();
        let mut stems = Vec::new();
        let mut sves = Vec::new();
        let mut rows = Vec::new();
        for src in &images {
            // `_encode_normalized`'s `data:` decode (`images.py:1155`); `http(s)` hosts and
            // `file_id` are not ported.
            let bytes = match vision::data_url_bytes(src.as_str().unwrap_or("")) {
                Ok(b) => b,
                Err(msg) => return refuse(400, &msg),
            };
            let stem = match v.normalize(&bytes) {
                Ok(s) => s,
                Err(msg) => return refuse(400, &msg),
            };
            let (sve, tokens) = match v.encode(&stem).await {
                Ok(t) => t,
                Err(msg) => return refuse(400, &msg),
            };
            rows.push(tokens);
            // `embeddings.keys = [p.stem[:16] for p in src_paths]` (`:8495`): the key is the
            // first 16 hex chars of the `{sha256[:32]}-...` stem, which is what the
            // `img_keys` hex gate (engine.rs:895-903) then accepts.
            stems.push(stem[..16].to_string());
            sves.push(sve);
        }
        drop(v);
        // `write_temporary(combined, src_paths)` (server.py:216-224, :8510): the plain
        // concatenation of the per-image `.sve` bytes with no header (the oracle's `SVM1`
        // manifest line belongs to the unported `mode: "dynamic"` splice store).
        let total: i64 = sves
            .iter()
            .map(|p| std::fs::metadata(p).map(|m| m.len() as i64).unwrap_or(0))
            .sum();
        let combined = vision::combined_path(&dir, total);
        let mut buf: Vec<u8> = Vec::with_capacity(total.max(0) as usize);
        for p in &sves {
            match std::fs::read(p) {
                Ok(b) => buf.extend_from_slice(&b),
                Err(e) => return refuse(400, &format!("the image could not be read ({e})")),
            }
        }
        // `write_temporary` (`:216-224`): `os.open(path, O_WRONLY|O_CREAT|O_TRUNC, 0o600)`
        // (`:219`) creates the embeddings file mode-`0600` atomically — never a
        // world-readable window between create and `chmod`.
        #[cfg(unix)]
        let opened = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&combined)
        };
        #[cfg(not(unix))]
        let opened = std::fs::File::create(&combined);
        let mut file = match opened {
            Ok(f) => f,
            Err(e) => return refuse(400, &format!("the image could not be written ({e})")),
        };
        if let Err(e) = file.write_all(&buf) {
            return refuse(400, &format!("the image could not be written ({e})"));
        }
        img_keys = Some(stems);
        embeddings = Some(combined);
        // `:8404-8419`: one <|im_start|> marker pad -> one  per image token. Only
        // the pads the template wrote right after a <|im_start|> (server.py:8355 `start`) are
        // images: the same literal inside a message (the `parse_special=False` spelling,
        // `:8404`) stays text, or the counts no longer match (`the prompt and its images
        // do not match`, `:8413-8419`).
        let pad = match sidecar(
            &st.kit,
            &json!({"op": "encode", "text": crate::messages::IMAGE_PAD, "parse_special": true}),
        )
        .await
        {
            Ok(r) => r
                .get("ids")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            Err(_) => None,
        };
        let start = match sidecar(
            &st.kit,
            &json!({"op": "encode", "text": crate::messages::VISION_START, "parse_special": true}),
        )
        .await
        {
            Ok(r) => r
                .get("ids")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            Err(_) => None,
        };
        match (pad, start) {
            (Some(pad), Some(start)) => {
                let literal = match sidecar(
                    &st.kit,
                    &json!({"op": "encode", "text": crate::messages::IMAGE_PAD, "parse_special": false}),
                )
                .await
                {
                    Ok(r) => r
                        .get("ids")
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_u64())
                                .map(|v| v as u32)
                                .collect::<Vec<u32>>()
                        })
                        .unwrap_or_default(),
                    Err(_) => vec![pad],
                };
                ids = match expand_image_pads(&ids, &rows, pad, start, &literal) {
                    Ok(v) => v,
                    Err(msg) => return refuse(400, msg),
                };
                if let Ok(mut g) = st.last_request.try_lock() {
                    if let Some(lp) = g.as_mut() {
                        lp.ids = ids.clone();
                    }
                }
            }
            // A vocabulary without the vision markers cannot carry image rows; the engine's
            // own `the prompt has more images than the embeddings file` answers instead.
            _ => {}
        }
    }
    let keys = match &img_keys {
        // `{**(sampling or {}), "strata_img_keys": img_keys}` (server.py:9181).
        Some(stems) => {
            let mut merged = req.clone();
            merged["strata_img_keys"] = json!(stems);
            sampling_keys(&merged)
        }
        None => sampling_keys(&req),
    };
    let max_new = openai::max_new(&req);
    let render_tools = render.get("tools").cloned();
    let rx = match run_gen(
        &st,
        &req,
        render_tools.as_ref(),
        &ids,
        &keys,
        max_new,
        embeddings.as_deref(),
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
                    // `run()` pops `self.embeddings.path` at admission (server.py:9173): only
                    // the first choice reads the combined file, the rest are text.
                    None => {
                        match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new, None)
                            .await
                        {
                            Ok(r) => r,
                            Err(e) => {
                                let _ = tx.send(Ok(sse_data(&e.openai_body()))).await;
                                return; // a choice that fails ends the whole request
                            }
                        }
                    }
                };
                let mut sent_role = false;
                let mut last_finish: Option<(String, i64, i64)> = None;
                // `fin["rejected_tool_calls"]` (server.py:11440-11441) rides this choice's
                // finishing chunk; the non-stream body reads it off the last choice.
                let mut last_rejected: Vec<Value> = Vec::new();
                let mut cs = CallStream::default();
                // `openai_chunks` (:11283-11295): the drive's `LpDelta` entries queue here
                // (`_pump` :1657-1658 pairs each `LP` line with the `T` before it) and go to
                // the chunk whose text spells them, under `logprobs.content` or
                // `logprobs.reasoning_content`.
                let mut lp_pending: Vec<Value> = Vec::new();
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
                                    let mut chunk = ck.chunk_at(d, None, k);
                                    // `c["choices"][0].setdefault("logprobs", {})[key] =
                                    // got` (:11293-11295): only a non-empty spell result
                                    // creates the key.
                                    if let Some(l) = choice_logprobs(
                                        &mut lp_pending,
                                        &chunk["choices"][0]["delta"],
                                    ) {
                                        chunk["choices"][0]["logprobs"] = l;
                                    }
                                    items.push(sse_data(&chunk));
                                }
                            }
                        }
                        GenMsg::Progress => items.push(SseEvent::default().comment("keep-alive")),
                        // `_pump`'s pair as `LpDelta` (server.py:1657-1658): the entry joins
                        // the queue the next spelling chunk drains.
                        GenMsg::LpDelta(d) => lp_pending.extend(d.entries),
                        GenMsg::Finish {
                            finish,
                            events,
                            prompt_tokens,
                            generated,
                            rejected,
                            ..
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
                                    let mut chunk = ck.chunk_at(d, None, k);
                                    if let Some(l) = choice_logprobs(
                                        &mut lp_pending,
                                        &chunk["choices"][0]["delta"],
                                    ) {
                                        chunk["choices"][0]["logprobs"] = l;
                                    }
                                    items.push(sse_data(&chunk));
                                }
                            }
                            add_usage(&mut total, openai::usage(prompt_tokens, generated));
                            // `:10542-10545`: only a whole streamed call set turns "stop"
                            // into "tool_calls" (a call the output ended inside stays "stop").
                            last_finish =
                                Some((cs.finish_reason(&finish), prompt_tokens, generated));
                            last_rejected = rejected;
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
                        // `if fin.get("rejected_tool_calls"):` (server.py:11440): an empty
                        // list (every block read as a call, or none named) stays absent.
                        if !last_rejected.is_empty() {
                            chunk["strata_rejected_tool_calls"] = json!(last_rejected);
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
        // `last["strata_rejected_tool_calls"]` (server.py:11574-11575): `openai_choices`
        // reads the body's value off the last choice's finish event.
        let mut last_rejected: Vec<Value> = Vec::new();
        let mut first_rx = Some(rx);
        for k in 0..n {
            let mut rxs = match first_rx.take() {
                Some(r) => r,
                None => match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new, None)
                    .await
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
            // `openai_chunks` (server.py:11283): `LogprobEntries` only for a request that
            // asked (`top_logprobs(req) is not None`); its `LP` lines ride the finish
            // message. The run task holds the kit lock until it sends, so the guard is
            // taken here, after the finish arrived.
            let want_lp = engine::top_logprobs(&req).is_some();
            // Declared uninitialized: the only read (`kit_guard.as_mut()`) follows
            // the single `= Some(..)` in the Finish arm, so no dead initial store.
            let mut kit_guard: Option<tokio::sync::OwnedMutexGuard<crate::textkit::TextKit>>;
            let mut lps: Option<engine::LogprobEntries> = None;
            while let Some(msg) = rxs.recv().await {
                match msg {
                    GenMsg::Events(events) => collect(
                        events,
                        &mut cs,
                        &mut content,
                        &mut reasoning,
                        &mut calls,
                        lps.as_mut(),
                    ),
                    GenMsg::Progress => {}
                    // The non-stream body renders logprobs from the `Finish.lp` deque with
                    // `take()` (`openai_collect` :11535); a streaming drive's per-delta
                    // events never arrive here.
                    GenMsg::LpDelta(_) => {}
                    GenMsg::Finish {
                        finish: f,
                        events,
                        prompt_tokens: pt,
                        generated: g,
                        rejected,
                        lp,
                    } => {
                        if want_lp {
                            kit_guard = Some(st.kit.clone().lock_owned().await);
                            lps = Some(engine::LogprobEntries::new(
                                kit_guard.as_mut().unwrap(),
                                &st.stop_ids,
                                engine::allowed_ids(&req),
                                lp,
                            ));
                        }
                        collect(
                            events,
                            &mut cs,
                            &mut content,
                            &mut reasoning,
                            &mut calls,
                            lps.as_mut(),
                        );
                        finish = cs.finish_reason(&f);
                        prompt_tokens = pt;
                        generated = g;
                        last_rejected = rejected;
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
            // `openai_collect` (server.py:11576-11579): the object carries "content" and,
            // when thinking produced entries, "reasoning_content"; the port's standing key
            // stays null when the request did not ask or no entry survived.
            let logprobs = match lps {
                Some(l) if !l.content.is_empty() || !l.reasoning.is_empty() => {
                    let mut o = serde_json::Map::new();
                    o.insert("content".to_string(), json!(l.content));
                    if !l.reasoning.is_empty() {
                        o.insert("reasoning_content".to_string(), json!(l.reasoning));
                    }
                    Value::Object(o)
                }
                _ => Value::Null,
            };
            choices.push(
                json!({"index": k, "message": message, "finish_reason": finish, "logprobs": logprobs}),
            );
        }
        let mut body = json!({"id": openai::new_id("chatcmpl"), "object": "chat.completion",
                                         "created": openai::now_unix(), "model": st.model, "system_fingerprint": fp,
                                         "choices": choices,
                                         "usage": total.unwrap_or_else(|| json!({}))});
        // `if last.get("strata_rejected_tool_calls"):` (server.py:11574-11575): the
        // names the model wrote inside a call block that did not read as a declared
        // tool, beside `finish_reason: "stop"` (the text stays as written).
        if !last_rejected.is_empty() {
            body["strata_rejected_tool_calls"] = json!(last_rejected);
        }
        crate::api_monitor::set_response(&rec, 200, &body);
        json_resp(StatusCode::OK, body)
    }
}
/// `:8404-8419`: one `<|im_start|>` marker pad -> one `` per image token. Only the
/// pads the template wrote right after a `<|im_start|>` (`start`) are images: the same
/// literal inside a message (the `parse_special=False` `literal` spelling) stays text, and
/// a prompt whose marker count differs from `rows.len()` answers the oracle's 400.
fn expand_image_pads(
    ids: &[u32],
    rows: &[i64],
    pad: u32,
    start: u32,
    literal: &[u32],
) -> Result<Vec<u32>, &'static str> {
    let mut out: Vec<u32> = Vec::with_capacity(ids.len() + rows.iter().sum::<i64>() as usize);
    let mut k = 0usize;
    for (j, t) in ids.iter().enumerate() {
        if *t == pad && j > 0 && ids[j - 1] == start {
            if k == rows.len() {
                return Err("the prompt and its images do not match");
            }
            out.resize(out.len() + rows[k] as usize, pad);
            k += 1;
        } else if *t == pad {
            out.extend_from_slice(literal);
        } else {
            out.push(*t);
        }
    }
    if k != rows.len() {
        return Err("the prompt and its images do not match");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;
    use crate::textkit::TextKit;
    use crate::vision::Vision;
    use axum::http::HeaderMap;
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
    use tokio::sync::Mutex;

    #[test]
    fn expand_image_pads_matches_the_oracle_loop() {
        let pad = 0xF0E06u32;
        let start = 0xF0E03u32;
        // one marker pad after each <|im_start|> -> that image's row count (server.py:8410).
        assert_eq!(
            expand_image_pads(&[1, start, pad, 2], &[3], pad, start, &[9]).unwrap(),
            vec![1, start, pad, pad, pad, 2]
        );
        // a literal (parse_special=False) spelling inside text stays text (:8412): only the
        // pad right after a `<|im_start|>` is a marker; the next one takes the `literal` ids.
        assert_eq!(
            expand_image_pads(&[start, pad, pad, 7], &[3], pad, start, &[9, 9]).unwrap(),
            vec![start, pad, pad, pad, 9, 9, 7]
        );
        // more markers than images (:8407-8409) and fewer (:8413-8414) answer the 400.
        assert_eq!(
            expand_image_pads(&[start, pad, start, pad], &[3], pad, start, &[9]).unwrap_err(),
            "the prompt and its images do not match"
        );
        assert_eq!(
            expand_image_pads(&[1, 2], &[3], pad, start, &[9]).unwrap_err(),
            "the prompt and its images do not match"
        );
        // two images: each marker takes its own row count, in order.
        assert_eq!(
            expand_image_pads(&[start, pad, start, pad], &[2, 3], pad, start, &[9]).unwrap(),
            vec![start, pad, pad, start, pad, pad, pad]
        );
    }
    /// `_prepare`'s image gate (server.py:8495's ordering: the prompt/400 gates run first, so
    /// the part reaches `data_url_bytes` only for an accepted request): an `https` `image_url`
    /// answers the oracle's `:4323` fall-through sentence (the `http(s)` host fetch itself
    /// is not ported).
    #[tokio::test]
    async fn chat_rejects_an_http_image_url_with_the_not_ported_message() {
        let (vision, _extras) = Vision::from_config(
            &json!({"vision": {"exe": "xestrata-vision", "mmproj": "m.gguf", "model": "m.gguf"}}),
            &[],
        );
        let st = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_strata_engine.sh"),
                    &[],
                    None,
                    &[],
                )
                .await
                .expect("fixture engine"),
            )),
            // `TextKit::fake()` (the `--fake` text kit) answers render/encode without the
            // pack tokenizer files.
            kit: Arc::new(Mutex::new(TextKit::fake())),
            model: "fake".into(),
            api_key: None,
            last_request: Arc::new(Mutex::new(None)),
            started: 0,
            context: 8192,
            fit_max_tokens: true,
            tool_call_recovery: false,
            undeclared_tool_calls: "text".into(),
            version: None,
            info: Arc::new(std::sync::Mutex::new(serde_json::Map::new())),
            busy: Arc::new(AtomicBool::new(false)),
            last_prompt: Arc::new(AtomicI64::new(0)),
            stop_ids: Vec::new(),
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(AtomicU64::new(0)),
            vision: vision.map(|v| Arc::new(Mutex::new(v))),
            text_only: None,
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
        });
        let body = json!({
            "model": "fake",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                {"type": "text", "text": "what is this?"},
            ]}],
        });
        let res = chat(State(st), HeaderMap::new(), JiterJson(body)).await;
        assert_eq!(res.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(res.into_body(), 16_384).await.unwrap();
        let parsed: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            parsed["error"]["message"],
            "an image must be a data: URL, an http(s) URL or a local file path"
        );
    }

    /// An `AppState` over `tests/<fixture>` and `TextKit::fake()` (no pack tokenizer).
    async fn fake_state(fixture: &str) -> Arc<AppState> {
        let exe = format!("{}/tests/{}", env!("CARGO_MANIFEST_DIR"), fixture);
        Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(&exe, &[], None, &[])
                    .await
                    .expect("fixture engine"),
            )),
            kit: Arc::new(Mutex::new(TextKit::fake())),
            model: "fake".into(),
            api_key: None,
            last_request: Arc::new(Mutex::new(None)),
            started: 0,
            context: 8192,
            fit_max_tokens: true,
            tool_call_recovery: false,
            undeclared_tool_calls: "text".into(),
            version: None,
            info: Arc::new(std::sync::Mutex::new(serde_json::Map::new())),
            busy: Arc::new(AtomicBool::new(false)),
            last_prompt: Arc::new(AtomicI64::new(0)),
            stop_ids: Vec::new(),
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(AtomicU64::new(0)),
            vision: None,
            text_only: None,
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
        })
    }

    /// The request the fixture's document answers: one declared tool (`bash`), so the
    /// sidecar reads `<tool_call><function=ghost>` as a call of an undeclared name
    /// (`declared_only`, run_gen) and counts it `unread`.
    fn ghost_request(stream: bool) -> Value {
        json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "list the files"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
            "max_tokens": 64,
            // `TextKit::fake()`'s template advertises thinking levels, so the parse session
            // would run in reasoning mode and never reach the `<function=` name check
            // (`gen.rs:350-365`); `enable_thinking: false` opens it in text mode.
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": stream,
        })
    }

    /// The SSE `data:` payloads of a stream response, in order.
    fn sse_chunks(bytes: &[u8]) -> Vec<Value> {
        String::from_utf8_lossy(bytes)
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).expect("chunk"))
            .collect()
    }

    /// `out["strata_rejected_tool_calls"] = last["strata_rejected_tool_calls"]`
    /// (server.py:11574-11575): the undeclared name rides the non-stream body beside
    /// `finish_reason: "stop"`, and the document stays content text as the model wrote it.
    #[tokio::test]
    async fn chat_answers_strata_rejected_tool_calls_for_an_undeclared_name() {
        let st = fake_state("fake_unread_call_engine.sh").await;
        let res = chat(State(st), HeaderMap::new(), JiterJson(ghost_request(false))).await;
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), 65_536).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["strata_rejected_tool_calls"],
            json!([{"name": "ghost", "reason": "undeclared"}])
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "<tool_call><function=ghost>\n<parameter=cmd>\nls\n</parameter>\n</function>\n"
        );
    }

    /// `last["strata_rejected_tool_calls"] = fin["rejected_tool_calls"]`
    /// (server.py:11440-11441): the same list rides the streamed choice's finishing chunk.
    #[tokio::test]
    async fn chat_stream_carries_strata_rejected_tool_calls_on_the_last_chunk() {
        let st = fake_state("fake_unread_call_engine.sh").await;
        let res = chat(State(st), HeaderMap::new(), JiterJson(ghost_request(true))).await;
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), 262_144)
            .await
            .unwrap();
        let chunks = sse_chunks(&bytes);
        let last = chunks
            .iter()
            .find(|c| c["choices"][0]["finish_reason"] != Value::Null)
            .expect("finishing chunk");
        assert_eq!(
            last["strata_rejected_tool_calls"],
            json!([{"name": "ghost", "reason": "undeclared"}])
        );
        assert_eq!(last["choices"][0]["finish_reason"], "stop");
    }

    // `openai_chunks` (server.py:11271-11296): a streaming `logprobs: true` request pairs
    // each drive `LpDelta` — the `LP` line beside the `T` (`_pump` :1657-1658) — with the
    // SSE chunk whose delta spells it, under `choices[0].logprobs.content`.
    #[tokio::test]
    async fn chat_stream_carries_logprobs_per_delta() {
        let st = fake_state("fake_lp_engine.sh").await;
        let body = json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 64,
            // `TextKit::fake()`'s template advertises thinking levels (see ghost_request);
            // pin content mode so the pieces land on `delta.content`.
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": true,
            "logprobs": true,
            "top_logprobs": 3,
        });
        let res = chat(State(Arc::clone(&st)), HeaderMap::new(), JiterJson(body)).await;
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), 262_144)
            .await
            .unwrap();
        let chunks = sse_chunks(&bytes);
        let h = chunks
            .iter()
            .find(|c| c["choices"][0]["delta"]["content"] == "h")
            .expect("the chunk for the token with the LP line");
        assert_eq!(
            h["choices"][0]["logprobs"]["content"],
            json!([{
                "token": "h",
                "logprob": -0.5,
                "bytes": [104],
                "top_logprobs": [{"token": "h", "logprob": -0.5, "bytes": [104]}]
            }]),
            "the entry the drive rendered for `LP -0.5 104:-0.5`: {bytes:?}"
        );
        // The `T 97` has no `LP` line (`_pump` releases it on `PP`, :1635-1637), so no
        // entry queues and its chunk keeps no `logprobs` key (:11290-11295); neither does
        // the role chunk, the finish chunk or the final usage chunk.
        for c in &chunks {
            if c["choices"][0]["delta"]["content"] != "h" {
                assert!(
                    c["choices"][0].get("logprobs").is_none(),
                    "a chunk without its own LP line gained a logprobs key: {bytes:?}"
                );
            }
        }
        // `top_logprobs(req) is None` (:11278): the drive sends no `LpDelta` event for a
        // plain stream, so no chunk grows the key.
        let plain = json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "x"}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": false},
            "stream": true,
        });
        let res = chat(State(st), HeaderMap::new(), JiterJson(plain)).await;
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), 262_144)
            .await
            .unwrap();
        for c in sse_chunks(&bytes) {
            assert!(
                c["choices"][0].get("logprobs").is_none(),
                "a non-logprobs stream grew a logprobs key: {bytes:?}"
            );
        }
    }

    /// `if fin.get("rejected_tool_calls"):` / `if last.get(...)` (server.py:11440,
    /// 11574): a turn the parser read whole (`unread == 0`) answers without the key.
    #[tokio::test(flavor = "multi_thread")]
    async fn chat_omits_strata_rejected_tool_calls_when_nothing_was_rejected() {
        let st = fake_state("fake_strata_engine.sh").await;
        let res = chat(State(st), HeaderMap::new(), JiterJson(ghost_request(false))).await;
        let bytes = axum::body::to_bytes(res.into_body(), 65_536).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(body.get("strata_rejected_tool_calls").is_none());
    }
}
