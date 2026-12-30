// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The shared engine drive for both generation routes: sidecar parse session in, typed
//! events out. The engine and sidecar locks are held for the whole generation (one
//! generation in flight, like the non-batch path of server.py).

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::engine::{self, Event as EngEvent};
use crate::metrics;
use crate::openai;
use crate::routes::AppState;
use crate::textkit::TextKit;

pub enum GenMsg {
    Events(Value), // sidecar Events: [{kind, text, call?}]
    Progress,      // a PP line: an SSE keep-alive
    Finish {
        finish: String,
        events: Value,
        prompt_tokens: i64,
        generated: i64,
        /// `done["rejected_tool_calls"]` (server.py:10084, 10093-10094): the names the
        /// model wrote inside a `<tool_call>` block that did not read as a call of a
        /// declared tool, as `[{"name": nm, "reason": "undeclared"}]`; empty when the
        /// parser read every block (`unread == 0`) or named none.
        rejected: Vec<Value>,
        /// `own_lp_lines` (server.py:2718-2732) as `_pump` :1657-1658 queued them: this
        /// request's `(last_t, LP line)` deque, `last_t` the id of the `T` line before the
        /// line (:1666, `None` when none preceded it). Empty when the request did not ask
        /// for logprobs (`top_logprobs(req)` is None, :2720).
        lp: Vec<(Option<u32>, String)>,
    },
    Error(String),
}

/// `time.time()` for the history row's `time`/`duration_s`/`ttft_ms` stamps.
fn now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `CTX_SLACK` (server.py:245): `xestrata-engine --serve` rejects prompt + max_new + 8 > context.
pub const CTX_SLACK: i64 = 8;
/// `FIT_MIN_ROOM` (server.py:240, 台帳 0828 #5924): fit_max_tokens never shortens below this.
pub const FIT_MIN_ROOM: i64 = 1024;

/// `fit_floor` (server.py:243-245): the least room fit_max_tokens shortens to.
pub fn fit_floor(ctx: i64) -> i64 {
    FIT_MIN_ROOM.min((ctx - CTX_SLACK) / 4).max(1)
}

/// `ContextOverflow` (server.py:332-350): a request that does not fit the context keeps the
/// numbers (prompt/context/max_new/min_room), so /v1/messages can say it the way Anthropic's
/// API does while the OpenAI routes report `message` (the ValueError str).
#[derive(Debug, PartialEq)]
pub struct Overflow {
    pub message: String,
    pub prompt: i64,
    pub context: i64,
    pub max_new: Option<i64>,
    pub min_room: Option<i64>,
}

impl Overflow {
    /// `ContextOverflow.anthropic_text` (server.py:343-350).
    pub fn anthropic_text(&self) -> String {
        if let Some(min_room) = self.min_room {
            // 台帳 0828: room left, but less than an answer needs: the client should compact.
            return format!(
                "prompt is too long: {} tokens > {} maximum; {}",
                self.prompt,
                self.context - CTX_SLACK - min_room,
                self.message
            );
        }
        let room = self.context - CTX_SLACK;
        if self.max_new.is_none() || self.prompt > room - 1 {
            // the prompt alone leaves no room
            return format!(
                "prompt is too long: {} tokens > {} maximum; {}",
                self.prompt,
                room - 1,
                self.message
            );
        }
        format!(
            "input length and `max_tokens` exceed context limit: {} + {} > {}; {}",
            self.prompt,
            self.max_new.unwrap_or(0),
            room,
            self.message
        )
    }
}

/// server.py:7785-7813: the room `ids_len` leaves in `ctx`, and what `max_new` becomes.
/// `Ok(n)` feeds `GEN n`; `Err(Overflow)` is the 400 (a refused prompt is not kept, #567 -
/// the client cannot resend it unchanged).
pub fn clamp_max_new(
    ctx: i64,
    ids_len: i64,
    max_new: Option<i64>,
    fit: bool,
) -> Result<i64, Overflow> {
    let room = ctx - CTX_SLACK - ids_len;
    if max_new.is_none() || max_new.unwrap_or(0) <= 0 || (fit && room < 1) {
        if room < 1 {
            return Err(Overflow {
                message: format!(
                    "request exceeds the context window: prompt ({ids_len} tokens) leaves no room \
                     to answer in the context ({ctx}); requests are never truncated"
                ),
                prompt: ids_len,
                context: ctx,
                max_new: None,
                min_room: None,
            });
        }
        return Ok(room);
    }
    let max_new = max_new.unwrap_or(0);
    if max_new > room {
        let floor = fit_floor(ctx);
        if fit && room < floor {
            // 台帳 0828: a clamp to a few hundred tokens left a thinking model no room to answer or call a tool.
            return Err(Overflow {
                message: format!(
                    "request exceeds the context window: the prompt ({ids_len} tokens) leaves {} of \
                     the {ctx}-token context, fewer than the {floor} an answer needs; XeStrata never \
                     truncates requests. Shorten the conversation, or send max_tokens {} or less",
                    room.max(0),
                    room.max(0)
                ),
                prompt: ids_len,
                context: ctx,
                max_new: Some(max_new),
                min_room: Some(floor),
            });
        }
        if !fit {
            return Err(Overflow {
                message: format!(
                    "request exceeds the context window: prompt ({ids_len} tokens) + max tokens \
                     ({max_new}) exceeds the context ({ctx}); requests are never truncated. Send \
                     a smaller max_tokens (at most {} here), or add \"fit_max_tokens\": true to \
                     the model's xestrata-<model>.json to shorten it to the room left (#545)",
                    room.max(0)
                ),
                prompt: ids_len,
                context: ctx,
                max_new: Some(max_new),
                min_room: None,
            });
        }
        eprintln!(
            "[xestrata] max_tokens {max_new} shortened to {}: the prompt ({ids_len} tokens) leaves \
             that much of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead",
            room.max(1)
        );
        return Ok(room.max(1)); // a shorter completion beats a 400 (the default; upstream f31b6efd6)
    }
    Ok(max_new)
}

/// What `run_gen` can refuse before the GEN line goes out: an HTTP body (sidecar/engine pipe,
/// EngineStarting 529) or the ContextOverflow numbers (400 `invalid_request_error` on the
/// OpenAI routes, `anthropic_text()` on /v1/messages).
#[derive(Debug)]
pub enum GenError {
    Http(StatusCode, Value),
    Overflow(Overflow),
}

impl GenError {
    pub fn status(&self) -> StatusCode {
        match self {
            GenError::Overflow(_) => StatusCode::BAD_REQUEST,
            GenError::Http(s, _) => *s,
        }
    }
    /// The OpenAI /v1 body (`api_error_body`, server.py:11045).
    pub fn openai_body(&self) -> Value {
        match self {
            GenError::Overflow(o) => {
                openai::error_body(400, &o.message, Some("invalid_request_error"), None, None)
            }
            GenError::Http(_, b) => b.clone(),
        }
    }
    fn http_message(&self) -> String {
        match self {
            GenError::Http(_, b) => b
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|v| v.as_str())
                .unwrap_or("bad request")
                .to_string(),
            GenError::Overflow(o) => o.message.clone(),
        }
    }
    /// The message for a route that flattens the error (the Responses route's `server_error`).
    pub fn message(&self) -> String {
        self.http_message()
    }
    /// The /v1/messages wording (ContextOverflow.anthropic_text, server.py:343-350).
    pub fn anthropic_message(&self) -> String {
        match self {
            GenError::Overflow(o) => o.anthropic_text(),
            GenError::Http(..) => self.http_message(),
        }
    }
}

/// `rejected = [{"name": nm, "reason": "undeclared"} for nm in named or []]`
/// (server.py:10084) read off the `parse_finish` reply (`unread`, `unread_names`;
/// parser.rs:3859-3866). `unread == 0` clears the list even if a name were present
/// (`unread = getattr(parser, "unread", 0)` then `if unread:` at :10074); an `unread > 0`
/// with no recorded name (the drifted `<` form, parser.rs:3182) stays empty, so
/// `if rejected:` (:10093) leaves `done["rejected_tool_calls"]` absent.
fn rejected_tool_calls(flush: &Value) -> Vec<Value> {
    if flush.get("unread").and_then(|v| v.as_i64()).unwrap_or(0) == 0 {
        return Vec::new();
    }
    flush
        .get("unread_names")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .map(|nm| json!({"name": nm, "reason": "undeclared"}))
                .collect()
        })
        .unwrap_or_default()
}

/// `tool_choice_of(request.get("tool_choice"))[0] == "none"` (frontend.py:1486-1506):
/// the string `"none"` or `{"type": "none"}`; anything else (absent, `"auto"`,
/// `"required"`, `{"type":"function"}`) names another kind.
fn tool_choice_is_none(req: &Value) -> bool {
    match req.get("tool_choice") {
        None => false,
        Some(v) if v.is_string() => v.as_str() == Some("none"),
        Some(v) => v.get("type").and_then(|t| t.as_str()) == Some("none"),
    }
}

/// `tool_ban_ids` (server.py:9333): `_tool_call_opener_ids` (server.py:8979-8995) only
/// when `tool_choice` normalizes to `"none"`, and only when the engine's INFO line
/// advertises `logit_bias` support (`info.get("logit_bias") != 1` returns `[]`).
async fn tool_ban_ids(
    req: &Value,
    info: &serde_json::Map<String, Value>,
    kit: &TextKit,
) -> Vec<i64> {
    if info.get("logit_bias").and_then(|v| v.as_i64()) != Some(1) || !tool_choice_is_none(req) {
        return Vec::new();
    }
    kit.tool_call_opener_ids()
}

/// The `smp_call = {**(smp_call or {}), "logit_bias": merged_bias}` merge
/// (server.py:9386-9389) on the GEN line's key string: the request's own
/// `logit_bias` (`bias_api.normalize`, logit_bias.py:13-51) with each ban id set to
/// `-100.0` unconditionally (`for tid in tool_ban_ids`, :9387; unlike `reopen_ban_id`
/// at :9384-9385, these overwrite), re-rendered by `logit_bias.engine_key()`.
/// `sampling_keys_dict` emits `logit_bias=` last (engine.rs:994), so splitting at the
/// last `" logit_bias="` drops the old tail; a request with no `logit_bias` key has no
/// such tail and gains one.
fn merge_tool_ban_keys(logit_bias: Option<&Value>, ban: &[i64], keys: &str) -> String {
    if ban.is_empty() {
        return keys.to_string();
    }
    let mut merged = logit_bias
        .and_then(engine::normalize_logit_bias)
        .unwrap_or_default();
    merged.retain(|(id, _)| !ban.contains(id));
    merged.extend(ban.iter().map(|id| (*id, -100.0)));
    let head = match keys.rfind(" logit_bias=") {
        Some(i) => &keys[..i],
        None => keys,
    };
    format!("{head}{}", engine::logit_bias_entries_key(merged))
}

pub async fn run_gen(
    st: &Arc<AppState>,
    req: &Value,
    tools: Option<&Value>,
    ids: &[u32],
    keys: &str,
    max_new: Option<i64>,
    embeddings: Option<&Path>,
) -> Result<tokio::sync::mpsc::Receiver<GenMsg>, GenError> {
    // `embeddings` is `Service._prepare`'s combined `.sve` file (server.py:8510): the
    // GEN line becomes `GENI {max_new}{keys} {path}` (server.py:3427). `run()` unlinks
    // it in its `finally`; a request that never reaches the GEN line unlinks it here
    // (`drop_embeddings`, server.py:8682-8689).
    let embeddings_path = embeddings.map(|p| p.to_path_buf());
    let drop_embeddings = |e: &Option<std::path::PathBuf>| {
        if let Some(p) = e {
            let _ = std::fs::remove_file(p);
        }
    };
    let mut engine = st.engine.clone().lock_owned().await;
    let mut kit = st.kit.clone().lock_owned().await;
    // ctx = engine.max_context (server.py:7777, the READY line; AppState.context keeps the
    // --context stand-in for a stub that names none). ctx <= 0 is EngineStarting (server.py:
    // 7778-7784): a 529, and the GEN line must not go out against an unknown context.
    let ctx = if engine.max_context > 0 {
        engine.max_context
    } else {
        st.context
    };
    if ctx <= 0 {
        drop_embeddings(&embeddings_path);
        return Err(GenError::Http(
            StatusCode::from_u16(529).unwrap(),
            openai::error_body(
                529,
                "the engine is starting (a minute or two); try again shortly",
                Some("overloaded_error"),
                None,
                None,
            ),
        ));
    }
    let max_new = match clamp_max_new(ctx, ids.len() as i64, max_new, st.fit_max_tokens) {
        Ok(v) => Some(v),
        Err(o) => {
            drop_embeddings(&embeddings_path);
            return Err(GenError::Overflow(o));
        }
    };
    // The parser's sidecar session (server.py:8406-8410): the request's tools plus the names its
    // own history called (#4663), the config's recover/deferred switches, declared_only like
    // every route (serve/frontend.py:2183-2186). The tools are the route's render-normalized
    // list (`openai_to_messages`' `listed`, frontend.py:861-864: a flat `{name, parameters}`);
    // the raw OpenAI nesting (`{"type":"function","function":{"name":…}}`) names no top-level
    // `name`, so `schemas` would stay empty and `declared_only` would reject every call,
    // leaking the whole `<tool_call>…` document as content text.
    // `thinking` is `Service._prepare`'s return (server.py:7895-7898): a template whose
    // `thinking` metadata names no levels never thinks, else `enable_thinking` is not
    // False. With `thinking: true` the parser holds the `<tool_call>` opener inside the
    // thinking span and emits the whole document as `reasoning` text (frontend.py
    // oracle: kinds `['reasoning', 'reasoning']`), so an `enable_thinking: false`
    // request's calls would never reach `tool_calls`.
    let tmpl_thinking = kit
        .handle(&json!({"op": "template_info"}))
        .get("template")
        .and_then(|t| t.get("thinking"))
        .and_then(|t| t.get("levels"))
        .map(|l| l.as_array().map_or(false, |a| !a.is_empty()))
        .unwrap_or(true);
    let enable_thinking = req
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .map(|v| !v.is_null() && v != &Value::Bool(false))
        .unwrap_or(true);
    let sid = kit
        .handle(&json!({
            "op": "parse_open",
            "thinking": tmpl_thinking && enable_thinking,
            "tools": openai::with_history_tools(tools.unwrap_or(&Value::Null), req),
            "stream_tools": true,
            "recover": st.tool_call_recovery,
            "declared_only": true,
            "deferred": st.undeclared_tool_calls == "call",
        }))
        .get("id")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    // `tool_ban_ids` (server.py:9333, 9380-9389): a `tool_choice: "none"` request masks
    // the tokenizer's single-token tool-call openers at -100.0, so the model cannot open
    // a call block on a no-tool turn.
    let keys = merge_tool_ban_keys(
        req.get("logit_bias"),
        &tool_ban_ids(req, &engine.info, &kit).await,
        keys,
    );
    if let Err(e) = engine
        .generate(max_new, &keys, ids, embeddings_path.as_deref())
        .await
    {
        drop_embeddings(&embeddings_path);
        return Err(GenError::Http(
            StatusCode::INTERNAL_SERVER_ERROR,
            openai::error_body(
                500,
                &format!("the engine pipe is gone ({e})"),
                None,
                None,
                None,
            ),
        ));
    }
    st.busy.store(true, std::sync::atomic::Ordering::Relaxed);
    // `svc.status`' live counters (server.py:6001-6010, set at admission :9189-9207): the
    // Monitor's `live` block reads these while `busy` is true.
    let epoch_ms = std::time::UNIX_EPOCH
        .elapsed()
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    st.live_started_ms.store(epoch_ms, Ordering::Relaxed);
    st.live_generated.store(0, Ordering::Relaxed);
    st.live_first_ms.store(0, Ordering::Relaxed);
    st.live_max_tokens
        .store(max_new.unwrap_or(0), Ordering::Relaxed);
    st.live_read.store(0, Ordering::Relaxed);
    st.live_total.store(0, Ordering::Relaxed);
    st.live_prefill_bits.store(0, Ordering::Relaxed);
    let busy = st.busy.clone();
    let last_prompt = st.last_prompt.clone();
    let live_generated = st.live_generated.clone();
    let live_first_ms = st.live_first_ms.clone();
    let live_read = st.live_read.clone();
    let live_total = st.live_total.clone();
    let live_prefill_bits = st.live_prefill_bits.clone();
    // `started` / `first_token` (server.py:9189/9200): the row's `time`, `duration_s` and
    // `ttft_ms` come from these two stamps.
    let started_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut first_token: Option<f64> = None;
    let stop_ids = st.stop_ids.clone();
    // `own_lp_lines` (server.py:2718-2732): only a request that asked for logprobs gets
    // the engine's `LP` lines of its own; `_pump` (:1625-1676) then holds each `T <id>`
    // until the line after it is read, so a token is never spelled before its logprob is
    // queued beside it.
    let want_lp = engine::top_logprobs(req).is_some();
    // `cache_inspector.record` (:9940) needs this request's ids after the spawn moves
    // the task into the runtime (`'static`).
    let ids = ids.to_vec();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenMsg>(64);
    tokio::spawn(async move {
        let mut stop_hit = false;
        // `_pump` (server.py:1625-1676): `last_t` is the id of the last `T` line (:1666),
        // `held` the `T` line waiting for the line after it (:1669-1671), `lp_lines` the
        // `(last_t, line)` deque `:1657-1658` appends. `q` re-injects the released token
        // ahead of the line that released it (`:1636`), keeping the read-before-release
        // order the Python queue write gives.
        // `raw_ids` (server.py:8689/8694): every engine token fed to the parse session;
        // the stop branch (`:8684-8690`) sets `finish = "stop"` and breaks WITHOUT
        // appending the closer, which `parse_finish`'s flush then never re-emits as
        // content (the `:10139-10141` completions rule).
        let mut held: Option<u32> = None;
        let mut last_t: Option<u32> = None;
        let mut lp_lines: Vec<(Option<u32>, String)> = Vec::new();
        let mut q: std::collections::VecDeque<EngEvent> = std::collections::VecDeque::new();
        // Whether the next popped `T` is the engine's own line (hold it again when the
        // request wants logprobs) or one this loop re-injected after releasing `held`.
        // Python's release hands the line straight to the output queue
        // (`lines.put(held)` :1637/:1660), so it never re-enters the `T` arm
        // (:1663-1670); the re-injected `EngEvent::Token` re-armed `held` there, the
        // release branch re-injected it again, and the loop ping-ponged `q` forever -
        // never feeding `parse_tokens` or the stop check, never sending `Finish`, and
        // wedging every later request behind this task's kit lock.
        let mut rearm = true;
        loop {
            let ev = match q.pop_front() {
                Some(ev) => ev,
                None => match engine.next_lp().await {
                    Ok(Some(ev)) => ev,
                    Ok(None) | Err(_) => {
                        let _ = tx.send(GenMsg::Error("the engine exited".into())).await;
                        break;
                    }
                },
            };
            if held.is_some() && !matches!(ev, EngEvent::Lp(_)) {
                // `if held is not None and not line.startswith("LP "): lines.put(held);
                // held = None` (:1635-1637): the token is released (it gets no entry)
                // before the non-LP line is handled.
                q.push_front(EngEvent::Token(held.take().unwrap()));
                q.push_back(ev);
                rearm = false;
                continue;
            }
            match ev {
                EngEvent::Token(t) => {
                    // `last_t = int(line[2:])` (:1664-1666)
                    last_t = Some(t);
                    if want_lp && rearm {
                        // `if getattr(self.lp_lines, "owner", None) is not None: held =
                        // line; continue` (:1669-1671)
                        held = Some(t);
                        continue;
                    }
                    // The released token is through the hold gate: re-arm for the
                    // engine's NEXT `T` line.
                    rearm = true;
                    let now = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs_f64())
                        .unwrap_or(0.0);
                    if first_token.is_none() {
                        live_first_ms
                            .store((now * 1000.0) as i64, std::sync::atomic::Ordering::Relaxed);
                    }
                    first_token.get_or_insert(now);
                    live_generated.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if stop_ids.contains(&t) {
                        // `if t in self.stop_ids: finish = "stop"; raw_ids.append(t); break`
                        // (server.py:8684-8690, the chat loop). The closer id never feeds
                        // the parse session (the `:10139-10141` completions rule), so
                        // `<|im_end|>` never becomes a content event - a reply's text never
                        // keeps the dangling closer that made the harness's ChatML turn
                        // unbalanced (no opening `<|im_start|>`). `break` + `parse_finish`
                        // still flush the parser's held buffers, so a `<|im_end|>`-
                        // terminated call document emits its final `tool_call` event
                        // (:3628 `finish` never emits the closer itself). The engine
                        // still writes its `DONE` line after the closer, so `continue`
                        // drains to it: the `Done` branch reads `stop_hit`, reports
                        // "stop", runs `parse_finish` (flushing the parser's held
                        // buffers) and sends `Finish` - a `break` here skipped all of
                        // that, left the `DONE` unread for the NEXT request to read as
                        // its own, and never read `stop_hit` at all.
                        stop_hit = true;
                        continue;
                    } // `first_token` (:9200)
                    {
                        let v = kit.handle(&json!({"op": "parse_tokens", "id": sid, "ids": [t]}));
                        let events = v.get("events").cloned().unwrap_or_else(|| json!([]));
                        if tx.send(GenMsg::Events(events)).await.is_err() {
                            let _ = engine.cancel().await; // client gone: STOP, keep draining
                            continue;
                        }
                    }
                }
                EngEvent::Lp(line) => {
                    // `self.lp_lines.append((last_t, line))` (:1657), then the held token
                    // is released once the pair is queued (:1658-1659).
                    if want_lp {
                        lp_lines.push((last_t, line));
                    }
                    if let Some(t) = held.take() {
                        q.push_back(EngEvent::Token(t));
                        rearm = false;
                    }
                }
                EngEvent::Progress {
                    read, total, tok_s, ..
                } => {
                    live_read.store(read, std::sync::atomic::Ordering::Relaxed);
                    live_total.store(total, std::sync::atomic::Ordering::Relaxed);
                    live_prefill_bits.store(tok_s.to_bits(), std::sync::atomic::Ordering::Relaxed);
                    if tx.send(GenMsg::Progress).await.is_err() {
                        let _ = engine.cancel().await;
                        continue;
                    }
                }
                EngEvent::Reused(_) => {}
                // BADM/YIELDED/BT/BDONE belong to batch admissions (server.py:2325/2329,
                // the BT/BDONE slot lines :1651); the single-slot drive never sees them
                // before DONE, so ignore.
                EngEvent::BadM { .. }
                | EngEvent::Yielded { .. }
                | EngEvent::Bt { .. }
                | EngEvent::Bdone { .. } => {}
                EngEvent::Done(info) => {
                    // `finish = "stop"` (server.py:10140/8687): the closer `T` line set the
                    // flag, so the row and the route report "stop" even if the DONE word
                    // differs.
                    let finish = if stop_hit {
                        "stop".to_string()
                    } else {
                        info.finish.clone()
                    };
                    let flush = kit
                        .handle(&json!({"op": "parse_finish", "id": sid, "reason": info.finish}));
                    let events = flush.get("events").cloned().unwrap_or_else(|| json!([]));
                    // `unread = getattr(parser, "unread", 0)` / `rejected = [{"name": nm,
                    // "reason": "undeclared"} for nm in named or []]` (:10073, :10084);
                    // `if rejected:` (:10093) keeps the DONE key absent when no name was
                    // recorded, so the routes project nothing.
                    let rejected = rejected_tool_calls(&flush);
                    // `self.history.append({...})` (server.py:9186-9211): the row from the
                    // DONE line.  The keys this port cannot observe (`reasoning_recoveries`,
                    // `reasoning_repeat_coverage`, `loop_guard`, `tokenize_ms`, `vision_ms`,
                    // `projection`) stay absent; `seen`/`prompt_total` are the DONE's
                    // `prompt_tokens` (no separate admission-time count exists here).
                    let round = |v: f64, d: i32| {
                        let m = 10f64.powi(d);
                        (v * m).round() / m
                    };
                    let hit_rate = info
                        .hits
                        .zip(info.lookups)
                        .and_then(|(h, l)| (l > 0).then(|| round(h as f64 / l as f64, 3)));
                    let pcie_share = info
                        .offloaded
                        .zip(info.prompt_read)
                        .and_then(|(o, r)| (r > 0).then(|| round(o as f64 / r as f64, 3)));
                    let decode_tok_s = (info.generated >= 2 && info.decode_ms > 0.0)
                        .then(|| round(info.generated as f64 / (info.decode_ms / 1000.0), 1));
                    metrics::record(json!({
                        "projection": Value::Null,
                        "time": started_at,
                        "duration_s": round(now_s() - started_at, 1),
                        "finish": finish.clone(),
                        "prompt_tokens": info.prompt_tokens,
                        "reused": info.reused.unwrap_or(0),
                        "output_tokens": info.generated,
                        "prompt_total": info.prompt_tokens,
                        "prompt_read": info.prompt_read.unwrap_or(0),
                        "engine_generated": info.generated,
                        "prompt_ms": info.prompt_ms,
                        "decode_ms": info.decode_ms,
                        "ttft_ms": first_token.map(|t| round((t - started_at) * 1000.0, 1)),
                        "hit_rate": hit_rate,
                        "pcie_share": pcie_share,
                        "ram_blobs": info.ram_blobs.unwrap_or(0),
                        "file_blobs": info.file_blobs.unwrap_or(0),
                        "file_mb": info.file_mb.unwrap_or(0.0),
                        "drafts_offered": info.drafts_offered.unwrap_or(0),
                        "drafts_accepted": info.drafts_accepted.unwrap_or(0),
                        "decode_tok_s": decode_tok_s,
                    }));
                    // `self.cache_inspector.record(cinfo)` (server.py:9940): classify this
                    // request's `reused` against its ids and the previous request's.
                    crate::cache_telemetry::record_outcome(&ids, info.reused.unwrap_or(0));
                    last_prompt.store(info.prompt_tokens, std::sync::atomic::Ordering::Relaxed);
                    let _ = tx
                        .send(GenMsg::Finish {
                            finish,
                            events,
                            prompt_tokens: info.prompt_tokens,
                            generated: info.generated,
                            rejected,
                            lp: lp_lines,
                        })
                        .await;
                    break;
                }
                EngEvent::Error(msg) => {
                    let _ = tx.send(GenMsg::Error(msg)).await;
                    break;
                }
            }
        }
        busy.store(false, std::sync::atomic::Ordering::Relaxed);
        // `run()`'s `finally: Path(emb).unlink(missing_ok=True)`: the combined
        // embeddings file is the engine's to read, gone once the stream ends.
        if let Some(p) = &embeddings_path {
            let _ = std::fs::remove_file(p);
        }
    });
    Ok(rx)
}

/// Per-stream tool-call bookkeeping for the OpenAI chat deltas
/// (`openai_chunks` server.py:10494-10545): `calls` is the next chunk index,
/// `streamed` maps a call id to the index its `tool_start` opened, and `finished`
/// marks the ids whose final `tool_call` event arrived (`:10542` `whole`).
#[derive(Default)]
pub struct CallStream {
    calls: i64,
    streamed: std::collections::HashMap<String, i64>,
    finished: std::collections::HashSet<String>,
}

impl CallStream {
    /// sidecar Event -> OpenAI chat delta (`server.py:10504-10538`). `tool_start`
    /// opens the call with `name` and empty `arguments`, `tool_args` streams the
    /// argument JSON as a string fragment - neither is ever content text (the leak
    /// that exposed `{"command": ...}` in the answer). `None` for a `tool_call`
    /// whose `tool_start` already streamed (`:10531-10532` emits no chunk) and for
    /// empty reasoning/content.
    pub fn delta(&mut self, e: &Value) -> Option<Value> {
        let kind = e.get("kind").and_then(|v| v.as_str()).unwrap_or("content");
        let text = e.get("text").cloned().unwrap_or_else(|| json!(""));
        match kind {
            "reasoning" => {
                if text.as_str().map(|s| s.is_empty()).unwrap_or(false) {
                    return None;
                }
                Some(json!({"reasoning_content": text, "reasoning": text}))
            }
            "content" => {
                if text.as_str().map(|s| s.is_empty()).unwrap_or(false) {
                    return None;
                }
                Some(json!({"content": text}))
            }
            "tool_start" => {
                let c = e.get("call").cloned().unwrap_or_else(|| json!({}));
                let id = c
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                self.streamed.insert(id.clone(), self.calls);
                self.calls += 1;
                Some(json!({"tool_calls": [{
                    "index": self.streamed.get(&id).copied().unwrap_or(0),
                    "id": id, "type": "function",
                    "function": {"name": c.get("name").cloned().unwrap_or_else(|| json!("")),
                                 "arguments": ""}}]}))
            }
            "tool_args" => {
                let c = e.get("call").cloned().unwrap_or_else(|| json!({}));
                let id = c.get("id").and_then(|v| v.as_str()).unwrap_or("");
                Some(json!({"tool_calls": [{
                    "index": self.streamed.get(id).copied()?,
                    "function": {"arguments": text}}]}))
            }
            "tool_call" => {
                let c = e.get("call").cloned().unwrap_or_else(|| json!({}));
                let id = c
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if self.streamed.contains_key(&id) {
                    self.finished.insert(id);
                    return None; // the chunks already hold the call (:10531-10532)
                }
                let index = self.calls;
                self.calls += 1;
                let arguments = serde_json::to_string(
                    c.get("arguments")
                        .unwrap_or(&Value::Object(Default::default())),
                )
                .unwrap_or_default();
                Some(json!({"tool_calls": [{
                    "index": index, "id": id, "type": "function",
                    "function": {"name": c.get("name").cloned().unwrap_or_else(|| json!("")),
                                 "arguments": arguments}}]}))
            }
            _ => None,
        }
    }

    /// `:10542-10545`: `whole = calls and streamed.keys() <= finished`; only a whole
    /// streamed call set turns `stop` into `tool_calls`, and `cancel` reports `stop`.
    pub fn finish_reason(&self, ended: &str) -> String {
        let whole = self.calls > 0 && self.streamed.keys().all(|id| self.finished.contains(id));
        if whole && ended == "stop" {
            "tool_calls".to_string()
        } else if ended == "cancel" {
            "stop".to_string()
        } else {
            ended.to_string()
        }
    }
}

/// Collect sidecar Events into (content, reasoning, tool_calls) exactly as the
/// non-stream path merges its own chunks (`server.py:10647-10660`): the call's
/// `name` rides the `tool_start` delta and `arguments` accumulates as a JSON
/// string, never as content text.
pub fn collect(
    events: Value,
    stream: &mut CallStream,
    content: &mut String,
    reasoning: &mut String,
    calls: &mut Vec<Value>,
    mut lps: Option<&mut engine::LogprobEntries>,
) {
    for e in events.as_array().into_iter().flatten() {
        let Some(d) = stream.delta(&e) else { continue };
        // `openai_chunks` (server.py:11287-11293): the entries whose tokens spell this
        // delta's text, the thinking's under reasoning_content, the answer's under
        // content (`if got:` keeps an empty piece from adding a key).
        if let Some(lp) = lps.as_mut() {
            if let Some(t) = d.get("reasoning_content").and_then(|v| v.as_str()) {
                let got = lp.spell(t);
                if !got.is_empty() {
                    lp.reasoning.extend(got);
                }
            }
            if let Some(t) = d.get("content").and_then(|v| v.as_str()) {
                let got = lp.spell(t);
                if !got.is_empty() {
                    lp.content.extend(got);
                }
            }
        }
        if let Some(t) = d.get("content").and_then(|v| v.as_str()) {
            content.push_str(t);
        }
        if let Some(t) = d.get("reasoning_content").and_then(|v| v.as_str()) {
            reasoning.push_str(t);
        }
        for tc in d
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
        {
            let index = tc.get("index").and_then(|v| v.as_i64()).unwrap_or(0) as usize;
            while calls.len() <= index {
                calls.push(json!({"id": null, "type": "function",
                                  "function": {"name": "", "arguments": ""}}));
            }
            if !tc
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .is_empty()
            {
                calls[index]["id"] = tc["id"].clone();
            }
            let fn_ = tc.get("function").cloned().unwrap_or_else(|| json!({}));
            calls[index]["function"]["name"] = json!(format!(
                "{}{}",
                calls[index]["function"]["name"].as_str().unwrap_or(""),
                fn_.get("name").and_then(|v| v.as_str()).unwrap_or("")
            ));
            calls[index]["function"]["arguments"] = json!(format!(
                "{}{}",
                calls[index]["function"]["arguments"].as_str().unwrap_or(""),
                fn_.get("arguments").and_then(|v| v.as_str()).unwrap_or("")
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Engine;
    use crate::routes::AppState;
    use crate::textkit::TextKit;
    use crate::tokenizer::{BpeTokenizer, Tokenizer};
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
    use tokio::sync::Mutex;

    /// `run()`'s `finally: Path(emb).unlink(missing_ok=True)` (server.py:10035): the
    /// combined `.sve` file a vision request wrote (`_prepare` :8510) is unlinked once
    /// the generation task ends, so a repeated request never reads a stale one.
    #[tokio::test]
    async fn run_gen_unlinks_the_combined_embeddings_when_it_ends() {
        let dir = std::env::temp_dir().join(format!(
            "xv-emb-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let combined = dir.join("req-abc123.sve");
        std::fs::write(&combined, b"sve-bytes").expect("combined file");
        // `TextKit::fake()` (the `--fake` text kit) keeps this off the pack tokenizer.
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_stop_engine.sh"),
                    &[],
                    None,
                    &[],
                )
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
            busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_prompt: Arc::new(std::sync::atomic::AtomicI64::new(0)),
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
        });
        let req = json!({"model": "fake", "messages": [{"role": "user", "content": "hi"}]});
        let mut rx = run_gen(&state, &req, None, &[0], "k", Some(8), Some(&combined))
            .await
            .expect("run_gen");
        // The channel closes (every `tx` dropped) only after the task's end runs the
        // `finally` unlink, so draining to `None` is the deterministic join.
        while rx.recv().await.is_some() {}
        assert!(
            !combined.exists(),
            "the combined .sve must be unlinked at the end"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The `want_lp` drive regression (the wedged first logprobs request): `_pump`
    /// releases a held `T` line exactly once - the `LP` arm queues the `(last_t,
    /// line)` pair then puts the token (:1657-1661), a non-LP line puts the held
    /// token before handling the line (:1635-1637) - so the released token reaches
    /// `parse_tokens` and the drive drains to `DONE`. The port re-armed `held` on
    /// the re-injected `EngEvent::Token`: the release branch and the `T` arm
    /// ping-ponged `q` forever, `Finish` never arrived, and the task's held kit
    /// lock starved every later request (the session saw 502 retries against a
    /// silent engine that had already flushed its `DONE`).
    #[tokio::test]
    async fn logprobs_drive_releases_held_once() {
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_lp_engine.sh"),
                    &[],
                    None,
                    &[],
                )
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
        });
        let req = json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 3,
        });
        let mut rx = run_gen(&state, &req, None, &[0], "k", Some(8), None)
            .await
            .expect("run_gen");
        // The timeout names the regression's shape: the wedged drive never sends
        // `Finish`, so the drain must fail the test, not hang the suite.
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut finish: Option<String> = None;
            let mut lp: Vec<(Option<u32>, String)> = Vec::new();
            let mut text = String::new();
            while let Some(msg) = rx.recv().await {
                match msg {
                    GenMsg::Events(events) => {
                        if let Some(arr) = events.as_array() {
                            for e in arr {
                                text.push_str(
                                    e.get("text").and_then(|v| v.as_str()).unwrap_or(""),
                                );
                            }
                        }
                    }
                    GenMsg::Finish { finish: f, lp: l, .. } => {
                        finish = Some(f);
                        lp = l;
                    }
                    _ => {}
                }
            }
            (finish, lp, text)
        })
        .await
        .expect("the drive must reach DONE, not wedge re-arming `held`");
        assert_eq!(got.0.as_deref(), Some("length"));
        // The `LP` line pairs with the `T` id before it (:1657-1658); the `T 97`
        // with no `LP` after it gets no entry (released by the `PP` line,
        // :1635-1637).
        assert_eq!(got.1, vec![(Some(104), "LP -0.5 104:-0.5".to_string())]);
        // Both released tokens fed the parse session (`FakeTokenizer` ids are
        // bytes): the wedged drive emitted no content at all.
        assert_eq!(got.2, "ha");
    }

    /// The `stop_hit` regression (the compiler's "value assigned to `stop_hit` is
    /// never read" warning named it): the engine's closer `T 248046` sets the flag and
    /// `continue`s, so the `Done` branch reads `stop_hit` - the row reports "stop"
    /// although the `DONE` word says `length` (server.py:8687 `finish = "stop"`), and
    /// the `DONE` line is consumed instead of leaking to the NEXT request. The old
    /// `break` skipped the `Done` branch entirely: `Finish` never sent, `parse_finish`
    /// never flushed, and the next request answered with the stale DONE's word.
    #[tokio::test]
    async fn stop_closer_drains_to_done_and_reports_stop() {
        let stop_ids = TextKit::new(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../XeStrata-data/packs/iq3_s/tokenizer"
            ),
            None as Option<&str>,
        )
        .expect("pack tokenizer loads")
        .stop_ids();
        assert!(
            stop_ids.contains(&248046),
            "the pack's `<|im_end|>` must be a stop id for this test to mean anything"
        );
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_stop_engine.sh"),
                    &[],
                    None,
                    &[],
                )
                .await
                .expect("fixture engine"),
            )),
            kit: Arc::new(Mutex::new(
                TextKit::new(
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../../XeStrata-data/packs/iq3_s/tokenizer"
                    ),
                    None as Option<&str>,
                )
                .expect("pack tokenizer loads"),
            )),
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
            stop_ids,
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(AtomicU64::new(0)),
            vision: None,
            text_only: None,
        });
        let req = json!({"model": "fake", "messages": [{"role": "user", "content": "hi"}]});
        let mut rx = run_gen(&state, &req, None, &[0], "k", Some(8), None)
            .await
            .expect("run_gen");
        let mut finish = None;
        while let Some(msg) = rx.recv().await {
            if let GenMsg::Finish { finish: f, .. } = msg {
                finish = Some(f);
            }
        }
        assert_eq!(
            finish.as_deref(),
            Some("stop"),
            "the closer's stop_hit must reach the Done branch"
        );
        // The first request consumed the engine's `DONE`: the next one gets its own
        // (the fixture's fixed `DONE ... stop`), never the first one's leftovers.
        let mut rx2 = run_gen(&state, &req, None, &[0], "k", Some(8), None)
            .await
            .expect("second run_gen");
        let mut finish2 = None;
        while let Some(msg) = rx2.recv().await {
            if let GenMsg::Finish { finish: f, .. } = msg {
                finish2 = Some(f);
            }
        }
        assert_eq!(finish2.as_deref(), Some("stop"));
    }

    /// The whole `run_gen` loop with a streamed `tool_start` + `tool_args` call
    /// (the session-01a2b321 shape): the closer's `Finish` carries the
    /// `parse_finish` flush, and the streamed call's closing `tool_call` event
    /// arrives with it - the old `break` before `Done` skipped `parse_finish`
    /// entirely, so no `Finish` message ever arrived (`left: None`). The ids are
    /// byte-exact (pack vocab): `<|im_start|>` = 248045, `user` = 846, `\n` = 198,
    /// `<tool_call>` = 248058, `<` `function` `=` `bash` `>` = 27, 1628, 21402,
    /// 956, 29, `<` `parameter` `=` `command` `>` = 27, 15704, 28, 5454, 29,
    /// `ls` = 4577, `</` `parameter` `>` = `</` `function` `>` = 510, 15704/1628,
    /// 29, `<|im_end|>` = 248046.
    #[tokio::test]
    async fn stop_closer_finish_flushes_streamed_call() {
        let stop_ids = TextKit::new(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../XeStrata-data/packs/iq3_s/tokenizer"
            ),
            None as Option<&str>,
        )
        .expect("pack tokenizer loads")
        .stop_ids();
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/tests/fake_stream_call_engine.sh"
                    ),
                    &[],
                    None,
                    &[],
                )
                .await
                .expect("fixture engine"),
            )),
            kit: Arc::new(Mutex::new(
                TextKit::new(
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../../XeStrata-data/packs/iq3_s/tokenizer"
                    ),
                    None as Option<&str>,
                )
                .expect("pack tokenizer loads"),
            )),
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
            stop_ids,
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(AtomicU64::new(0)),
            vision: None,
            text_only: None,
        });
        // `enable_thinking: false`: with the template's thinking levels on, the
        // parser holds the `<tool_call>` opener inside the thinking span and
        // emits the whole document as `reasoning` text (:252-256), so the call
        // would never reach `tool_calls`.
        // `enable_thinking: false` keeps the `<tool_call>` opener out of the
        // thinking span (:252-256) so the document reaches `tool_start`/`tool_args`.
        let req = json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": false}
        });
        // The route's render-normalized `tools` (`render.get("tools")`, chat.rs:112)
        // declare `bash`: `declared_only: true` (:276) refuses an undeclared call.
        let tools = json!([{"name": "bash", "parameters": {
            "type": "object", "properties": {"command": {"type": "string"}}
        }}]);
        let mut rx = run_gen(&state, &req, Some(&tools), &[0], "k", Some(8), None)
            .await
            .expect("run_gen");
        let mut cs = CallStream::default();
        let mut ids = Vec::new();
        let mut finish = None;
        while let Some(msg) = rx.recv().await {
            match msg {
                GenMsg::Events(events) => {
                    for e in events.as_array().unwrap_or(&vec![]) {
                        if let Some(d) = cs.delta(e) {
                            ids.push(d);
                        }
                    }
                }
                GenMsg::Finish {
                    finish: f, events, ..
                } => {
                    // The parse_finish flush: the streamed call's closing `tool_call`
                    // is `None` (its chunks already hold it, :10531-10532); the
                    // trailing `\n` after `</function>` is the only flush content.
                    // The Finish message's existence proves the Done branch ran
                    // (the old break left `finish` None).
                    for e in events.as_array().unwrap_or(&vec![]) {
                        if let Some(d) = cs.delta(e) {
                            ids.push(d);
                        }
                    }
                    finish = Some(f);
                }
                _ => {}
            }
        }
        assert_eq!(finish.as_deref(), Some("stop"));
        let call_ids: Vec<&str> = ids
            .iter()
            .filter_map(|d| {
                d.get("tool_calls")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("id"))
                    .and_then(|v| v.as_str())
            })
            .collect();
        // The parser generates `call_<hex>` per session (no fixed literal).
        assert_eq!(call_ids.len(), 1, "tool_start delta: {ids:?}");
        assert!(call_ids[0].starts_with("call_"), "call id: {call_ids:?}");
    }

    /// The session-01a2b321 shape: a call streamed as `tool_start` + `tool_args`

    /// The session-01a2b321 shape: a call streamed as `tool_start` + `tool_args`
    /// fragments. None of those events may surface as content text (the answer showed
    /// `{"command": ...}` twice and the toolCall lost its name), the `tool_start` delta
    /// carries `name` with empty `arguments`, `tool_args` carries the JSON as a string
    /// fragment, and the closing `tool_call` emits no chunk (`:10531-10532`).
    #[test]
    fn streamed_call_never_leaks_into_content() {
        let mut cs = CallStream::default();
        let start = cs
            .delta(&json!({"kind": "tool_start", "text": "",
                           "call": {"name": "bash", "arguments": {}, "id": "call_f0b6"}}))
            .expect("tool_start delta");
        assert_eq!(
            start,
            json!({"tool_calls": [{"index": 0, "id": "call_f0b6", "type": "function",
                                   "function": {"name": "bash", "arguments": ""}}]})
        );
        let args = cs
            .delta(&json!({"kind": "tool_args",
                           "text": "{\"command\":\"git remote -v\",\"i\":\"Checking\"}",
                           "call": {"name": "bash", "arguments": {}, "id": "call_f0b6"}}))
            .expect("tool_args delta");
        assert_eq!(
            args,
            json!({"tool_calls": [{"index": 0,
                                   "function": {"arguments": "{\"command\":\"git remote -v\",\"i\":\"Checking\"}"}}]})
        );
        assert!(start.get("content").is_none() && args.get("content").is_none());
        assert!(cs
            .delta(&json!({"kind": "tool_call", "text": "",
                           "call": {"name": "bash", "arguments": {"command": "git remote -v"}, "id": "call_f0b6"}}))
            .is_none());
        assert_eq!(cs.finish_reason("stop"), "tool_calls"); // whole streamed set (:10542)
    }

    /// A second call gets the next chunk index, and a call the output ended inside
    /// (its `tool_call` never arrived) keeps `finish_reason` at `stop` (`:10542`
    /// `streamed.keys() <= finished` fails).
    #[test]
    fn call_indexes_increment_and_partial_stays_stop() {
        let mut cs = CallStream::default();
        cs.delta(&json!({"kind": "tool_start", "text": "",
                         "call": {"name": "a", "arguments": {}, "id": "c1"}}));
        let second = cs
            .delta(&json!({"kind": "tool_start", "text": "",
                           "call": {"name": "b", "arguments": {}, "id": "c2"}}))
            .expect("second tool_start");
        assert_eq!(second["tool_calls"][0]["index"], 1);
        cs.delta(&json!({"kind": "tool_call", "text": "",
                         "call": {"name": "a", "arguments": {}, "id": "c1"}}));
        assert_eq!(cs.finish_reason("stop"), "stop"); // c2 never finished
        assert_eq!(cs.finish_reason("length"), "length");
        assert_eq!(cs.finish_reason("cancel"), "stop"); // {"cancel": "stop"} (:10545)
    }

    /// A call the parser finished in one go (no `tool_start`) emits the whole call
    /// with `arguments` as a JSON string, not an object (`:10533-10537`).
    #[test]
    fn unstreamed_call_emits_string_arguments() {
        let mut cs = CallStream::default();
        let d = cs
            .delta(&json!({"kind": "tool_call", "text": "",
                           "call": {"name": "bash", "arguments": {"command": "ls"}, "id": "c9"}}))
            .expect("tool_call delta");
        assert_eq!(
            d,
            json!({"tool_calls": [{"index": 0, "id": "c9", "type": "function",
                                   "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]})
        );
    }

    /// The non-stream merge (`:10647-10660`): `name` rides the `tool_start` delta and
    /// `arguments` accumulates as one JSON string; content stays clean.
    #[test]
    fn collect_merges_streamed_call_by_index() {
        let mut cs = CallStream::default();
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = Vec::<Value>::new();
        collect(
            json!([
                {"kind": "content", "text": "done "},
                {"kind": "tool_start", "text": "", "call": {"name": "bash", "arguments": {}, "id": "c1"}},
                {"kind": "tool_args", "text": "{\"command\":", "call": {"name": "bash", "arguments": {}, "id": "c1"}},
                {"kind": "tool_args", "text": "\"ls\"}", "call": {"name": "bash", "arguments": {}, "id": "c1"}},
                {"kind": "content", "text": "now"},
                {"kind": "tool_call", "text": "", "call": {"name": "bash", "arguments": {"command": "ls"}, "id": "c1"}},
            ]),
            &mut cs,
            &mut content,
            &mut reasoning,
            &mut calls,
            None,
        );
        assert_eq!(content, "done now");
        assert_eq!(
            calls,
            vec![json!({"id": "c1", "type": "function",
                        "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}})]
        );
        assert_eq!(cs.finish_reason("stop"), "tool_calls");
    }

    /// `unread = getattr(parser, "unread", 0)` then `rejected = [{"name": nm, "reason":
    /// "undeclared"} for nm in named or []]` (server.py:10073, 10084): the `parse_finish`
    /// names ride the DONE as `{name, reason}` pairs. `unread == 0` clears the list, and
    /// the drifted `<` form (parser.rs:3182) counts an unread block that named nothing, so
    /// `if rejected:` (:10093) leaves `done["rejected_tool_calls"]` absent.
    #[test]
    fn rejected_tool_calls_reads_the_parse_finish_names() {
        assert_eq!(
            rejected_tool_calls(&json!({"unread": 2, "unread_names": ["ghost", "nope"]})),
            vec![
                json!({"name": "ghost", "reason": "undeclared"}),
                json!({"name": "nope", "reason": "undeclared"}),
            ]
        );
        assert!(rejected_tool_calls(&json!({"unread": 0, "unread_names": []})).is_empty());
        assert!(rejected_tool_calls(&json!({"unread": 1})).is_empty());
        assert!(rejected_tool_calls(&json!({})).is_empty());
    }

    /// `tool_choice_of(request.get("tool_choice"))[0]` (frontend.py:1486-1506): the string
    /// `"none"` and `{"type": "none"}` normalize to kind `none`; an absent choice,
    /// `"auto"`, `"required"` and a named function normalize to another kind.
    #[test]
    fn tool_choice_is_none_reads_the_oracle_normalization() {
        assert!(tool_choice_is_none(&json!({"tool_choice": "none"})));
        assert!(tool_choice_is_none(
            &json!({"tool_choice": {"type": "none"}})
        ));
        assert!(!tool_choice_is_none(&json!({})));
        assert!(!tool_choice_is_none(&json!({"tool_choice": "auto"})));
        assert!(!tool_choice_is_none(&json!({"tool_choice": "required"})));
        assert!(!tool_choice_is_none(
            &json!({"tool_choice": {"type": "function", "function": {"name": "bash"}}})
        ));
    }

    /// The `smp_call = {**(smp_call or {}), "logit_bias": merged_bias}` merge
    /// (server.py:9386-9389): `for tid in tool_ban_ids: merged_bias[tid] = -100.0`
    /// (:9387) overwrites the request's own bias on the same id (unlike `reopen_ban_id`
    /// at :9384-9385), and `logit_bias.engine_key()` re-renders the list sorted by id.
    /// An empty `tool_ban_ids` (every kind but `none`, server.py:9333) leaves the keys.
    #[test]
    fn merge_tool_ban_keys_masks_the_opener_ids_at_minus_100() {
        assert_eq!(
            merge_tool_ban_keys(None, &[248058], " think_auto cvec=0"),
            " think_auto cvec=0 logit_bias=248058:-100"
        );
        assert_eq!(
            merge_tool_ban_keys(
                Some(&json!({"5": -1})),
                &[248058],
                " cvec=0 logit_bias=5:-1"
            ),
            " cvec=0 logit_bias=5:-1,248058:-100"
        );
        assert_eq!(
            merge_tool_ban_keys(
                Some(&json!({"248058": 2})),
                &[248058],
                " cvec=0 logit_bias=248058:2"
            ),
            " cvec=0 logit_bias=248058:-100"
        );
        assert_eq!(
            merge_tool_ban_keys(Some(&json!({"5": -1})), &[], " cvec=0 logit_bias=5:-1"),
            " cvec=0 logit_bias=5:-1"
        );
    }

    /// `tool_ban_ids` (server.py:9333): `_tool_call_opener_ids` (server.py:8979-8995)
    /// returns the single-token opener ids only when the INFO line advertises
    /// `logit_bias` support (`info.get("logit_bias") != 1` at :8981) AND `tool_choice`
    /// normalizes to `"none"`.
    #[tokio::test]
    async fn tool_ban_ids_gate_on_the_capability_and_the_choice() {
        let kit = TextKit::from_tokenizer(Tokenizer::Bpe(
            BpeTokenizer::new(
                vec![
                    "<|im_start|>".to_string(),
                    "a".to_string(),
                    "<tool_call>".to_string(),
                    "<|tool_call|>".to_string(),
                    "</s>".to_string(),
                    // `<|call|>` and `<tool_call>` are not specials here, so their
                    // plain pieces must exist in the vocabulary: `encode` returns several
                    // ids (the oracle skips the marker) instead of failing on a token
                    // outside it.
                    "<".to_string(),
                    "|".to_string(),
                    "c".to_string(),
                    "l".to_string(),
                    ">".to_string(),
                    "f".to_string(),
                    "u".to_string(),
                    "n".to_string(),
                    "t".to_string(),
                    "i".to_string(),
                    "o".to_string(),
                    "_".to_string(),
                    "s".to_string(),
                ],
                Vec::new(),
                // 3: the special tokens encode() reads whole; 1: the plain pieces.
                Some(vec![3, 1, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
                "gpt2",
                None,
                None,
            )
            .expect("in-memory BPE"),
        ));
        let mut info = serde_json::Map::new();
        info.insert("logit_bias".into(), json!(1));
        assert_eq!(
            tool_ban_ids(&json!({"tool_choice": "none"}), &info, &kit).await,
            vec![2, 3]
        );
        assert_eq!(
            tool_ban_ids(&json!({"tool_choice": {"type": "none"}}), &info, &kit).await,
            vec![2, 3]
        );
        assert_eq!(
            tool_ban_ids(&json!({"tool_choice": "auto"}), &info, &kit).await,
            Vec::<i64>::new()
        );
        assert_eq!(
            tool_ban_ids(&json!({}), &info, &kit).await,
            Vec::<i64>::new()
        );
        assert_eq!(
            tool_ban_ids(
                &json!({"tool_choice": "none"}),
                &serde_json::Map::new(),
                &kit
            )
            .await,
            Vec::<i64>::new()
        );
    }

    /// `done["rejected_tool_calls"]` (server.py:10084, 10093-10094): the drive reads the
    /// sidecar's `parse_finish` names off the flush and rides them on `GenMsg::Finish`,
    /// while the document itself stays content text (`finish_reason` "stop").
    #[tokio::test]
    async fn run_gen_finish_carries_the_rejected_tool_calls() {
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/tests/fake_unread_call_engine.sh"
                    ),
                    &[],
                    None,
                    &[],
                )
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
        });
        let mut rx = run_gen(
            &state,
            &json!({"max_tokens": 64, "chat_template_kwargs": {"enable_thinking": false}}),
            Some(&json!([{"name": "bash", "parameters": {"type": "object"}}])),
            &[],
            "",
            Some(64),
            None,
        )
        .await
        .expect("run_gen");
        let mut finish: Option<Vec<Value>> = None;
        while let Some(msg) = rx.recv().await {
            if let GenMsg::Finish { rejected, .. } = msg {
                finish = Some(rejected);
            }
        }
        assert_eq!(
            finish.unwrap(),
            vec![json!({"name": "ghost", "reason": "undeclared"})]
        );
    }
}
