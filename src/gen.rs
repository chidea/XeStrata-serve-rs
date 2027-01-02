// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The shared engine drive for both generation routes: sidecar parse session in, typed
//! events out. The engine and sidecar locks are held for the whole generation (one
//! generation in flight, like the non-batch path of server.py).

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::StatusCode;
use serde_json::{json, Value};

use crate::batch::{self, BatchState};
use crate::engine::{self, EngineInfo, Event as EngEvent};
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
    /// `_pump`'s LP event (server.py:1651, 1657-1658): one `LP <chosen_lp> [id:lp ...]` line
    /// paired with the id of the `T <id>` line read before it (`last_t`, :1666), rendered by
    /// `LogprobEntries::next_delta()` as the entry that token completes. `openai_chunks`
    /// (:11271-11296) attaches the entries whose tokens spell a chunk's text to that
    /// chunk's choice under `logprobs.content` or, while it thinks,
    /// `logprobs.reasoning_content`; this is one such pair as a typed event, so a
    /// streaming route queues it before the token's own `Events` arrive.
    LpDelta(engine::LpDelta),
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

/// The oracle's `raise EngineNonFinite("the engine's logits became non-finite (upstream
/// Strata #879)")` text (:2891, :3081, :3130).
const NONFINITE_MESSAGE: &str = "the engine's logits became non-finite (upstream Strata #879)";

/// What `run_gen` can refuse before the GEN line goes out: an HTTP body (sidecar/engine pipe,
/// EngineStarting 529) or the ContextOverflow numbers (400 `invalid_request_error` on the
/// OpenAI routes, `anthropic_text()` on /v1/messages).
#[derive(Debug)]
pub enum GenError {
    Http(StatusCode, Value),
    Overflow(Overflow),
    /// `EngineNonFinite` (server.py:691-693): "#879: the engine's DONE (or a slot's BDONE)
    /// said `nonfinite`: a window's logits held a NaN or an infinity." The oracle raises it as
    /// a `ValueError` and its route answers `except EngineNonFinite as e: #879, twice: not
    /// the request's fault` with 503 `{"error": {"type": "server_error", "message": str(e)}}`
    /// (:13415-13418; the /v1/responses route :15288-15290 is the same body), so this arm
    /// mirrors that shape.
    NonFinite,
}

impl GenError {
    pub fn status(&self) -> StatusCode {
        match self {
            GenError::Overflow(_) => StatusCode::BAD_REQUEST,
            GenError::Http(s, _) => *s,
            GenError::NonFinite => StatusCode::SERVICE_UNAVAILABLE, // :13415-13418
        }
    }
    /// The OpenAI /v1 body (`api_error_body`, server.py:11045).
    pub fn openai_body(&self) -> Value {
        match self {
            GenError::Overflow(o) => {
                openai::error_body(400, &o.message, Some("invalid_request_error"), None, None)
            }
            GenError::Http(_, b) => b.clone(),
            // :13415-13418: `{"error": {"type": "server_error", "message": str(e)}}`
            GenError::NonFinite => {
                openai::error_body(503, NONFINITE_MESSAGE, Some("server_error"), None, None)
            }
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
            GenError::NonFinite => NONFINITE_MESSAGE.to_string(),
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
            // oracle 503 handler: `str(e)` = NONFINITE_MESSAGE (:13415-13418)
            GenError::NonFinite => self.http_message(),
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

/// `StrataEngine.leg_keys` (server.py:2168-2174): the `sampling_keys` for a leg of a
/// `--batch` request that continues a reply (a slot after the one-at-a-time path, or
/// that path again): the prompt's last `written` tokens are the reply so far, which
/// its grammar goes on from (`strata_grammar.reply_tokens = written`).
fn leg_keys(req: &Value, written: usize) -> String {
    let mut sampling = crate::sampling::merged_sampling(req);
    if written > 0 {
        if let Some(grammar) = sampling.get("strata_grammar").and_then(|g| g.as_object()) {
            let mut grammar = grammar.clone();
            grammar.insert("reply_tokens".to_string(), json!(written as u64));
            sampling["strata_grammar"] = Value::Object(grammar);
        }
    }
    engine::sampling_keys_dict(&sampling)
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
    // `par = bool(getattr(self.engine, "batch", 0) ...)` (server.py:9204): when the engine
    // advertises `INFO batch_slots=N` (N > 0), `Service.run` drives `generate_batched`
    // (:3416) instead of `generate`.  `Engine::spawn` records N in `AppState.batch`, so the
    // route's single `run_gen` entry fans out to `run_batched` here — no route change, and
    // a solo engine (batch == 0) keeps the original path.
    if st.batch.lock().await.batch > 0 {
        return run_batched(
            Arc::clone(st),
            req,
            tools,
            ids,
            keys,
            max_new,
            embeddings_path.as_deref(),
            None,
        )
        .await;
    }
    // Item 3 safety net (the oracle has none): a wedged request holds `st.engine`/`st.kit`
    // for its whole life, so every later request would block at admission forever. Bound
    // each lock with `ADMIT_WAIT_S` (the same `batch_take_control` bound, :697) and answer
    // a 503 instead — the timed-out guard never materialises, so no lock is taken. The
    // drive loop's rearm fix (55c3fb5) is untouched: this only gates ENTRY, not the loop.
    let engine = match tokio::time::timeout(ADMIT_WAIT_S, st.engine.clone().lock_owned()).await {
        Ok(g) => g,
        Err(_) => {
            drop_embeddings(&embeddings_path);
            return Err(GenError::Http(
                StatusCode::SERVICE_UNAVAILABLE,
                openai::error_body(
                    503,
                    "the engine is busy (admission wait timed out); try again shortly",
                    Some("overloaded_error"),
                    None,
                    None,
                ),
            ));
        }
    };
    let mut kit = match tokio::time::timeout(ADMIT_WAIT_S, st.kit.clone().lock_owned()).await {
        Ok(g) => g,
        Err(_) => {
            drop_embeddings(&embeddings_path);
            return Err(GenError::Http(
                StatusCode::SERVICE_UNAVAILABLE,
                openai::error_body(
                    503,
                    "the engine is busy (admission wait timed out); try again shortly",
                    Some("overloaded_error"),
                    None,
                    None,
                ),
            ));
        }
    };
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
    // `openai_chunks` (:11271-11296) wraps only a streaming request's chunks, so only one
    // gets the per-token `LpDelta` events; a non-streaming request keeps today's `Finish.lp`
    // deque that `take()` renders into the final object. `allowed_ids` (:9892) feeds each
    // delta's `LogprobEntries` the same `allowed_token_ids` renormalisation as `take()`.
    let streaming = req.get("stream").and_then(|v| v.as_bool()) == Some(true);
    let allowed = engine::allowed_ids(req);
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
                        lp_lines.push((last_t, line.clone()));
                        // A streaming request also gets the pair as `LpDelta` at the moment
                        // `_pump` queues it: `next_delta()` renders this one line, so a line
                        // with no `T` before it, the stop token or a non-finite value gives
                        // no delta and the route queues nothing (:11195-11201). The kit
                        // borrow ends with the block, so the `parse_tokens` calls keep
                        // their order; the rearm flag's semantics (55c3fb5) are untouched.
                        if streaming {
                            let mut le = engine::LogprobEntries::new(
                                &mut kit,
                                &stop_ids,
                                allowed.clone(),
                                vec![(last_t, line)],
                            );
                            if let Some(d) = le.next_delta() {
                                let _ = tx.send(GenMsg::LpDelta(d)).await;
                            }
                        }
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

/// `ADMIT_WAIT_S` (no oracle constant; this port's item-3 safety net): the longest a
/// batched request waits for the engine lock at admission or for the control lines
/// (`self.ctl`, server.py:1594) before answering 503. The oracle has no timeout on
/// `ctl.acquire()`; a wedged holder would park every later request forever.
pub const ADMIT_WAIT_S: std::time::Duration = std::time::Duration::from_secs(120);
/// `_control`'s `lines.get(timeout=0.5)` (server.py:2548): the tick that re-checks the
/// client and makes the one `BYIELD` reservation.
const CONTROL_TICK_S: std::time::Duration = std::time::Duration::from_millis(500);
/// `_read_slot_line`'s `slot_q[slot].get(timeout=10)` (server.py:2481-2490).
const SLOT_READ_S: std::time::Duration = std::time::Duration::from_secs(10);
/// `_control`'s heartbeat yield every 10 s (:2560-2562, the SSE keep-alive).
const HEARTBEAT_S: f64 = 10.0;

/// `conn.gone()` (the oracle's client-disconnect check): the SSE body's receiver was
/// dropped, so the drive must cancel.
fn client_gone(tx: &tokio::sync::mpsc::Sender<GenMsg>) -> bool {
    tx.is_closed()
}

/// `_take_control()` (server.py:2693-2711): `self.ctl.acquire()` with the port's bounded
/// wait; `waiting`/`wait_lens` carry the queued prompt lengths `shorter_waiting` reads.
async fn batch_take_control(
    st: &Arc<AppState>,
    ids_len: i64,
) -> Result<tokio::sync::OwnedMutexGuard<()>, GenError> {
    {
        let mut b = st.batch.lock().await;
        b.waiting += 1;
        b.wait_lens.push(ids_len);
    }
    let guard = match tokio::time::timeout(ADMIT_WAIT_S, st.ctl.clone().lock_owned()).await {
        Ok(g) => g,
        Err(_) => {
            let mut b = st.batch.lock().await;
            b.waiting -= 1;
            if let Some(pos) = b.wait_lens.iter().position(|l| *l == ids_len) {
                b.wait_lens.remove(pos);
            }
            return Err(GenError::Http(
                StatusCode::SERVICE_UNAVAILABLE,
                openai::error_body(
                    503,
                    "the engine is busy (control-line wait timed out); try again shortly",
                    Some("overloaded_error"),
                    None,
                    None,
                ),
            ));
        }
    };
    {
        let mut b = st.batch.lock().await;
        b.waiting -= 1;
        if let Some(pos) = b.wait_lens.iter().position(|l| *l == ids_len) {
            b.wait_lens.remove(pos);
        }
    }
    Ok(guard)
}

/// The drive's consumer side of the oracle generator's `yield t` - the solo leg's
/// `out.append(t); yield t` (:2877-2880/:2886-2889), the admit leg's (:3043-3046) and the
/// slot's `t = int(line.split()[2]); out.append(t); yield t` (:3106-3114): the HTTP layer
/// feeds the request's one sidecar parse session per id
/// (`evs = cut(parser.feed(detok.push(t)))`, server.py:9660/:9702/:9782/:9808/:9868) and
/// streams its events. This port's drive task IS that consumer, so `parse_tokens` runs
/// here - exactly as the non-batch drive does at :600-602 - and the events go out as
/// `GenMsg::Events`. `sid` is `None` on a drain (`_drain_control`, :2429-2450: the
/// consumer left and its ids never reach a parser).
async fn feed_sidecar(
    st: &AppState,
    tx: &tokio::sync::mpsc::Sender<GenMsg>,
    sid: Option<i64>,
    t: u32,
) {
    let Some(sid) = sid else { return };
    let v = st
        .kit
        .lock()
        .await
        .handle(&json!({"op": "parse_tokens", "id": sid, "ids": [t]}));
    let events = v.get("events").cloned().unwrap_or_else(|| json!([]));
    let _ = tx.send(GenMsg::Events(events)).await;
}

/// `_control` (server.py:2361-2427) + `_drain_control` (:2429-2450): read the control
/// queue with the 0.5 s tick (`Empty`: the cancel check, the one `BYIELD` reservation, the
/// 10 s heartbeat), the 300 s drain bound as an `Empty`, and EOF as the oracle's
/// `EngineDied("the engine exited")`. `YIELDED` sets `yielded` (:2532-2534);
/// `held`/`rearm` pair `T` lines with the `LP ` lines after them exactly as 55c3fb5's solo
/// drive does (the re-injected token never re-arms `held`).
/// `drain_until`: `None` = the request's own `_control` read; `Some(true)` =
/// `_drain_control("DONE")` and `Some(false)` = `_drain_control("BADM")` (:2429-2450, the
/// finally phase at :3168-3175) - the drain tracks its OWN end line, not `last`.
/// `solo`: the oracle's `_ctl_mode` - `"solo"` (`:2851`) ends the read at `DONE`
/// (:2420-2422), `"batch"` (`:3025`) only records the partial DONE (:2405-2408) and keeps
/// reading until the `BADM <slot> <flag>` after it (:2409-2411). `sid`: the request's one
/// parse session - `Some` feeds it per id as the HTTP layer does over the generator's
/// yields (`evs = cut(parser.feed(detok.push(t)))` at :9660/:9702/:9782/:9808/:9868 for
/// the :2877-2880/:3043-3046 legs); `None` on a drain, whose ids never reach a consumer.
/// `last_seq` counts every `*last = Some(...)` write, standing in for Python's object
/// identity: the drive compares it with the value recorded at the BGEN send to decide
/// whether `self.last is not admission_before` (`:3185`).
#[allow(clippy::too_many_arguments)]
async fn batch_control(
    st: &AppState,
    tx: &tokio::sync::mpsc::Sender<GenMsg>,
    ids: &[u32],
    _max_new: i64,
    want_lp: bool,
    out: &mut Vec<u32>,
    cancel: &mut bool,
    yielded: &mut bool,
    byield_sent: &mut Option<(usize, usize)>,
    reserved: &mut Option<usize>,
    yielded_legs: &mut Vec<EngineInfo>,
    last: &mut Option<EngineInfo>,
    last_seq: &mut u64,
    drain_until: Option<bool>,
    solo: bool,
    sid: Option<i64>,
    key: Option<&batch::SlotKey>,
) -> Result<ControlOutcome, String> {
    let mut held: Option<u32> = None;
    let mut rearm = true;
    let mut waited = 0.0_f64;
    loop {
        let line = {
            let engine = st.engine.lock().await;
            tokio::time::timeout(CONTROL_TICK_S, engine.next_line()).await
        };
        let ev = match line {
            Ok(Some(line)) => engine::parse_line_lp(&line),
            Ok(None) => return Err("the engine exited".into()), // `EngineDied` (:1672-1679)
            Err(_) => {
                // `Empty`: the 300 s `_drain_control` bound (:2585-2590).
                if matches!(last, Some(_)) && waited >= 300.0 {
                    return Err("the engine did not answer STOP within 300 seconds".into());
                }
                waited += CONTROL_TICK_S.as_secs_f64();
                if client_gone(tx) {
                    *cancel = true; // `conn.gone()` (:2548)
                }
                // `if not yielded and not byield_sent and (len(yielded_legs) >= YIELDS_MAX or
                // shorter_waiting(len(ids)))` (:2549-2556): claim a slot early, reserve.
                // `on_quiet=give_way` is a `_control` parameter only (server.py:2361-2386):
                // `_drain_control` (:2429-2450) has no on_quiet, so a STOP drain never
                // claims a slot or writes BYIELD while the engine wraps up.
                if drain_until.is_none()
                    && !*yielded
                    && byield_sent.is_none()
                    && (yielded_legs.len() as i64 >= batch::YIELDS_MAX
                        || st.batch.lock().await.shorter_waiting(ids.len() as i64))
                {
                    let picked = {
                        let mut b = st.batch.lock().await;
                        b.reap_orphan_slots(crate::openai::now_unix() as f64);
                        b.pick_slot(ids, key)
                    };
                    if let Some(slot) = picked {
                        st.batch.lock().await.slot_claims.insert(slot);
                        *reserved = Some(slot);
                        *byield_sent = Some((slot, yielded_legs.len() + 1));
                        let _ = tx.send(GenMsg::Progress).await; // the yield heartbeat
                        let _ = st.engine.lock().await.byield().await;
                        continue;
                    }
                }
                if waited >= HEARTBEAT_S {
                    waited = 0.0;
                    let _ = tx.send(GenMsg::Progress).await; // `yield None` (:2560-2562)
                }
                continue;
            }
        };
        // `_pump` :1636-1637: a held `T` line is released before any non-LP line is
        // handled (here the LP arm releases it itself, in the token's own order).
        if !matches!(ev, Some(EngEvent::Lp(_))) {
            if let Some(h) = held.take() {
                out.push(h);
                feed_sidecar(st, tx, sid, h).await;
                let _ = tx.send(GenMsg::Progress).await;
            }
        }
        match ev {
            None => {} // a blank or unknown line: the drive's loop `continue`s past it
            Some(EngEvent::Token(t)) => {
                if want_lp && rearm {
                    held = Some(t); // the `T` line waits for the line after it (:1669-1671)
                    continue;
                }
                out.push(t);
                // `out.append(t); yield t` (:2877-2880) - the HTTP layer feeds the sidecar
                // parser per yielded id, so this drive does the same and relays its events.
                feed_sidecar(st, tx, sid, t).await;
                let _ = tx.send(GenMsg::Progress).await;
            }
            Some(EngEvent::Lp(line)) => {
                if let Some(h) = held.take() {
                    // the released token goes to the output ahead of the LP pairing
                    // (55c3fb5's `rearm` rule: the re-injected line never re-arms `held`).
                    out.push(h);
                    rearm = true;
                    feed_sidecar(st, tx, sid, h).await; // the same id the consumer yields
                    let _ = tx.send(GenMsg::Progress).await;
                } else {
                    let _ = line; // no `T` preceded it: `(last_t, LP)` pairs stay ordered
                }
            }
            Some(EngEvent::Progress { read, total, .. }) => {
                st.live_read.store(read, Ordering::Relaxed);
                st.live_total.store(total, Ordering::Relaxed); // `svc.status` (:6001-6010)
                let _ = tx.send(GenMsg::Progress).await;
            }
            Some(EngEvent::Reused(_)) => {}
            Some(EngEvent::Yielded { .. }) => {
                *yielded = true; // `line.split()[1]` (:2532-2534)
                if let Some(info) = last.as_ref() {
                    yielded_legs.push((*info).clone()); // `yielded_legs.append(dict(self.last))`
                }
            }
            Some(EngEvent::BadM { flag }) => {
                // `_drain_control("BADM")` (server.py:2429-2450; the finally phase calls it
                // right after `_send("STOP")` at :3168-3175) ends at the NEXT `BADM` line
                // whatever `last` already holds - the Admit phase's partial DONE must not
                // make the drain read on forever.
                if drain_until == Some(false) {
                    return Ok(ControlOutcome::Badm(flag));
                }
                if drain_until == Some(true) {
                    continue; // `_drain_control("DONE")`: only `DONE`/`ERR` end it (:2447)
                }
                // `_control`: `self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1");
                // return` (:2409-2411). The BADM ends the batch admission's read even after
                // the partial `DONE` above recorded `last` (`_ctl_mode = "batch"`, :3025:
                // the `DONE` at :2405-2408 never returns, only :2420-2422's solo check -
                // and the oracle's own fake engine emits `T` -> `DONE` -> `BADM <slot> 1`,
                // serve/test_parallel.py:169-179).
                return Ok(ControlOutcome::Badm(flag));
            }
            Some(EngEvent::Done(info)) => {
                // `_drain_control("DONE")` (server.py:2429-2450; the finally phase calls it
                // right after `_send("STOP")` at :3168-3175): `_parse_done` (:2445-2446)
                // records it and the NEXT `DONE` ends the drain, independent of a
                // pre-existing `last`.
                if drain_until == Some(true) {
                    *last = Some(info);
                    *last_seq += 1; // a new `self.last` object (`is not admission_before`, :3185)
                    return Ok(ControlOutcome::Done);
                }
                if drain_until == Some(false) {
                    *last = Some(info); // `_parse_done` (:2445-2446): read, but BADM ends it
                    *last_seq += 1;
                    continue;
                }
                // `_control`: `self._parse_done(line); self._last_done = line` (:2405-2408)
                // records the partial figures WITHOUT returning; the return is the separate
                // `if line.startswith("DONE") and self._ctl_mode == "solo":
                // self._ctl_result = ("done", None); return` (:2420-2422, `_ctl_mode =
                // "solo"` at :2851). A batch admission (`_ctl_mode = "batch"`, :3025)
                // records `last` and keeps reading until the `BADM` after it (:2409-2411).
                *last = Some(info);
                *last_seq += 1;
                if solo {
                    return Ok(ControlOutcome::Done);
                }
                continue;
            }
            Some(EngEvent::Error(msg)) => {
                // `_control` raises EngineDied on an ERR line (:2573-2574); the phase in
                // the caller decides: a refusal (admit) parks and retries, else a 500.
                return Err(if msg.is_empty() {
                    "engine error".to_string()
                } else {
                    msg
                });
            }
            Some(EngEvent::Bt { .. }) | Some(EngEvent::Bdone { .. }) => {} // routed to slot_q
        }
    }
}

/// `_drain_control("DONE"/"BADM", born=born)` (server.py:2429-2450): the finally phase
/// calls it after `_send("STOP")` (:3168-3175) and it returns at the NEXT `until` line -
/// its own end marker, not a `last` an earlier phase already set. Read until that line or
/// EOF; the 300 s bound is this port's, the oracle's `born` restart check has no
/// engine-restart path here.
async fn drain_control_lines(
    st: &AppState,
    tx: &tokio::sync::mpsc::Sender<GenMsg>,
    ids: &[u32],
    max_new: i64,
    want_lp: bool,
    out: &mut Vec<u32>,
    cancel: &mut bool,
    yielded: &mut bool,
    byield_sent: &mut Option<(usize, usize)>,
    reserved: &mut Option<usize>,
    yielded_legs: &mut Vec<EngineInfo>,
    last: &mut Option<EngineInfo>,
    last_seq: &mut u64,
    until_done: bool,
    key: Option<&batch::SlotKey>,
) -> Result<Option<bool>, String> {
    match batch_control(
        st,
        tx,
        ids,
        max_new,
        want_lp,
        out,
        cancel,
        yielded,
        byield_sent,
        reserved,
        yielded_legs,
        last,
        last_seq,
        Some(until_done),
        false,
        None,
        key,
    )
    .await
    {
        // `line = self._drain_control("BADM", born=born)` (:3168-3171): the BADM flag is
        // the line's `f[2] == "1"`; a DONE-ended drain has no BADM line (`None`).
        Ok(ControlOutcome::Badm(flag)) => Ok(Some(flag)),
        Ok(ControlOutcome::Done) => Ok(None),
        Err(msg) => Err(msg),
    }
}

/// `_read_slot_line` (server.py:2481-2490): `slot_q[slot].get(timeout=10)`; the pump
/// already routed the `BT`/`BDONE` lines to this slot's queue (src/engine.rs).
enum SlotLine {
    Event(EngEvent),
    Empty,
    Eof,
}

async fn read_slot_line(st: &AppState, slot: usize) -> SlotLine {
    // The engine lock must NOT be held across the 10 s wait: the drive's own `BSTOP`/BGEN
    // sends need it (the oracle reads `slot_q[slot]` with no lock at all).
    let rx = st.slot_rx.get(slot).cloned();
    match tokio::time::timeout(SLOT_READ_S, async {
        match rx {
            Some(rx) => rx.lock().await.recv().await.flatten(),
            None => None,
        }
    })
    .await
    {
        Ok(Some(line)) => {
            SlotLine::Event(
                engine::parse_line(&line).unwrap_or_else(|| EngEvent::Progress {
                    read: 0,
                    total: 0,
                    ms: 0.0,
                    tok_s: 0.0,
                }),
            )
        }
        Ok(None) => SlotLine::Eof, // the pump's EOF sentinel (:1672-1679)
        Err(_) => SlotLine::Empty,
    }
}

/// `carry_leg` (server.py:10109-10118): keep the leg's decode time, tokens and prompt
/// figures to add to the final DONE's; the oracle's None-poisoning has no state here
/// because this port's `EngineInfo` fields are never null.
fn batch_carry_leg(
    carry: Option<(f64, i64, f64, Option<i64>)>,
    leg: &EngineInfo,
) -> (f64, i64, f64, Option<i64>) {
    let (d, g, pms, pr) = carry.unwrap_or((0.0, 0, 0.0, None));
    (
        d + leg.decode_ms,
        g + leg.generated,
        pms.max(leg.prompt_ms),
        pr.or(leg.prompt_read),
    )
}

/// `add_carry` + `prefill_leg_stats` (server.py:10120-10214): the request's totals over
/// the legs - the earlier legs' decode time and tokens plus the final one's, the prompt
/// figures of the leg that read the prompt, and (after a yield ended the request) the
/// summed `prompt_ms` with `prompt_read = min(fresh, sum)`.
fn finish_batch_figures(
    info: &mut EngineInfo,
    carry: Option<(f64, i64, f64, Option<i64>)>,
    yielded_legs: &[EngineInfo],
    ended_on_yield: bool,
) {
    if let Some((d, g, pms, pr)) = carry {
        info.decode_ms += d;
        info.generated += g;
        info.prompt_ms = info.prompt_ms.max(pms);
        if info.prompt_read.is_none() {
            info.prompt_read = pr;
        }
    }
    let earlier: &[EngineInfo] = if ended_on_yield && !yielded_legs.is_empty() {
        &yielded_legs[..yielded_legs.len() - 1]
    } else {
        &yielded_legs[..]
    };
    if earlier.is_empty() {
        return;
    }
    // `request_stats`: `reused` is the first leg's (upstream #5318).
    info.reused = earlier[0].reused;
    info.prompt_ms = earlier.iter().map(|l| l.prompt_ms).sum::<f64>() + info.prompt_ms;
    let reads: Option<i64> = earlier
        .iter()
        .try_fold(0_i64, |acc, l| l.prompt_read.map(|r| acc + r));
    if let (Some(sum), Some(reused)) = (reads, info.prompt_read) {
        let fresh = (info.prompt_tokens - reused).max(0);
        info.prompt_read = Some(fresh.min(sum));
    } else if let Some(sum) = reads {
        let fresh = info.prompt_tokens; // `reused` absent: fresh = the whole prompt
        info.prompt_read = Some(fresh.min(sum));
    }
}

/// The `finally` block (server.py:3153-3266), in the oracle's order: release the control
/// lines, STOP-and-drain a solo/admit phase, update `slot_live`/`slot_used`, drop the
/// reserved claim, and hand the slot back (`slot_held = prompt + out[:-1]` after a real
/// `BDONE`, `_release_slot_when_done`' `BSTOP` otherwise). The oracle's `self.gen != born`
/// and `alive()` restart branches have no engine-restart path in this port.
#[allow(clippy::too_many_arguments)]
async fn finalize_batch(
    st: &AppState,
    tx: &tokio::sync::mpsc::Sender<GenMsg>,
    ids: &[u32],
    max_new: i64,
    want_lp: bool,
    phase: Option<Phase>,
    slot: Option<usize>,
    mut ctl_guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    out: &mut Vec<u32>,
    cancel: &mut bool,
    yielded: &mut bool,
    byield_sent: &mut Option<(usize, usize)>,
    reserved: &mut Option<usize>,
    yielded_legs: &mut Vec<EngineInfo>,
    last: &mut Option<EngineInfo>,
    admission_pending: &mut bool,
    last_seq: &mut u64,
    stop_sent: &mut bool,
    key: Option<&batch::SlotKey>,
) {
    // `if phase in ("solo","admit") and (self.gen != born or not self.alive()): phase = None`
    // (:3157-3160, #1012) and `if phase in ("solo","admit") and self._ctl_erred:
    // phase = None` (:3161-3164, #1059): an ERR ended the engine, so no DONE is coming.
    let phase = match phase {
        Some(Phase::Solo) | Some(Phase::Admit) if last.is_none() => None,
        other => other,
    };
    if matches!(phase, Some(Phase::Solo) | Some(Phase::Admit)) {
        // `_send("STOP")` + `_drain_control("DONE"/"BADM", born)` (:3168-3175).
        if !*stop_sent {
            *stop_sent = true;
            let _ = st.engine.lock().await.cancel().await;
        }
        let until_done = matches!(phase, Some(Phase::Solo));
        // `except EngineDied: pass` (:3176-3177): a dead engine ends the drain silently.
        let badm = drain_control_lines(
            st,
            tx,
            ids,
            max_new,
            want_lp,
            out,
            cancel,
            yielded,
            byield_sent,
            reserved,
            yielded_legs,
            last,
            last_seq,
            until_done,
            key,
        )
        .await
        .unwrap_or(None);
        // `line = self._drain_control("BADM", born=born); if line and
        // line.startswith("BADM "): admission_pending = line.split()[2:3] == ["1"]`
        // (:3168-3171): only the admit phase's drain reads BADM - the abandoned
        // admission's flag 1 means a background drain owns the rest of the figures.
        if matches!(phase, Some(Phase::Admit)) {
            if let Some(flag) = badm {
                *admission_pending = flag;
            }
        }
    }
    // `if holding: self.ctl.release()` (:3176-3177) - the guard drops at the end of this
    // function; tokio's Mutex hands the lock to the next waiter.
    let _ = ctl_guard.take();
    if let Some(s) = slot {
        {
            let mut b = st.batch.lock().await;
            // `same_engine -> slot_live[slot] = None` (:3204-3206); `slot_used[slot] =
            // time.time()` (:3207).
            b.slot_live[s] = None;
            b.slot_used[s] = crate::openai::now_unix() as f64;
        }
        if matches!(phase, Some(Phase::Slot)) && !out.is_empty() {
            // `stream = prompt + out[gen0:]; slot_held[slot] = stream[:-1]` (:3215-3220):
            // the next BGEN on this slot continues from the held prefix.
            let mut b = st.batch.lock().await;
            let mut held = b.slot_held[s].clone();
            held.extend(out.iter().copied());
            held.pop();
            b.slot_held[s] = held;
        } else if matches!(phase, Some(Phase::Slot)) {
            // `_release_slot_when_done(slot, stream, born)` (:2496-2504): BSTOP, then the
            // engine's own BDONE frees the slot (the `slot_q` read lives in the drive).
            let _ = st.engine.lock().await.bstop(s).await;
        }
        // `cancelled-while-yielded -> BSTOP + slot_held[slot] = []` (:3229-3234).
        if *cancel && *yielded {
            let _ = st.engine.lock().await.bstop(s).await;
            st.batch.lock().await.slot_held[s] = Vec::new();
        }
        // `same_engine and (cancel or not out) and not slot_held[slot] ->
        // slot_lease.restore_on_abort()` (:3235-3240): the port has no card_lease layer, so
        // there is no prev_key/prev_prompt to restore - only the busy flag falls back. The
        // condition's two branches were identical here (no lease to restore either way), so
        // the single block stands: every exit frees `slot_busy`/`slot_claims` the same way.
        {
            let mut b = st.batch.lock().await;
            b.slot_busy[s] = false;
            b.slot_claims.remove(&s);
        }
    }
    if let Some(s) = reserved.take() {
        // `reserved_lease.restore_on_abort()` + `slot_busy[reserved] = False` (:3190-3200):
        // the early BYIELD claim never sent its BGEN, so free the claim.
        let mut b = st.batch.lock().await;
        b.slot_busy[s] = false;
        b.slot_claims.remove(&s);
    }
}

/// `generate()`' dispatch (server.py:3408-3412): `if getattr(self, "batch", 0):
/// yield from self.generate_batched(...)`. The solo path stops its `GEN` with `STOP` as
/// soon as another request starts waiting (`stop_when=others()`), then continues in a
/// batch slot (`BGEN`); arrivals take slots directly (`BGEN`/`BT`/`BDONE`), with the
/// engine's `ERR` refusal parking the slot for a retry (<= `BGEN_REFUSALS_MAX`).
pub async fn run_batched(
    st: Arc<AppState>,
    req: &Value,
    tools: Option<&Value>,
    ids: &[u32],
    keys: &str,
    max_new: Option<i64>,
    embeddings: Option<&Path>,
    key: Option<&batch::SlotKey>,
) -> Result<tokio::sync::mpsc::Receiver<GenMsg>, GenError> {
    let drop_embeddings = |e: &Option<PathBuf>| {
        if let Some(p) = e {
            let _ = std::fs::remove_file(p);
        }
    };
    // Admission (item 3): the engine lock is only held for one line at a time inside the
    // drive, so this bounded wait covers a solo drive still holding it end-to-end.
    let ctx = match tokio::time::timeout(ADMIT_WAIT_S, st.engine.clone().lock_owned()).await {
        Ok(g) => {
            let ctx = if g.max_context > 0 {
                g.max_context
            } else {
                st.context
            };
            drop(g);
            ctx
        }
        Err(_) => {
            drop_embeddings(&embeddings.map(Path::to_path_buf));
            return Err(GenError::Http(
                StatusCode::SERVICE_UNAVAILABLE,
                openai::error_body(
                    503,
                    "the engine is busy (admission wait timed out); try again shortly",
                    Some("overloaded_error"),
                    None,
                    None,
                ),
            ));
        }
    };
    if ctx <= 0 {
        drop_embeddings(&embeddings.map(Path::to_path_buf));
        return Err(GenError::Http(
            StatusCode::SERVICE_UNAVAILABLE,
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
        Ok(v) => v,
        Err(o) => {
            drop_embeddings(&embeddings.map(Path::to_path_buf));
            return Err(GenError::Overflow(o));
        }
    };
    let want_lp = engine::top_logprobs(req).is_some();
    let tmpl_thinking = st
        .kit
        .lock()
        .await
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
    let sid = st
        .kit
        .lock()
        .await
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
    let info_map = st.engine.lock().await.info.clone();
    let kit_guard = st.kit.clone().lock_owned().await;
    let ban = tool_ban_ids(req, &info_map, &kit_guard).await;
    drop(kit_guard);
    let keys = merge_tool_ban_keys(req.get("logit_bias"), &ban, keys);
    let embeddings_path = embeddings.map(Path::to_path_buf);
    let ids = ids.to_vec();
    // Owned copy for the `'static` drive task's `leg_keys` (:2168-2174) at the BGEN head.
    let req = req.clone();
    // `SlotKey` is owned data (`Chat { cache, first_user, ids }`/`Str`): clone it into the
    // task so the `'static` spawn can borrow it.
    let key = key.cloned();
    let (tx, rx) = tokio::sync::mpsc::channel::<GenMsg>(64);
    tokio::spawn(async move {
        st.busy.store(true, Ordering::Relaxed);
        let slot_cache = st
            .engine
            .lock()
            .await
            .info
            .get("slot_cache")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
            != 0;
        let mut phase: Option<Phase> = None;
        let mut slot: Option<usize> = None;
        let mut ctl_guard: Option<tokio::sync::OwnedMutexGuard<()>> = None;
        let mut out: Vec<u32> = Vec::new();
        let mut cancel = false;
        let mut yielded = false;
        let mut byield_sent: Option<(usize, usize)> = None;
        let mut reserved: Option<usize> = None;
        let mut yielded_legs: Vec<EngineInfo> = Vec::new();
        let mut last: Option<EngineInfo> = None;
        // `admission_pending, admission_before = False, None` (:2779): the admission's DONE
        // is partial until BADM 0 or BDONE. Rust has no object identity to test `self.last
        // is not admission_before` (:3185), so `last_seq` counts every `*last = Some(...)`
        // write in `batch_control` and `admission_before` records that counter at the BGEN
        // send (:3023): `Some(s) != last_seq` stands for `is not`, and `None` for the
        // oracle's `admission_before = None` (no `self.last` dict yet).
        let mut admission_pending = false;
        let mut admission_before: Option<u64> = None;
        let mut last_seq = 0_u64;
        let mut stop_sent = false;
        let mut going_solo = false;
        let mut solo_again = 0_i64;
        let mut attempts = 0_i64;
        let mut reused0: Option<i64> = None;
        let mut carry: Option<(f64, i64, f64, Option<i64>)> = None;
        let result: Result<(), String> = async {
            loop {
                // `alone = not any(self.slot_busy) and self.waiting == 0` (:2813-2815);
                // `solo = alone and max_new > 1` (the `left` of the first leg).
                let alone = {
                    let b = st.batch.lock().await;
                    !b.slot_busy.iter().any(|busy| *busy) && b.waiting == 0
                };
                if alone && max_new > 1 {
                    phase = Some(Phase::Solo);
                    out.clear();
                    stop_sent = false;
                    // `self._send("GEN %d%s %s" % (left, keys + pen_from(len(ids)), wire))`
                    // (:2827): `Engine::generate`' `pen_from=` tail is already the port's.
                    if let Err(e) = st
                        .engine
                        .lock()
                        .await
                        .generate(Some(max_new), &keys, &ids, embeddings_path.as_deref())
                        .await
                    {
                        return Err(format!("the engine pipe is gone ({e})"));
                    }
                    // `_control(stop_when=others(), on_quiet=give_way)` (:2836-2905): the
                    // `T` lines stream; `STOP` goes as soon as `waiting > 0`, and the
                    // engine's own `DONE` ends the leg.
                    match batch_control(
                        &st, &tx, &ids, max_new, want_lp, &mut out, &mut cancel, &mut yielded,
                        &mut byield_sent, &mut reserved, &mut yielded_legs, &mut last,
                        &mut last_seq,
                        None, // `_control` (server.py:2361-2427), not a drain (:2429-2450)
                        true, // `_ctl_mode = "solo"` (:2851): `DONE` ends the leg (:2420-2422)
                        Some(sid), // the one parse session sees this leg's ids (:9660 etc.)
                        key.as_ref(),
                    )
                    .await
                    {
                        Ok(ControlOutcome::Done) => {}
                        // `_control` returns ("badm", ...) at a `BADM` line in ANY mode
                        // (:2409-2411); the solo phase ignores `_ctl_result` and continues
                        // with `phase = "none"` once its DONE was read (:2875), so a stray
                        // BADM ends the leg like a DONE — never a panic that would skip
                        // `finalize_batch` and leak `slot_busy`.
                        Ok(ControlOutcome::Badm(_)) => {}
                        Err(msg) => return Err(msg),
                    }
                    // `if self._done_finish() == "nonfinite": raise EngineNonFinite`
                    // (:2890-2891): the solo leg is never promoted to a slot, so its
                    // `DONE`'s word ends the request with the oracle's message.
                    if last.as_ref().map(|i| i.finish.as_str()) == Some("nonfinite") {
                        return Err(GenError::NonFinite.message());
                    }
                    // `_done_finish(self.last["finish"])` (:2907-2913): the engine's word.
                    if reused0.is_none() {
                        reused0 = last.as_ref().and_then(|i| i.reused); // :2909-2910
                    }
                    let finish = last.as_ref().map(|i| i.finish.as_str()).unwrap_or("");
                    if cancel || max_new <= 0 || finish == "length" {
                        break;
                    }
                    if out
                        .last()
                        .map(|t| st.stop_ids.contains(t))
                        .unwrap_or(false)
                    {
                        break; // the closer's id: the reply is finished (:2925-2933)
                    }
                    // #1869: carry the leg's figures into the slot phase.
                    if let Some(info) = last.as_ref() {
                        carry = Some(batch_carry_leg(carry, info));
                    }
                    going_solo = false;
                    // `if self._yielded is not None and reserved is not None and
                    // self._yielded[0] == reserved: slot, reserved = reserved, None;
                    // yielded_slot = True` (:2896-2900): the engine honored this leg's own
                    // BYIELD on that slot, so the read goes on there - no second `BGEN`.
                    // `self.slot_held[slot] = list(prompt[:self._yielded[1]])` (:2983-2991)
                    // rides the same handoff: the session the slot keeps is the prompt up
                    // to the yield's read count - the `(slot, yielded_legs.len() + 1)` pair
                    // `give_way` recorded (:935) - over `prompt = list(ids) + out`
                    // (:2914-2915); Python's `[:n]` clamps, so `min` keeps the slice legal.
                    if let Some((s, reads)) =
                        byield_sent.filter(|(s, _)| reserved == Some(*s))
                    {
                        let prompt_len = ids.len() + out.len();
                        st.batch.lock().await.slot_held[s] =
                            ids.iter().chain(out.iter()).copied().take(reads.min(prompt_len)).collect();
                        slot = reserved.take();
                        continue; // the guarded admit block below is skipped
                    }
                    continue; // the slot path below admits the continuation
                }
                // `if slot is None:` guards the whole admit block (:2904-2917): a slot
                // already handed over by the solo leg's own BYIELD (`slot, reserved =
                // reserved, None`, :2896-2900) re-enters the slot phase directly, never a
                // second `BGEN` on the same slot.
                if slot.is_none() {
                if ctl_guard.is_none() {
                    ctl_guard = Some(
                        batch_take_control(&st, ids.len() as i64)
                            .await
                            .map_err(|e| match e {
                                GenError::Http(_, body) => body
                                    .get("error")
                                    .and_then(|e| e.get("message"))
                                    .and_then(|m| m.as_str())
                                    .unwrap_or("the engine is busy")
                                    .to_string(),
                                _ => "the engine is busy".to_string(),
                            })?,
                    );
                }
                // The admit loop (:2954-3027): `pick_slot`, the `BGEN` line, and the
                // engine's `ERR` refusal -> `park_slot` + retry.
                let s = loop {
                    if attempts >= batch::BGEN_REFUSALS_MAX {
                        return Err(format!(
                            "the engine refused every BGEN attempt for this request ({attempts} refusals)"
                        ));
                    }
                    let picked = {
                        let mut b = st.batch.lock().await;
                        b.reap_orphan_slots(crate::openai::now_unix() as f64);
                        b.pick_slot(&ids, key.as_ref())
                    };
                    match picked {
                        Some(s) => break s,
                        None => {
                            // no free slot: release the control lines and re-queue
                            // (:2963-2966), then `_take_control()` again.
                            drop(ctl_guard.take());
                            continue;
                        }
                    }
                };
                phase = Some(Phase::Admit);
                slot = Some(s);
                {
                    let mut b = st.batch.lock().await;
                    b.slot_busy[s] = true;
                    b.slot_claims.insert(s);
                }
                stop_sent = false;
                // `_bgen_head(slot, left, keys, pen_from=0, embeddings) + " " + wire` with
                // `prompt = list(ids) + out` / `prompt_wire = ids_wire + ("," +
                // ",".join(map(str, out)) if out else "")` (:2914-2915): the promoted solo
                // leg's wire is its own prompt plus what it already wrote (the engine
                // reuses that prefix); a fresh arrival has `out.is_empty()`, i.e.
                // `prompt, left = list(ids)` (:2760-2761). The yield write
                // `slot_held[slot] = prompt[:self._yielded[1]]` (:2983-2991) is `pick_slot`
                // bookkeeping - `slot_held` never joins the BGEN wire.
                let prompt: Vec<u32> = ids.iter().chain(out.iter()).copied().collect();
                // `keys = self.leg_keys(sampling, len(out)) if out else
                // self.sampling_keys(sampling)` (:2812, :2917): `out` is what this request
                // has already written - the solo STOP leg's reply (`slot_held[s]` itself
                // only grows in `finalize_batch`, :3215-3220) - so the continuation's
                // grammar goes on from its last `out.len()` tokens.
                let leg = if out.is_empty() {
                    None
                } else {
                    Some(leg_keys(&req, out.len()))
                };
                let head = BatchState::bgen_head(
                    s,
                    max_new,
                    leg.as_deref().unwrap_or(&keys),
                    "",
                    embeddings_path.as_deref(),
                );
                let wire = prompt
                    .iter()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                if let Err(e) = st.engine.lock().await.generate_batched(&head, &wire).await {
                    return Err(format!("the engine pipe is gone ({e})"));
                }
                // `self.slot_held[slot] = []` (:2993): the fresh session holds no prefix.
                st.batch.lock().await.slot_held[s] = Vec::new();
                // `admission_pending, admission_before = True, self.last` (:3023): from the
                // `BGEN` send until BADM 0 (:3074) or the slot's BDONE (:3123), the
                // admission's DONE only partially reports this request.
                admission_pending = true;
                admission_before = last.as_ref().map(|_| last_seq);
                match batch_control(
                    &st, &tx, &ids, max_new, want_lp, &mut out, &mut cancel, &mut yielded,
                    &mut byield_sent, &mut reserved, &mut yielded_legs, &mut last,
                    &mut last_seq,
                    None, // `_control` (server.py:2361-2427), not a drain (:2429-2450)
                    false, // `_ctl_mode = "batch"` (:3025): the partial DONE only records
                           // `last` (:2405-2408); the `BADM` after it ends the read (:2409-2411)
                    Some(sid), // the one parse session sees this leg's ids (:9660 etc.)
                    key.as_ref(),
                )
                .await
                {
                    Ok(ControlOutcome::Badm(flag)) => {
                        // `cont = bool(self._ctl_result and self._ctl_result[1]);
                        // admission_pending = cont` (:3073-3074): BADM 0 ends the read with
                        // no slot, so nothing is partial anymore; BADM 1 keeps the
                        // admission's figures partial until the slot's BDONE (:3123).
                        admission_pending = flag;
                        // `if not cont and self._done_finish() == "nonfinite": raise`
                        // (:3080-3081) - the admission's `DONE` ended the read without a
                        // slot, so its word ends the request.
                        if !flag
                            && last.as_ref().map(|i| i.finish.as_str()) == Some("nonfinite")
                        {
                            return Err(GenError::NonFinite.message());
                        }
                        // `BADM <slot> <flag>` (:3005-3008): flag 1 admits the session.
                        if flag {
                            phase = Some(Phase::Slot);
                        }
                        break;
                    }
                    Ok(ControlOutcome::Done) => {
                        // `admission_pending` bookkeeping (:3181-3187): the partial DONE
                        // never arrives on this path.
                        break;
                    }
                    Err(_) => {
                        // `_ctl_erred` + the BGEN refusal (:3009-3024): park and retry.
                        {
                            let mut b = st.batch.lock().await;
                            b.slot_busy[s] = false;
                            b.slot_claims.remove(&s);
                            b.park_slot(s, crate::openai::now_unix() as f64);
                        }
                        slot = None;
                        attempts += 1;
                        continue;
                    }
                }
                }
            }
            // The slot phase (:3029-3148): `BT <slot> <id>` appends, `BDONE` ends it.
            let s = match slot {
                Some(s) => s,
                None => return Err("no batch slot was admitted".into()),
            };
            if phase.is_none() {
                phase = Some(Phase::Slot);
            }
            loop {
                match read_slot_line(&st, s).await {
                    SlotLine::Empty => {
                        let _ = tx.send(GenMsg::Progress).await; // the 10 s heartbeat
                        continue;
                    }
                    SlotLine::Eof => return Err("the engine exited".into()),
                    SlotLine::Event(EngEvent::Bt { id, .. }) => {
                        out.push(id); // `out.append(int(f[2]))` (:3045-3049)
                        // `t = int(line.split()[2]); out.append(t); ...; yield t`
                        // (:3106-3114): the HTTP layer feeds this id to the sidecar parser
                        // (:9660/:9702/:9782/:9808/:9868), so the drive does the same and
                        // its events reach `GenMsg::Events` - the one parse session opened
                        // at :1247 then sees every leg's ids, never zero of them.
                        feed_sidecar(&st, &tx, Some(sid), id).await;
                        let _ = tx.send(GenMsg::Progress).await;
                        if cancel && !stop_sent {
                            stop_sent = true;
                            let _ = st.engine.lock().await.bstop(s).await; // :3050-3053
                        }
                        let left = max_new - out.len() as i64;
                        if st.batch.lock().await.may_go_solo(
                            left,
                            solo_again,
                            embeddings_path.is_some(),
                            slot_cache,
                        ) {
                            going_solo = true;
                            let _ = st.engine.lock().await.bstop(s).await; // :3061-3064
                        }
                    }
                    SlotLine::Event(EngEvent::Bdone {
                        generated,
                        finish,
                        decode_ms,
                        ..
                    }) => {
                        // `_apply_bdone` (:2451-2458, :3070): the slot's own figures
                        // replace the admission's partial DONE. The oracle keeps `self.last`
                        // as None and guards every later read with `isinstance(self.last,
                        // dict)`; this drive ends with
                        // `last.expect("the drive ended with a DONE or BDONE")`, so a BDONE
                        // that arrives with no prior DONE must create `last` from its own
                        // fields (the figures a BDONE line never reports stay zero/None).
                        if last.is_none() {
                            last = Some(EngineInfo {
                                generated: 0,
                                prompt_tokens: 0,
                                prompt_ms: 0.0,
                                decode_ms: 0.0,
                                finish: String::new(),
                                drafts_accepted: None,
                                drafts_offered: None,
                                reused: None,
                                hits: None,
                                lookups: None,
                                ram_blobs: None,
                                file_blobs: None,
                                file_mb: None,
                                prompt_read: None,
                                offloaded: None,
                            });
                        }
                        if let Some(info) = last.as_mut() {
                            info.finish = finish;
                            info.decode_ms += decode_ms.unwrap_or(0.0);
                            if let Some(g) = generated {
                                info.generated = g;
                            }
                        }
                        // `self._apply_bdone(f); admission_pending = False` (:3121-3123):
                        // the slot's own figures replace the admission's partial DONE.
                        admission_pending = false;
                        st.batch.lock().await.slot_live[s] = None; // :3075
                        let finish_now =
                            last.as_ref().map(|i| i.finish.as_str()).unwrap_or("");
                        // `if f[3:4] == ["nonfinite"]: self.slot_held[slot] = []; raise
                        // EngineNonFinite` (:3126-3130): the engine dropped the slot's
                        // state, so the held prefix goes empty too; `phase = "none"`
                        // (:3122) keeps `finalize_batch` from re-extending it. The oracle's
                        // `conv_checkpoints.clear_slot(slot)` (:3129) has no layer in this
                        // port.
                        if finish_now == "nonfinite" {
                            phase = None;
                            st.batch.lock().await.slot_held[s] = Vec::new();
                            return Err(GenError::NonFinite.message());
                        }
                        if finish_now == "cancel" {
                            // `_may_go_solo` promoted the request: go back to the solo
                            // path with the carried prefix (:3129-3148).
                            if going_solo
                                && !cancel
                                && (out.len() as i64) < max_new
                                && out.last().map(|t| !st.stop_ids.contains(t)).unwrap_or(true)
                            {
                                if reused0.is_none() {
                                    reused0 = last.as_ref().and_then(|i| i.reused);
                                }
                                solo_again += 1;
                                continue;
                            }
                            break;
                        }
                        break; // `stop`/`length`: the reply ended on its own
                    }
                    SlotLine::Event(EngEvent::Error(msg)) => {
                        return Err(if msg.is_empty() {
                            "engine error".to_string()
                        } else {
                            msg
                        });
                    }
                    SlotLine::Event(_) => {} // the pump routes other lines to control
                }
            }
            Ok(())
        }
        .await;
        finalize_batch(
            &st,
            &tx,
            &ids,
            max_new,
            want_lp,
            phase,
            slot,
            ctl_guard,
            &mut out,
            &mut cancel,
            &mut yielded,
            &mut byield_sent,
            &mut reserved,
            &mut yielded_legs,
            &mut last,
            &mut admission_pending,
            &mut last_seq,
            &mut stop_sent,
            key.as_ref(),
        )
        .await;
        if let Err(msg) = result {
            st.busy.store(false, Ordering::Relaxed);
            let _ = tx.send(GenMsg::Error(msg)).await;
            drop_embeddings(&embeddings_path);
            return;
        }
        // `if admission_pending and isinstance(self.last, dict) and (self.last is not
        // admission_before or carry): self.last = {**self.last, "generated": None,
        // "decode_ms": None}` (:3185-3187): a background drain owns the rest, so the
        // admission's one token and time are not this request's totals. `isinstance(self.last,
        // dict)` is `last.is_some()`; this port's figures have no `None`, so 0/0.0 stand for
        // the oracle's `None` before `add_carry`/`reused0` fold them in (:3188-3200).
        if admission_pending {
            if let Some(info) = last.as_mut() {
                if admission_before.map(|s| s != last_seq).unwrap_or(true) || carry.is_some() {
                    info.generated = 0;
                    info.decode_ms = 0.0;
                }
            }
        }
        // #1869 figures over the last DONE/BDONE: the legs' carry totals, then the yield
        // legs' `prefill_leg_stats`; `reused0` is the first read's reused (:3188-3189).
        let mut info = last.expect("the drive ended with a DONE or BDONE");
        let ended_on_yield = yielded && !yielded_legs.is_empty();
        finish_batch_figures(&mut info, carry, &yielded_legs, ended_on_yield);
        if let Some(r) = reused0 {
            info.reused = Some(r);
        }
        // `Service.history.append(row)` for the request's combined figures (the oracle's
        // last DONE/BDONE over the legs).
        metrics::record(json!({
            "time": crate::openai::now_unix() as f64,
            "finish": info.finish.clone(),
            "prompt_tokens": info.prompt_tokens,
            "reused": info.reused.unwrap_or(0),
            "output_tokens": info.generated,
            "prompt_total": info.prompt_tokens,
            "prompt_read": info.prompt_read.unwrap_or(0),
            "engine_generated": info.generated,
            "prompt_ms": info.prompt_ms,
            "decode_ms": info.decode_ms,
        }));
        st.last_prompt.store(info.prompt_tokens, Ordering::Relaxed);
        let events = match st
            .kit
            .lock()
            .await
            .handle(&json!({"op": "parse_finish", "id": sid}))
        {
            Value::Array(a) => json!(a),
            _ => json!([]),
        };
        st.busy.store(false, Ordering::Relaxed);
        drop_embeddings(&embeddings_path);
        let _ = tx
            .send(GenMsg::Finish {
                finish: info.finish.clone(),
                events,
                prompt_tokens: info.prompt_tokens,
                generated: info.generated,
                rejected: Vec::new(),
                lp: Vec::new(), // LP lines pair on the control queue only for the solo drive
            })
            .await;
    });
    Ok(rx)
}

/// `generate_batched`' phase marker (server.py:2746 `phase = None/"solo"/"admit"/"slot"`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Solo,
    Admit,
    Slot,
}

/// `_control`' return marker: the `DONE` line's figures or the `BADM <slot> <flag>` flag.
enum ControlOutcome {
    Done,
    Badm(bool),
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

    /// `want_lp` in the `--batch` control read: the engine's `LP` line follows `T`
    /// (`generate.cpp:15760`), so `parse_line_lp` releases the held token and no
    /// response token is dropped when `logprobs` is requested with multiple slots.
    #[tokio::test]
    async fn batch_control_pairs_lp_lines_with_tokens() {
        let dir = std::env::temp_dir().join(format!(
            "rs-batch-lp-repro-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("fake.sh");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf 'INFO batch_slots=2\\nREADY 8192\\n'\nprintf 'T 104\\nLP -0.2 104:-0.2\\nT 97\\nLP -0.3 97:-0.3\\nDONE 2 5 0.5 4.0 stop\\nBADM 0 1\\n'\nsleep 1\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let st = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(script.to_str().unwrap(), &[], None, &[])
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
        });
        let (tx, _rx) = tokio::sync::mpsc::channel::<GenMsg>(64);
        let mut out = Vec::new();
        let mut cancel = false;
        let mut yielded = false;
        let mut byield_sent = None;
        let mut reserved = None;
        let mut yielded_legs = Vec::new();
        let mut last = None;
        let mut last_seq = 0;
        let res = batch_control(
            &st,
            &tx,
            &[1, 2, 3],
            2,
            true,
            &mut out,
            &mut cancel,
            &mut yielded,
            &mut byield_sent,
            &mut reserved,
            &mut yielded_legs,
            &mut last,
            &mut last_seq,
            Some(true),
            false,
            None,
            None,
        )
        .await;
        assert!(matches!(res, Ok(ControlOutcome::Done)));
        assert_eq!(out, vec![104, 97]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `leg_keys` (server.py:2168-2174): with no `strata_grammar` the keys are the plain
    /// `sampling_keys(merged_sampling(req))`; a grammar dict gains `reply_tokens =
    /// written` (the prompt's last `written` tokens are the reply the grammar goes on
    /// from); `written = 0` adds none. The grammar renders as base64 JSON
    /// (engine.rs:1313-1318), so equality with `sampling_keys_dict` of the expected
    /// merged dict is the "contains `reply_tokens=3`" check.
    #[test]
    fn leg_keys_adds_reply_tokens_to_grammar() {
        let req = json!({
            "temperature": 1.0,
            "strata_grammar": {"type": "json_schema", "schema": {"x": 1}},
        });
        // no grammar: the keys are unchanged vs `sampling_keys(merged_sampling(req))`
        let plain = json!({"temperature": 1.0});
        assert_eq!(
            leg_keys(&plain, 3),
            engine::sampling_keys_dict(&crate::sampling::merged_sampling(&plain))
        );
        // grammar dict + written=3: the emitted keys are `sampling_keys` of the merged
        // dict with `reply_tokens: 3` inside `strata_grammar`
        let mut expect = crate::sampling::merged_sampling(&req);
        expect["strata_grammar"]["reply_tokens"] = json!(3);
        assert_eq!(leg_keys(&req, 3), engine::sampling_keys_dict(&expect));
        // written=0: no `reply_tokens` is added
        assert_eq!(
            leg_keys(&req, 0),
            engine::sampling_keys_dict(&crate::sampling::merged_sampling(&req))
        );
    }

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
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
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
    /// `EngineNonFinite` (server.py:691-693, #879): the solo leg's `DONE` line reads its
    /// finish word at f[5] (`_parse_done`, engine.rs:384), so `if self._done_finish() ==
    /// "nonfinite": raise EngineNonFinite` (:2890-2891, "never promoted to a slot") ends the
    /// drive with the oracle's message. `finalize_batch` still runs its STOP drain
    /// (:3168-3175; the fixture answers `STOP` with its own `DONE`), then the consumer sees
    /// `GenMsg::Error` (:1743-1746).
    #[tokio::test]
    async fn solo_done_nonfinite_ends_with_the_engine_nonfinite_message() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!(
            "xv-nf-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let script = dir.join("fake_nonfinite_engine.sh");
        // The `DONE 2 5 0.0 10.0 nonfinite` shape is the neighboring fixtures'
        // (`tests/fake_stop_engine.sh`' `DONE 3 5 0.0 10.0 length`) with the finish word
        // replaced by `nonfinite`.
        std::fs::write(
            &script,
            r#"#!/bin/sh
echo "READY 8192"
while IFS= read -r line; do
    case "$line" in
        QUIT) break ;;
        STOP) echo "DONE 0 5 0.0 10.0 nonfinite" ;;
        GEN*)
            echo "T 104"
            echo "T 999"
            echo "DONE 2 5 0.0 10.0 nonfinite"
            ;;
    esac
done
"#,
        )
        .expect("fixture script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("fixture executable");
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn(script.to_str().expect("utf-8 path"), &[], None, &[])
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
        });
        let req = json!({"model": "fake", "messages": [{"role": "user", "content": "hi"}]});
        let mut rx = run_batched(state.clone(), &req, None, &[0], "k", Some(8), None, None)
            .await
            .expect("run_batched");
        let err = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut err = None;
            while let Some(msg) = rx.recv().await {
                if let GenMsg::Error(m) = msg {
                    err = Some(m);
                }
            }
            err
        })
        .await
        .expect("the drive must end with the NonFinite error, not hang");
        assert_eq!(
            err.as_deref(),
            Some("the engine's logits became non-finite (upstream Strata #879)"),
            "the solo leg's `DONE ... nonfinite` must raise EngineNonFinite (:2890-2891)"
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
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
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
                                text.push_str(e.get("text").and_then(|v| v.as_str()).unwrap_or(""));
                            }
                        }
                    }
                    GenMsg::Finish {
                        finish: f, lp: l, ..
                    } => {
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

    /// The live engine's serial logprobs loop (`generate.cpp:18000` forces
    /// `pl_serial` for `logprobs` requests) emits `T`/`LP` pairs back-to-back, then
    /// `DONE` — no non-LP line sits between the last `T` and `DONE`. The drive must
    /// release each `held` token through the `LP` arm (`:1657-1661`) and drain to
    /// `DONE`, not wedge waiting for a non-LP release line that never comes.
    #[tokio::test]
    async fn logprobs_drive_releases_consecutive_pairs() {
        let state = Arc::new(AppState {
            engine: Arc::new(Mutex::new(
                Engine::spawn("/tmp/fake_lp_consec.sh", &[], None, &[])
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
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut finish: Option<String> = None;
            let mut lp: Vec<(Option<u32>, String)> = Vec::new();
            while let Some(msg) = rx.recv().await {
                if let GenMsg::Finish {
                    finish: f, lp: l, ..
                } = msg
                {
                    finish = Some(f);
                    lp = l;
                }
            }
            (finish, lp)
        })
        .await
        .expect("the drive must reach DONE, not wedge on consecutive T/LP pairs");
        assert_eq!(got.0.as_deref(), Some("length"));
        // Each `T` id pairs with the `LP` line right after it (:1657-1658).
        assert_eq!(
            got.1,
            vec![
                (Some(248069), "LP -1.797838 248069:-1.797838".to_string()),
                (Some(271), "LP -0.000000 271:-0.000000".to_string()),
                (Some(248058), "LP -0.476553 248058:-0.476553".to_string()),
                (Some(198), "LP -0.000001 198:-0.000001".to_string()),
            ]
        );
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
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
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
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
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
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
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
