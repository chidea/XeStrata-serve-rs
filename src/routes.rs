// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! HTTP routes: the OpenAI text surface of serve/server.py — /health, /status, /v1/status,
//! /v1/models[/id], /tokenize, /detokenize; the generation routes live in chat.rs.
//! Auth mirrors `_authorized` (server.py:11491): no key = open, else `Authorization: Bearer`
//! or `x-api-key`; /health stays open. Errors use `api_error_body`'s /v1/ shape (openai.rs).

use std::convert::Infallible;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use axum::extract::{Path as AxPath, Query, Request, State};
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post, put};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::{Mutex, MutexGuard};

use crate::engine::Engine;
use crate::jsonbody::JiterJson;
use crate::openai;
use crate::sampling;
use crate::textkit::TextKit;

/// The last `/v1/chat/completions` prompt the sidecar resolved (server.py:7932 `row_offsets()`
/// unpacks `messages, tools, kwargs, ids` from `Service.last_prompt`).
pub struct LastPrompt {
    pub messages: Value,
    pub tools: Value,
    pub kwargs: Value,
    pub ids: Vec<u32>,
}
/// `_lcp` (server.py:7903-7910): the number of leading ids `a` and `b` share, stopping at the
/// first difference (strata_prefix's match, `row_offsets()`).
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `row_offsets()`' return (server.py:7960): `{"prompt_tokens": len(ids), "offsets":
/// [lcp(ids, heads[k])...]}` — `heads[k]` is `_head_ids(messages[:k], tools, kwargs)` (an empty
/// `Vec` when the template refuses the empty list at k = 0, the `except` branch at :7955).
pub fn row_offsets_body(ids: &[u32], heads: &[Vec<u32>]) -> Value {
    json!({
        "prompt_tokens": ids.len(),
        "offsets": heads.iter().map(|h| lcp(ids, h)).collect::<Vec<usize>>(),
    })
}
pub struct AppState {
    pub engine: Arc<Mutex<Engine>>,
    pub kit: Arc<Mutex<TextKit>>,
    pub model: String,
    /// `parse_api_keys` (server.py:14982): several keys comma-separated; empty/`none` = open.
    pub api_key: Option<Vec<String>>,
    /// `Service.last_prompt` (server.py:5937, 2444b98e4): the last rendered chat request's
    /// `(messages, tools, kwargs, ids)`, the state `/v1/xestrata/session/row_offsets` reads.
    pub last_request: Arc<Mutex<Option<LastPrompt>>>,
    pub started: i64,
    pub context: i64,
    /// `Service.fit_max_tokens` (server.py:5927/5935): clamp max_tokens to the room left (the
    /// default); false answers 400 instead.
    pub fit_max_tokens: bool,
    /// `tool_call_recovery_setting` (server.py:15949-15954): OutputParser's `recover`.
    pub tool_call_recovery: bool,
    /// `undeclared_tool_calls_setting` (server.py:15936-15945): "text" (default) or "call";
    /// "call" makes the parser's `deferred` true (#4622).
    pub undeclared_tool_calls: String,
    pub version: Option<String>,
    /// `StrataEngine.info` (server.py:1360): the engine's `INFO k=v` facts plus the later
    /// `vram()`/`sleep()`/`wake()` updates (:1835-1836/:1980/:2011); `/metrics` merges the map
    /// into its `engine` block (:7842), which is where the dashboard reads `expert_slots`.
    pub info: Arc<std::sync::Mutex<serde_json::Map<String, serde_json::Value>>>,
    pub busy: Arc<std::sync::atomic::AtomicBool>,
    /// `svc.status["prompt_tokens"]` kept after the request (#562): the last DONE's prompt size.
    pub last_prompt: Arc<AtomicI64>,
    /// `svc.status`' live counters during a generation (server.py:6001-6010, read by
    /// `metrics()`' `live` block :7794-7806): the `PP` line's read/total and prefill
    /// tok/s (f64 bits), the fed token count, the first-token stamp in ms (0 = not yet),
    /// the admission stamp in ms, and the clamped `max_tokens`.
    pub live_read: Arc<AtomicI64>,
    pub live_total: Arc<AtomicI64>,
    pub live_generated: Arc<AtomicI64>,
    pub live_first_ms: Arc<AtomicI64>,
    pub live_started_ms: Arc<AtomicI64>,
    pub live_max_tokens: Arc<AtomicI64>,
    pub live_prefill_bits: Arc<std::sync::atomic::AtomicU64>,

    /// `svc.stop_ids` (server.py:6102, `stop_token_ids` :1127-1143): the ids the engine emits
    /// as its final `T` line; `run_gen` never feeds them to the parse session
    /// (server.py:10139-10141), so the closer never lands in a reply's text.
    pub stop_ids: Vec<u32>,
    /// `Service.vision` (`class Vision`, server.py:3863): the resident image encoder a chat
    /// request's `image_url` parts drive; `None` when the config has no `vision` section.
    /// `None` also covers `mode: "dynamic"` (the instance exists but never spawns).
    pub vision: Option<Arc<tokio::sync::Mutex<crate::vision::Vision>>>,
    /// `svc.text_only` (`:17475-17478`): why a `--device cpu` model reads no images by
    /// design; the `_require_vision` gate (`:8347-8348`) answers `images are not
    /// available: {text_only}`.
    pub text_only: Option<String>,
    /// `StrataEngine`'s `--batch` slot bookkeeping (`slot_busy`/`slot_held`/`slot_q` ...,
    /// server.py:1562-1593): the shared state `run_batched` drives (src/batch.rs).
    pub batch: Arc<Mutex<crate::batch::BatchState>>,
    /// `self.ctl = threading.Lock()` (server.py:1594): the one request at a time may hold the
    /// engine's control lines while `generate_batched` admits its `BGEN`.
    pub ctl: Arc<tokio::sync::Mutex<()>>,
    /// `self.slot_q[slot]` (server.py:1634-1638, :2481-2490): the per-slot `BT`/`BDONE`
    /// queues `_pump` fills; mirrored from `Engine::slot_rx` so a batched drive reads its
    /// slot with the 10 s timeout without holding the engine lock.
    pub slot_rx: Vec<Arc<tokio::sync::Mutex<tokio::sync::mpsc::Receiver<Option<String>>>>>,
    /// `self.slot_save_path` (server.py:1582, `slot_save_dir` :6283-6295): the directory
    /// `POST /slots/0?action=save|restore` reads and writes; `None` = the route answers 501.
    pub slot_save_path: Option<String>,
}

impl AppState {
    pub fn fingerprint(&self) -> String {
        openai::system_fingerprint(self.version.as_deref(), &self.model)
    }
}

pub fn router(state: Arc<AppState>) -> Router {
    // do_OPTIONS (server.py:11447) answers 204 on every path, known or not; a wrong method on a
    // known path falls through do_GET/do_POST's dispatch to the 404 "Invalid URL" body, so the
    // 405 axum would answer is rewritten by `four05_to_404` below.
    Router::new()
        .route("/health", get(health).options(opt204))
        .route("/api/health", get(health).options(opt204))
        .route("/status", get(status).options(opt204))
        .route("/v1/status", get(v1_status).options(opt204))
        .route("/v1/capabilities", get(v1_capabilities).options(opt204))
        .route("/v1/models", get(models).options(opt204))
        .route("/v1/models/{id}", get(model_one).options(opt204))
        .route("/slots", get(slots).options(opt204))
        .route("/slots/{id}", post(slot_action).options(opt204))
        .route("/props", get(props).options(opt204))
        .route(
            "/v1/completions",
            post(crate::completions::completions).options(opt204),
        )
        .route(
            "/v1/chat/completions",
            post(crate::chat::chat).options(opt204),
        )
        .route("/tokenize", post(tokenize).options(opt204))
        .route("/detokenize", post(detokenize).options(opt204))
        // anthropic.rs (Messages dialect)
        .route(
            "/v1/messages",
            post(crate::anthropic::messages).options(opt204),
        )
        .route(
            "/v1/messages/count_tokens",
            post(crate::anthropic::count_tokens).options(opt204),
        )
        // responses.rs (OpenAI Responses dialect)
        .route(
            "/v1/responses",
            post(crate::responses::create).options(opt204),
        )
        .route(
            "/v1/responses/compact",
            post(crate::responses::compact).options(opt204),
        )
        .route(
            "/v1/responses/{id}",
            get(crate::responses::retrieve)
                .delete(crate::responses::delete)
                .options(opt204),
        )
        .route(
            "/v1/responses/{id}/cancel",
            post(crate::responses::cancel).options(opt204),
        )
        // metrics.rs
        .route("/metrics", get(crate::metrics::metrics).options(opt204))
        .route(
            "/metrics/prometheus",
            get(crate::metrics::metrics_prometheus).options(opt204),
        )
        .route(
            "/metrics/reset",
            post(crate::metrics::reset).options(opt204),
        )
        // web.rs (static files)
        .route("/", get(crate::web::index).options(opt204))
        .route("/web/{*rest}", get(crate::web::web).options(opt204))
        .route("/fonts/{*rest}", get(crate::web::fonts).options(opt204))
        .route("/api-monitor", get(crate::web::api_monitor).options(opt204))
        .route(
            "/tool-media/{name}",
            get(crate::web::tool_media).options(opt204),
        )
        // api_monitor.rs (the recorded API requests)
        .route(
            "/api/requests",
            get(crate::api_monitor::requests).options(opt204),
        )
        // debug_chat.rs (the debug chat log)
        .route(
            "/v1/xestrata/debug/chat",
            post(crate::debug_chat::chat).options(opt204),
        )
        // sidecar.rs (MCP + skills)
        .route("/v1/skills", get(crate::sidecar::v1_skills).options(opt204))
        .route(
            "/v1/skills/{name}",
            get(crate::sidecar::v1_skills_one).options(opt204),
        )
        // the last prompt's message-boundary offsets (server.py:11659): the row anchors of
        // src/core/context_eviction.hpp for a bridge folding a conversation range into the session
        .route(
            "/v1/xestrata/session/row_offsets",
            get(session_row_offsets).options(opt204),
        )
        // lora.rs (training jobs)
        .route(
            "/v1/lora/models",
            get(crate::lora::models)
                .post(crate::lora::models_post)
                .options(opt204),
        )
        .route(
            "/v1/lora/jobs",
            get(crate::lora::list)
                .post(crate::lora::create)
                .options(opt204),
        )
        .route(
            "/v1/lora/jobs/{id}",
            get(crate::lora::retrieve)
                .delete(crate::lora::delete)
                .options(opt204),
        )
        .route(
            "/v1/lora/jobs/{id}/images",
            post(crate::lora::add_images).options(opt204),
        )
        .route(
            "/v1/lora/jobs/{id}/captions",
            put(crate::lora::captions).options(opt204),
        )
        .route(
            "/v1/lora/jobs/{id}/register",
            post(crate::lora::register).options(opt204),
        )
        .route(
            "/v1/lora/jobs/{id}/{kind}/{name}",
            get(crate::lora::image).options(opt204),
        )
        // videos.rs
        .route(
            "/v1/videos",
            get(crate::videos::list)
                .post(crate::videos::create)
                .options(opt204),
        )
        .route(
            "/v1/videos/sync",
            post(crate::videos::create).options(opt204),
        )
        .route(
            "/v1/videos/segmentations",
            post(crate::videos::create).options(opt204),
        )
        .route(
            "/v1/videos/files",
            post(crate::videos::files_post).options(opt204),
        )
        .route(
            "/v1/videos/files/{name}",
            get(crate::videos::file).options(opt204),
        )
        .route(
            "/v1/videos/{id}",
            get(crate::videos::retrieve)
                .delete(crate::videos::delete)
                .options(opt204),
        )
        .route(
            "/v1/videos/{id}/content",
            get(crate::videos::content).options(opt204),
        )
        // translate.rs
        .route(
            "/v2/translate",
            post(crate::translate::translate_post).options(opt204),
        )
        .route(
            "/v2/languages",
            get(crate::translate::deepl_languages_get).options(opt204),
        )
        .route(
            "/languages",
            get(crate::translate::languages).options(opt204),
        )
        // images.rs
        .route(
            "/v1/images/generations",
            post(crate::images::generations).options(opt204),
        )
        .route(
            "/v1/images/edits",
            post(crate::images::edits).options(opt204),
        )
        .route(
            "/v1/images/upscale",
            post(crate::images::upscale).options(opt204),
        )
        .route(
            "/v1/images/segmentations",
            post(crate::images::regions).options(opt204),
        )
        .route(
            "/v1/images/remove-background",
            post(crate::images::regions).options(opt204),
        )
        .route(
            "/v2beta/stable-image/edit/remove-background",
            post(crate::images::regions).options(opt204),
        )
        .route(
            "/v1/images/vectorize",
            post(crate::images::vectorize).options(opt204),
        )
        .route(
            "/v1/images/controls",
            post(crate::images::controls).options(opt204),
        )
        .route(
            "/v1/images/loras",
            post(crate::images::loras_add).options(opt204),
        )
        .route(
            "/v1/images/loras/remove",
            post(crate::images::loras_remove).options(opt204),
        )
        .route(
            "/v1/images/loras/fetch/{id}",
            get(crate::images::lora_fetch).options(opt204),
        )
        .route(
            "/v1/images/files/{name}",
            get(crate::images::file_get).options(opt204),
        )
        .route(
            "/v1/images/licenses/{name}",
            get(crate::images::license_get)
                .post(crate::images::license_post)
                .options(opt204),
        )
        // cache.rs (engine admin)
        .route(
            "/v1/xestrata/cache/evict",
            get(crate::cache::cache_evict_get)
                .post(crate::cache::cache_evict)
                .options(opt204),
        )
        .route("/v1/vram", post(crate::cache::vram).options(opt204))
        .route(
            "/sleep",
            get(crate::cache::sleep_get)
                .post(crate::cache::sleep)
                .options(opt204),
        )
        .route("/v1/sleep", get(crate::cache::sleep_get).options(opt204))
        .route("/wake", post(crate::cache::wake).options(opt204))
        .route("/load", post(crate::cache::load).options(opt204))
        .route("/unload", post(crate::cache::unload).options(opt204))
        .route(
            "/v1/xestrata/conversation-cache/exchange",
            get(crate::cache::exchange_get)
                .post(crate::cache::exchange_post)
                .options(opt204),
        )
        // replies.rs (kept replies: replay, Stop, ack)
        .route("/v1/xestrata/replies/{id}", get(reply_get).options(opt204))
        .route(
            "/v1/xestrata/replies/{id}/cancel",
            post(reply_cancel).options(opt204),
        )
        .route(
            "/v1/xestrata/replies/{id}/ack",
            post(reply_ack).options(opt204),
        )
        // webui.rs (web-page JSON)
        .route("/settings", get(crate::webui::settings).options(opt204))
        .route("/switcher", get(crate::webui::switcher).options(opt204))
        .route("/config", get(crate::webui::config).options(opt204))
        .route("/skills", get(crate::webui::skills).options(opt204))
        .route(
            "/skills/{name}",
            get(crate::webui::skills_one).options(opt204),
        )
        .route("/mcp", get(crate::webui::mcp).options(opt204))
        .route(
            "/update",
            get(crate::webui::update)
                .post(crate::webui::update_post)
                .options(opt204),
        )
        .fallback(any(fallback_any))
        .layer(middleware::from_fn(four05_to_404))
        .with_state(state)
}

/// `do_OPTIONS` (server.py:11447): 204, `Content-Length: 0`, no API key.
async fn opt204() -> Response {
    StatusCode::NO_CONTENT.into_response()
}

// replies.rs (kept replies): GET replays, POST Stop/ack (server.py:11508-11522, 12231-12248)

/// `_control_body()` (server.py:13461) is this port's usual API-key gate (webui.rs:443).
/// `REPLIES.get` (server.py:634) drops one that ended more than KEEP_S ago; the 404 shape
/// matches the handler's (`no such reply (it ended long ago, or never began)` on GET).
async fn reply_get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
    Query(q): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let reply = match crate::replies::replies().lock().unwrap().get(&id) {
        Some(r) => r,
        None => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": {"message": "no such reply (it ended long ago, or never began)"}}),
            )
        }
    };
    // parse_qs keeps no blank values: `?from=` is the default 0; a non-number is the 400.
    let start = match q
        .get("from")
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<i64>())
        .unwrap_or(Ok(0))
    {
        Ok(v) => v.max(0) as usize,
        Err(_) => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                json!({"error": {"message": "from: a line number"}}),
            )
        }
    };
    // `_sse()` (server.py:13840) + `_stream_reply` (server.py:14220): the stored frames from
    // `start` as they come, `: keep-alive` while none does, and the stream ends once the reply
    // is done with no new lines.  A broken connection only ends this read (`send` fails): the
    // reply goes on.
    let (tx, out) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, Infallible>>(64);
    tokio::spawn(async move {
        let mut at = start;
        loop {
            let (got, done) = reply.read(at, 1.0).await;
            let empty = got.is_empty();
            for line in got {
                if tx.send(Ok(axum::body::Bytes::from(line))).await.is_err() {
                    return;
                }
                at += 1;
            }
            if done && empty {
                break;
            }
            if empty {
                if tx
                    .send(Ok(axum::body::Bytes::from_static(b": keep-alive\n\n")))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }
    });
    axum::response::Response::builder()
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "text/event-stream")
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(axum::body::Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(out),
        ))
        .unwrap()
}

/// `POST /v1/xestrata/replies/<id>/cancel` (server.py:12231): the web app's Stop.
async fn reply_cancel(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let reply = match crate::replies::replies().lock().unwrap().get(&id) {
        Some(r) => r,
        None => {
            return json_resp(
                StatusCode::NOT_FOUND,
                json!({"error": {"message": "no such reply"}}),
            )
        }
    };
    reply.cancel();
    json_resp(StatusCode::OK, json!({"cancelled": !reply.done()}))
}

/// `POST /v1/xestrata/replies/<id>/ack` (server.py:12242): the web app has read it.
async fn reply_ack(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if !crate::replies::replies().lock().unwrap().ack(&id) {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {"message": "no such reply"}}),
        );
    }
    json_resp(StatusCode::OK, json!({"released": true}))
}

async fn fallback_any(req: Request) -> Response {
    if req.method() == Method::OPTIONS {
        return StatusCode::NO_CONTENT.into_response();
    }
    not_found(req).await
}

/// A method axum has no route for on a known path: server.py's fallthrough 404, not a bare 405.
async fn four05_to_404(req: Request, next: Next) -> Response {
    let method = req.method().as_str().to_string();
    let path = req.uri().path().to_string();
    let mut res = next.run(req).await;
    if res.status() == StatusCode::METHOD_NOT_ALLOWED {
        res = json_resp(
            StatusCode::NOT_FOUND,
            openai::error_body(
                404,
                &format!("Invalid URL ({method} {path})"),
                None,
                None,
                None,
            ),
        );
    }
    res
}

/// `_authorized` (server.py:11491): the key in `Authorization: Bearer` or `x-api-key`.
pub fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(want) = &state.api_key else {
        return true;
    };
    if let Some(v) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = v
            .strip_prefix("Bearer ")
            .or_else(|| v.strip_prefix("bearer "))
        {
            if want.iter().any(|k| k == tok.trim()) {
                return true;
            }
        }
    }
    headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(|v| want.iter().any(|k| k == v.trim()))
        .unwrap_or(false)
}

pub fn deny() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(openai::error_body(
            401,
            "missing or wrong API key",
            Some("authentication_error"),
            None,
            None,
        )),
    )
        .into_response()
}

pub fn json_resp(status: StatusCode, body: Value) -> Response {
    (status, Json(body)).into_response()
}

async fn not_found(req: Request) -> Response {
    let method = req.method().as_str();
    let path = req.uri().path();
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(
            404,
            &format!("Invalid URL ({method} {path})"),
            None,
            None,
            None,
        ),
    )
}

/// `has_vision()` (`:6782-6785`): a separate vision encoder, or the in-process engine
/// reporting `images=1` in its `INFO` facts.
fn has_vision(st: &AppState, info: &serde_json::Map<String, Value>) -> bool {
    st.vision.is_some() || info.get("images").and_then(Value::as_i64) == Some(1)
}

/// `v1_status`'s vision block (`:8003-8004`, `:8021-8023`): `available` is the live
/// encoder (present and not dead), `enabled` also covers a reader that failed to start
/// (`vision_error`, unported here), `error` its dead reason, `encoder` its label.
async fn vision_status(st: &AppState) -> Value {
    let Some(m) = st.vision.as_ref() else {
        return json!({"enabled": false, "available": false, "error": null,
                      "encoder": null, "fallback": null});
    };
    let v = m.lock().await;
    let images = v.dead().is_none();
    let error = v.dead().map(|s| json!(s)).unwrap_or(Value::Null);
    json!({
        "enabled": images || error != Value::Null,
        "available": images,
        "error": error,
        "encoder": v.label(),
        "fallback": null,
    })
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    // /health (server.py:11699) with the image/translation/web-search lanes absent from this port.
    json_resp(
        StatusCode::OK,
        json!({
            "status": "ok", "max_context": st.context, "model": st.model,
            // `"images": svc.vision is not None` (`:12603`): the webui's attach gate
            // (`serve/web/app.js:145` `health.images`).
            "images": st.vision.is_some(), "api_key": st.api_key.is_some(), "image_generation": false,
            "image_only": false, "llm": true, "web_search": false, "thinking": Value::Null,
            "kept_replies": false, "loaded": true, "service": "strata",
        }),
    )
}

async fn status(State(st): State<Arc<AppState>>) -> Response {
    json_resp(
        StatusCode::OK,
        json!({
            "busy": st.busy.load(Ordering::Relaxed), "loaded": true, "model": st.model,
            "max_context": st.context, "elapsed_s": openai::now_unix() - st.started,
            "tokens_per_s": Value::Null, "service": "strata",
        }),
    )
}

async fn v1_status(State(st): State<Arc<AppState>>) -> Response {
    // v1_status (server.py:7312): the fields a client probes; images/audio lanes are absent here.
    json_resp(
        StatusCode::OK,
        json!({
            "service": "strata", "model": st.model, "loaded": true, "auto_load": false,
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": false, "stream_buffered": true},
            "engine": st.version, "downgrades": [], "started": st.started,
            "uptime_s": openai::now_unix() - st.started, "cache_max_tokens": st.context,
            "context": {"native": st.context, "max_positions": st.context},
            "concurrency": {"serving": 1, "requested": 1},
            "dialects": ["/v1/chat/completions", "/v1/completions"],
            // `v1_status` (`:7989-8023`): `images` is the live encoder (present and not
            // dead), `enabled` also covers a configured reader that failed to start
            // (`vision_error`, which this port does not set); `error` is the dead reason,
            // `encoder` the config's label, `fallback` the GPU -> CPU note (unported).
            "vision": vision_status(&st).await,
            "images": null, "audio": null, "web_search": null, "translation": null,
        }),
    )
}

/// `v1_capabilities` (server.py:7955-7985): machine-readable endpoint and feature
/// advertisement for clients and agent launchers. This port has no images/translation
/// service objects and no batch slots, so the endpoint list is the static base list
/// (no `/v1/images/*` or `/v2/translate` extensions) and `loaded`/`vision`/
/// `max_concurrent`/`prefix_cache` are the fixed answers `v1_status` (:576) also uses;
/// `logit_bias` reads the spawn `INFO` map (`engine.info`, :1360).
async fn v1_capabilities(State(st): State<Arc<AppState>>) -> Response {
    let info = st.info.lock().unwrap_or_else(|e| e.into_inner());
    let logit_bias = info.get("logit_bias").and_then(Value::as_i64) == Some(1);
    json_resp(
        StatusCode::OK,
        json!({
            "service": "xestrata", "model": st.model, "loaded": true,
            "max_context": st.context, "max_concurrent": 1,
            "endpoints": [
                "/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens",
                "/v1/responses", "/v1/models", "/v1/capabilities", "/v1/status", "/v1/skills",
                "/tokenize", "/detokenize", "/health", "/metrics", "/metrics/prometheus",
            ],
            "features": {
                // `has_vision()` (`:6782-6785`): the resident encoder or an in-process
                // engine reporting `images=1`.
                "streaming": true, "tools": true, "structured_output": true, "vision": has_vision(&st, &info),
                "logit_bias": logit_bias, "thinking_budget": true, "prefix_cache": true,
                "cache_headers": crate::cache_telemetry::EXPOSE_CACHE_HEADERS,
                "anthropic_messages": true, "openai_responses": true,
            },
        }),
    )
}

fn model_object(st: &AppState) -> Value {
    // _models (server.py:11841): id, owned_by, status, meta.n_ctx, architecture, limit.
    // `:12757`: `input_modalities` gains "image" when the server can read pictures.
    let info = st.info.lock().unwrap_or_else(|e| e.into_inner());
    let modalities: Value = if has_vision(st, &info) {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    json!({"id": st.model, "object": "model", "created": st.started, "owned_by": "xestrata",
           "status": {"value": "loaded"}, "meta": {"n_ctx": st.context},
           "architecture": {"input_modalities": modalities, "output_modalities": ["text"]},
           "limit": {"context": st.context}})
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    json_resp(
        StatusCode::OK,
        json!({"object": "list", "data": [model_object(&st)]}),
    )
}

async fn model_one(State(st): State<Arc<AppState>>, AxPath(id): AxPath<String>) -> Response {
    if id == st.model {
        return json_resp(StatusCode::OK, model_object(&st));
    }
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(
            404,
            &format!("The model '{id}' does not exist"),
            None,
            Some("model"),
            Some("model_not_found"),
        ),
    )
}

/// GET /slots (server.py:11816): one llama.cpp-shaped entry for the single slot; `in_use` is the
/// last DONE's prompt size kept on the conversation cache (#562).
async fn slots(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    json_resp(
        StatusCode::OK,
        json!([{
            "id": 0, "n_ctx": st.context,
            "is_processing": st.busy.load(Ordering::Relaxed),
            "n_prompt_tokens": st.last_prompt.load(Ordering::Relaxed),
        }]),
    )
}

/// `_WIN_DEVICES` (server.py:6253): a name whose first dot-segment is one of these is a
/// reserved Windows device (`NUL.txt`), rejected on Linux and Windows alike.
fn win_device(stem: &str) -> bool {
    const DEVICES: &[&str] = &[
        "con", "prn", "aux", "nul", "conin$", "conout$", "com1", "com2", "com3", "com4", "com5",
        "com6", "com7", "com8", "com9", "com¹", "com²", "com³", "lpt1", "lpt2", "lpt3", "lpt4",
        "lpt5", "lpt6", "lpt7", "lpt8", "lpt9", "lpt¹", "lpt²", "lpt³",
    ];
    DEVICES.contains(&stem)
}

/// `slot_filename_problem` (server.py:6256-6276): why `filename` is not one plain file name
/// inside the slot save path (`None` when it is). No separator/drive/stream/device, no trailing
/// dot or space, no control character, no leading dot, at most 200 bytes.
fn slot_filename_problem(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        return Some("must be a non-empty string");
    }
    if name.len() > 200 {
        return Some("is too long (at most 200 bytes)");
    }
    if name.chars().any(|c| (c as u32) < 32 || c == '\u{7f}') {
        return Some("must not contain control characters");
    }
    if name.contains(['/', '\\', ':', '*', '?', '"', '<', '>', '|']) {
        return Some("must be a plain file name (no / \\ : * ? \" < > |)");
    }
    if name.starts_with('.') {
        return Some("must not start with a dot");
    }
    if name.ends_with(['.', ' ']) {
        return Some("must not end with a dot or a space");
    }
    let stem = name.split('.').next().unwrap_or("").trim_end();
    if win_device(&stem.to_lowercase()) {
        return Some("names a Windows device");
    }
    None
}

/// The oracle's `error(code, message)` (server.py:6677-6679): `invalid_request_error` under 500,
/// `server_error` at or above.
fn slot_error(code: u16, message: impl Into<String>) -> Response {
    let type_ = if code < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    json_resp(
        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        json!({"error": {"code": code, "message": message.into(), "type": type_}}),
    )
}

/// `slot_action` (server.py:6674-6757): llama-server's `POST /slots/{id}?action=save|restore`
/// `{"filename": NAME}` — the conversation the engine holds, to or from a file under
/// `slot_save_path`. 501 when `--slot-save-path` is unset or the engine runs parallel requests
/// (`batch > 0`, #465), 400 for a bad slot/action/filename, 404 when `restore` names no saved
/// file, else 200 with the `session_file` figures. Holds the `st.ctl` FIFO (the oracle's
/// `_turn()`) so a SAVE/RESTORE never interleaves with an admitted request.
async fn slot_action(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(slot): AxPath<String>,
    Query(q): Query<std::collections::HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let dir = match &st.slot_save_path {
        Some(d) => d.clone(),
        None => {
            return slot_error(
                501,
                "slot save/restore is disabled (start the server with --slot-save-path DIR)",
            )
        }
    };
    if st.batch.lock().await.batch > 0 {
        return slot_error(
            501,
            "slot save/restore is not available with parallel requests (\"parallel\" / --batch)",
        );
    }
    if slot != "0" {
        return slot_error(400, "this server has one slot: 0");
    }
    let action = q.get("action").cloned().unwrap_or_default();
    if action != "save" && action != "restore" {
        return slot_error(400, "action must be save or restore");
    }
    let filename = match body.get("filename").and_then(|v| v.as_str()) {
        Some(f) => f.to_string(),
        None => return slot_error(400, "must be a non-empty string"),
    };
    if let Some(why) = slot_filename_problem(&filename) {
        return slot_error(400, format!("filename {why}"));
    }
    let path = std::path::Path::new(&dir).join(&filename);
    if action == "restore" && !path.exists() {
        return slot_error(404, format!("no saved session named {filename}"));
    }
    // `self.last_request_at = time.time()` + `status["queued"] += 1` then `_turn()`: the idle
    // unload counts this as activity, and the FIFO serialises it against a live request.
    *st.last_request.lock().await = None;
    let _turn = st.ctl.clone().lock_owned().await;
    st.busy.store(true, Ordering::Relaxed);
    let r = {
        let mut engine = st.engine.lock().await;
        crate::cache::session_file(&mut engine, &action, &path.to_string_lossy()).await
    };
    st.busy.store(false, Ordering::Relaxed);
    *st.last_request.lock().await = None;
    let r = match r {
        Ok(v) => v,
        Err(crate::cache::SessionError::Invalid(m)) => return slot_error(400, m),
        Err(crate::cache::SessionError::Died(m)) => return slot_error(500, m),
        Err(crate::cache::SessionError::Refused(refused)) => {
            let mut body = json!({
                "error": {
                    "code": refused.status(),
                    "message": refused.message,
                    "type": if refused.status() < 500 { "invalid_request_error" } else { "server_error" },
                    "kind": refused.kind,
                }
            });
            if refused.published {
                body["error"]["published"] = json!(true);
            }
            return json_resp(
                StatusCode::from_u16(refused.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                body,
            );
        }
    };
    if action == "save" {
        json_resp(
            StatusCode::OK,
            json!({
                "id_slot": 0, "filename": filename,
                "n_saved": r["tokens"], "n_written": r["bytes"],
                "timings": {"save_ms": r["ms"]},
            }),
        )
    } else {
        json_resp(
            StatusCode::OK,
            json!({
                "id_slot": 0, "filename": filename,
                "n_restored": r["tokens"], "n_read": r["bytes"],
                "timings": {"restore_ms": r["ms"]},
            }),
        )
    }
}

/// GET /props (server.py:13422): the llama.cpp capability probe, as far as this port reaches —
/// no config `sampling` layers, so `params` carries only `n_predict` (the shared max_tokens is
/// absent here: -1). The template source/caps come from the text sidecar.
async fn props(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let info = match sidecar(&st.kit, &json!({"op": "template_info"})).await {
        Ok(r) => r,
        Err(e) => return json_resp(e.0, e.1),
    };
    json_resp(
        StatusCode::OK,
        json!({
            "default_generation_settings": {"n_ctx": st.context, "params": {"n_predict": -1}},
            "total_slots": 1,
            "model_alias": st.model,
            "chat_template": info.get("source").cloned().unwrap_or_else(|| json!("")),
            "chat_template_caps": info.get("caps").cloned().unwrap_or_else(|| json!({})),
            // `:14343`: `"vision": svc.vision is not None` — the configured reader, dead or not.
            "modalities": {"vision": st.vision.is_some()},
            "models_autoload": false,
            "is_sleeping": false,
        }),
    )
}

pub async fn sidecar(kit: &Mutex<TextKit>, req: &Value) -> Result<Value, (StatusCode, Value)> {
    let op = req
        .get("op")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let reply = {
        let mut g: MutexGuard<'_, TextKit> = kit.lock().await;
        g.handle(req)
    };
    // the head boundary's inputs (server.py:7869-7883 computes them during prep): the last render's
    // messages/tools/kwargs and the last encode's ids, with head_ids fetched only when the
    // turn-id branch cannot win, as Python's lazy resolve_messages callback would be called
    match op.as_str() {
        "render" => sampling::note_render(&reply),
        "encode" => {
            let ids: Vec<i64> = reply
                .get("ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_i64()).collect())
                .unwrap_or_default();
            let head_ids = match sampling::need_head_ids() {
                Some((messages, tools, kwargs)) => {
                    let r = kit
                        .lock()
                        .await
                        .handle(&json!({"op": "head_ids", "messages": messages, "tools": tools, "kwargs": kwargs}));
                    // an error reply carries no `ids`: 0, as Python's except branch leaves n = 0
                    Some(
                        r.get("ids")
                            .and_then(|v| v.as_array())
                            .map(|a| a.len() as i64)
                            .unwrap_or(0),
                    )
                }
                None => None,
            };
            sampling::note_encode(ids, head_ids);
        }
        _ => {}
    }
    Ok(reply)
}

/// A sidecar error reply: `bad_request` (a ValueError from the template/parser) is a 400.
pub fn sidecar_error(reply: Value) -> (StatusCode, Value) {
    let msg = reply
        .get("error")
        .and_then(|v| v.as_str())
        .unwrap_or("sidecar error")
        .to_string();
    if reply.get("bad_request").and_then(|v| v.as_bool()) == Some(true) {
        (
            StatusCode::BAD_REQUEST,
            openai::error_body(400, &msg, None, None, None),
        )
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            openai::error_body(500, &msg, None, None, None),
        )
    }
}

async fn tokenize(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // _tokenize (server.py:12605): `content` a string, `parse_special` a bool (default true)
    let content = match req.get("content").and_then(|v| v.as_str()) {
        Some(c) => c,
        None => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                openai::error_body(400, "content: a string", None, None, None),
            )
        }
    };
    let parse_special = match req.get("parse_special") {
        Some(v) => match v.as_bool() {
            Some(b) => b,
            None => {
                return json_resp(
                    StatusCode::BAD_REQUEST,
                    openai::error_body(400, "parse_special: true or false", None, None, None),
                )
            }
        },
        None => true,
    };
    match sidecar(
        &st.kit,
        &json!({"op": "encode", "text": content, "parse_special": parse_special}),
    )
    .await
    {
        Ok(r) => json_resp(
            StatusCode::OK,
            json!({"tokens": r.get("ids").cloned().unwrap_or(json!([]))}),
        ),
        Err(e) => json_resp(e.0, e.1),
    }
}

async fn detokenize(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // _detokenize (server.py:12615): `tokens` a list of ints >= 0; an id outside the vocabulary is a 400
    let ids = match req.get("tokens") {
        Some(v)
            if v.is_array()
                && v.as_array()
                    .unwrap()
                    .iter()
                    .all(|t| t.is_i64() && !t.is_boolean() && t.as_i64().unwrap() >= 0) =>
        {
            v.clone()
        }
        _ => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                openai::error_body(400, "tokens: a list of token ids", None, None, None),
            )
        }
    };
    match sidecar(&st.kit, &json!({"op": "decode", "ids": ids})).await {
        // an id outside the vocabulary: textkit raises the ValueError, sidecar_error answers the 400 body
        Ok(r) => json_resp(
            StatusCode::OK,
            json!({"content": r.get("text").cloned().unwrap_or(json!(""))}),
        ),
        Err(e) => json_resp(e.0, e.1),
    }
}

/// `GET /v1/xestrata/session/row_offsets` (server.py:11659-11664): `Service.row_offsets()`
/// (server.py:7931-7960) over the stashed `last_request` tuple (chat.rs:102, the port's
/// `Service.last_prompt` server.py:7662).  One `head_ids` sidecar render per prefix
/// `messages[:k]`, k in `range(len(messages) + 1)` (the op takes a single message list, so the
/// k renders are sequential calls, not one batched request).  A `ValueError` — no prompt
/// rendered yet, or `_head_ids` failing at k > 0 — is the route's 503 `server_error`.
async fn session_row_offsets(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let guard = st.last_request.lock().await;
    let (messages, tools, kwargs, ids) = match guard.as_ref() {
        Some(l) => (
            l.messages.as_array().cloned().unwrap_or_default(),
            l.tools.clone(),
            l.kwargs.clone(),
            l.ids.clone(),
        ),
        // `if state is None: raise ValueError("no prompt has been rendered yet")` (:7933-7934)
        None => {
            return json_resp(
                StatusCode::SERVICE_UNAVAILABLE,
                json!({"error": {
                    "type": "server_error",
                    "message": "no prompt has been rendered yet",
                }}),
            )
        }
    };
    drop(guard); // the sidecar calls below must not hold the stash's lock
    let mut heads: Vec<Vec<u32>> = Vec::with_capacity(messages.len() + 1);
    for k in 0..=messages.len() {
        let req = json!({
            "op": "head_ids",
            "messages": &messages[..k],
            "tools": tools,
            "kwargs": kwargs,
        });
        match sidecar(&st.kit, &req).await {
            Ok(r) => heads.push(
                r.get("ids")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64())
                            .map(|v| v as u32)
                            .collect()
                    })
                    .unwrap_or_default(),
            ),
            Err((status, body)) => {
                // `bad_request` is the sidecar's ValueError (a template or tokenizer refusal)
                if status == StatusCode::BAD_REQUEST {
                    if k == 0 {
                        // the model's own template may refuse an empty list (the pack's
                        // chat_template.jinja `raise_exception('No messages provided.')`):
                        // offsets[0], the prologue before the first message, is then 0 (head = [])
                        heads.push(Vec::new());
                        continue;
                    }
                    // `except ValueError as e: self._json(503, ...)` (:11661-11663)
                    let msg = body
                        .get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("sidecar error")
                        .to_string();
                    return json_resp(
                        StatusCode::SERVICE_UNAVAILABLE,
                        json!({"error": {"type": "server_error", "message": msg}}),
                    );
                }
                // not a ValueError (the sidecar died): the 500, as Python leaves it uncaught
                return json_resp(status, body);
            }
        }
    }
    json_resp(StatusCode::OK, row_offsets_body(&ids, &heads))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The same fixture AppState gen.rs's tests build (fake engine + pack tokenizer);
    // `v1_capabilities` only reads `model`/`context`/`info`, but `AppState` has no
    // cheaper constructor.
    async fn fake_state() -> Arc<AppState> {
        Arc::new(AppState {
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
            busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_prompt: Arc::new(AtomicI64::new(0)),
            stop_ids: Vec::new(),
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(std::sync::atomic::AtomicU64::new(0)),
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

    async fn capabilities_body(st: Arc<AppState>) -> Value {
        let res = v1_capabilities(State(st)).await;
        assert_eq!(res.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(res.into_body(), 16_384).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn capabilities_base_shape() {
        // v1_capabilities (server.py:7955-7985): the base fields and the 14-entry
        // endpoint list in the Python order (no images/translation extensions here).
        let body = capabilities_body(fake_state().await).await;
        assert_eq!(body["service"], "xestrata");
        assert_eq!(body["model"], "fake");
        assert_eq!(body["loaded"], true);
        assert_eq!(body["max_context"], 8192);
        assert_eq!(body["max_concurrent"], 1);
        assert_eq!(
            body["endpoints"],
            json!([
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/v1/responses",
                "/v1/models",
                "/v1/capabilities",
                "/v1/status",
                "/v1/skills",
                "/tokenize",
                "/detokenize",
                "/health",
                "/metrics",
                "/metrics/prometheus",
            ])
        );
    }

    #[tokio::test]
    async fn capabilities_features() {
        // The fixed feature flags plus `logit_bias` from `engine.info` (:1360) and
        // `cache_headers` from EXPOSE_CACHE_HEADERS (cache_telemetry.py:19-24).
        let st = fake_state().await;
        let body = capabilities_body(st.clone()).await;
        let features = &body["features"];
        assert_eq!(features["streaming"], true);
        assert_eq!(features["tools"], true);
        assert_eq!(features["structured_output"], true);
        assert_eq!(features["thinking_budget"], true);
        assert_eq!(features["anthropic_messages"], true);
        assert_eq!(features["openai_responses"], true);
        assert_eq!(features["prefix_cache"], true);
        assert_eq!(features["vision"], false);
        assert_eq!(features["logit_bias"], false);
        assert_eq!(
            features["cache_headers"],
            json!(crate::cache_telemetry::EXPOSE_CACHE_HEADERS)
        );
        // `info.get("logit_bias") == 1` (server.py:7977): the INFO fact flips it.
        st.info
            .lock()
            .unwrap()
            .insert("logit_bias".into(), serde_json::json!(1));
        let body = capabilities_body(st).await;
        assert_eq!(body["features"]["logit_bias"], true);
    }
}
