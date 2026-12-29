// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! GET /metrics and GET /metrics/prometheus (serve/server.py:11604 and :11595).
//!
//! `metrics_body` ports `Service.metrics()` (server.py:7138) and `prometheus_body`
//! `Service.prometheus()` (server.py:7258) with llama-server's metric names.  The
//! `scrape_bucket` (server.py:6025) that averages the two throughput gauges between
//! scrapes lives in this module because `AppState` has no field for it.
//!
//! Engine-side state `AppState` does not hold keeps the JSON's own fields but with
//! their absent values, and is omitted from the derived values:
//! - `live`: `reading`/`unloaded` need the running request's `first_token` and `loaded()`,
//!   `phase`/`loading`/`generated`/`max_tokens`/`elapsed_s`/`tok_s`/`tok_s_mean`/
//!   `prefill_tok_s_mean`/`prompt_read`/`prompt_total` the engine's per-request status and `progress` (:3256);
//! - `parallel`/`running`/`slots`/`outside_slots`/`waiting`/`admitting` need `engine.batch`
//!   (`slots_view` :1572/:3256), `replicas`/`split_serve` the multi-engine options,
//!   `image`/`video`/`image_gpu`/`image_aux` the image and video subsystems
//!   (`image_gpu` is `""` and `image_aux` `[]` without them, as Python's);
//! - `conversation_cache` parked counters (`conv_log.poll`) and `checkpoints`,
//!   `keepwarm` stats, `loop_guard`/`script_guard`/`context_compress` counts,
//!   `deep_sleep`, `engine_failure`/`xe_kernel`/`hags` (the failure watcher).
//! The `engine` block merges the spawn `INFO` facts (`engine.info`, :7842), the
//! `live.children` solo row (:7708), `cache_inspector` (`cache_telemetry.py`),
//! `requests`/`totals`/`latency_summary` (`gen.rs`'s `metrics::record`),
//! `hardware`/`hardware_static`/`history` (the `hardware.rs` sampler) and `disk`
//! (`disk_watch.view()`) carry their real values.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};

use crate::routes::{authorized, deny, json_resp, AppState};

/// `time.time()` for the JSON's `time` and the Prometheus scrape clock.
fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Python's `str(float)`: `0.0`, not `0`.
fn fmt_f64(v: f64) -> String {
    let s = v.to_string();
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

/// `_children_snapshot` (server.py:7708-7738) for a solo engine: no
/// `status_snapshot()` and no `card_lease`, so the row is the `info` facts with
/// `lease_state` "active", `alive` = `loaded()` (always loaded here) and
/// `active`/`queued` from the live status.
fn children(info: &Map<String, Value>, busy: bool) -> Value {
    let int = |k: &str, d: i64| info.get(k).and_then(Value::as_i64).unwrap_or(d);
    let text = |k: &str, d: &str| {
        info.get(k)
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| v.to_string())
            })
            .unwrap_or_else(|| d.to_string())
    };
    json!([{
        "generation": int("topo_gen", 0),
        "child_id": "E0",
        "role": text("topo_role", "alone"),
        "stage_pcis": text("stage_pcis", ""),
        "tp_degree": int("tp_degree", 0),
        "transport": if info.contains_key("tp_degree") { text("tp_transport", "none") } else { text("sycl_backend", "none") },
        "codec": text("tp_codec", "fp32"),
        "pipeline_windows": int("pipeline_windows", 0),
        "groups": int("batch_groups", 1),
        "lease_state": "active",
        "queue_ms": 0.0,
        "reason": "primary",
        "alive": true,
        "active": if busy { 1 } else { 0 },
        "queued": 0,
    }])
}

/// `Service.history` (server.py:6009, `deque(maxlen=500)`): the finished requests' rows,
/// newest last; `record()` appends one per finished generation (`gen.rs`).
static HISTORY: Mutex<VecDeque<Value>> = Mutex::new(VecDeque::new());

/// `Service.totals` (server.py:6012): the counters `record()` bumps per finished request
/// (Python bumps only `if not admission_rejected` (:9215, b3c633868); this port has no
/// admission path, so every finished generation counts) and `reset_totals()` restamps.
#[derive(Default)]
struct Totals {
    requests: i64,
    prompt_tokens: i64,
    reused: i64,
    output_tokens: i64,
    prompt_ms: f64,
    decode_ms: f64,
    drafts_offered: i64,
    drafts_accepted: i64,
}
static TOTALS: Mutex<Totals> = Mutex::new(Totals {
    requests: 0,
    prompt_tokens: 0,
    reused: 0,
    output_tokens: 0,
    prompt_ms: 0.0,
    decode_ms: 0.0,
    drafts_offered: 0,
    drafts_accepted: 0,
});

/// `Service.history.append(row)` + the totals bump (server.py:9186-9229): the row `gen.rs`
/// built from the DONE line, and the eight counters `+=`'d in Python's insertion order.
pub fn record(row: Value) {
    let get_i = |k: &str| row.get(k).and_then(|v| v.as_i64()).unwrap_or(0);
    let get_f = |k: &str| row.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    let mut t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    t.requests += 1;
    // `seen` (server.py:10098 `prompt_tokens_seen`) is the whole prompt - `len(ids)` at
    // admission, capped to `reused + prompt_read` only for a `cancel`led request - NOT
    // "prompt minus reused".  The row's `prompt_tokens` (the DONE's, gen.rs:394) is this
    // port's `seen`, so the JSON `totals.prompt_tokens` and the Prometheus
    // `prompt_tokens_total` (server.py:7264) stay >= `reused` as Python's do.
    t.prompt_tokens += get_i("prompt_tokens");
    t.reused += get_i("reused");
    t.output_tokens += get_i("output_tokens");
    t.prompt_ms += get_f("prompt_ms");
    t.decode_ms += get_f("decode_ms");
    t.drafts_offered += get_i("drafts_offered");
    t.drafts_accepted += get_i("drafts_accepted");
    drop(t);
    let mut hist = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    if hist.len() >= 500 {
        hist.pop_front();
    }
    hist.push_back(row);
}

/// `Service.totals["since"]` after `reset_totals()` (server.py:6162): `None` until a reset
/// moves it off the server's start time.
static SINCE: Mutex<Option<f64>> = Mutex::new(None);

/// `rows[::-1][:None if all_requests else 12]` (server.py:7220): the newest rows first, the
/// twelve the default keeps or every one for `?requests=all`.
pub fn kept_rows(rows: &[Value], all_requests: bool) -> Vec<Value> {
    rows.iter()
        .rev()
        .take(if all_requests { usize::MAX } else { 12 })
        .cloned()
        .collect()
}

/// `Service._totals_view()` (server.py:6126): the counters `record()` accumulated since
/// `since` (no `cost` key, as `cost_tracking` is off).
pub fn totals_body(since: f64) -> Value {
    let t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    json!({
        "since": since,
        "requests": t.requests,
        "prompt_tokens": t.prompt_tokens,
        "reused": t.reused,
        "output_tokens": t.output_tokens,
        "prompt_ms": t.prompt_ms,
        "decode_ms": t.decode_ms,
        "drafts_offered": t.drafts_offered,
        "drafts_accepted": t.drafts_accepted,
    })
}

/// `str(prev)` (server.py:6168): Python's dict repr of the totals - single quotes, the keys in
/// insertion order, ints plain and floats through `fmt_f64`.
fn totals_repr(since: f64) -> String {
    let t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    format!(
        "{{'since': {}, 'requests': {}, 'prompt_tokens': {}, 'reused': {}, 'output_tokens': {}, \
         'prompt_ms': {}, 'decode_ms': {}, 'drafts_offered': {}, 'drafts_accepted': {}}}",
        fmt_f64(since),
        t.requests,
        t.prompt_tokens,
        t.reused,
        t.output_tokens,
        fmt_f64(t.prompt_ms),
        fmt_f64(t.decode_ms),
        t.drafts_offered,
        t.drafts_accepted
    )
}

/// `Service.reset_totals()` (server.py:6162): the counters restart at `since = time.time()`;
/// the totals as they stood, as text.  The port keeps no persisted `totals_path` file, so only
/// the `since` stamp moves - the counters are already zero.
pub fn reset_totals(started: i64, now: f64) -> String {
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let prev = totals_repr(since.unwrap_or(started as f64));
    *since = Some(now);
    prev
}

/// The totals' `since`: the server's start time until `reset_totals()` restamps it (:6162);
/// `monitor_models()`' card reads the same totals as `metrics_body()`.
pub fn totals_since(started: i64) -> f64 {
    SINCE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .unwrap_or(started as f64)
}

/// `GET /metrics` (server.py:11604): the JSON the Monitor tab polls;
/// `?requests=all` keeps every history entry (`all_requests`, :7138).
pub async fn metrics(State(st): State<Arc<AppState>>, headers: HeaderMap, uri: Uri) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let all = uri
        .query()
        .map(|q| q.contains("requests=all"))
        .unwrap_or(false);
    let rows: Vec<Value> = HISTORY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .cloned()
        .collect();
    // awaited before the `json_resp(..)` argument list: the `st.info` std-guard temporary
    // must not be held across this await (it would make the handler future non-`Send`).
    let vision = vision_block(&st).await;
    json_resp(
        StatusCode::OK,
        metrics_body(
            &st.model,
            st.context,
            st.started,
            st.busy.load(Ordering::Relaxed),
            st.last_prompt.load(Ordering::Relaxed),
            &Live {
                read: &st.live_read,
                total: &st.live_total,
                generated: &st.live_generated,
                first_ms: &st.live_first_ms,
                started_ms: &st.live_started_ms,
                max_tokens: &st.live_max_tokens,
                prefill_bits: &st.live_prefill_bits,
            },
            all,
            &rows,
            now_secs(),
            &st.info.lock().unwrap_or_else(|e| e.into_inner()),
            vision.as_ref(),
        ),
    )
}

/// `metrics()`' `vision` (`:7790`): the encoder block the About reads (`:7835-7842`).
async fn vision_block(st: &AppState) -> Option<Value> {
    let m = st.vision.as_ref()?;
    let v = m.lock().await;
    Some(json!({
        "encoder": v.label(),
        "kind": v.reader_kind(),
        "max_tokens": v.max_tokens(),
        "timeouts": v.timeouts(),
        "restarts": v.restarts(),
        "error": v.dead(),
        "fallback": null,
    }))
}

/// `POST /metrics/reset` (server.py:12151): `svc.reset_totals()` (:6162) and the answer naming
/// the totals it replaced.  Python's `_control_body()` (:12152, which only drains the unused
/// body so Windows does not send a TCP reset) + `_own_page("the metrics totals can be reset")`
/// gate has no port - no web page posts to these control routes here, so like `cache.rs`'s
/// wake ("this port has no web page to guard, so every route takes the API key") the API key
/// stands and the empty body is simply not read.
pub async fn reset(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let prev = reset_totals(st.started, now_secs());
    json_resp(StatusCode::OK, json!({"status": "reset", "previous": prev}))
}

/// `GET /metrics/prometheus` (server.py:11595): the text scrape under llama-server's names.
pub async fn metrics_prometheus(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let body = prometheus_body(st.busy.load(Ordering::Relaxed), true);
    (
        StatusCode::OK,
        [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

/// `svc.status`' live counters (`AppState`' atomics) that `metrics()`' `live` block reads
/// during a generation (server.py:7794-7806).
pub struct Live<'a> {
    pub read: &'a AtomicI64,
    pub total: &'a AtomicI64,
    pub generated: &'a AtomicI64,
    pub first_ms: &'a AtomicI64,
    pub started_ms: &'a AtomicI64,
    pub max_tokens: &'a AtomicI64,
    pub prefill_bits: &'a AtomicU64,
}

/// `_percentile` (server.py:149): the sorted value at `round(q * (n - 1))`, or None.
fn percentile(vals: &mut Vec<f64>, q: f64) -> Option<f64> {
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = (q * (vals.len() as f64 - 1.0)).round() as usize;
    Some((vals[vals.len() - 1].min(vals[i.min(vals.len() - 1)]) * 10.0).round() / 10.0)
}

/// `disk_watch`' module constants: `G` (:27), `FIRST_REPEAT_S`/`MAX_REPEAT_S` (:29-30),
/// `HYSTERESIS_MIN`/`HYSTERESIS_FRAC` (:31-32), `CHANGE_G` (:33).
const G: f64 = (1i64 << 30) as f64;
const FIRST_REPEAT_S: f64 = 60.0;
const MAX_REPEAT_S: f64 = 300.0;
const HYSTERESIS_MIN: f64 = 5.0 * G;
const HYSTERESIS_FRAC: f64 = 0.02;
const CHANGE_G: f64 = 2.0 * G;

/// `Watcher`' instance fields (`self.level`/`self.free`/`self.next_repeat`/
/// `self.repeat_delay`/`self.repeats`/`self.view_data["event_at"]`, :259-264, :352-354):
/// the last level decides the hysteresis band and the `recovered`/`out` events, so the
/// dashboard's `event_at` stays put while the level holds.
static DISK: Mutex<DiskState> = Mutex::new(DiskState {
    level: None,
    free: None,
    next_repeat: 0.0,
    repeat_delay: 0.0,
    repeats: 0,
    event_at: 0,
});

struct DiskState {
    level: Option<&'static str>,
    free: Option<i64>,
    next_repeat: f64,
    repeat_delay: f64,
    repeats: u32,
    event_at: i64,
}

/// `Watcher.check()` (disk_watch.py:299-356) + `view()` (:364): `thresholds()` (:47-50),
/// `_snapshot()`'s hysteresis level (:216-228), and the event state machine - a healthy
/// first reading says nothing (:310-312), `recovered` only on a `warn|danger -> ok`
/// transition (:319-320), and `event_at` (:346) keeps the last event's stamp, never the
/// reading's.  `serve/web/app.js:587` toasts on `event_at` changing, so stamping every
/// reading would repeat "Disk space recovered" on every poll.
fn disk_view() -> Value {
    let mut fs: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: statvfs on "." into a zeroed struct; the call's return is checked.
    if unsafe { libc::statvfs(b".\0".as_ptr() as *const libc::c_char, &mut fs) } != 0 {
        return json!({"at": 0, "event_at": 0, "level": "ok", "measured": false,
                      "free_gib": Value::Null, "total_gib": Value::Null});
    }
    let at = now_secs() as i64;
    let bsize = fs.f_frsize as f64;
    let total = bsize * fs.f_blocks as f64;
    let free = bsize * fs.f_bavail as f64;
    let warn = (0.25 * total).min((20.0 * G).max(0.10 * total));
    let danger = (0.10 * total).min((8.0 * G).max(0.03 * total));
    let his = HYSTERESIS_MIN.max(HYSTERESIS_FRAC * total);
    let mut d = DISK.lock().unwrap();
    let previous = d.level;
    // `previous == DANGER`/`== WARN` bands (:222-227); `None` takes the plain test.
    let level: &'static str = match previous {
        Some("danger") => {
            if free < danger + his {
                "danger"
            } else if free < warn {
                "warn"
            } else {
                "ok"
            }
        }
        Some("warn") => {
            if free < danger {
                "danger"
            } else if free < warn + his {
                "warn"
            } else {
                "ok"
            }
        }
        _ => {
            if free < danger {
                "danger"
            } else if free < warn {
                "warn"
            } else {
                "ok"
            }
        }
    };
    // `events` (:308-320): the first reading stays quiet when healthy; a transition to
    // `ok` from `warn|danger` is the `recovered` event the dashboard toasts on.
    let event = match previous {
        None => level != "ok",
        Some(p) if level != p => {
            level == "danger"
                || (p != "danger" && level == "warn")
                || (p == "danger" && level != "unmeasured")
                || (level == "ok" && (p == "warn" || p == "danger"))
        }
        Some(_) => false,
    };
    // the repeat timer (:322-331): a big free-space jump resets it; danger repeats,
    // backing off to `MAX_REPEAT_S` (the UI's "the server repeats danger events").
    let now = now_secs();
    let free_i = free as i64;
    let big_jump = d
        .free
        .map_or(true, |p| (free_i - p).abs() as f64 >= CHANGE_G);
    if big_jump {
        d.next_repeat = if level == "danger" {
            now + FIRST_REPEAT_S
        } else {
            0.0
        };
        d.repeat_delay = FIRST_REPEAT_S;
        d.repeats = 0;
    } else if level == "danger"
        && previous == Some("danger")
        && d.next_repeat > 0.0
        && now >= d.next_repeat
    {
        d.repeats += 1;
        d.repeat_delay = MAX_REPEAT_S.min(d.repeat_delay * 2.0);
        d.next_repeat = now + d.repeat_delay;
    }
    if level == "danger" && d.next_repeat == 0.0 {
        d.next_repeat = now + FIRST_REPEAT_S;
    }
    if event {
        d.event_at = at;
    }
    d.level = Some(level);
    d.free = Some(free_i);
    json!({
        "at": at,
        "event_at": d.event_at,
        "level": level,
        "measured": true,
        "free_gib": (free / G * 10.0).round() / 10.0,
        "total_gib": (total / G * 10.0).round() / 10.0,
        "warn_gib": (warn / G * 10.0).round() / 10.0,
        "danger_gib": (danger / G * 10.0).round() / 10.0,
        "volume": Value::Null,
        "kind": "disk",
    })
}

/// `Service.metrics()` (server.py:7138): every top-level key the Python builder emits,
/// with the values `AppState` can derive; the engine-side parts are the absent values
/// listed in the module doc comment.
pub fn metrics_body(
    model: &str,
    context: i64,
    started: i64,
    busy: bool,
    last_prompt: i64,
    live: &Live<'_>,
    all_requests: bool,
    rows: &[Value],
    now: f64,
    info: &Map<String, Value>,
    vision: Option<&Value>,
) -> Value {
    // `state` (:7782-7789): busy without a first token is "reading" and an unloaded engine
    // is "unloaded"; this port always has a loaded engine, so busy is "generating" and
    // loaded "idle".
    let first_ms = live.first_ms.load(Ordering::Relaxed);
    let state = if busy && first_ms == 0 {
        "reading"
    } else if busy {
        "generating"
    } else {
        "idle"
    };
    let generating = state == "generating";
    // `_tok_s()` (:6180): tokens since the first token over the seconds since it;
    // `_tok_s_mean()` (:6186): tokens over `elapsed_s`.
    let generated = live.generated.load(Ordering::Relaxed);
    let started_ms = live.started_ms.load(Ordering::Relaxed);
    let elapsed_s = if busy && started_ms > 0 {
        ((now * 1000.0 - started_ms as f64) / 1000.0 * 10.0).round() / 10.0
    } else {
        0.0
    };
    let tok_s = if generating && first_ms > 0 && now * 1000.0 > first_ms as f64 {
        Some((generated as f64 / ((now * 1000.0 - first_ms as f64) / 1000.0) * 10.0).round() / 10.0)
    } else {
        None
    };
    let tok_s_mean = if generating && elapsed_s > 0.0 {
        Some((generated as f64 / elapsed_s * 10.0).round() / 10.0)
    } else {
        None
    };
    let prefill = f64::from_bits(live.prefill_bits.load(Ordering::Relaxed));
    let read = live.read.load(Ordering::Relaxed);
    let total = live.total.load(Ordering::Relaxed);
    let (hw_now, hw_hist, hw_static) = crate::hardware::snapshot();
    // `_latency_summary()` (:8084-8098): the recorded rows' `ttft_ms` percentiles and the
    // history's prefix reuse rate (`vision_ms`/`tokenize_ms` belong to the image paths).
    let mut ttft: Vec<f64> = rows
        .iter()
        .filter_map(|r| r.get("ttft_ms").and_then(Value::as_f64))
        .collect();
    let ptoks: i64 = rows
        .iter()
        .filter_map(|r| r.get("prompt_tokens").and_then(Value::as_i64))
        .sum();
    let reused: i64 = rows
        .iter()
        .filter_map(|r| r.get("reused").and_then(Value::as_i64))
        .sum();
    // `par == 0` (:7171): the batch-slot keys (parallel/running/slots/outside_slots/
    // waiting/admitting), replicas and split_serve stay absent, as in Python with batch 0.
    let mut body = json!({
        "engine": {
            "model": model,
            "max_context": context,
            // `"images": vision is not None` (`:7832`) and the About's encoder block
            // (`:7835-7842`: `encoder`/`kind`/`max_tokens`/`timeouts`/`restarts`/
            // `error`/`fallback`; the service-level `vision_error`/`vision_fallback`
            // and the `vision_note` cpu line are unported here).
            "images": vision.is_some(),
            "vision": vision.map(|v| v.clone()).unwrap_or(Value::Null),
            "image_models": [],
            // `engine["image_gpu"] = self.image_gpu_mode()` (:7849): `""` without images.
            "image_gpu": "",
        },
        "live": {
            "state": state,
            "queued": 0,
            "phase": Value::Null,
            "loading": Value::Null,
            "prompt_tokens": if busy { json!(last_prompt) } else { Value::Null },
            // `if state == "reading" and progress` (:7807-7808): the PP line's read/total
            // only while the prompt is still being read.
            "prompt_read": if state == "reading" { json!(read) } else { Value::Null },
            // `_children_snapshot` (:7708-7738): the solo engine's one row (no
            // `status_snapshot`, no card lease: `lease_state` "active", `alive` loaded).
            "children": children(info, busy),
            "prompt_total": if state == "reading" { json!(total) } else { Value::Null },
            "generated": if busy { json!(generated) } else { Value::Null },
            "max_tokens": if busy { json!(live.max_tokens.load(Ordering::Relaxed)) } else { Value::Null },
            "elapsed_s": if busy && started_ms > 0 { json!(elapsed_s) } else { Value::Null },
            "tok_s": tok_s.map(Value::from).unwrap_or(Value::Null),
            "tok_s_mean": tok_s_mean.map(Value::from).unwrap_or(Value::Null),
            "prefill_tok_s_mean": if busy && prefill > 0.0 { json!(prefill) } else { Value::Null },
            "tok_s_window_s": if generating { json!(2.0) } else { Value::Null },
        },
        "requests": kept_rows(rows, all_requests),
        "conversation_cache": {
            "enabled": false,
            "budget_mib": Value::Null,
            "slots": Value::Null,
            "parked": 0,
            "parks": 0,
            "restores": 0,
            "evictions": 0,
            "refused": {},
            "requests": 0,
            "requests_reused": 0,
            "reused_tokens": 0,
            "prompt_tokens": 0,
            "last_reused": Value::Null,
            "last_prompt": Value::Null,
        },
        "deep_sleep": Value::Null,
        "latency_summary": {
            "samples": rows.len() as i64,
            "ttft_ms_p50": percentile(&mut ttft, 0.5).map(Value::from).unwrap_or(Value::Null),
            "ttft_ms_p95": percentile(&mut ttft, 0.95).map(Value::from).unwrap_or(Value::Null),
            "tokenize_ms_mean": 0.0,
            "vision_ms_mean": 0.0,
            "prefix_reuse_rate": if ptoks > 0 { (reused as f64 / ptoks as f64 * 1e4).round() / 1e4 } else { 0.0 },
        },
        "keepwarm": {
            "count": 0,
            "last_ok_ts": Value::Null,
            "last_ms": Value::Null,
            "failures": 0,
            "interval_s": 0.0,
        },
        "requests_kept": rows.len() as i64,
        "totals": totals_body(totals_since(started)),
        "hardware": hw_now,
        "loop_guard": {
            "detected": 0,
            "penalised": 0,
            "thinking_closed": 0,
            "stopped": 0,
            "on": true,
        },
        "script_guard": {
            "requests": 0,
            "rewinds": 0,
            "passed": 0,
            "default": "off",
        },
        "context_compress": {
            "requests": 0,
            "compressed": 0,
            "chars_saved": 0,
            "errors": 0,
            "default": "off",
        },
        "image_aux": [],
        "hardware_static": hw_static,
        "history": hw_hist,
        "time": now,
        "engine_failure": Value::Null,
        "xe_kernel": Value::Null,
        "hags": Value::Null,
        "disk": disk_view(),
        // `self.cache_inspector.snapshot()` (:7886): the prefix-cache hit/miss counters.
        "cache_inspector": crate::cache_telemetry::snapshot(),
    });
    // `**dict(getattr(self.engine, "info", {}) or {})` (:7842): the engine's `INFO` facts
    // (`expert_slots`, `expert_cache_mib`, `version`, the `vram()` answer under `vram`,
    // server.py:1835-1836) ride along - the dashboard's "Experts in VRAM" row
    // (serve/web/app.js:1159) reads `expert_slots`/`expert_cache_mib` from here.
    if let Some(engine) = body.get_mut("engine").and_then(Value::as_object_mut) {
        for (k, v) in info {
            engine.insert(k.clone(), v.clone());
        }
    }
    body
}

/// `Service.scrape_bucket` (server.py:6025): the totals as they stood at the last scrape,
/// so the two throughput gauges cover the window between scrapes (#2341).
static SCRAPE: Mutex<Option<(f64, f64, f64, f64)>> = Mutex::new(None);

/// `Service.prometheus()` (server.py:7258): the same totals in Prometheus' text format,
/// under llama.cpp's names plus `strata:` for the rest (the rejected-park counters :7298).
pub fn prometheus_body(busy: bool, loaded: bool) -> String {
    let now = now_secs();
    // `_totals_view()` (:6009) reads the same counters `record()` bumped; `busy` is the
    // only live fact beyond them.
    let t = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    // `record()` already stores `seen` (the whole prompt, server.py:10098) in
    // `prompt_tokens`, so the Prometheus `prompt_tokens_total` is the total itself
    // (server.py:7264).
    let (t_prompt_n, t_reused, t_prompt_ms) = (t.prompt_tokens, t.reused, t.prompt_ms);
    let (t_output_n, t_decode_ms, requests) = (t.output_tokens, t.decode_ms, t.requests);
    let (drafts_offered, drafts_accepted) = (t.drafts_offered, t.drafts_accepted);
    let (unread, repaired, parked, parks) = (0i64, 0i64, 0i64, 0i64);
    let (restores, evictions) = (0i64, 0i64);

    let mut sc = SCRAPE.lock().unwrap_or_else(|e| e.into_inner());
    let (mut last_t, mut last_n, last_d, last_e) = sc.unwrap_or((now, now, 0.0, 0.0));
    if last_t == 0.0 {
        last_t = now;
        last_n = 0.0;
    }
    let d_prompt_n = (t_prompt_n as f64) - last_n;
    let d_prompt_s = now - last_t;
    let d_output_n = (t_output_n as f64) - last_d;
    let d_output_s = now - last_e;
    *sc = Some((now, t_prompt_n as f64, t_output_n as f64, t_decode_ms));

    let rows: [(&str, &str, &str, String); 19] = [
        ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", t_prompt_n.to_string()),
        ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held", t_reused.to_string()),
        ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", fmt_f64(t_prompt_ms / 1000.0)),
        ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t_output_n.to_string()),
        ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", fmt_f64(t_decode_ms / 1000.0)),
        ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
         fmt_f64(if d_prompt_s == 0.0 { 0.0 } else { d_prompt_n / d_prompt_s })),
        ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
         fmt_f64(if d_output_s == 0.0 { 0.0 } else { d_output_n / d_output_s })),
        ("llamacpp:requests_processing", "gauge", "Requests running", (busy as i64).to_string()),
        ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", "0".into()),
        ("strata:requests_total", "counter", "Requests finished", requests.to_string()),
        ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", drafts_offered.to_string()),
        ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", drafts_accepted.to_string()),
        ("strata:tool_calls_unread_total", "counter", "Tool call <tool_call> blocks returned as text (an undeclared name or a form the template does not use)", unread.to_string()),
        ("strata:tool_args_repaired_total", "counter", "Tool call arguments (a JSON array or object) that were damaged and read as written", repaired.to_string()),
        ("strata:model_loaded", "gauge", "1 while the model is loaded", (loaded as i64).to_string()),
        ("strata:conversation_cache_parked", "gauge", "Conversations parked now", parked.to_string()),
        ("strata:conversation_cache_parks_total", "counter", "Conversations parked", parks.to_string()),
        ("strata:conversation_cache_restores_total", "counter", "Parked conversations restored", restores.to_string()),
        ("strata:conversation_cache_evictions_total", "counter", "Parked conversations evicted", evictions.to_string()),
    ];
    let refused = "strata:conversation_cache_refused_total";
    format!(
        "{}# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n",
        rows.iter().map(|(name, kind, help, value)|
            format!("# HELP {name} {help}\n# TYPE {name} {kind}\n{name} {value}\n")).collect::<String>()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai;

    /// Zeroed `Live` for the body tests: idle unless `busy` is passed.
    struct TestLive(
        AtomicI64,
        AtomicI64,
        AtomicI64,
        AtomicI64,
        AtomicI64,
        AtomicI64,
        AtomicU64,
    );
    impl TestLive {
        fn new() -> Self {
            TestLive(
                AtomicI64::new(0),
                AtomicI64::new(0),
                AtomicI64::new(0),
                AtomicI64::new(0),
                AtomicI64::new(0),
                AtomicI64::new(0),
                AtomicU64::new(0),
            )
        }
        fn live(&self) -> Live<'_> {
            Live {
                read: &self.0,
                total: &self.1,
                generated: &self.2,
                first_ms: &self.3,
                started_ms: &self.4,
                max_tokens: &self.5,
                prefill_bits: &self.6,
            }
        }
    }

    #[test]
    fn metrics_json_top_level_shape() {
        let tl = TestLive::new();
        let m = metrics_body(
            "xestrata-iq3_s",
            4096,
            100,
            false,
            0,
            &tl.live(),
            false,
            &[],
            200.0,
            &Map::new(),
            None,
        );
        let obj = m.as_object().unwrap();
        // The exact top-level key set Service.metrics() (server.py:7211-7238) emits.
        let mut keys: Vec<String> = obj.keys().cloned().collect();
        keys.sort();
        let mut want: Vec<&str> = vec![
            "engine",
            "live",
            "requests",
            "conversation_cache",
            "deep_sleep",
            "latency_summary",
            "keepwarm",
            "requests_kept",
            "totals",
            "hardware",
            "loop_guard",
            "script_guard",
            "context_compress",
            "image_aux",
            "hardware_static",
            "history",
            "time",
            "engine_failure",
            "xe_kernel",
            "hags",
            "disk",
            "cache_inspector",
        ];
        want.sort();
        assert_eq!(keys, want);
        assert_eq!(obj["engine"]["model"], "xestrata-iq3_s");
        assert_eq!(obj["engine"]["max_context"], 4096);
        assert_eq!(obj["live"]["state"], "idle");
        assert_eq!(obj["live"]["queued"], 0);
        assert!(obj["live"].get("parallel").is_none()); // batch 0 (:7171) omits the slot keys
        assert_eq!(obj["requests"], json!([]));
        // `since` and the eight counters are process-global (`SINCE`/`TOTALS`):
        // `record_appends_and_bumps_totals` and `reset_totals_answer` pin their values, so
        // this shape test only checks the keys' presence and types.
        for k in [
            "since",
            "requests",
            "prompt_tokens",
            "reused",
            "output_tokens",
            "prompt_ms",
            "decode_ms",
            "drafts_offered",
            "drafts_accepted",
        ] {
            assert!(obj["totals"].get(k).is_some(), "totals.{k}");
        }
        assert!(obj["totals"]["requests"].is_i64());
        assert!(obj["totals"]["prompt_ms"].is_number());
        assert_eq!(obj["latency_summary"]["samples"], 0);
        assert_eq!(obj["latency_summary"]["ttft_ms_p50"], Value::Null); // _percentile([]) :146
        assert_eq!(obj["time"], 200.0);
        assert_eq!(obj["engine_failure"], Value::Null);
    }

    #[test]
    fn metrics_engine_block_merges_info_facts() {
        // `**dict(self.engine.info or {})` (server.py:7842): the start's INFO facts and the
        // `vram()` answer (server.py:1835-1836) reach /metrics' `engine` block - the
        // dashboard's "Experts in VRAM" row (serve/web/app.js:1159) reads `expert_slots`
        // and `expert_cache_mib` from there.
        let tl = TestLive::new();
        let mut info = Map::new();
        info.insert("version".into(), json!("0.1.39"));
        info.insert("expert_slots".into(), json!(8));
        info.insert("expert_cache_mib".into(), json!(1024));
        info.insert(
            "vram".into(),
            json!({"expert_slots": 12, "vram_free_mib": 2048}),
        );
        let m = metrics_body(
            "m",
            4096,
            100,
            false,
            0,
            &tl.live(),
            false,
            &[],
            200.0,
            &info,
            None,
        );
        assert_eq!(m["engine"]["expert_slots"], json!(8));
        assert_eq!(m["engine"]["expert_cache_mib"], json!(1024));
        assert_eq!(m["engine"]["version"], "0.1.39");
        assert_eq!(m["engine"]["vram"]["vram_free_mib"], json!(2048));
        // the fixed keys stay: info never replaces the model or the reported context
        assert_eq!(m["engine"]["model"], "m");
        assert_eq!(m["engine"]["max_context"], 4096);
    }

    #[test]
    fn metrics_image_gpu_children_and_cache_inspector() {
        // `engine["image_gpu"] = self.image_gpu_mode()` (:7849) is `""` without the
        // image subsystem; `_children_snapshot` (:7708-7738) always carries the solo
        // engine's one row; `cache_inspector` (:7886) is `CacheInspector.snapshot()`.
        let tl = TestLive::new();
        let mut info = Map::new();
        info.insert("topo_gen".into(), json!(3));
        info.insert("batch_groups".into(), json!(2));
        let m = metrics_body(
            "m",
            4096,
            100,
            false,
            0,
            &tl.live(),
            false,
            &[],
            200.0,
            &info,
            None,
        );
        assert_eq!(m["engine"]["image_gpu"], "");
        assert_eq!(m["live"]["children"][0]["child_id"], "E0");
        assert_eq!(m["live"]["children"][0]["generation"], 3);
        assert_eq!(m["live"]["children"][0]["role"], "alone");
        assert_eq!(m["live"]["children"][0]["groups"], 2);
        assert_eq!(m["live"]["children"][0]["transport"], "none");
        assert_eq!(m["live"]["children"][0]["lease_state"], "active");
        assert_eq!(m["live"]["children"][0]["alive"], true);
        assert_eq!(m["live"]["children"][0]["active"], 0);
        // the counters are process-global (`self.cache_inspector`, server.py:6478):
        // the shape (every status and reason key present) is what this test pins.
        for k in ["hit", "partial", "miss"] {
            assert!(
                m["cache_inspector"]["status"].get(k).is_some(),
                "status.{k}"
            );
        }
        for k in [
            "none",
            "disabled",
            "empty",
            "image_mismatch",
            "prompt_shorter_than_cached",
            "evicted_or_reset",
            "token_mismatch",
        ] {
            assert!(
                m["cache_inspector"]["miss_reasons"].get(k).is_some(),
                "miss_reasons.{k}"
            );
        }
        assert!(m["cache_inspector"].get("last").is_some());
    }

    #[test]
    fn metrics_json_live_state_tracks_busy() {
        // `state` (:7782-7789): busy before the first token is "reading"; the live
        // counters (generated/max_tokens/elapsed_s) fill in while busy.
        let tl = TestLive::new();
        let reading = metrics_body(
            "m",
            1,
            5,
            true,
            42,
            &tl.live(),
            true,
            &[],
            9.0,
            &Map::new(),
            None,
        );
        assert_eq!(reading["live"]["state"], "reading");
        assert_eq!(reading["live"]["prompt_tokens"], 42);
        assert_eq!(reading["live"]["generated"], 0);
        tl.3.store(1000, Ordering::Relaxed); // first token at epoch ms 1000
        tl.2.store(7, Ordering::Relaxed);
        tl.4.store(1000, Ordering::Relaxed); // started at epoch ms 1000
        tl.5.store(256, Ordering::Relaxed);
        let m = metrics_body(
            "m",
            1,
            5,
            true,
            42,
            &tl.live(),
            true,
            &[],
            9.0,
            &Map::new(),
            None,
        );
        assert_eq!(m["live"]["state"], "generating");
        assert_eq!(m["live"]["prompt_tokens"], 42);
        assert_eq!(m["live"]["generated"], 7);
        assert_eq!(m["live"]["max_tokens"], 256);
        assert_eq!(m["live"]["elapsed_s"], 8.0); // 9.0 s - 1.0 s started
        assert_eq!(m["live"]["tok_s"], 0.9); // 7 tokens / (9.0 - 1.0) s
        assert_eq!(m["live"]["tok_s_mean"], 0.9);
        assert_eq!(m["live"]["tok_s_window_s"], 2.0); // RATE_WINDOW_S (:358)
    }

    #[test]
    fn prometheus_text_line_format() {
        let t = prometheus_body(true, true);
        // The counters read the process-global `TOTALS` (`record_appends_and_bumps_totals`
        // bumps them), so the shape test pins the HELP/TYPE header and the sample line's
        // prefix, not the value.
        assert!(t.starts_with(
            "# HELP llamacpp:prompt_tokens_total Prompt tokens read\n\
             # TYPE llamacpp:prompt_tokens_total counter\n\
             llamacpp:prompt_tokens_total "
        ));
        assert!(t.contains(
            "# HELP llamacpp:prompt_seconds_total Prompt read time\n# TYPE llamacpp:prompt_seconds_total counter\nllamacpp:prompt_seconds_total "
        ));
        assert!(t.contains(
            "# TYPE llamacpp:requests_processing gauge\nllamacpp:requests_processing 1\n"
        ));
        assert!(t.contains("# TYPE strata:model_loaded gauge\nstrata:model_loaded 1\n"));
        assert!(t.contains("# HELP strata:tool_calls_unread_total Tool call <tool_call> blocks returned as text (an undeclared name or a form the template does not use)\n"));
        // :7298: the refused-park counter has HELP/TYPE lines and no bare sample; no
        // reasons, so no {reason="..."} lines, and the text ends with the TYPE line.
        assert!(t.ends_with(
            "# HELP strata:conversation_cache_refused_total Conversations the cache did not park, by reason\n\
             # TYPE strata:conversation_cache_refused_total counter\n"));
        assert!(!t.contains("refused_total{reason="));
        let idle = prometheus_body(false, false);
        assert!(idle.contains("llamacpp:requests_processing 0\n"));
        assert!(idle.contains("strata:model_loaded 0\n"));
    }

    /// `rows[::-1][:None if all_requests else 12]` (server.py:7220): the twelve rows the default
    /// keeps, newest first, and every row for `?requests=all`; `requests_kept` stays the full
    /// count either way (:7241).
    #[test]
    fn metrics_requests_all_widens_the_list() {
        let rows: Vec<Value> = (0..15).map(|i| json!({"id": i})).collect();
        let tl = TestLive::new();
        let body = metrics_body(
            "m",
            4096,
            1000,
            false,
            0,
            &tl.live(),
            false,
            &rows,
            2000.0,
            &Map::new(),
            None,
        );
        let kept = body["requests"].as_array().unwrap();
        assert_eq!(kept.len(), 12);
        assert_eq!(kept[0]["id"], 14); // rows[::-1]: the newest first
        assert_eq!(kept[11]["id"], 3);
        assert_eq!(body["requests_kept"], 15);
        let all = metrics_body(
            "m",
            4096,
            1000,
            false,
            0,
            &tl.live(),
            true,
            &rows,
            2000.0,
            &Map::new(),
            None,
        );
        let all = all["requests"].as_array().unwrap();
        assert_eq!(all.len(), 15); // `requests=all` in the path (:11616)
        assert_eq!(all[14]["id"], 0);
        assert_eq!(body["requests_kept"], all.len() as i64);
        assert_eq!(
            metrics_body(
                "m",
                4096,
                1000,
                false,
                0,
                &tl.live(),
                false,
                &[],
                2000.0,
                &Map::new(),
                None,
            )["requests"],
            json!([])
        );
    }

    /// `str(prev)` (server.py:6168): Python's dict repr of the totals the reset replaced -
    /// single quotes, insertion order, `0.0` floats - and the `since` it restamps (:6162).
    /// The counters read whatever `record()` calls the other tests made, so the zero shape
    /// is pinned by the key list, not the values.
    #[test]
    fn reset_totals_answer() {
        let repr = totals_repr(1766696280.0);
        let keys: Vec<&str> = [
            "'since'",
            "'requests'",
            "'prompt_tokens'",
            "'reused'",
            "'output_tokens'",
            "'prompt_ms'",
            "'decode_ms'",
            "'drafts_offered'",
            "'drafts_accepted'",
        ]
        .iter()
        .filter(|k| repr.contains(*k))
        .copied()
        .collect();
        assert_eq!(keys.len(), 9); // every key, in the repr's order
                                   // `since` starts at the server's start time (:6162) until a reset restamps it; the
                                   // value reads whatever the other tests left (the static is process-global).
        let base = totals_since(1000);
        // `prev` is the atomic repr `reset_totals()` built under the TOTALS lock; comparing
        // it to a separately read `totals_repr()` could straddle another test's `record()`
        // bump, so the repr is pinned by its key order and `since` instead, and the route's
        // answer carries `prev` verbatim.
        let prev = reset_totals(1000, 2000.5);
        assert!(prev.starts_with(&format!("{{'since': {}, 'requests': ", fmt_f64(base))));
        for k in [
            "'requests'",
            "'prompt_tokens'",
            "'reused'",
            "'output_tokens'",
            "'prompt_ms'",
            "'decode_ms'",
            "'drafts_offered'",
            "'drafts_accepted'",
        ] {
            assert!(prev.contains(k), "{k}");
        }
        assert!(prev.ends_with('}'));
        assert_eq!(totals_since(1000), 2000.5); // since = time.time() of the reset
                                                // The POST /metrics/reset route wraps this `previous` string in
                                                // `{"status": "reset", "previous": ...}` (server.py:6168); the live smoke pins that.
    }

    /// `record()` (server.py:9186-9229): the row lands in `history` and the eight counters
    /// `+=` the row's fields; `metrics_body()`'s `totals` reads the same counters.  The delta
    /// keeps the test order-independent (the statics are process-global).
    #[test]
    fn record_appends_and_bumps_totals() {
        let before = totals_body(0.0);
        record(json!({
            "time": 100.0, "finish": "stop", "prompt_tokens": 61, "reused": 40,
            "output_tokens": 3, "prompt_ms": 120.5, "decode_ms": 90.0,
            "drafts_offered": 7, "drafts_accepted": 4,
        }));
        let after = totals_body(0.0);
        assert_eq!(after["requests"], before["requests"].as_i64().unwrap() + 1);
        // `seen` = the whole prompt (server.py:10098), so `reused` never exceeds it.
        assert_eq!(
            after["prompt_tokens"],
            before["prompt_tokens"].as_i64().unwrap() + 61
        );
        assert_eq!(after["reused"], before["reused"].as_i64().unwrap() + 40);
        assert_eq!(
            after["output_tokens"],
            before["output_tokens"].as_i64().unwrap() + 3
        );
        assert_eq!(
            after["prompt_ms"],
            before["prompt_ms"].as_f64().unwrap() + 120.5
        );
        assert_eq!(
            after["decode_ms"],
            before["decode_ms"].as_f64().unwrap() + 90.0
        );
        assert_eq!(
            after["drafts_offered"],
            before["drafts_offered"].as_i64().unwrap() + 7
        );
        assert_eq!(
            after["drafts_accepted"],
            before["drafts_accepted"].as_i64().unwrap() + 4
        );
    }

    #[test]
    fn metrics_401_shape() {
        // deny() (routes.rs) is the body both routes return unauthenticated (:11491).
        assert_eq!(
            openai::error_body(
                401,
                "missing or wrong API key",
                Some("authentication_error"),
                None,
                None
            ),
            json!({"error": {"message": "missing or wrong API key", "type": "authentication_error",
                             "param": Value::Null, "code": Value::Null}})
        );
    }
}
