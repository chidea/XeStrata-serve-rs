// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The cache/admin routes of `serve/server.py`: `POST`/`GET /v1/xestrata/cache/evict`
//! (`cache_evict` :1806 with the 600 s timeout of 2444b98e4, `evict_status` :1837 with its
//! `EVICT_STATUS` fields), `POST /v1/vram` (#533, :12357), `POST /sleep` and `/wake` (#9,
//! :12287/:12306), `POST /load` and `/unload` (#208/#1997, :12252/:12240) and
//! `GET`/`POST /v1/xestrata/conversation-cache/exchange` (:11638/:12394).
//!
//! The engine commands go through `engine.rs` (`vram`/`evict`/`evict_status`/`sleep`/`wake`) under
//! the shared engine `Mutex`; each route reads the engine's answer line and parses its `k=v`
//! fields exactly as `StrataEngine` does (server.py:1768/:1806/:1837/:1914/:1945).
//!
//! Not ported here, and why:
//! - `_own_page`/`_control_body` (server.py:13496/:13461): this port has no web page to guard, so
//!   every route takes the API key like the other `/v1/` routes (`authorized`/`deny`).
//! - `Service.vram`'s FIFO (`server.py:6699`) and `deep_sleep.py`'s state machine: the engine
//!   `Mutex` serializes control commands instead of refusing with `ModelBusy` (409), and this port
//!   sends the engine's own native `SLEEP`/`WAKE` command (`_supports_native_sleep`), so there is
//!   no `asleep`/`already`/`not loaded` state to report and no unload fallback.
//! - `conversation_cache.py`'s exchange directory: `main.rs` has no `--conversation-cache-exchange`
//!   flag, so `svc.conversation_cache_exchange` is always `None` and both exchange routes answer
//!   Python's disabled 501 verbatim.
//! - `GpuBusy`'s `Retry-After` on `/load` and `/wake` (server.py:12257/:12310): the port never
//!   unloads, so the GPU is never busy against a start.
//! - The oracle's triggers for `arena_drop` (:1780), `helper` (:1925) and `session_file`
//!   (:3625): the engine-side calls and their answer-line parses are ported below, but nothing
//!   calls them yet — this port has no `KeptArena` image unload (`images.rs:11-13`, `/unload`
//!   answers 501), no `card_lease.py` helper card (`hardware.rs:5-7`, one Intel card), and no
//!   `--slot-save-path` flag or `POST /slots/{slot}` route (`routes.rs` registers `GET /slots`
//!   only), so each flow's call site is reported rather than invented.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::jsonbody::JiterJson;
use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::http::StatusCode;
use axum::response::Response;
use serde_json::{json, Map, Value};

use crate::engine::Engine;
use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};

/// `StrataEngine.vram`'s `timeout=120.0` (server.py:1768).
const VRAM_TIMEOUT: Duration = Duration::from_secs(120);
/// `StrataEngine.cache_evict`'s `timeout=600.0` (server.py:1806, 2444b98e4).
const EVICT_TIMEOUT: Duration = Duration::from_secs(600);
/// `StrataEngine.evict_status`'s `timeout=10.0` (server.py:1837).
const EVICT_STATUS_TIMEOUT: Duration = Duration::from_secs(10);
/// `StrataEngine.sleep`/`wake`'s `timeout=120.0` (server.py:1914/:1945).
const SLEEP_TIMEOUT: Duration = Duration::from_secs(120);
/// `StrataEngine.arena_drop`'s `timeout=60.0` (server.py:1780).
const ARENA_TIMEOUT: Duration = Duration::from_secs(60);
/// `StrataEngine.helper`'s `timeout=120.0` (server.py:1926).
const HELPER_TIMEOUT: Duration = Duration::from_secs(120);
/// `SESSION_WAIT_MAX_S` (server.py:364): the largest `SWAIT <phase> <s>` allowance the engine may
/// announce for one blocking step of a `SAVE`/`RESTORE`.
const SESSION_WAIT_MAX_S: i64 = 3600;

/// `Service.UNLOAD_WAIT_S` (server.py:6785): what `?wait=1` means.
pub const UNLOAD_WAIT_S: f64 = 300.0;

/// An engine control command's failure: `EngineDied` (the process is gone or did not answer) or
/// `ValueError` (the engine refused with `ERR <reason>`).
pub enum CtrlError {
    Died(String),
    Refused(String),
}

impl CtrlError {
    /// The route's reply for the failure: `EngineDied` takes the caller's status with
    /// `server_error`, `ValueError` the route's own status and `type` (each route picks them;
    /// the messages are the engine's own words).
    pub fn body(&self, died: u16, refused: u16, kind: &str) -> Value {
        match self {
            CtrlError::Died(m) => openai::error_body(died, m, Some("server_error"), None, None),
            CtrlError::Refused(m) => openai::error_body(refused, m, Some(kind), None, None),
        }
    }
}

fn died(msg: &str) -> CtrlError {
    CtrlError::Died(msg.to_string())
}

/// `is_digits` (engine.rs): `v.lstrip("-").isdigit()` for the `k=v` answers, ASCII digits only.
fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

fn is_signed_digits(s: &str) -> bool {
    is_digits(s.trim_start_matches('-'))
}

/// One `k=v` token of an answer line: `int(v)` when `v.lstrip("-").isdigit()`, else the string
/// (`StrataEngine._parse` of server.py:1793/:1929).
fn kv_value(token: &str) -> (String, Value) {
    let (k, v) = match token.split_once('=') {
        Some((k, v)) => (k, v),
        None => (token, ""),
    };
    let value = if is_signed_digits(v) {
        json!(v.parse::<i64>().unwrap_or(0))
    } else {
        json!(v)
    };
    (k.to_string(), value)
}

/// The `k=v...` fields of an answer line after its tag (`line.split()[1:]`), as a JSON object.
/// `allow_empty_key` mirrors `vram()` (server.py:1792, no `if k:`) versus `sleep()`/`wake()`
/// (server.py:1931/:1962, `if k:`).
fn parse_kv(parts: &[String], allow_empty_key: bool) -> Map<String, Value> {
    let mut out = Map::new();
    for token in parts {
        let (k, v) = kv_value(token);
        if !allow_empty_key && k.is_empty() {
            continue;
        }
        out.insert(k, v);
    }
    out
}

/// The answer line for `tag`, skipping the lines in between and honouring the command's deadline
/// (`StrataEngine`'s `while True` loop: `max(0.1, deadline - now)` per read, `queue.Empty` and a
/// passed deadline both raise `EngineDied("the engine did not answer the X command")`, EOF raises
/// `EngineDied("the engine ended")`, `ERR` raises `ValueError(line[4:].strip() or default)`).
async fn read_answer(
    engine: &mut Engine,
    tag: &str,
    cmd: &str,
    timeout: Duration,
) -> Result<Vec<String>, CtrlError> {
    let deadline = tokio::time::Instant::now() + timeout;
    let no_answer = || died(&format!("the engine did not answer the {cmd} command"));
    loop {
        let left = deadline.saturating_duration_since(tokio::time::Instant::now());
        let slice = left.max(Duration::from_millis(100)); // Python's max(0.1, deadline - now)
        let line = match tokio::time::timeout(slice, engine.next_line()).await {
            Err(_) => return Err(no_answer()),
            Ok(None) => return Err(died("the engine ended")),
            Ok(Some(line)) => line,
        };
        let line = line.trim();
        if line.starts_with("ERR") {
            return Err(CtrlError::Refused(err_reason(&line, cmd)));
        }
        if line.starts_with(tag) {
            return Ok(line
                .split_whitespace()
                .skip(1)
                .map(str::to_string)
                .collect());
        }
        if tokio::time::Instant::now() > deadline {
            return Err(no_answer());
        }
    }
}

/// The `ValueError` reason of an `ERR [reason]` line: `line[4:].strip() or "the engine refused
/// the X command"` (`StrataEngine`'s per-command defaults, server.py:1787/:1824/:1857).
fn err_reason(line: &str, cmd: &str) -> String {
    let reason = line.get(4..).unwrap_or("").trim();
    if reason.is_empty() {
        format!("the engine refused the {cmd} command")
    } else {
        reason.to_string()
    }
}

/// The `ARENA k=v ...` answer fields (`arena_drop` server.py:1795):
/// `{k: int(v) for k, _, v in (kv.partition("=") for kv in line.split()[1:]) if v.isdigit()}` —
/// a field lands only when its value is a plain digit run (`isdigit()`, no sign), so
/// `ARENA dropped_mib=12 ranges=3` gives `{"dropped_mib": 12, "ranges": 3}` and a non-digit
/// value (`ranges=a,b`) or a signed one (`dropped_mib=-3`) is dropped entirely.
fn parse_arena_fields(parts: &[String]) -> Map<String, Value> {
    let mut out = Map::new();
    for token in parts {
        let (k, v) = match token.split_once('=') {
            Some((k, v)) => (k, v),
            None => (token.as_str(), ""),
        };
        if is_digits(v) {
            out.insert(k.to_string(), json!(v.parse::<i64>().unwrap_or(0)));
        }
    }
    out
}

/// `arena_drop()` (server.py:1780-1810): `ARENA DROP <mib> <path>` before an image job's unload
/// while the caller holds the service's FIFO -> `{"dropped_mib": int, "ranges": [...]}` (the
/// engine answers `ARENA dropped_mib=N ranges=N`, `expert_source.cpp:6921`). `ERR <reason>` is
/// the oracle's `ValueError` (`CtrlError::Refused`), no answer within 60 s or EOF its
/// `EngineDied` (`CtrlError::Died`), and a path holding `\r`/`\n`/`\0` the upfront
/// `ValueError("invalid arena drop path")` (:1783).
///
/// No port call site yet: the oracle calls it from `KeptArena` (server.py:16498-16522,
/// `self.pending` = the ranges file) before an image job unloads the engine; this port has no
/// image engine (`images.rs:11-13`) and never unloads (`/unload` answers 501 at :745 below).
pub async fn arena_drop(engine: &mut Engine, mib: i64, path: &str) -> Result<Value, CtrlError> {
    if path.contains(['\r', '\n', '\0']) {
        return Err(CtrlError::Refused(String::from("invalid arena drop path")));
    }
    if let Err(e) = engine.arena_drop(mib, path).await {
        return Err(died(&format!("the engine ended ({e})")));
    }
    let parts = read_answer(engine, "ARENA ", "ARENA", ARENA_TIMEOUT).await?;
    Ok(Value::Object(parse_arena_fields(&parts)))
}

/// `helper()` (server.py:1925-1952): `HELPER on|off` between requests while the caller holds the
/// service's FIFO -> the helper-card figures. The engine answers
/// `HELPER <off|on> topo_gen=G req_seq=Q status=S experts=N vram_free_mib=M held_mib=H ms=T`
/// (`info_line.hpp:113`) and `line.split()[2:]` skips the tag and the direction echo, each
/// `k=v` taking `int(v)` when `v.lstrip("-").isdigit()`, else the string — so
/// `HELPER on experts=3 vram_free_mib=100 ms=5` gives
/// `{"experts": 3, "vram_free_mib": 100, "ms": 5}`.
///
/// No port call site yet: the oracle drives it from `card_lease.py`'s helper-card state machine
/// (`borrow_helper` :1143 sends `HELPER off`, `return_helper` :1347 / `reopen_helper` :1383 send
/// `HELPER on`, `helper_card_for` server.py:5903 picking the card); this port has no card_lease
/// layer and serves one Intel card (`hardware.rs:5-7`).
pub async fn helper(engine: &mut Engine, on: bool) -> Result<Value, CtrlError> {
    if let Err(e) = engine.helper(on).await {
        return Err(died(&format!("the engine ended ({e})")));
    }
    let parts = read_answer(engine, "HELPER ", "HELPER", HELPER_TIMEOUT).await?;
    // `line.split()[2:]`: parts[0] is the direction echo, the `k=v` fields follow (:1947)
    Ok(Value::Object(parse_kv(
        parts.get(1..).unwrap_or_default(),
        true,
    )))
}

/// `SessionRefused` (server.py:700-716): the engine refused or failed a `SAVE`/`RESTORE` and is
/// still in step (`SERR <kind> <published> <reason>`, `generate.cpp:15464`); `kind` is the
/// engine's category and `status()` its HTTP status.
pub struct SessionRefused {
    pub kind: String,
    pub message: String,
    pub published: bool,
}

impl SessionRefused {
    /// `SessionRefused.STATUS` (server.py:703-705): `invalid` 400, `storage` 507, `memory` 503,
    /// `io` 500 (an unknown kind falls back to `io` in `parse_session_line`).
    pub fn status(&self) -> u16 {
        match self.kind.as_str() {
            "invalid" => 400,
            "storage" => 507,
            "memory" => 503,
            _ => 500,
        }
    }
}

/// `session_file()`'s failure (server.py:3625-3731): the request itself (`ValueError` -> a 400),
/// the engine refusing while still in step (`SessionRefused`), or the engine ending / answering
/// out of step (`EngineDied` -> the next request starts it again).
pub enum SessionError {
    Invalid(String),
    Refused(SessionRefused),
    Died(String),
}

/// One line of the `SAVE`/`RESTORE` exchange as `session_file`'s loop classifies it
/// (server.py:3682-3731). `OutOfStep` is the oracle's `out_of_step(line)`: the engine is ended
/// and the next request starts it again.
enum SessionLine {
    Progress {
        done: i64,
    },
    Wait,
    Fatal(String),
    Refused {
        kind: String,
        reason: String,
        published: bool,
    },
    Answer {
        tokens: i64,
        bytes: i64,
        ms: f64,
    },
    Log,
    OutOfStep,
}

/// `count(s)` (server.py:3660-3663): `s.isdigit()` only — no sign, no blank, no fraction.
fn session_count(s: &str) -> Option<i64> {
    if is_digits(s) {
        Some(s.parse::<i64>().unwrap_or(0))
    } else {
        None
    }
}

/// Classify one `SAVE`/`RESTORE` progress line (`session_file`'s loop, server.py:3682-3731):
/// `SESSION done total` (never going back, `done <= total`), `SWAIT <alpha-phase> <1..=3600>`,
/// `FATAL <msg>`, `SERR <invalid|storage|memory|io> <0|1> <reason>` (split on single spaces, at
/// most 4 parts), the `SAVED`/`RESTORED` answer (`<tokens> <bytes> <ms>` with a finite `ms >= 0`),
/// and the `INFO`/`WARN` heartbeats; anything else is out of step.
fn parse_session_line(line: &str, want: &str, last_done: i64) -> SessionLine {
    let f: Vec<&str> = line.split_whitespace().collect(); // Python's `line.split()`
    let head = f.first().copied().unwrap_or("");
    match head {
        "SESSION" => {
            if f.len() != 3 {
                return SessionLine::OutOfStep;
            }
            let (Some(done), Some(total)) = (session_count(f[1]), session_count(f[2])) else {
                return SessionLine::OutOfStep;
            };
            if done > total || done < last_done {
                return SessionLine::OutOfStep;
            }
            SessionLine::Progress { done }
        }
        "SWAIT" => {
            // `f[1].isalpha() and f[1].isascii()`, `0 < count(f[2]) <= SESSION_WAIT_MAX_S`
            if f.len() != 3 || f[1].is_empty() || !f[1].bytes().all(|b| b.is_ascii_alphabetic()) {
                return SessionLine::OutOfStep;
            }
            match session_count(f[2]) {
                Some(s) if (1..=SESSION_WAIT_MAX_S).contains(&s) => SessionLine::Wait,
                _ => SessionLine::OutOfStep,
            }
        }
        "FATAL" => SessionLine::Fatal(line.get(6..).unwrap_or("").trim().to_string()),
        "SERR" => {
            // `line.rstrip("\r\n").split(" ", 3)`: single spaces, at most 4 parts (:3712-15)
            let parts: Vec<&str> = line.splitn(4, ' ').collect();
            if parts.len() != 4 {
                return SessionLine::OutOfStep;
            }
            let kind = match parts[1] {
                "invalid" | "storage" | "memory" | "io" => parts[1].to_string(),
                _ => return SessionLine::OutOfStep,
            };
            let published = match parts[2] {
                "0" => false,
                "1" => true,
                _ => return SessionLine::OutOfStep,
            };
            SessionLine::Refused {
                kind,
                reason: parts[3].trim().to_string(),
                published,
            }
        }
        "INFO" | "WARN" => SessionLine::Log, // the heartbeat reset; no `downgrades.from_info_line`
        head if head == want => {
            if f.len() != 4 {
                return SessionLine::OutOfStep;
            }
            let (Some(tokens), Some(bytes)) = (session_count(f[1]), session_count(f[2])) else {
                return SessionLine::OutOfStep;
            };
            // `not math.isfinite(ms) or ms < 0` -> out of step (:3725-29)
            let Ok(ms) = f[3].parse::<f64>() else {
                return SessionLine::OutOfStep;
            };
            if !ms.is_finite() || ms < 0.0 {
                return SessionLine::OutOfStep;
            }
            SessionLine::Answer { tokens, bytes, ms }
        }
        _ => SessionLine::OutOfStep,
    }
}

/// `session_file()` (server.py:3625-3731): `SAVE <path>` / `RESTORE <path>` between requests
/// (the caller holds the service's FIFO) -> `{"tokens": int, "bytes": int, "ms": float}`;
/// `SERR <kind> <published> <reason>` -> `SessionError::Refused`, `FATAL` / an out-of-step line
/// / EOF -> `SessionError::Died` (the oracle ends the engine, so the next request starts it
/// again), and `action not in ("save", "restore")` or a path holding `\r`/`\n`/`\0` ->
/// `SessionError::Invalid` (the oracle's `ValueError`, :3637). The oracle's silence timer
/// (`engine_silence_s`) cannot fire here: this port has no silence config, exactly its
/// `silence = 0` path (`left = None`, the wait is untimed), so `SWAIT`'s seconds are only
/// bounds-checked.
///
/// The oracle's only caller is `slot_action` (server.py:6674-6757, `POST /slots/0?action=save|
/// restore`), gated on `slot_save_path` (the `--slot-save-path` flag at :17138, the config key
/// at :17688): this port's `main.rs:363` reads that config key into `AppState.slot_save_path`
/// and `routes.rs` registers `POST /slots/{id}` (`slot_action`), so this sender now has its call
/// site. The oracle also refuses with 501 when the engine runs parallel requests (`batch > 0`,
/// #465) — the port mirrors that gate in `slot_action`.
pub async fn session_file(
    engine: &mut Engine,
    action: &str,
    path: &str,
) -> Result<Value, SessionError> {
    if (action != "save" && action != "restore") || path.contains(['\r', '\n', '\0']) {
        return Err(SessionError::Invalid(String::from(
            "invalid session command",
        )));
    }
    let want =
        if action == "save" {
            engine.save(path).await.map_err(|e| {
                SessionError::Died(format!("the engine stopped unexpectedly ({e})"))
            })?;
            "SAVED"
        } else {
            engine.restore(path).await.map_err(|e| {
                SessionError::Died(format!("the engine stopped unexpectedly ({e})"))
            })?;
            "RESTORED"
        };
    let mut last_done = -1; // `last_done = -1` before the loop (:3675)
    loop {
        let line = match engine.next_line().await {
            Some(l) => l,
            // `line is None` -> EngineDied("the engine stopped unexpectedly (...)") (:3680)
            None => {
                return Err(SessionError::Died(String::from(
                    "the engine stopped unexpectedly",
                )));
            }
        };
        match parse_session_line(&line, want, last_done) {
            SessionLine::Progress { done } => last_done = done,
            SessionLine::Wait => {}
            SessionLine::Fatal(msg) => {
                // `line[6:].strip() or "the engine ended during a session restore"` (:3706)
                return Err(SessionError::Died(if msg.is_empty() {
                    String::from("the engine ended during a session restore")
                } else {
                    msg
                }));
            }
            SessionLine::Refused {
                kind,
                reason,
                published,
            } => {
                return Err(SessionError::Refused(SessionRefused {
                    kind,
                    message: reason,
                    published,
                }));
            }
            SessionLine::Answer { tokens, bytes, ms } => {
                return Ok(json!({"tokens": tokens, "bytes": bytes, "ms": ms}));
            }
            SessionLine::Log => {}
            // `out_of_step(line)` (:3652-3659): the engine is ended and the next request starts
            // it again, with the offending line's first 200 chars in Python `repr`.
            SessionLine::OutOfStep => {
                let cut: String = line.trim().chars().take(200).collect();
                return Err(SessionError::Died(format!(
                    "the engine answered a session {action} with {}; the server ended the engine",
                    crate::images::py_repr(&cut)
                )));
            }
        }
    }
}

/// The evict route's bounds guard (server.py:12193): `keep < 0 or until < keep` is a 400.
fn evict_bounds(keep: i64, until: i64) -> bool {
    keep < 0 || until < keep
}

/// `int(body.get(key, default))` of the evict route (server.py:12188): a number truncates like
/// Python's `int()`, a numeric string parses, `true`/`false` are 1/0; anything else is the
/// `TypeError`/`ValueError` that leaves `keep = until = -1`.
fn py_int(v: Option<&Value>) -> Option<i64> {
    match v? {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// `parse_sleep_level` (serve/deep_sleep.py:50): 1/"vram"/"light" or 2/"full"/"deep".
fn parse_sleep_level(v: Option<&Value>) -> Result<i64, String> {
    let bad = || String::from("level must be 1 (\"vram\") or 2 (\"full\")");
    let Some(v) = v else { return Ok(1) };
    match v {
        Value::Null => Ok(1),
        Value::Bool(_) => Err(bad()),
        Value::String(s) => {
            let word = s.trim().to_lowercase();
            if word.is_empty() || word == "1" || word == "vram" || word == "light" {
                Ok(1)
            } else if word == "2" || word == "full" || word == "deep" {
                Ok(2)
            } else {
                Err(bad())
            }
        }
        Value::Number(n) => match n.as_i64() {
            Some(1) | Some(2) => Ok(n.as_i64().unwrap()),
            _ => Err(bad()),
        },
        _ => Err(bad()),
    }
}

/// `unload_wait` (server.py:772): absent/0/false -> 0; 1/true/yes -> `default`; a number of
/// seconds above 1: that long, at most an hour.
pub fn unload_wait(value: Option<&str>, default: f64) -> f64 {
    let Some(raw) = value else { return 0.0 };
    let v = raw.trim().to_lowercase();
    if v.is_empty() || v == "0" || v == "false" || v == "no" || v == "off" {
        return 0.0;
    }
    if v == "1" || v == "true" || v == "yes" || v == "on" {
        return default;
    }
    match v.parse::<f64>() {
        Ok(f) => f.clamp(0.0, 3600.0),
        Err(_) => default,
    }
}

/// `AWAKE` and `ASLEEP` (serve/deep_sleep.py:35): the two states this port answers.
const AWAKE: &str = "awake";
const ASLEEP: &str = "asleep";

/// The `DeepSleepController`' fields behind `status()` (deep_sleep.py:125-146), kept in this
/// module because `AppState` has no field for them: the state machine's last answer.
struct SleepState {
    state: &'static str,
    level: i64,
    mode: Option<String>,
    auto_wake: bool,
    slept_at: Option<f64>,
    woke_at: Option<f64>,
    wake_ms: Option<f64>,
    freed_mib: Option<i64>,
    vram_free_mib: Option<i64>,
    sleep_count: u64,
    wake_count: u64,
}

/// `DeepSleepController.__init__` (deep_sleep.py:125-146): awake, level 0, no mode, `auto_wake`
/// on (the native engine's default), nothing stamped or counted yet.
static SLEEP: LazyLock<Mutex<SleepState>> = LazyLock::new(|| {
    Mutex::new(SleepState {
        state: AWAKE,
        level: 0,
        mode: None,
        auto_wake: true,
        slept_at: None,
        woke_at: None,
        wake_ms: None,
        freed_mib: None,
        vram_free_mib: None,
        sleep_count: 0,
        wake_count: 0,
    })
});

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `DeepSleepController._status_unlocked()` (deep_sleep.py:381-395): the exact key set;
/// `int(slept_at) or None` drops a 0 stamp, `asleep` is `state == ASLEEP` (:35).
fn sleep_status_body(s: &SleepState) -> Value {
    json!({
        "state": s.state,
        "asleep": s.state == ASLEEP,
        "level": s.level,
        "mode": s.mode,
        "auto_wake": s.auto_wake,
        "slept_at": s.slept_at.map(|t| t as i64).filter(|t| *t != 0),
        "woke_at": s.woke_at.map(|t| t as i64).filter(|t| *t != 0),
        "wake_ms": s.wake_ms,
        "freed_mib": s.freed_mib,
        "vram_free_mib": s.vram_free_mib,
        "sleep_count": s.sleep_count,
        "wake_count": s.wake_count,
    })
}

/// `svc.deep_sleep.status()` (deep_sleep.py:150): the current sleep-state dict.
pub fn sleep_status() -> Value {
    sleep_status_body(&SLEEP.lock().unwrap_or_else(|e| e.into_inner()))
}

/// `deep_sleep.sleep`'s argument checks (serve/deep_sleep.py:239-245), kept verbatim so a bad
/// request answers the same 400 even though this port has no unload fallback to configure.
fn check_sleep_args(body: &Value) -> Result<(), String> {
    if let Some(r) = body.get("reserve_mib") {
        if !r.is_null()
            && (r.is_boolean()
                || r.as_i64().map_or(true, |v| v < 0)
                || r.as_f64().map_or(true, |f| f.fract() != 0.0))
        {
            return Err(String::from(
                "reserve_mib must be a whole number of MiB (0 or more)",
            ));
        }
    }
    if let Some(a) = body.get("auto_wake") {
        if !a.is_null() && !a.is_boolean() {
            return Err(String::from("auto_wake must be true or false"));
        }
    }
    if let Some(a) = body.get("allow_unload") {
        if !a.is_boolean() {
            return Err(String::from("allow_unload must be true or false"));
        }
    }
    Ok(())
}

/// `POST /v1/xestrata/cache/evict` (server.py:12176): `EVICT <keep_prefix> <evict_until>` and the
/// `EVICTED ...` answer (2444b98e4's four fields).
pub async fn cache_evict(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let body = match body.as_object() {
        Some(b) => b,
        None => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                openai::error_body(
                    400,
                    "send a JSON object with keep_prefix and evict_until",
                    Some("invalid_request_error"),
                    None,
                    None,
                ),
            )
        }
    };
    // int() raising on either key leaves BOTH at -1 (server.py:12188-91)
    let (keep, until) = match (
        py_int(body.get("keep_prefix")),
        py_int(body.get("evict_until")),
    ) {
        (k, u) if k.is_some() && u.is_some() => (k.unwrap(), u.unwrap()),
        _ => (-1, -1),
    };
    if evict_bounds(keep, until) {
        return json_resp(
            StatusCode::BAD_REQUEST,
            openai::error_body(
                400,
                "keep_prefix and evict_until must be integers with 0 <= keep_prefix <= evict_until",
                Some("invalid_request_error"),
                None,
                None,
            ),
        );
    }
    let mut g = st.engine.lock().await;
    if let Err(e) = g.evict(keep, until).await {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            openai::error_body(
                503,
                &format!("the engine ended ({e})"),
                Some("server_error"),
                None,
                None,
            ),
        );
    }
    let parts = match read_answer(&mut g, "EVICTED ", "EVICT", EVICT_TIMEOUT).await {
        Ok(p) => p,
        Err(e) => {
            return json_resp(
                if matches!(e, CtrlError::Died(_)) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                },
                e.body(503, 400, "invalid_request_error"),
            )
        }
    };
    // parts[1..4] of `EVICTED <actual> <anchor> <replay> <status_code>` (server.py:1832)
    let at = |i: usize| {
        parts
            .get(i)
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0)
    };
    json_resp(
        StatusCode::OK,
        json!({
            "actual_evicted_tokens": at(0),
            "new_anchor_pos": at(1),
            "replay_tokens_needed": at(2),
            "status_code": at(3),
        }),
    )
}

/// `GET /v1/xestrata/cache/evict` (server.py:11650): `EVICT_STATUS` and its answer's fields
/// (2444b98e4: `seq_tip`, `evict_base`, `block`, `kv_mode`, `has_recurrent`, `anchors`).
pub async fn cache_evict_get(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let mut g = st.engine.lock().await;
    if let Err(e) = g.evict_status().await {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            openai::error_body(
                503,
                &format!("the engine ended ({e})"),
                Some("server_error"),
                None,
                None,
            ),
        );
    }
    let parts = match read_answer(
        &mut g,
        "EVICT_STATUS ",
        "EVICT_STATUS",
        EVICT_STATUS_TIMEOUT,
    )
    .await
    {
        Ok(p) => p,
        // the route maps EngineDied to 503 and the engine's ValueError to 501 (server.py:11653-57)
        Err(e) => {
            return json_resp(
                if matches!(e, CtrlError::Died(_)) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::NOT_IMPLEMENTED
                },
                e.body(501, 501, "server_error"),
            )
        }
    };
    let at = |i: usize| {
        parts
            .get(i)
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(0)
    };
    json_resp(
        StatusCode::OK,
        json!({
            "seq_tip": at(0),
            "evict_base": at(1),
            "block": at(2),
            "kv_mode": at(3),
            "has_recurrent": at(4) != 0,
            "anchors": parts.get(6..).map(|a| a.iter().map(|v| v.parse::<i64>().unwrap_or(0)).collect::<Vec<i64>>())
                .unwrap_or_default(),
        }),
    )
}

/// `POST /v1/vram` (server.py:12357): `reserve_mib` (a whole number of MiB or null) and the
/// engine's figures under `{"status": "ok", ...}` (`Service.vram`, server.py:6699).
pub async fn vram(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // `r is not None and (...)`: an explicit null is the start's reserve, not an error
    // (server.py:12361).
    let r = body.get("reserve_mib");
    if r.filter(|r| !r.is_null()).is_some_and(|r| {
        r.is_boolean()
            || r.as_i64().map_or(true, |v| v < 0)
            || r.as_f64().map_or(true, |f| f.fract() != 0.0)
    }) {
        return json_resp(
            StatusCode::BAD_REQUEST,
            openai::error_body(
                400,
                "reserve_mib: a whole number of MiB (0 or more), or null for the start's",
                Some("invalid_request_error"),
                None,
                None,
            ),
        );
    }
    let reserve = r.and_then(Value::as_i64);
    let mut g = st.engine.lock().await;
    if let Err(e) = g.vram(reserve).await {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            openai::error_body(
                503,
                &format!("the engine ended ({e})"),
                Some("server_error"),
                None,
                None,
            ),
        );
    }
    let parts = match read_answer(&mut g, "VRAM ", "VRAM", VRAM_TIMEOUT).await {
        Ok(p) => p,
        Err(e) => {
            return json_resp(
                if matches!(e, CtrlError::Died(_)) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                },
                e.body(503, 400, "invalid_request_error"),
            )
        }
    };
    // {"status": "ok", **out} (server.py:6725); `vram()` keeps the empty key (no `if k:`)
    let kv = parse_kv(&parts, true);
    // `vram()` (:1835-1836): the answer's `expert_slots`/`vram_free_mib` update `engine.info`,
    // the whole answer lands under `info["vram"]` - `/metrics` merges `info` into its `engine`
    // block (:7842), the dashboard's "Experts in VRAM" figure.
    {
        let mut info = st.info.lock().unwrap_or_else(|e| e.into_inner());
        for k in ["expert_slots", "vram_free_mib"] {
            if let Some(v) = kv.get(k) {
                info.insert(k.to_string(), v.clone());
            }
        }
        info.insert("vram".to_string(), Value::Object(kv.clone()));
    }
    let mut out = json!({"status": "ok"});
    for (k, v) in kv {
        out[k] = v;
    }
    json_resp(StatusCode::OK, out)
}

/// `POST /sleep` (server.py:12287): the engine's native `SLEEP <level>` and its `k=v` answer;
/// `status == "busy"` answers 409 as the route does.
pub async fn sleep(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(qs): Query<HashMap<String, String>>,
    JiterJson(body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if !body.is_object() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            openai::error_body(
                400,
                "send a JSON object",
                Some("invalid_request_error"),
                None,
                None,
            ),
        );
    }
    if let Err(m) = check_sleep_args(&body) {
        return json_resp(
            StatusCode::BAD_REQUEST,
            openai::error_body(400, &m, Some("invalid_request_error"), None, None),
        );
    }
    // `req_s.get("level", qs.get("level", [None])[0])` (server.py:12293): a body key that is
    // present (even as null) wins over the query; only an absent key falls back to it.
    let level = match body.get("level") {
        Some(v) => parse_sleep_level(Some(v)),
        None => parse_sleep_level(qs.get("level").map(|s| json!(s)).as_ref()),
    };
    let level = match level {
        Ok(l) => l,
        Err(m) => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                openai::error_body(400, &m, Some("invalid_request_error"), None, None),
            )
        }
    };
    let mut g = st.engine.lock().await;
    if let Err(e) = g.sleep(level).await {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            openai::error_body(
                503,
                &format!("the engine ended ({e})"),
                Some("server_error"),
                None,
                None,
            ),
        );
    }
    let parts = match read_answer(&mut g, "SLEEP", "SLEEP", SLEEP_TIMEOUT).await {
        Ok(p) => p,
        Err(e) => {
            return json_resp(
                if matches!(e, CtrlError::Died(_)) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                },
                e.body(503, 400, "invalid_request_error"),
            )
        }
    };
    let out = Value::Object(parse_kv(&parts, false));
    let busy = out.get("status").and_then(Value::as_str) == Some("busy");
    if !busy && out.get("vram_free_mib").is_some() {
        // `sleep()` (server.py:1979-1981): the answer's `vram_free_mib` updates `engine.info`,
        // which `/metrics` merges into its `engine` block (:7842).
        *st.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry("vram_free_mib".to_string())
            .or_insert(Value::Null) = out["vram_free_mib"].clone();
    }
    if !busy {
        // `DeepSleepController.sleep()`' state (deep_sleep.py:349-357): ASLEEP at the level with
        // `mode = "native"`, `auto_wake` as asked (the native default when the body leaves it
        // out, :248), the `slept_at` stamp, the answer's `freed_mib`/`vram_free_mib`, counted.
        let mut s = SLEEP.lock().unwrap_or_else(|e| e.into_inner());
        s.state = ASLEEP;
        s.level = level;
        s.mode = Some("native".to_string());
        s.auto_wake = body
            .get("auto_wake")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        s.slept_at = Some(now_secs());
        s.freed_mib = out.get("freed_mib").and_then(Value::as_i64);
        s.vram_free_mib = out.get("vram_free_mib").and_then(Value::as_i64);
        s.sleep_count += 1;
    }
    json_resp(
        if busy {
            StatusCode::CONFLICT
        } else {
            StatusCode::OK
        },
        out,
    )
}

/// `POST /wake` (server.py:12306): the engine's `WAKE` and its `k=v` answer; `status == "busy"`
/// answers 409.
pub async fn wake(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let mut g = st.engine.lock().await;
    if let Err(e) = g.wake().await {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            openai::error_body(
                503,
                &format!("the engine ended ({e})"),
                Some("server_error"),
                None,
                None,
            ),
        );
    }
    let parts = match read_answer(&mut g, "WAKE", "WAKE", SLEEP_TIMEOUT).await {
        Ok(p) => p,
        Err(e) => {
            return json_resp(
                if matches!(e, CtrlError::Died(_)) {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::BAD_REQUEST
                },
                e.body(503, 400, "invalid_request_error"),
            )
        }
    };
    let out = Value::Object(parse_kv(&parts, false));
    let busy = out.get("status").and_then(Value::as_str) == Some("busy");
    if !busy && out.get("vram_free_mib").is_some() {
        // `wake()` (server.py:2010-2011): the answer's `vram_free_mib` updates `engine.info`.
        *st.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry("vram_free_mib".to_string())
            .or_insert(Value::Null) = out["vram_free_mib"].clone();
    }
    if !busy {
        // `DeepSleepController.wake()`' state (deep_sleep.py:459-470): AWAKE at level 0 with no
        // mode, the `woke_at` stamp, `wake_ms` - Python's own `perf_counter` timer, so the
        // native answer's `ms` rounded to 0.1 is the closest this port holds - the answer's
        // `vram_free_mib`, and the counter.
        let mut s = SLEEP.lock().unwrap_or_else(|e| e.into_inner());
        s.state = AWAKE;
        s.level = 0;
        s.mode = None;
        s.woke_at = Some(now_secs());
        s.wake_ms = out
            .get("ms")
            .and_then(Value::as_f64)
            .map(|ms| (ms * 10.0).round() / 10.0);
        s.vram_free_mib = out.get("vram_free_mib").and_then(Value::as_i64);
        s.wake_count += 1;
    }
    json_resp(
        if busy {
            StatusCode::CONFLICT
        } else {
            StatusCode::OK
        },
        out,
    )
}

/// `GET /sleep` and `GET /v1/sleep` (server.py:11631-11634): `self._authorized()` then
/// `self._json(200, svc.deep_sleep.status())` - the current sleep-state dict.
pub async fn sleep_get(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    json_resp(StatusCode::OK, sleep_status())
}

/// `POST /load` (server.py:12252): this port's engine is always loaded (`"loaded": true` in
/// routes.rs), so the reply is the already-loaded one; `GpuBusy`'s 503 + `Retry-After` cannot
/// happen without an unload to load back from.
pub async fn load(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    json_resp(StatusCode::OK, json!({"status": "loaded"}))
}

/// `POST /unload` (server.py:12240): `{"status": "busy"}` as 409 while a turn runs, as `svc.unload()`
/// answers when the FIFO is held. This port has no engine restart (`AppState` holds one live
/// `Engine`, never `None`), so an idle unload is refused rather than ending the process for good.
pub async fn unload(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if st.busy.load(std::sync::atomic::Ordering::Relaxed) {
        return json_resp(StatusCode::CONFLICT, json!({"status": "busy"}));
    }
    json_resp(
        StatusCode::NOT_IMPLEMENTED,
        openai::error_body(
            501,
            "this server keeps the model loaded (it cannot be unloaded while running)",
            Some("server_error"),
            None,
            None,
        ),
    )
}

/// The disabled-exchange 501 of both routes (server.py:11641-55/:12396-12401), `code` an integer.
fn exchange_disabled_body() -> Value {
    json!({"error": {
        "code": 501,
        "type": "server_error",
        "message": "conversation cache exchange is disabled (start with --conversation-cache-exchange DIR)",
    }})
}

fn exchange_disabled() -> Response {
    json_resp(StatusCode::NOT_IMPLEMENTED, exchange_disabled_body())
}

/// `GET /v1/xestrata/conversation-cache/exchange` (server.py:11638): `{"enabled": true, "files":
/// [...]}` when an exchange dir was configured; this port has no flag, so the 501.
pub async fn exchange_get(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    exchange_disabled()
}

/// `POST /v1/xestrata/conversation-cache/exchange` (server.py:12394): `ex.action(...)`'s code and
/// body; this port has no exchange dir, so the same 501.
pub async fn exchange_post(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(_body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    exchange_disabled()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(s: &str) -> Vec<String> {
        s.split_whitespace().skip(1).map(str::to_string).collect()
    }

    /// `DeepSleepController._status_unlocked()` (deep_sleep.py:381-395): the exact key set with
    /// the `__init__` values (:125-146), the asleep and awake stamps, and `int(x) or None`.
    #[test]
    fn sleep_status_shape() {
        let awake = SleepState {
            state: AWAKE,
            level: 0,
            mode: None,
            auto_wake: true,
            slept_at: None,
            woke_at: None,
            wake_ms: None,
            freed_mib: None,
            vram_free_mib: None,
            sleep_count: 0,
            wake_count: 0,
        };
        let out = sleep_status_body(&awake);
        let mut keys: Vec<&str> = out
            .as_object()
            .unwrap()
            .keys()
            .map(|k| k.as_str())
            .collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "asleep",
                "auto_wake",
                "freed_mib",
                "level",
                "mode",
                "sleep_count",
                "slept_at",
                "state",
                "vram_free_mib",
                "wake_count",
                "wake_ms",
                "woke_at"
            ]
        );
        assert_eq!(out["state"], "awake");
        assert_eq!(out["asleep"], false); // `state == ASLEEP` (:35)
        assert_eq!(out["level"], 0);
        assert_eq!(out["mode"], Value::Null);
        assert_eq!(out["auto_wake"], true); // the native engine's default (:141)
        assert_eq!(out["slept_at"], Value::Null);
        assert_eq!(out["wake_ms"], Value::Null);
        assert_eq!(out["freed_mib"], Value::Null);
        assert_eq!(out["sleep_count"], 0);
        assert_eq!(out["wake_count"], 0);
        // `sleep()` (deep_sleep.py:349-357): ASLEEP at the level, mode "native", int(slept_at)
        let out = sleep_status_body(&SleepState {
            state: ASLEEP,
            level: 1,
            mode: Some("native".to_string()),
            auto_wake: false,
            slept_at: Some(1766696280.9),
            woke_at: None,
            wake_ms: None,
            freed_mib: Some(1024),
            vram_free_mib: Some(2048),
            sleep_count: 1,
            wake_count: 0,
        });
        assert_eq!(out["state"], "asleep");
        assert_eq!(out["asleep"], true);
        assert_eq!(out["level"], 1);
        assert_eq!(out["mode"], "native");
        assert_eq!(out["auto_wake"], false);
        assert_eq!(out["slept_at"], 1766696280); // `int(slept_at)`
        assert_eq!(out["freed_mib"], 1024);
        assert_eq!(out["vram_free_mib"], 2048);
        assert_eq!(out["sleep_count"], 1);
        // `wake()` (:459-470): AWAKE at level 0, no mode, wake_ms, counted
        let out = sleep_status_body(&SleepState {
            state: AWAKE,
            level: 0,
            mode: None,
            auto_wake: false,
            slept_at: Some(1766696280.9),
            woke_at: Some(1766696400.25),
            wake_ms: Some(123.4),
            freed_mib: Some(1024),
            vram_free_mib: Some(3072),
            sleep_count: 1,
            wake_count: 1,
        });
        assert_eq!(out["asleep"], false);
        assert_eq!(out["level"], 0);
        assert_eq!(out["mode"], Value::Null);
        assert_eq!(out["woke_at"], 1766696400);
        assert_eq!(out["wake_ms"], 123.4);
        assert_eq!(out["vram_free_mib"], 3072);
        assert_eq!(out["wake_count"], 1);
        // `int(x) or None` drops a 0 stamp
        let out = sleep_status_body(&SleepState {
            slept_at: Some(0.4),
            woke_at: Some(0.0),
            ..awake
        });
        assert_eq!(out["slept_at"], Value::Null);
        assert_eq!(out["woke_at"], Value::Null);
    }

    #[test]
    fn parses_evict_status_fields() {
        // `EVICT_STATUS <tip> <base> <block> <kv_mode> <has_recurrent> <count> <anchors...>`
        // (server.py:1861-65: parts[6] is the count, parts[7:] the anchor sizes)
        let p = parts("EVICT_STATUS 4096 512 32 1 1 3 1024 2048 4096");
        let at = |i: usize| p.get(i).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        let body = json!({
            "seq_tip": at(0), "evict_base": at(1), "block": at(2), "kv_mode": at(3),
            "has_recurrent": at(4) != 0,
            "anchors": p.get(6..).unwrap().iter().map(|v| v.parse::<i64>().unwrap()).collect::<Vec<i64>>(),
        });
        assert_eq!(
            body,
            json!({"seq_tip": 4096, "evict_base": 512, "block": 32, "kv_mode": 1,
                                "has_recurrent": true, "anchors": [1024, 2048, 4096]})
        );
        // no live session: tip 0, count 0, no anchors
        let p = parts("EVICT_STATUS 0 0 32 0 0 0");
        assert_eq!(p.get(6..).unwrap().len(), 0);
        assert_eq!(p[4].parse::<i64>().unwrap(), 0);
    }

    #[test]
    fn parses_evict_reply_shape() {
        // `EVICTED <actual> <anchor> <replay> <status_code>` (server.py:1832)
        let p = parts("EVICTED 2048 1024 512 0");
        let at = |i: usize| p.get(i).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        assert_eq!(
            json!({"actual_evicted_tokens": at(0), "new_anchor_pos": at(1),
                          "replay_tokens_needed": at(2), "status_code": at(3)}),
            json!({"actual_evicted_tokens": 2048, "new_anchor_pos": 1024,
                          "replay_tokens_needed": 512, "status_code": 0})
        );
    }

    #[test]
    fn parses_vram_and_sleep_kv_answers() {
        // `VRAM k=v ...`: ints for digit values, strings otherwise (server.py:1792-95)
        let out = parse_kv(
            &parts("VRAM expert_slots=8 expert_cache_mib=1024 vram_free_mib=-1 mode=elastic"),
            true,
        );
        assert_eq!(out["expert_slots"], json!(8));
        assert_eq!(out["vram_free_mib"], json!(-1)); // lstrip("-").isdigit() -> int(v)
        assert_eq!(out["mode"], json!("elastic"));
        assert_eq!(out["expert_cache_mib"], json!(1024));
        // `SLEEP`/`WAKE` skip an empty key (`if k:`, server.py:1931/:1962); vram() does not
        assert!(!parse_kv(&parts("SLEEP =x vram_free_mib=2048"), false).contains_key(""));
        assert!(parse_kv(&parts("VRAM =x"), true).contains_key(""));
        // a '-' alone is not a digit run
        assert_eq!(
            parse_kv(&parts("WAKE status=-"), false)["status"],
            json!("-")
        );
    }

    #[test]
    fn sleep_and_wake_reply_shape() {
        let out = Value::Object(parse_kv(
            &parts("SLEEP status=asleep level=1 vram_free_mib=12288 ms=412"),
            false,
        ));
        assert_eq!(
            out,
            json!({"status": "asleep", "level": 1, "vram_free_mib": 12288, "ms": 412})
        );
        assert_eq!(out.get("status").and_then(Value::as_str), Some("asleep"));
        let busy = Value::Object(parse_kv(&parts("WAKE status=busy"), false));
        assert_eq!(busy.get("status").and_then(Value::as_str), Some("busy")); // -> 409
    }

    #[test]
    fn sleep_level_and_args_match_python() {
        assert_eq!(parse_sleep_level(None), Ok(1));
        assert_eq!(parse_sleep_level(Some(&json!("vram"))), Ok(1));
        assert_eq!(parse_sleep_level(Some(&json!("Deep"))), Ok(2));
        assert_eq!(parse_sleep_level(Some(&json!(2))), Ok(2));
        assert_eq!(parse_sleep_level(Some(&json!(null))), Ok(1)); // an explicit null is 1
        let bad = "level must be 1 (\"vram\") or 2 (\"full\")";
        assert_eq!(parse_sleep_level(Some(&json!(3))), Err(bad.to_string()));
        assert_eq!(parse_sleep_level(Some(&json!(true))), Err(bad.to_string()));
        assert_eq!(
            check_sleep_args(&json!({"reserve_mib": -1})),
            Err("reserve_mib must be a whole number of MiB (0 or more)".to_string())
        );
        assert_eq!(
            check_sleep_args(&json!({"auto_wake": "yes"})),
            Err("auto_wake must be true or false".to_string())
        );
        assert_eq!(
            check_sleep_args(&json!({"allow_unload": 1})),
            Err("allow_unload must be true or false".to_string())
        );
        assert!(check_sleep_args(&json!({"allow_unload": true, "reserve_mib": null})).is_ok());
    }

    #[test]
    fn evict_body_bounds_match_python() {
        assert_eq!(py_int(Some(&json!(7))), Some(7));
        assert_eq!(py_int(Some(&json!(7.9))), Some(7)); // int(7.9) truncates
        assert_eq!(py_int(Some(&json!("12"))), Some(12));
        assert_eq!(py_int(Some(&json!(true))), Some(1)); // int(True)
        assert_eq!(py_int(Some(&json!(null))), None); // int(None) -> TypeError -> keep = until = -1
        assert_eq!(py_int(None), None); // the key is absent: int(-1) default
        assert_eq!(py_int(Some(&json!("x"))), None);
        // until < keep or keep < 0 is the route's 400 (server.py:12193)
        assert!(evict_bounds(-1, -1)); // an int() that raised leaves both at -1
        assert!(evict_bounds(5, 3));
        assert!(!evict_bounds(0, 0));
        assert!(!evict_bounds(0, 4096));
    }

    #[test]
    fn unload_wait_matches_python() {
        assert_eq!(unload_wait(None, UNLOAD_WAIT_S), 0.0);
        assert_eq!(unload_wait(Some("0"), UNLOAD_WAIT_S), 0.0);
        assert_eq!(unload_wait(Some(" FALSE "), UNLOAD_WAIT_S), 0.0);
        assert_eq!(unload_wait(Some("1"), UNLOAD_WAIT_S), 300.0);
        assert_eq!(unload_wait(Some("yes"), UNLOAD_WAIT_S), 300.0);
        assert_eq!(unload_wait(Some("45"), UNLOAD_WAIT_S), 45.0);
        assert_eq!(unload_wait(Some("99999"), UNLOAD_WAIT_S), 3600.0); // at most an hour
        assert_eq!(unload_wait(Some("nonsense"), UNLOAD_WAIT_S), 300.0);
    }

    #[test]
    fn refused_answer_uses_the_engines_words() {
        // ERR with no reason falls back to the per-command default (server.py:1787/:1824/:1857)
        assert_eq!(
            err_reason("ERR", "EVICT_STATUS"),
            "the engine refused the EVICT_STATUS command"
        );
        assert_eq!(
            err_reason("ERR ", "VRAM"),
            "the engine refused the VRAM command"
        );
        assert_eq!(
            err_reason("ERR it was not started with --vram-elastic", "VRAM"),
            "it was not started with --vram-elastic"
        );
    }

    #[test]
    fn four01_shape_matches_the_other_routes() {
        let body = openai::error_body(
            401,
            "missing or wrong API key",
            Some("authentication_error"),
            None,
            None,
        );
        assert_eq!(body["error"]["type"], "authentication_error");
        assert_eq!(body["error"]["message"], "missing or wrong API key");
    }

    #[test]
    fn exchange_disabled_body_matches_python() {
        // the 501 carries the integer code and no param (server.py:11641-45)
        assert_eq!(exchange_disabled_body()["error"]["code"], json!(501));
        assert_eq!(
            exchange_disabled_body()["error"]["type"],
            json!("server_error")
        );
        assert_eq!(exchange_disabled_body()["error"]["message"],
                   "conversation cache exchange is disabled (start with --conversation-cache-exchange DIR)");
    }

    #[test]
    fn parses_arena_answer_fields() {
        // `ARENA dropped_mib=12 ranges=3` (expert_source.cpp:6921) -> the dict of int fields
        let out = parse_arena_fields(&parts("ARENA dropped_mib=12 ranges=3"));
        assert_eq!(out["dropped_mib"], json!(12));
        assert_eq!(out["ranges"], json!(3));
        // `if v.isdigit()`: a non-digit value is dropped, not kept as a string (:1795)
        let out = parse_arena_fields(&parts("ARENA dropped_mib=12 ranges=a,b"));
        assert_eq!(out["dropped_mib"], json!(12));
        assert!(!out.contains_key("ranges"));
        // `isdigit()` does not accept a sign, so `-3` is dropped too (unlike parse_kv)
        assert!(!parse_arena_fields(&parts("ARENA dropped_mib=-3")).contains_key("dropped_mib"));
        // `ERR <reason>` is the oracle's ValueError with the engine's words (:1791)
        assert_eq!(
            err_reason("ERR expected: ARENA DROP <mib> <file>", "ARENA"),
            "expected: ARENA DROP <mib> <file>"
        );
        assert_eq!(
            err_reason("ERR", "ARENA"),
            "the engine refused the ARENA command" // the :1791 default
        );
    }

    #[test]
    fn parses_helper_answer_fields() {
        // the engine's real line (info_line.hpp:113): `line.split()[2:]` skips the tag and the
        // direction echo, `int(v)` for `v.lstrip("-").isdigit()`, the string otherwise (:1947)
        let p = parts("HELPER off topo_gen=7 req_seq=3 status=ok experts=3 vram_free_mib=100 held_mib=512 ms=5");
        let out = Value::Object(parse_kv(p.get(1..).unwrap_or_default(), true));
        assert_eq!(
            out,
            json!({"topo_gen": 7, "req_seq": 3, "status": "ok", "experts": 3,
                   "vram_free_mib": 100, "held_mib": 512, "ms": 5})
        );
        // the assignment's shape: `HELPER on experts=3 vram_free_mib=100 ms=5`
        let p = parts("HELPER on experts=3 vram_free_mib=100 ms=5");
        let out = Value::Object(parse_kv(p.get(1..).unwrap_or_default(), true));
        assert_eq!(out, json!({"experts": 3, "vram_free_mib": 100, "ms": 5}));
        // `ERR` is the ValueError with the :1934 default
        assert_eq!(
            err_reason("ERR", "HELPER"),
            "the engine refused the HELPER command"
        );
    }

    #[test]
    fn parses_session_answer_and_serr_shapes() {
        // `SAVED <tokens> <bytes> <ms>` (generate.cpp:15604) -> {"tokens", "bytes", "ms"}
        match parse_session_line("SAVED 4096 16384 12.5", "SAVED", -1) {
            SessionLine::Answer { tokens, bytes, ms } => {
                assert_eq!(tokens, 4096);
                assert_eq!(bytes, 16384);
                assert_eq!(ms, 12.5);
            }
            _ => panic!("the SAVED answer must parse as Answer"),
        }
        // `RESTORED` is the want head only for a restore (:3676)
        assert!(matches!(
            parse_session_line("RESTORED 4096 16384 0", "RESTORED", -1),
            SessionLine::Answer { .. }
        ));
        assert!(matches!(
            parse_session_line("RESTORED 4096 16384 0", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        // `count()` is `s.isdigit()`: no sign, no fraction (:3660-63); `ms` must be finite >= 0
        assert!(matches!(
            parse_session_line("SAVED -1 5 2.0", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SAVED 1 5 nan", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SAVED 1 5 -0.5", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SAVED 1 5", "SAVED", -1),
            SessionLine::OutOfStep // len(f) != 4
        ));
        // `SERR <kind> <published> <reason>` (generate.cpp:15464) -> the SessionRefused shape
        match parse_session_line("SERR storage 1 no space left on /var", "SAVED", -1) {
            SessionLine::Refused {
                kind,
                reason,
                published,
            } => {
                assert_eq!(kind, "storage");
                assert_eq!(reason, "no space left on /var");
                assert!(published);
                assert_eq!(
                    SessionRefused {
                        kind,
                        message: reason,
                        published
                    }
                    .status(),
                    507
                );
            }
            _ => panic!("the SERR line must parse as Refused"),
        }
        // `SessionRefused.STATUS` (server.py:703-705): invalid 400, memory 503, io 500
        assert_eq!(
            SessionRefused {
                kind: "invalid".to_string(),
                message: String::new(),
                published: false
            }
            .status(),
            400
        );
        assert_eq!(
            SessionRefused {
                kind: "memory".to_string(),
                message: String::new(),
                published: true
            }
            .status(),
            503
        );
        assert_eq!(
            SessionRefused {
                kind: "io".to_string(),
                message: String::new(),
                published: false
            }
            .status(),
            500
        );
        // an unknown kind or a bare `SERR` is out of step (:3712-15)
        assert!(matches!(
            parse_session_line("SERR weird 1 x", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SERR io 1", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        // `SESSION done total`: done <= total and never going back (:3684-90)
        assert!(matches!(
            parse_session_line("SESSION 100 200", "SAVED", -1),
            SessionLine::Progress { done: 100 }
        ));
        assert!(matches!(
            parse_session_line("SESSION 300 200", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SESSION 50 200", "SAVED", 100),
            SessionLine::OutOfStep
        ));
        // `SWAIT <phase> <s>`: an alpha phase within 1..=SESSION_WAIT_MAX_S (:3696-3704)
        assert!(matches!(
            parse_session_line("SWAIT flush 30", "SAVED", -1),
            SessionLine::Wait
        ));
        assert!(matches!(
            parse_session_line("SWAIT flush 0", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SWAIT flush 3601", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("SWAIT fl_ush 30", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        // `FATAL <msg>` ends the engine; an empty reason takes the caller's default (:3706)
        match parse_session_line("FATAL the restore transfer failed", "RESTORED", -1) {
            SessionLine::Fatal(msg) => assert_eq!(msg, "the restore transfer failed"),
            _ => panic!("the FATAL line must parse as Fatal"),
        }
        match parse_session_line("FATAL", "RESTORED", -1) {
            SessionLine::Fatal(msg) => assert_eq!(msg, ""), // -> the "session restore" default
            _ => panic!("the bare FATAL line must parse as Fatal"),
        }
        // `INFO`/`WARN` are heartbeats; any other line ends the engine (:3716-31)
        assert!(matches!(
            parse_session_line("INFO version=0.1.40", "SAVED", -1),
            SessionLine::Log
        ));
        assert!(matches!(
            parse_session_line("WARN slow flush", "SAVED", -1),
            SessionLine::Log
        ));
        assert!(matches!(
            parse_session_line("T 5", "SAVED", -1),
            SessionLine::OutOfStep
        ));
        assert!(matches!(
            parse_session_line("", "SAVED", -1),
            SessionLine::OutOfStep
        ));
    }
}
