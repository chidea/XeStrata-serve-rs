// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `StrataEngine` bridge (serve/server.py:1889): `xestrata-engine --serve`, `GEN` in, `T`/`PP`/
//! `RESUME`/`DONE`/`ERR` out. One generation in flight (the non-batch path); shutdown sends
//! `QUIT`, then SIGTERM (the engine drains its GPU queues), then SIGKILL (line_process.py:169).

use std::path::Path;
use std::process::Stdio;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};

#[derive(Debug, PartialEq)]
pub struct EngineInfo {
    pub generated: i64,
    pub prompt_tokens: i64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    // the conversation cache's fields (engine 0.1.3+), the hit rate (0.1.3+), the expert tiers (0.1.31+),
    // the prompt read (#471, 0.1.36+) and the PCIe offload (#588, 0.1.39+): set only when the DONE line
    // reaches the field (the len>=9/11/14/15/16 gates of _parse_done, server.py:2092-2107).
    pub drafts_accepted: Option<i64>,
    pub drafts_offered: Option<i64>,
    pub reused: Option<i64>,
    pub hits: Option<i64>,
    pub lookups: Option<i64>,
    pub ram_blobs: Option<i64>,
    pub file_blobs: Option<i64>,
    pub file_mb: Option<f64>,
    pub prompt_read: Option<i64>,
    pub offloaded: Option<i64>,
}

#[derive(Debug, PartialEq)]
pub enum Event {
    Token(u32),
    Progress {
        read: i64,
        total: i64,
        ms: f64,
        tok_s: f64,
    },
    Reused(i64),
    Done(EngineInfo),
    Error(String),
    /// `BADM <slot> <flag>` after DONE: the request hit a bad-morning guard (server.py:2325-2328).
    BadM {
        flag: bool,
    },
    /// `YIELDED <slot> <tokens>`: the read gave way (BYIELD), tokens read so far (server.py:2330-2333).
    Yielded {
        slot: i64,
        tokens: i64,
    },
}

/// `v.lstrip("-").isdigit()` (card_lease.py:113): digits after leading `-` signs.
fn is_info_digits(s: &str) -> bool {
    let t = s.trim_start_matches('-');
    !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit())
}

pub struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    pub version: Option<String>,
    /// `READY <max_context>` (server.py:1456): the context the engine plans requests against; 0 until READY.
    pub max_context: i64,
    /// `StrataEngine.info` (server.py:1360): the start's `INFO k=v` facts (expert slots, the
    /// expert cache's MiB, deep_sleep, ...) merged into `/metrics`' `engine` block (:7842
    /// `**dict(self.engine.info or {})`); `vram()`/`sleep()`/`wake()` update it later.
    pub info: serde_json::Map<String, serde_json::Value>,
}

impl Engine {
    /// `StrataEngine.__init__` + `start()`: spawn with `--serve` and wait for `READY`.
    /// `cwd` is the config's "cwd" (server.py:5415) and `env` carries "lib_dirs" as
    /// LD_LIBRARY_PATH plus the config's "env" pairs (`child_env`, server.py:5548-5562).
    pub async fn spawn(
        exe: &str,
        args: &[String],
        cwd: Option<&str>,
        env: &[(String, String)],
    ) -> std::io::Result<Self> {
        // `exe` may carry its own arguments ("python3 fake_engine.py --serve ..."):
        // the first word is the program, the rest are args kept before --serve.
        let mut parts = exe.split_whitespace();
        let program = parts.next().unwrap_or(exe);
        let mut cmd = Command::new(program);
        cmd.args(parts);
        cmd.arg("--serve");
        cmd.args(args);
        if let Some(d) = cwd {
            cmd.current_dir(d);
        }
        for (k, v) in env {
            cmd.env(k, v);
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let mut engine = Engine {
            child,
            stdin,
            lines: BufReader::new(stdout).lines(),
            version: None,
            max_context: 0,
            info: serde_json::Map::new(),
        };
        // start-up: "servers before 0.1.8 skip unknown lines until READY" (line_process.py).
        while let Some(line) = engine.lines.next_line().await? {
            if let Some(rest) = line.strip_prefix("READY") {
                // `READY <max_context> [flags]` (server.py:1456): the number is the context to plan against
                let head = rest.split_whitespace().next();
                engine.max_context = head.and_then(|v| v.parse().ok()).unwrap_or(0);
                return Ok(engine);
            }
            if let Some(rest) = line.strip_prefix("INFO ") {
                // `parse_info_line_checked` (card_lease.py:100-114): `k=v` only (no `sep` or an
                // empty `k` is skipped), the first of a duplicated key wins, `int(v)` unless a
                // bare `-`.
                for part in rest.split_whitespace() {
                    let (key, value) = match part.split_once('=') {
                        Some((k, v)) => (k, v),
                        None => continue,
                    };
                    if key.is_empty() || engine.info.contains_key(key) {
                        continue;
                    }
                    let value = if value != "-" && is_info_digits(value) {
                        serde_json::Value::from(value.parse::<i64>().unwrap_or(0))
                    } else {
                        serde_json::Value::from(value)
                    };
                    if key == "version" {
                        engine.version = Some(value.as_str().unwrap_or("").to_string());
                    }
                    engine.info.insert(key.to_string(), value);
                }
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "engine exited before READY",
        ))
    }

    /// `generate()` (server.py:3277): `GEN <max_new><keys> <ids csv>`; `None` max_new asks for
    /// the rest of the window (`GEN -1`). `embeddings` (server.py:3427) swaps the id list for
    /// the combined `.sve` file a vision request wrote (`GENI <max_new><keys> <path>`).
    pub async fn generate(
        &mut self,
        max_new: Option<i64>,
        keys: &str,
        ids: &[u32],
        embeddings: Option<&Path>,
    ) -> std::io::Result<()> {
        let line = gen_line(max_new, keys, ids, embeddings);
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await
    }

    /// The next protocol line: `T id`, `PP read total ms tok_s`, `RESUME n`, `DONE ...`, `ERR msg`.
    /// Unrecognized lines (`LP ...`, blanks - anything `parse_line` returns `None` for) are
    /// skipped, like the Python reader's `continue` (`generate()` server.py:3328): only a real
    /// EOF yields `None`. Returning `None` for a stray line faked "the engine exited" (500)
    /// while the engine kept running and served the next request warm.
    pub async fn next(&mut self) -> std::io::Result<Option<Event>> {
        while let Some(line) = self.lines.next_line().await? {
            if let Some(ev) = parse_line(&line) {
                return Ok(Some(ev));
            }
        }
        Ok(None)
    }

    /// The next raw line, for the control answers `parse_line` does not surface (`VRAM k=v`,
    /// `EVICTED ...`, `EVICT_STATUS ...`, `SLEEP k=v`, `WAKE k=v`); `None` at EOF.
    pub async fn next_line(&mut self) -> std::io::Result<Option<String>> {
        self.lines.next_line().await
    }
}

/// One protocol line -> an event (`T id`, `PP read total ms tok_s`, `RESUME n`, `DONE ...`,
/// `BADM <slot> <flag>`, `YIELDED <slot> <tokens>`, `ERR msg`); other lines (LP, ...) are `None`.
pub fn parse_line(line: &str) -> Option<Event> {
    let mut it = line.split(' ');
    match it.next().unwrap_or("") {
        "T" => it.next().and_then(|v| v.parse().ok()).map(Event::Token),
        "PP" => {
            let read = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            let total = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
            let ms = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let tok_s = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            Some(Event::Progress {
                read,
                total,
                ms,
                tok_s,
            })
        }
        "RESUME" => it.next().and_then(|v| v.parse().ok()).map(Event::Reused),
        "DONE" => {
            let f: Vec<&str> = line.split_whitespace().collect();
            let num = |i: usize| f.get(i).and_then(|v| v.parse().ok()).unwrap_or(0);
            let flt = |i: usize| f.get(i).and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let opt = |i: usize| f.get(i).and_then(|v| v.parse().ok());
            // _parse_done's gates (server.py:2092-2107): each field only when the line reaches it
            let (drafts_accepted, drafts_offered, reused) = if f.len() >= 9 {
                (opt(6), opt(7), opt(8))
            } else {
                (None, None, None)
            };
            let (hits, lookups) = if f.len() >= 11 {
                (opt(9), opt(10))
            } else {
                (None, None)
            };
            let (ram_blobs, file_blobs, file_mb) = if f.len() >= 14 {
                (opt(11), opt(12), f.get(13).and_then(|v| v.parse().ok()))
            } else {
                (None, None, None)
            };
            let prompt_read = if f.len() >= 15 { opt(14) } else { None };
            let offloaded = if f.len() >= 16 { opt(15) } else { None };
            Some(Event::Done(EngineInfo {
                generated: num(1),
                prompt_tokens: num(2),
                prompt_ms: flt(3),
                decode_ms: flt(4),
                finish: f.get(5).copied().unwrap_or("stop").to_string(),
                drafts_accepted,
                drafts_offered,
                reused,
                hits,
                lookups,
                ram_blobs,
                file_blobs,
                file_mb,
                prompt_read,
                offloaded,
            }))
        }
        "BADM" => {
            // f[2] == "1": the guard fired with a continue flag (server.py:2326-2327)
            let f: Vec<&str> = line.split_whitespace().collect();
            Some(Event::BadM {
                flag: f.len() >= 3 && f[2] == "1",
            })
        }
        "YIELDED" => {
            // <slot> may carry a '-', <tokens> never does (server.py:2331-2333)
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() >= 3 && is_signed_digits(f[1]) && is_digits(f[2]) {
                Some(Event::Yielded {
                    slot: f[1].parse().ok()?,
                    tokens: f[2].parse().ok()?,
                })
            } else {
                None
            }
        }
        "ERR" => Some(Event::Error(
            line.get(4..).unwrap_or("engine error").to_string(),
        )),
        _ => None, // LP and other lines this port does not surface yet
    }
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit())
}

fn is_signed_digits(s: &str) -> bool {
    is_digits(s.trim_start_matches('-')) // Python's lstrip("-") drops every leading '-'
}

/// The `GEN <max_new><keys> id,id,...\n` line (server.py:3277): one pre-reserved buffer with
/// digits appended in place. `map(to_string).collect().join(",")` allocated one `String` per
/// id: measured 2.5 ms for a 128K-token prompt, this builds it in 0.74 ms.
/// `embeddings` is server.py:3427's `GENI {max_new}{keys} {embeddings}` head: the combined
/// `.sve` file names the prompt, and the ids still follow it (`{head} {ids}`, server.py:3436).
/// The engine needs the space after the path to end `emb_path` (`parse_gen_keys`,
/// include/strata/program/gen_keys.hpp:227-231); without the id tail `emb_path` stays empty and
/// `generate.cpp:15895` answers `ERR bad request: max_new`. The GENI path ignores the ids' values.
fn gen_line(max_new: Option<i64>, keys: &str, ids: &[u32], embeddings: Option<&Path>) -> String {
    let head = match embeddings {
        Some(_) => format!("GENI {}", max_new.unwrap_or(-1)),
        None => format!("GEN {}", max_new.unwrap_or(-1)),
    };
    let mut line = String::with_capacity(
        head.len()
            + keys.len()
            + match embeddings {
                Some(p) => p.as_os_str().len() + 2,
                None => 0,
            }
            + ids.len() * 11
            + 2,
    );
    line.push_str(&head);
    line.push_str(keys);
    line.push(' ');
    if let Some(p) = embeddings {
        line.push_str(&p.to_string_lossy());
        line.push(' ');
    }
    for (k, id) in ids.iter().enumerate() {
        if k > 0 {
            line.push(',');
        }
        push_u32(&mut line, *id);
    }
    line.push('\n');
    line
}

/// Appends `v`'s decimal digits to `s` (no leading zeros, no allocation).
fn push_u32(s: &mut String, v: u32) {
    let mut buf = [0u8; 10];
    let mut p = 10;
    let mut v = v;
    loop {
        p -= 1;
        buf[p] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    s.push_str(std::str::from_utf8(&buf[p..]).expect("digits are ASCII"));
}

impl Engine {
    /// `_send` (server.py:2295-2301): write one line + `\n`, flush; a dead pipe surfaces as an IO
    /// error (the Python side raises `EngineDied` from the `OSError`).
    async fn send_line(&mut self, text: &str) -> std::io::Result<()> {
        self.stdin.write_all(format!("{text}\n").as_bytes()).await?;
        self.stdin.flush().await
    }

    /// `vram()` (server.py:1777): `VRAM` (back to the start's reserve) or `VRAM <mib>`; the caller
    /// reads the engine's `VRAM k=v...` answer on `next()` like any other control reply.
    pub async fn vram(&mut self, reserve_mib: Option<i64>) -> std::io::Result<()> {
        self.send_line(&format!(
            "VRAM{}",
            reserve_mib.map(|m| format!(" {m}")).unwrap_or_default()
        ))
        .await
    }

    /// `cache_evict()` (server.py:1817): `EVICT <keep_prefix> <evict_until>`; answer `EVICTED ...`.
    pub async fn evict(&mut self, keep_prefix: i64, evict_until: i64) -> std::io::Result<()> {
        self.send_line(&format!("EVICT {keep_prefix} {evict_until}"))
            .await
    }

    /// `evict_status()` (server.py:1848): `EVICT_STATUS`; answer `EVICT_STATUS ...` (read-only,
    /// answers even with no live session).
    pub async fn evict_status(&mut self) -> std::io::Result<()> {
        self.send_line("EVICT_STATUS").await
    }

    /// `arena_drop()` (server.py:1749): `ARENA DROP <mib> <path>`; answer `ARENA k=v...`.
    pub async fn arena_drop(&mut self, mib: i64, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("ARENA DROP {mib} {path}")).await
    }

    /// `helper()` (server.py:1892): `HELPER on|off`; answer `HELPER ... k=v...`.
    pub async fn helper(&mut self, on: bool) -> std::io::Result<()> {
        self.send_line(&format!("HELPER {}", if on { "on" } else { "off" }))
            .await
    }

    /// `sleep()` (server.py:1920): `SLEEP <level>` (engines advertising `INFO deep_sleep=1`).
    pub async fn sleep(&mut self, level: i64) -> std::io::Result<()> {
        self.send_line(&format!("SLEEP {level}")).await
    }

    /// `wake()` (server.py:1951): `WAKE` after `SLEEP`.
    pub async fn wake(&mut self) -> std::io::Result<()> {
        self.send_line("WAKE").await
    }

    /// `encode()` (server.py:1986): `ENCODE <ids file> <states file>`.
    pub async fn encode_cmd(&mut self, ids_path: &str, out_path: &str) -> std::io::Result<()> {
        self.send_line(&format!("ENCODE {ids_path} {out_path}"))
            .await
    }

    /// `_session_command("save")` (server.py:3497): `SAVE <path>`; answer `SAVED`.
    pub async fn save(&mut self, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("SAVE {path}")).await
    }

    /// `_session_command("restore")` (server.py:3497): `RESTORE <path>`; answer `RESTORED`.
    pub async fn restore(&mut self, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("RESTORE {path}")).await
    }

    /// The batched encode/`BGEN` send (server.py:2024): `f"{head} {pairs}\n"` with the head
    /// (`BGEN <slot> <left><keys><pf>`, `ENCB <max> <min>`, ...) and the space-joined pairs built
    /// by the caller; `generate()` above stays the one-at-a-time `GEN` path.
    pub async fn generate_batched(&mut self, head: &str, pairs: &str) -> std::io::Result<()> {
        self.send_line(&format!("{head} {pairs}")).await
    }

    /// `cancel()` (server.py:2302): `STOP`, then the caller drains until `DONE`.
    pub async fn cancel(&mut self) -> std::io::Result<()> {
        self.stdin.write_all(b"STOP\n").await?;
        self.stdin.flush().await
    }

    /// `shutdown()` (line_process.py:169): `QUIT`, SIGTERM (drain GPU queues), SIGKILL after a grace.
    pub async fn shutdown(&mut self) {
        let _ = self.stdin.write_all(b"QUIT\n").await;
        let _ = self.stdin.flush().await;
        if let Some(pid) = self.child.id() {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        }
        for _ in 0..100 {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => tokio::time::sleep(std::time::Duration::from_millis(100)).await,
                Err(_) => return,
            }
        }
        let _ = self.child.start_kill();
    }
}

/// A line-delimited JSON peer (the textkit sidecar): one request line in, one reply line out.
pub struct LinePeer {
    stdin: ChildStdin,
    lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    pub child: Child,
}

impl LinePeer {
    pub async fn spawn(program: &str, args: &[String]) -> std::io::Result<Self> {
        let mut cmd = Command::new(program);
        cmd.args(args);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        Ok(LinePeer {
            stdin,
            lines: BufReader::new(stdout).lines(),
            child,
        })
    }

    pub async fn request(&mut self, req: &Value) -> std::io::Result<Value> {
        let line = format!("{}\n", serde_json::to_string(req).unwrap());
        self.stdin.write_all(line.as_bytes()).await?;
        self.stdin.flush().await?;
        while let Some(line) = self.lines.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str(&line) {
                Ok(v) => return Ok(v),
                Err(_) => continue, // a stray log line: skip, like the Python sidecar reader
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "sidecar exited",
        ))
    }

    pub async fn quit(&mut self) {
        let _ = self.stdin.write_all(b"{\"op\": \"quit\"}\n").await;
        let _ = self.stdin.flush().await;
        let _ = self.child.wait().await;
    }
}

/// `KEEP_CKPT_KEY` (server.py:131): internal keep-flag that also forces `ckpt=0`.
const KEEP_CKPT_KEY: &str = "_xestrata_keep_ckpt";

/// `isinstance(x, (int, float)) and not isinstance(x, bool)` (serde's `Number` excludes `Bool`/`Null`).
fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

/// `isinstance(x, int) and not isinstance(x, bool)`: serde parses `5` as an integer and `5.0` as a float.
fn int(v: Option<&Value>) -> Option<i64> {
    v.and_then(Value::as_i64)
}

/// Python's `float(v)!r` (server.py:2121 etc.): the shortest round-trip digits, always with a '.'.
/// (Rust prints `1e16` positionally where Python uses `1e+16`; both parse to the same double.)
fn py_float(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || !v.is_finite() {
        s
    } else {
        format!("{s}.0")
    }
}

/// C's `%g` at Python's default precision 6 (logit_bias.py:111's `f"{b:g}"`).
fn py_g(v: f64) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let sci = format!("{v:.5e}");
    let (mant, exp) = sci.split_once('e').expect("lower-exp");
    let x: i32 = exp.parse().expect("lower-exp exponent");
    if x < -4 || x >= 6 {
        // Python writes the exponent sign and at least two digits: 1e-05, 1e+16
        return format!(
            "{}e{:+03}",
            mant.trim_end_matches('0').trim_end_matches('.'),
            x
        );
    }
    format!("{v:.prec$}", prec = (5 - x).max(0) as usize)
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

/// Python truthiness of a JSON value (the `if sgt.get("allow")` guards, server.py:2270-2272).
fn is_truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `str(value)` for the `script_table`/`script_allow` f-strings (scalars only).
fn json_str_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => n.to_string(),
        Value::Null => "None".to_string(),
        Value::Array(_) | Value::Object(_) => v.to_string(),
    }
}

const B64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// `base64.b64encode` (server.py:2263): standard alphabet, `=` padding.
fn b64(data: &[u8]) -> String {
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let n = (chunk[0] as u32) << 16
            | (chunk.get(1).copied().unwrap_or(0) as u32) << 8
            | chunk.get(2).copied().unwrap_or(0) as u32;
        out.push(B64_CHARS[(n >> 18 & 63) as usize] as char);
        out.push(B64_CHARS[(n >> 12 & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_CHARS[(n >> 6 & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_CHARS[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// `top_logprobs()` (server.py:9880): the K of `logprobs=K`, or None when the request did not ask.
fn top_logprobs(req: &Value) -> Option<i64> {
    match req.get("logprobs") {
        Some(Value::Bool(true)) => Some(
            int(req.get("top_logprobs"))
                .map(|k| k.max(0).min(20))
                .unwrap_or(0),
        ),
        Some(v) => int(Some(v)).filter(|n| *n >= 0).map(|n| n.min(20)),
        None => None,
    }
}

/// `allowed_ids()` (server.py:9892): the ids a caller named, or [].
fn allowed_ids(req: &Value) -> Vec<i64> {
    match req.get("allowed_token_ids") {
        Some(Value::Array(ids)) => ids
            .iter()
            .filter_map(|x| int(Some(x)))
            .filter(|x| *x >= 0)
            .collect(),
        _ => Vec::new(),
    }
}

/// `projection_key()` (server.py:2279-2286): `cvec=0|1` from `refusal_removal`, else the legacy
/// alias `experimental_speed_projection`; absent = no key.
fn projection_key(sampling: &Value) -> String {
    let mut on = sampling.get("refusal_removal");
    if !matches!(on, Some(Value::Bool(_))) {
        on = sampling.get("experimental_speed_projection");
    }
    match on {
        Some(Value::Bool(b)) => format!(" cvec={}", if *b { 1 } else { 0 }),
        _ => String::new(),
    }
}

/// `logit_bias._normalize(value, None)` (logit_bias.py:13-51): the validated (id, bias) pairs.
/// A Python `ValueError` (bad id/bias/duplicate) becomes `None`: this port's fixed `String`
/// signature cannot propagate it, and the serve layer validates requests separately
/// (`logit_bias.validate_request`, logit_bias.py:115).
pub(crate) fn normalize_logit_bias(value: &Value) -> Option<Vec<(i64, f64)>> {
    if value.is_null() {
        return Some(Vec::new());
    }
    // `isinstance(value, dict): entries = value.items()`: each dict entry becomes the
    // `[key, bias]` pair below; a list already carries the pairs (`pairs = True`).
    let (entries, pairs): (Vec<Value>, bool) = match value {
        Value::Object(map) => (
            map.iter().map(|(k, v)| serde_json::json!([k, v])).collect(),
            false,
        ),
        Value::Array(list) => (list.clone(), true),
        _ => return None, // expected an object or a list of [token_id, bias] pairs
    };
    let mut out: Vec<(i64, f64)> = Vec::new();
    for entry in entries {
        let arr = match entry {
            Value::Array(a) if a.len() == 2 => a,
            _ => return None, // each entry must be [token_id, bias]
        };
        let token = match &arr[0] {
            // re.fullmatch(r"[0-9]+", str(token)): a str of digits, or a non-negative integer
            Value::String(s) if is_digits(s) => s.parse().ok()?,
            Value::Number(n) => match n.as_i64() {
                Some(i) if i >= 0 && i <= 2147483647 => i,
                _ => return None, // non-integer, negative, or outside int32
            },
            _ => return None, // bool or any other type
        };
        if out.iter().any(|(t, _)| *t == token) {
            return None; // duplicate token ID
        }
        // false in a [id, bias] pair list is a ban: -100.0 (logit_bias.py:36)
        let bias = if pairs && matches!(&arr[1], Value::Bool(false)) {
            -100.0
        } else {
            num(Some(&arr[1]))? // bool or string biases raise; finite -100..100 checked below
        };
        if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
            return None;
        }
        out.push((token, bias));
    }
    Some(out)
}

/// `logit_bias.engine_key()` (logit_bias.py:106-112): ` logit_bias=<id>:<%g>,...` sorted by id.
pub(crate) fn logit_bias_key(value: Option<&Value>) -> String {
    let Some(entries) = value.and_then(normalize_logit_bias) else {
        return String::new();
    };
    logit_bias_entries_key(entries)
}

/// The same key for entries the serve layer merged itself (`run_gen`'s `tool_ban_ids`
/// merge, server.py:9380-9389): sorted by id, `%g` biases, empty list -> no key.
pub(crate) fn logit_bias_entries_key(mut entries: Vec<(i64, f64)>) -> String {
    if entries.is_empty() {
        return String::new();
    }
    entries.sort_by_key(|(i, _)| *i); // sorted(entry[0].items()): ids are unique, so the key decides
    format!(
        " logit_bias={}",
        entries
            .iter()
            .map(|(i, b)| format!("{i}:{}", py_g(*b)))
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// The ` GEN` key string for a request: the startup defaults, the head boundary and the phase ids
/// merged under it first (`sampling::merged_sampling`, server.py:8356/8415-8427/8495).
pub fn sampling_keys(req: &Value) -> String {
    sampling_keys_dict(&crate::sampling::merged_sampling(req))
}

/// `StrataEngine.sampling_keys` (server.py:2176-2347): the ` GEN` line's key string for a
/// sampling dict, in the oracle's exact order with the same guards - the sampling core, the
/// `sampled_on`-gated thinking keys and phase ids, the loop/tune/logprobs/ckpt/image/pin/head/
/// grammar/script/wss/flex keys, `cvec=0|1` and `logit_bias=`.
pub fn sampling_keys_dict(sampling: &Value) -> String {
    let req = sampling;
    let mut keys = String::new();
    let t = num(req.get("temperature"));
    if let Some(v) = t {
        if v > 0.0 {
            keys += &format!(" temperature={}", py_float(v));
        }
    }
    if let Some(v) = num(req.get("top_p")) {
        if v < 1.0 {
            keys += &format!(" top_p={}", py_float(v));
        }
    }
    if let Some(tk) = int(req.get("top_k")) {
        if tk >= 0 {
            // the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += &format!(" top_k={}", if (1..=64).contains(&tk) { tk } else { 64 });
        }
    }
    if let Some(v) = num(req.get("min_p")) {
        if v > 0.0 && v <= 1.0 {
            keys += &format!(" min_p={}", py_float(v));
        }
    }
    let rp = num(req.get("repetition_penalty"));
    let pf = num(req.get("frequency_penalty"));
    let pp = num(req.get("presence_penalty"));
    let sampled_on = t.map(|v| v > 0.0).unwrap_or(false);
    let tpp = if sampled_on {
        num(req.get("think_penalty_present"))
    } else {
        None
    };
    let think_pp_on = tpp.map(|v| v > 0.0).unwrap_or(false);
    let rp_on = rp.map(|v| v != 1.0).unwrap_or(false);
    let pf_on = pf.map(|v| v != 0.0).unwrap_or(false);
    let pp_on = pp.map(|v| v != 0.0).unwrap_or(false);
    if rp_on {
        keys += &format!(" penalty_repeat={}", py_float(rp.unwrap()));
    }
    if pf_on {
        keys += &format!(" penalty_freq={}", py_float(pf.unwrap()));
    }
    if pp_on {
        keys += &format!(" penalty_present={}", py_float(pp.unwrap()));
    }
    if rp_on || pf_on || pp_on || think_pp_on {
        // a penalty without a window counts over nothing: the engine's default is the last 64 tokens
        match int(req.get("penalty_last_n")) {
            Some(n) if n > 0 => keys += &format!(" penalty_last_n={n}"),
            _ => keys += " penalty_last_n=64",
        }
    }
    if sampled_on {
        if let Some(v) = num(req
            .get("thinking_temperature")
            .or_else(|| req.get("think_temperature")))
        {
            if v >= 0.0 {
                keys += &format!(" think_temperature={}", py_float(v));
            }
        }
        if let Some(v) = num(req.get("think_top_p")) {
            if v > 0.0 && v <= 1.0 {
                keys += &format!(" think_top_p={}", py_float(v));
            }
        }
        if let Some(v) = tpp {
            if v >= 0.0 {
                keys += &format!(" think_penalty_present={}", py_float(v));
            }
        }
        if let Some(v) = num(req.get("tool_temperature")) {
            if v >= 0.0 {
                keys += &format!(" tool_temperature={}", py_float(v));
            }
        }
        for pkey in [
            "phase_think_ids",
            "phase_ans_ids",
            "phase_tool_ids",
            "phase_end_ids",
        ] {
            match req.get(pkey) {
                Some(Value::Array(list)) => {
                    let csv: Vec<String> = list
                        .iter()
                        .filter_map(|x| int(Some(x)))
                        .filter(|x| *x >= 0)
                        .map(|x| x.to_string())
                        .collect();
                    if !csv.is_empty() {
                        keys += &format!(" {pkey}={}", csv.join(","));
                    }
                }
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    keys += &format!(" {pkey}={}", s.trim())
                }
                _ => {}
            }
        }
        if matches!(req.get("edt"), Some(Value::Bool(true))) {
            keys += " edt=1";
            for ekey in ["edt_min", "edt_max", "edt_kref"] {
                if let Some(v) = num(req.get(ekey)) {
                    if v > 0.0 {
                        keys += &format!(" {ekey}={}", py_float(v));
                    }
                }
            }
        }
    }
    if let Some(n) = int(req.get("no_repeat_ngram_size")) {
        if n >= 2 {
            keys += &format!(" no_repeat_ngram_size={n}");
        }
    }
    if let Some(s) = int(req.get("seed")) {
        if s > 0 {
            keys += &format!(" seed={s}");
        }
    }
    if matches!(req.get("strata_route_prior"), Some(Value::Bool(false))) {
        // the loop guard saw a loop: route exactly from here on
        keys += " route_prior=0";
    }
    // "xestrata_draft": this request's drafter under the engine's --draft auto (a new field: no strata_ name)
    if let Some(Value::String(dr)) = req.get("xestrata_draft") {
        if matches!(
            dr.as_str(),
            "mtp" | "dflash2" | "dfly2" | "df2" | "auto" | "off"
        ) {
            keys += &format!(" draft={dr}");
        }
    }
    if let Some(lp) = int(req
        .get("xestrata_loop_passes")
        .or_else(|| req.get("loop_passes")))
    {
        if lp >= 1 {
            keys += &format!(" loop_passes={lp}");
        }
    }
    if let Some(v) = num(req.get("loop_cd_omega")) {
        keys += &format!(" loop_cd_omega={}", py_float(v));
    }
    if let Some(Value::Bool(b)) = req.get("loop_cd_thinking") {
        keys += &format!(" loop_cd_thinking={}", if *b { 1 } else { 0 });
    }
    // setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
    if let Some(Value::Object(tune)) = req.get("strata_tune") {
        for k in ["pcie_frac", "spec_min_p"] {
            if let Some(v) = num(tune.get(k)) {
                if (0.0..=1.0).contains(&v) {
                    keys += &format!(" {k}={}", py_float(v));
                }
            }
        }
        // --aux-cpus for this request: true/false or 1/0; anything else is not sent
        match tune.get("aux_cpus") {
            Some(Value::Bool(b)) => keys += &format!(" aux_cpus={}", if *b { 1 } else { 0 }),
            Some(v) => {
                if let Some(f) = num(Some(v)) {
                    if f == 0.0 || f == 1.0 {
                        keys += &format!(" aux_cpus={}", f as i64);
                    }
                }
            }
            None => {}
        }
    }
    if let Some(k) = top_logprobs(req) {
        keys += &format!(" logprobs={k}");
        let ids = allowed_ids(req);
        if !ids.is_empty() {
            // only these ids are printed (upstream 9ea044962, #3200); renormalised in LogprobEntries
            keys += &format!(
                " allowed={}",
                ids.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
    // "strata_checkpoint": false - a one-shot call whose turn no later request extends (#830);
    // "_xestrata_keep_ckpt": true - keep the slot's prompt-end checkpoint on a later pass. Absent = as before.
    if matches!(req.get("strata_checkpoint"), Some(Value::Bool(false)))
        || matches!(req.get(KEEP_CKPT_KEY), Some(Value::Bool(true)))
    {
        keys += " ckpt=0";
    }
    // #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them
    if let Some(Value::Array(ik)) = req.get("strata_img_keys") {
        if !ik.is_empty()
            && ik.iter().all(|k| {
                matches!(k, Value::String(s) if !s.is_empty()
                && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)))
            })
        {
            keys += &format!(
                " img_keys={}",
                ik.iter()
                    .map(|k| k.as_str().unwrap())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
    // "strata_prefix" (resolved to {"tokens": N}): the engine pins the checkpoint at N. Absent = as before.
    if let Some(Value::Object(prefix)) = req.get("strata_prefix") {
        if let Some(pn) = int(prefix.get("tokens")) {
            if pn > 0 {
                keys += &format!(" pin={pn}");
            }
        }
    }
    // system prompt / tool definitions head boundary -> the engine protects head KV outside LRU slots
    if let Some(hn) = int(req.get("xestrata_head_tokens")) {
        if hn > 0 {
            keys += &format!(" head={hn}");
        }
    }
    // "strata_grammar" (Service.attach_grammar): the reply follows this grammar (src/core/grammar.cpp)
    if let Some(grammar @ Value::Object(_)) = req.get("strata_grammar") {
        keys += &format!(
            " grammar={}",
            b64(serde_json::to_string(grammar).unwrap().as_bytes())
        );
    }
    // the script guard's table (serve/script_guard.py; src/core/script_guard.hpp), its path in hex (spaces)
    if let Some(sgt @ Value::Object(_)) = req.get("strata_script") {
        let table = sgt.get("table").unwrap_or(&Value::Null);
        keys += &format!(
            " script_table={}",
            json_str_of(table)
                .as_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        );
        if is_truthy(sgt.get("allow")) {
            keys += &format!(" script_allow={}", json_str_of(sgt.get("allow").unwrap()));
        }
        if is_truthy(sgt.get("pending")) {
            keys += &format!(
                " script_pending={}",
                json_str_of(sgt.get("pending").unwrap())
            );
        }
        if is_truthy(sgt.get("code")) {
            keys += " script_code=1";
        }
        if is_truthy(sgt.get("alt")) {
            keys += " script_alt=1";
        }
    }
    if let Some(Value::String(ws)) = req.get("wss_scale") {
        if ws.trim().eq_ignore_ascii_case("auto") {
            keys += " wss_scale=auto";
        }
    } else if let Some(v) = num(req.get("wss_scale")) {
        if v >= 0.0 {
            keys += &format!(" wss_scale={}", py_float(v));
        }
    }
    if let Some(v) = int(req.get("wss_seed")) {
        if v >= 0 {
            keys += &format!(" wss_seed={v}");
        }
    }
    if let Some(v) = num(req.get("flex_lambda")) {
        if v > 0.0 {
            keys += &format!(" flex_lambda={}", py_float(v));
            if let Some(a) = num(req.get("flex_alpha")) {
                if a > 0.0 && a <= 1.0 {
                    keys += &format!(" flex_alpha={}", py_float(a));
                }
            }
            if let Some(mt) = int(req.get("flex_max_tokens")) {
                if mt >= 0 {
                    keys += &format!(" flex_max_tokens={mt}");
                }
            }
            match req.get("flex_neg_ids") {
                Some(Value::Array(list)) if !list.is_empty() => {
                    let pts: Vec<String> = list
                        .iter()
                        .filter_map(|x| int(Some(x)))
                        .filter(|x| *x >= 0)
                        .map(|x| x.to_string())
                        .collect();
                    if !pts.is_empty() {
                        keys += &format!(" flex_neg_ids={}", pts.join(","));
                    }
                }
                Some(Value::String(s)) if !s.trim().is_empty() => {
                    keys += &format!(" flex_neg_ids={}", s.trim())
                }
                _ => {}
            }
        }
    }
    keys + &projection_key(req) + &logit_bias_key(req.get("logit_bias"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gen_line_matches_the_engine_contract() {
        assert_eq!(gen_line(None, "", &[1, 23, 456], None), "GEN -1 1,23,456\n");
        assert_eq!(
            gen_line(Some(5), " temp=0.7", &[0, u32::MAX], None),
            "GEN 5 temp=0.7 0,4294967295\n"
        );
        // empty ids: "{head}{keys} \n" (the old join("") parity, server.py:3277)
        assert_eq!(gen_line(None, "", &[], None), "GEN -1 \n");
        // `:3427`+`:3436`: the GENI head names the combined embeddings file, then the ids follow
        // it (the engine ends emb_path at the space before them).
        assert_eq!(
            gen_line(
                Some(128),
                " temperature=0.7 img_keys=ab12,cd34",
                &[1, 23],
                Some(Path::new("/tmp/vision/req-abc123.sve"))
            ),
            "GENI 128 temperature=0.7 img_keys=ab12,cd34 /tmp/vision/req-abc123.sve 1,23\n"
        );
    }

    /// A stray non-protocol line on the engine's stdout (an `LP ...`, a blank) must not
    /// end the stream: the Python reader `continue`s past it (`generate()`
    /// server.py:3328) and only a real EOF is `None`. Returning `None` for a stray line
    /// is what answered "500 the engine exited" while the engine kept serving the next
    /// request warm (session 01a2b321, 01:14:40).
    #[tokio::test(flavor = "multi_thread")]
    async fn next_skips_unrecognized_lines() {
        // `tests/fake_strata_engine.sh` prints `READY 0`, an `LP x` line, a blank
        // and `T 5`: the two stray lines must not end the stream.
        let fake = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_strata_engine.sh");
        let mut engine = Engine::spawn(fake, &[], None, &[]).await.expect("spawn");
        assert_eq!(engine.max_context, 0);
        match engine.next().await.expect("read") {
            Some(Event::Token(t)) => assert_eq!(t, 5),
            other => panic!("expected Token(5), got {other:?}"),
        }
    }
}
