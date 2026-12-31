// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `StrataEngine` bridge (serve/server.py:1889): `xestrata-engine --serve`, `GEN` in, `T`/`PP`/
//! `RESUME`/`DONE`/`ERR` out. One generation in flight (the non-batch path); shutdown sends
//! `QUIT`, then SIGTERM (the engine drains its GPU queues), then SIGKILL (line_process.py:169).

use std::path::Path;
use std::process::Stdio;

use serde_json::{json, Value};
use std::sync::Arc;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{mpsc, Mutex as AsyncMutex};

#[derive(Debug, PartialEq, Clone)]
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
    /// `BT <slot> <id>`: one generated token of a batch slot (`_pump` server.py:1651 routes it to
    /// that slot's `slot_q`; the drive reads `f[2]` server.py:3105-3108).
    Bt {
        slot: i64,
        id: u32,
    },
    /// `BDONE <slot> <generated> <finish> <decode_ms>`: a batch slot finished (`_apply_bdone`
    /// server.py:2451-2458 reads `f[2]`/`f[3]`/`f[4]`; `f[3:4] == ["nonfinite"]` server.py:2517
    /// drops the slot's state, surfaced as `finish = "nonfinite"`).
    Bdone {
        slot: i64,
        generated: Option<i64>,
        finish: String,
        decode_ms: Option<f64>,
    },
    /// `LP <lp> [id:lp ...]`: the engine's raw full-vocabulary natural logprobs beside the
    /// `T <id>` token before it (`StrataEngine._pump` server.py:1657-1658). `next()` ignores
    /// it (its `parse_line` returns `None`); `next_lp()` surfaces it so `run_gen` can keep it
    /// beside the token's id for `LogprobEntries`.
    Lp(String),
}

/// `v.lstrip("-").isdigit()` (card_lease.py:113): digits after leading `-` signs.
fn is_info_digits(s: &str) -> bool {
    let t = s.trim_start_matches('-');
    !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit())
}

/// The one stdout reader (`_pump`, server.py:1626-1679): `BT`/`BDONE` lines are routed to
/// their slot's own queue (`slot_q[slot]`, :1634-1638) and every other line to the control
/// queue (:1676), so a batched request reads its slot's `BT` lines while another request
/// holds the control lines. The task starts after `READY` (:1508) and owns stdout from then
/// on; EOF sends the `None` sentinel on every queue (:1672-1679).
pub struct Engine {
    child: Arc<std::sync::Mutex<Child>>,
    stdin: AsyncMutex<ChildStdin>,
    ctl_tx: mpsc::Sender<Option<String>>,
    ctl_rx: AsyncMutex<mpsc::Receiver<Option<String>>>,
    /// `slot_q` (server.py:1634): one queue per `INFO batch_slots` slot; empty on the
    /// non-batch path, exactly the oracle's `and slot_q:` routing guard.
    /// `_pump`'s per-slot queues (`slot_q`, server.py:1634-1638): `BT <slot> ...`/`BDONE
    /// <slot> ...` lines routed by slot number; the `None` sentinel on EOF (:1672-1679).
    /// `AppState.slot_rx` mirrors this list so a drive can read a slot without taking the
    /// engine lock (the oracle's `slot_q[slot].get(timeout=10)` holds no lock).
    pub slot_rx: Vec<Arc<AsyncMutex<mpsc::Receiver<Option<String>>>>>,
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
        let mut lines = BufReader::new(stdout).lines();
        let (ctl_tx, ctl_rx) = mpsc::channel::<Option<String>>(64);
        let mut engine = Engine {
            child: Arc::new(std::sync::Mutex::new(child)),
            stdin: AsyncMutex::new(stdin),
            ctl_tx,
            ctl_rx: AsyncMutex::new(ctl_rx),
            slot_rx: Vec::new(),
            version: None,
            max_context: 0,
            info: serde_json::Map::new(),
        };
        // start-up: "servers before 0.1.8 skip unknown lines until READY" (line_process.py).
        while let Some(line) = lines.next_line().await? {
            if let Some(rest) = line.strip_prefix("READY") {
                // `READY <max_context> [flags]` (server.py:1456): the number is the context to plan against
                let head = rest.split_whitespace().next();
                engine.max_context = head.and_then(|v| v.parse().ok()).unwrap_or(0);
                // `self.batch = int(self.info.get("batch_slots") or 0)` (server.py:1565): the
                // start-up INFO lines are read, so `_pump` (:1626-1679) can route BT/BDONE.
                let batch = engine
                    .info
                    .get("batch_slots")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0)
                    .max(0) as usize;
                let (slot_txs, slot_rxs): (Vec<_>, Vec<_>) = (0..batch)
                    .map(|_| mpsc::channel::<Option<String>>(64))
                    .unzip();
                engine.slot_rx = slot_rxs
                    .into_iter()
                    .map(|rx| Arc::new(AsyncMutex::new(rx)))
                    .collect();
                // `_pump` starts after READY (:1508) and owns stdout from then on. The FATAL
                // prefixes (`FATAL_PREFIXES`, :1151) end the engine (:1640-1646); EOF sends
                // the `None` sentinel on the control queue and every slot queue (:1672-1679).
                let child_for_pump = Arc::clone(&engine.child);
                let ctl_tx = engine.ctl_tx.clone();
                tokio::spawn(async move {
                    while let Ok(Some(line)) = lines.next_line().await {
                        if line.starts_with("ERR verify") {
                            let _ = child_for_pump.lock().unwrap().start_kill();
                            break;
                        }
                        // `if line.startswith(("BT ", "BDONE ")) and slot_q:` (:1634-1638); an
                        // unparseable or out-of-range slot falls to the control queue like the
                        // oracle's int()/index ValueError does.
                        if !slot_txs.is_empty() {
                            if let Some(rest) = line
                                .strip_prefix("BT ")
                                .or_else(|| line.strip_prefix("BDONE "))
                            {
                                let head = rest.split_whitespace().next().unwrap_or("");
                                if let Ok(slot) = head.parse::<usize>() {
                                    if slot < slot_txs.len()
                                        && slot_txs[slot].send(Some(line.clone())).await.is_err()
                                    {
                                        break;
                                    }
                                    continue;
                                }
                            }
                        }
                        if ctl_tx.send(Some(line)).await.is_err() {
                            break;
                        }
                    }
                    // The `None` EOF sentinel (:1672-1679) MUST be awaited: an un-awaited
                    // `send()` future is dropped without running, so the queue never sees
                    // EOF and every drive's `recv()` blocks forever after the last token.
                    let _ = ctl_tx.send(None).await;
                    for tx in slot_txs {
                        let _ = tx.send(None).await;
                    }
                });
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
        &self,
        max_new: Option<i64>,
        keys: &str,
        ids: &[u32],
        embeddings: Option<&Path>,
    ) -> std::io::Result<()> {
        let line = gen_line(max_new, keys, ids, embeddings);
        let mut stdin = self.stdin.lock().await;
        stdin.write_all(line.as_bytes()).await?;
        stdin.flush().await
    }

    /// `_send("BYIELD")` (server.py:2556): the control-line yield for a batched request
    /// that reserved a slot (`slot_claims.add(slot)` before it).
    pub async fn byield(&self) -> std::io::Result<()> {
        self.send_line("BYIELD").await
    }

    /// `next()` plus the `LP ` line `parse_line` ignores: `run_gen`'s drive needs the
    /// engine's logprob line beside the `T <id>` token before it (`_pump` server.py:1657),
    /// so it reads through this instead of `next()`. Blanks and other stray lines still
    /// `continue` past, and only a real EOF yields `None`.
    pub async fn next_lp(&self) -> std::io::Result<Option<Event>> {
        while let Some(line) = self.next_line().await {
            if let Some(ev) = parse_line_lp(&line) {
                return Ok(Some(ev));
            }
        }
        Ok(None)
    }

    /// The next raw line, for the control answers `parse_line` does not surface (`VRAM k=v`,
    /// `EVICTED ...`, `EVICT_STATUS ...`, `SLEEP k=v`, `WAKE k=v`); `None` at EOF.
    /// The `_pump` control queue (`self.lines`, server.py:1676): `Ok(None)` is the EOF
    /// sentinel (:1672-1679, "the engine exited").
    pub async fn next_line(&self) -> Option<String> {
        // `recv()`' own `None` (the closed queue) and the pump's `None` EOF sentinel
        // (:1672-1679) collapse to one `Option<String>`: a closed queue also means "gone".
        self.ctl_rx.lock().await.recv().await.flatten()
    }

    /// `_send("BSTOP <slot>")` (server.py:3052, :3063, :3231): stop one batch slot; the
    /// engine answers its own `BDONE <slot>` which frees the slot (`_release_slot_when_done`
    /// :2496-2504).
    pub async fn bstop(&self, slot: usize) -> std::io::Result<()> {
        self.send_line(&format!("BSTOP {slot}")).await
    }
}

/// `parse_line` plus the `LP ` line: `Some(Event::Lp(line))` when the line starts with
/// `"LP "` (`_pump` server.py:1654 checks `line.startswith("LP ")`), else `parse_line`'s.
pub fn parse_line_lp(line: &str) -> Option<Event> {
    match parse_line(line) {
        Some(ev) => Some(ev),
        None if line.starts_with("LP ") => Some(Event::Lp(line.to_string())),
        None => None,
    }
}

/// `parse_raw_lp_line` (server.py:10687-10699): one engine `LP <chosen_lp> [id:lp ...]` line
/// as raw full-vocabulary natural logprobs (no renormalisation). `None` when the line has no
/// value field (`len(fields) < 2`), a field does not parse as a number (`int()`/`float()`
/// raising `ValueError`), or a value is not finite: `nan`, MSVC's `-nan(ind)`, a line cut
/// mid-write.
pub fn parse_lp(line: &str) -> Option<(f64, Vec<(i32, f64)>)> {
    let fields: Vec<&str> = line.split_whitespace().collect(); // `line.split()`
    if fields.len() < 2 {
        return None;
    }
    let chosen_lp: f64 = fields[1].parse().ok()?;
    let mut alts: Vec<(i32, f64)> = Vec::with_capacity(fields.len() - 2);
    for x in &fields[2..] {
        // `x.partition(":")` (:10694): the id before the first colon, the value after it;
        // a field with no colon gives `float("")` -> ValueError -> None.
        let (i, v) = x.split_once(':')?;
        alts.push((i.parse().ok()?, v.parse().ok()?));
    }
    if !chosen_lp.is_finite() || !alts.iter().all(|(_, v)| v.is_finite()) {
        return None;
    }
    Some((chosen_lp, alts))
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
        "BT" => {
            // `BT <slot> <id>` (`_pump` :1653 `int(line.split()[1])`, the drive :3108 `int(line.split()[2])`)
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() >= 3 && is_digits(f[1]) && is_digits(f[2]) {
                Some(Event::Bt {
                    slot: f[1].parse().ok()?,
                    id: f[2].parse().ok()?,
                })
            } else {
                None
            }
        }
        "BDONE" => {
            // `_apply_bdone` (server.py:2451-2458): f[2] generated, f[3] finish, f[4] decode_ms;
            // f[3:4] == ["nonfinite"] (:2517) means the engine dropped the slot's state.
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() >= 4 && is_digits(f[1]) {
                Some(Event::Bdone {
                    slot: f[1].parse().ok()?,
                    generated: if is_digits(f[2]) {
                        f[2].parse().ok()
                    } else {
                        None
                    },
                    finish: f[3].to_string(),
                    decode_ms: f.get(4).and_then(|v| v.parse().ok()),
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
    async fn send_line(&self, text: &str) -> std::io::Result<()> {
        let mut stdin = self.stdin.lock().await;
        stdin.write_all(format!("{text}\n").as_bytes()).await?;
        stdin.flush().await
    }

    /// `vram()` (server.py:1777): `VRAM` (back to the start's reserve) or `VRAM <mib>`; the caller
    /// reads the engine's `VRAM k=v...` answer on `next()` like any other control reply.
    pub async fn vram(&self, reserve_mib: Option<i64>) -> std::io::Result<()> {
        self.send_line(&format!(
            "VRAM{}",
            reserve_mib.map(|m| format!(" {m}")).unwrap_or_default()
        ))
        .await
    }

    /// `cache_evict()` (server.py:1817): `EVICT <keep_prefix> <evict_until>`; answer `EVICTED ...`.
    pub async fn evict(&self, keep_prefix: i64, evict_until: i64) -> std::io::Result<()> {
        self.send_line(&format!("EVICT {keep_prefix} {evict_until}"))
            .await
    }

    /// `evict_status()` (server.py:1848): `EVICT_STATUS`; answer `EVICT_STATUS ...` (read-only,
    /// answers even with no live session).
    pub async fn evict_status(&self) -> std::io::Result<()> {
        self.send_line("EVICT_STATUS").await
    }

    /// `arena_drop()` (server.py:1749): `ARENA DROP <mib> <path>`; answer `ARENA k=v...`.
    pub async fn arena_drop(&self, mib: i64, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("ARENA DROP {mib} {path}")).await
    }

    /// `helper()` (server.py:1892): `HELPER on|off`; answer `HELPER ... k=v...`.
    pub async fn helper(&self, on: bool) -> std::io::Result<()> {
        self.send_line(&format!("HELPER {}", if on { "on" } else { "off" }))
            .await
    }

    /// `sleep()` (server.py:1920): `SLEEP <level>` (engines advertising `INFO deep_sleep=1`).
    pub async fn sleep(&self, level: i64) -> std::io::Result<()> {
        self.send_line(&format!("SLEEP {level}")).await
    }

    /// `wake()` (server.py:1951): `WAKE` after `SLEEP`.
    pub async fn wake(&self) -> std::io::Result<()> {
        self.send_line("WAKE").await
    }

    /// `encode()` (server.py:1986): `ENCODE <ids file> <states file>`.
    pub async fn encode_cmd(&self, ids_path: &str, out_path: &str) -> std::io::Result<()> {
        self.send_line(&format!("ENCODE {ids_path} {out_path}"))
            .await
    }

    /// `_session_command("save")` (server.py:3497): `SAVE <path>`; answer `SAVED`.
    pub async fn save(&self, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("SAVE {path}")).await
    }

    /// `_session_command("restore")` (server.py:3497): `RESTORE <path>`; answer `RESTORED`.
    pub async fn restore(&self, path: &str) -> std::io::Result<()> {
        self.send_line(&format!("RESTORE {path}")).await
    }

    /// The batched encode/`BGEN` send (server.py:2024): `f"{head} {pairs}\n"` with the head
    /// (`BGEN <slot> <left><keys><pf>`, `ENCB <max> <min>`, ...) and the space-joined pairs built
    /// by the caller; `generate()` above stays the one-at-a-time `GEN` path.
    pub async fn generate_batched(&self, head: &str, pairs: &str) -> std::io::Result<()> {
        self.send_line(&format!("{head} {pairs}")).await
    }

    /// `cancel()` (server.py:2302): `STOP`, then the caller drains until `DONE`.
    pub async fn cancel(&self) -> std::io::Result<()> {
        let mut stdin = self.stdin.lock().await;
        stdin.write_all(b"STOP\n").await?;
        stdin.flush().await
    }

    /// `shutdown()` (line_process.py:169): `QUIT`, SIGTERM (drain GPU queues), SIGKILL after a grace.
    pub async fn shutdown(&self) {
        {
            let mut stdin = self.stdin.lock().await;
            let _ = stdin.write_all(b"QUIT\n").await;
            let _ = stdin.flush().await;
        }
        if let Some(pid) = self.child.lock().unwrap().id() {
            unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        }
        for _ in 0..100 {
            // The std lock is released before the sleep: `try_wait` is polled, never held.
            match self.child.lock().unwrap().try_wait() {
                Ok(Some(_)) => return,
                Ok(None) => tokio::time::sleep(std::time::Duration::from_millis(100)).await,
                Err(_) => return,
            }
        }
        let _ = self.child.lock().unwrap().start_kill();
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
pub(crate) fn top_logprobs(req: &Value) -> Option<i64> {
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
pub(crate) fn allowed_ids(req: &Value) -> Vec<i64> {
    match req.get("allowed_token_ids") {
        Some(Value::Array(ids)) => ids
            .iter()
            .filter_map(|x| int(Some(x)))
            .filter(|x| *x >= 0)
            .collect(),
        _ => Vec::new(),
    }
}

/// `_renormalised` (server.py:11215-11229): only the named `allowed` ids, normalised over
/// them so they sum to 1, most likely first. The chosen token goes back among them when the
/// caller named it and the line did not list it (named alone it is the whole distribution,
/// logprob 0); a line with none of the named ids gives no alternatives `[]`, and the entry
/// keeps the chosen token's own logprob (:11207).
fn renormalised(allowed: &[i32], t: i32, lp: f64, alts: Vec<(i32, f64)>) -> Vec<(i32, f64)> {
    let mut alts: Vec<(i32, f64)> = alts
        .into_iter()
        .filter(|(i, _)| allowed.contains(i))
        .collect();
    if allowed.contains(&t) && alts.iter().all(|(i, _)| *i != t) {
        alts.insert(0, (t, lp));
    }
    if alts.is_empty() {
        return alts;
    }
    let mx = alts
        .iter()
        .map(|(_, v)| *v)
        .fold(f64::NEG_INFINITY, f64::max);
    let lse = mx + alts.iter().map(|(_, v)| (v - mx).exp()).sum::<f64>().ln();
    alts.iter_mut().for_each(|(_, v)| *v -= lse);
    // `sorted(key=lambda x: -x[1])` (:11228): a stable sort, most likely first.
    alts.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    alts
}

/// One token's streaming logprob delta: the payload a `GenMsg::LpDelta` variant would carry.
/// `_pump` (server.py:1651, 1657-1658) pairs each `LP <chosen_lp> [id:lp ...]` line with the
/// id of the `T <id>` line before it (`last_t`, :1666), and `openai_chunks` (:11271-11296)
/// attaches the entries that spell a chunk to that chunk's `delta` under `content` or
/// `reasoning_content`; this is one such pair as a typed event, so a streaming route can
/// emit it before the next token is read.
#[derive(Debug)]
pub struct LpDelta {
    /// The `T <id>` token the `LP` line belongs to (`last_t`, :1666); a line with no token
    /// before it gives no delta (:11195-11197).
    pub token: u32,
    /// The entry's final `"logprob"` (:11207: the renormalised value when
    /// `allowed_token_ids` named ids, else the line's own `<chosen_lp>`).
    pub logprob: f64,
    /// `take()`' one entry for that token (`token`/`logprob`/`bytes`/`top_logprobs`) as
    /// OpenAI lists them, the incremental decoder (:11204) continuing across deltas.
    pub entries: Vec<Value>,
}

/// `LogprobEntries` (server.py:11131-11229): the engine's `LP` lines as OpenAI's
/// `logprobs.content` entries.
///
/// Each entry's `"token"` is the text the token completes (`self.inc.decode(raw(t))`,
/// :11204: `codecs.getincrementaldecoder("utf-8")(errors="replace")` holds a trailing
/// partial sequence for the next token, so a character split across tokens lands in the
/// token that finishes it and the tokens, joined, spell the reply); `"bytes"` are the
/// token's own bytes (`raw()` :11178-11181, `tok.token_bytes`). A line with no token before
/// it or with the stop token gives no entry (:11195-11197, the closer ends the reply), and
/// one whose values are not finite gives none either (:11201 re-check). `allowed`
/// (`allowed_token_ids`, :11211/:11215-11229) filters the alternatives and renormalises
/// them over the named ids.
pub struct LogprobEntries<'a> {
    kit: &'a mut crate::textkit::TextKit,
    stop_ids: &'a [u32],
    allowed: Vec<i32>,
    /// `self.inc` (:11141): the incremental decoder's held trailing partial sequence.
    inc: Vec<u8>,
    /// `self.pending` (:11142): entries read but not yet given to a piece of text.
    pending: Vec<Value>,
    /// `own_lp_lines` (server.py:2718-2732) as `_pump` :1657-1658 queued them: this
    /// request's `(last_t, line)` deque (:1666), the id `None` for a line with no `T`
    /// token before it.
    lines: std::collections::VecDeque<(Option<u32>, String)>,
    /// `lps["content"]` / `lps["reasoning_content"]` (`openai_collect` :11535).
    pub content: Vec<Value>,
    pub reasoning: Vec<Value>,
}

impl<'a> LogprobEntries<'a> {
    pub fn new(
        kit: &'a mut crate::textkit::TextKit,
        stop_ids: &'a [u32],
        allowed: Vec<i64>,
        lines: Vec<(Option<u32>, String)>,
    ) -> Self {
        Self {
            kit,
            stop_ids,
            allowed: allowed.into_iter().map(|i| i as i32).collect(),
            inc: Vec::new(),
            pending: Vec::new(),
            lines: lines.into(),
            content: Vec::new(),
            reasoning: Vec::new(),
        }
    }

    /// `raw()` (server.py:11178-11181): `tok.token_bytes(t)`, the vocabulary entry's own
    /// bytes (the byte alphabet or the `<0xNN>` escape), for `"bytes"`.
    fn raw(&self, t: i32) -> Vec<u8> {
        self.kit.token_bytes(t).unwrap_or_default()
    }

    /// `self.inc.decode(bytes)` (:11204, :11210): `codecs.getincrementaldecoder("utf-8")
    /// (errors="replace")` without its final flush - a trailing partial sequence waits for
    /// the next token, an invalid unit becomes one U+FFFD.
    fn inc_decode(&mut self, bytes: &[u8]) -> String {
        let mut data = std::mem::take(&mut self.inc);
        data.extend_from_slice(bytes);
        let mut out = String::new();
        let mut i = 0;
        while i < data.len() {
            match std::str::from_utf8(&data[i..]) {
                Ok(s) => {
                    out.push_str(s);
                    i = data.len();
                }
                Err(e) => {
                    let up = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&data[i..i + up]).unwrap_or(""));
                    i += up;
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            i += n;
                        }
                        // `None`: the truncated tail is the partial sequence, held for the
                        // next token.
                        None => break,
                    }
                }
            }
        }
        self.inc = data.split_off(i);
        out
    }

    /// `take()`' loop body for one queued `(last_t, line)` pair (`_pump` :1657-1658): the
    /// entry that token completes, as `(token id, logprob, entry)`, or `None` when the
    /// queue is empty. A line with no token before it or with the stop token is skipped
    /// (:11195-11197), and one whose values are not finite gives none either (:11201).
    fn next_entry(&mut self) -> Option<(u32, f64, Value)> {
        while let Some((t, line)) = self.lines.pop_front() {
            // `if t is None or t in self.stop_ids: continue` (:11195-11197)
            let Some(t) = t else { continue };
            if self.stop_ids.contains(&(t as u32)) {
                continue;
            }
            let t = t as i32;
            // :11201: a line re-parsed as non-finite or malformed gives no entry.
            let Some((lp, alts)) = parse_lp(&line) else {
                continue;
            };
            let b = self.raw(t);
            let token = self.inc_decode(&b);
            let mut lp = lp;
            let alts = if self.allowed.is_empty() {
                alts
            } else {
                let alts = renormalised(&self.allowed, t, lp, alts);
                // :11207 `e["logprob"] = next((v for i, v in alts if i == t), lp)`
                lp = alts
                    .iter()
                    .find(|(i, _)| *i == t)
                    .map(|(_, v)| *v)
                    .unwrap_or(lp);
                alts
            };
            let mut e = json!({
                "token": token,
                "logprob": lp,
                "bytes": b,
                "top_logprobs": [],
            });
            for (i, v) in alts {
                // :11210-11211: the alternative's bytes, decoded utf-8 (errors="replace").
                let alt = self.raw(i);
                e["top_logprobs"].as_array_mut().unwrap().push(json!({
                    "token": String::from_utf8_lossy(&alt),
                    "logprob": v,
                    "bytes": alt,
                }));
            }
            return Some((t as u32, lp, e));
        }
        None
    }

    /// `take()` (server.py:11186-11213): every queued line as an entry, in order.
    pub fn take(&mut self) -> Vec<Value> {
        let mut out = Vec::new();
        while let Some((_, _, e)) = self.next_entry() {
            out.push(e);
        }
        out
    }

    /// The next token's streaming delta as `LpDelta` (server.py:1651, 1657-1658 pair the
    /// `LP` line with the `T <id>` before it; `openai_chunks` :11271-11296 attaches such
    /// entries to each chunk's `delta`): one queued line as `take()` would render it, so the
    /// incremental decoder (:11204) carries a partial sequence across deltas. `None` when
    /// this request's lines are exhausted.
    pub fn next_delta(&mut self) -> Option<LpDelta> {
        let (token, logprob, e) = self.next_entry()?;
        Some(LpDelta {
            token,
            logprob,
            entries: vec![e],
        })
    }

    /// `spell()` (server.py:11149-11171): the entries whose tokens spell `text`, the next
    /// piece of the reply - both ends of the range fall on token boundaries. Anything left
    /// over when no such range exists is flushed whole (`out, self.pending = self.pending,
    /// []`, :11171), so a piece the parser rewrites (a tool-call block projected to a call)
    /// still accounts for every entry.
    pub fn spell(&mut self, text: &str) -> Vec<Value> {
        let taken = self.take();
        self.pending.extend(taken);
        let joined: String = self
            .pending
            .iter()
            .map(|e| e["token"].as_str().unwrap_or(""))
            .collect();
        let mut at: Vec<usize> = Vec::with_capacity(self.pending.len() + 1);
        at.push(0);
        for e in self.pending.iter() {
            let n = at[at.len() - 1] + e["token"].as_str().unwrap_or("").len();
            at.push(n);
        }
        let mut i = joined.find(text);
        while let Some(pos) = i {
            if text.is_empty() {
                break; // `while i >= 0 and text:` (:11157)
            }
            if let Some(a) = at.iter().position(|&x| x == pos) {
                let end = pos + text.len();
                if let Some(b) = (a + 1..at.len()).find(|&j| at[j] == end) {
                    return self.pending.drain(a..b).collect();
                }
            }
            i = joined[pos + 1..].find(text).map(|j| pos + 1 + j);
        }
        std::mem::take(&mut self.pending)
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

    /// `parse_raw_lp_line` (server.py:10687-10699): the head value and the `id:lp` pairs;
    /// `nan`, MSVC's `-nan(ind)`, a line cut at `7` (no colon, `float("")` ValueError) and
    /// a short line give `None`.
    #[test]
    fn parse_lp_finite_nan_cut_short() {
        assert_eq!(
            parse_lp("LP -0.5 7:1.0 9:-2.0"),
            Some((-0.5, vec![(7, 1.0), (9, -2.0)]))
        );
        assert_eq!(parse_lp("LP -0.5"), Some((-0.5, vec![])));
        assert_eq!(parse_lp("LP"), None); // `len(fields) < 2`
        assert_eq!(parse_lp("LP nan"), None);
        assert_eq!(parse_lp("LP -nan(ind)"), None); // Rust: not a float -> None
        assert_eq!(parse_lp("LP -0.5 7:nan"), None); // an alt's value is not finite
        assert_eq!(parse_lp("LP -0.5 7"), None); // `float("")` -> ValueError
        assert_eq!(parse_lp("LP -0.5 x:1.0"), None); // `int("x")` -> ValueError
    }

    /// `take()` (server.py:11186-11213): `codecs.getincrementaldecoder("utf-8")` lands a
    /// character split across two tokens in the token that finishes it (the joined tokens
    /// spell the reply), `"bytes"` are the token's own bytes (`raw()` :11178-11181), and
    /// the stop token gives no entry (`t in self.stop_ids`, :11195-11197).
    #[test]
    fn logprob_entries_split_char_and_stop() {
        use crate::textkit::TextKit;
        let kit = &mut TextKit::fake();
        let mut lps = LogprobEntries::new(
            kit,
            &[2u32],
            vec![],
            vec![
                (Some(195), "LP -0.1 195:-0.1".to_string()), // 0xC3: half of "é"
                (Some(169), "LP -0.2 169:-0.2".to_string()), // 0xA9 finishes the character
                (Some(2), "LP -0.3 2:-0.3".to_string()),     // the closer ends the reply
            ],
        );
        let e = lps.take();
        assert_eq!(e.len(), 2);
        assert_eq!(e[0]["token"], json!("")); // the partial sequence waits for the next token
        assert_eq!(e[0]["bytes"], json!([195u8]));
        assert_eq!(e[0]["logprob"], json!(-0.1));
        assert_eq!(e[1]["token"], json!("é"));
        assert_eq!(e[1]["bytes"], json!([169u8]));
        // no `allowed_token_ids`: the line's raw alts stay as they came
        assert_eq!(e[1]["top_logprobs"].as_array().unwrap().len(), 1);
    }

    /// `_renormalised` (server.py:11215-11229): the alternatives are only the named ids,
    /// renormalised so they sum to 1 and sort most likely first, the chosen id named but
    /// unlisted goes back among them (named alone it is the whole distribution, logprob 0),
    /// and a line with none of the named ids gives `[]` with the entry keeping its own
    /// logprob (:11207).
    #[test]
    fn logprob_entries_allowed_renormalised() {
        use crate::textkit::TextKit;
        let kit = &mut TextKit::fake();
        let mut lps = LogprobEntries::new(
            kit,
            &[],
            vec![7, 9],
            vec![(Some(7), "LP -0.5 9:-1.0 7:0.0".to_string())],
        );
        let e = lps.take();
        let tops = e[0]["top_logprobs"].as_array().unwrap();
        assert_eq!(tops.len(), 2);
        let sum: f64 = tops
            .iter()
            .map(|t| t["logprob"].as_f64().unwrap().exp())
            .sum();
        assert!((sum - 1.0).abs() < 1e-9);
        assert!(tops[0]["logprob"].as_f64().unwrap() >= tops[1]["logprob"].as_f64().unwrap());
        // :11207 `e["logprob"] = next((v for i, v in alts if i == t), lp)`: the chosen id's
        // renormalised value, `0 - ln(exp(0) + exp(-1))`.
        assert!((e[0]["logprob"].as_f64().unwrap() + (1.0f64 + (-1.0f64).exp()).ln()).abs() < 1e-9);

        // the chosen id named but unlisted: re-added, and alone it is the whole distribution
        let mut lps = LogprobEntries::new(
            kit,
            &[],
            vec![7],
            vec![(Some(7), "LP -0.5 9:0.0".to_string())],
        );
        let e = lps.take();
        assert_eq!(e[0]["logprob"], json!(0.0));
        assert_eq!(e[0]["top_logprobs"].as_array().unwrap().len(), 1);

        // none of the named ids on the line: `[]`, the entry keeps its own logprob
        let mut lps = LogprobEntries::new(
            kit,
            &[],
            vec![5, 6],
            vec![(Some(7), "LP -0.5 7:0.0".to_string())],
        );
        let e = lps.take();
        assert_eq!(e[0]["logprob"], json!(-0.5));
        assert_eq!(e[0]["top_logprobs"], json!([]));
    }

    /// `next_delta()`: one queued `(last_t, LP line)` pair (`_pump` server.py:1657-1658) as
    /// the streaming payload a `GenMsg::LpDelta` would carry - the token id, the entry's
    /// final logprob (:11207 renormalised over `allowed_token_ids`) and `take()`'s entry -
    /// and the incremental decoder (:11204) carries a partial sequence across deltas, so the
    /// joined tokens still spell the reply.
    #[test]
    fn logprob_entries_next_delta_matches_take() {
        use crate::textkit::TextKit;
        let kit = &mut TextKit::fake();
        let lines = vec![
            (Some(195), "LP -0.1 195:-0.1".to_string()), // 0xC3: half of "é"
            // 0xA9 finishes the character, and the chosen id is one of the named ids so
            // :11207 takes the renormalised value.
            (Some(169), "LP -0.5 169:0.0 9:-1.0".to_string()),
        ];
        let mut a = LogprobEntries::new(kit, &[2u32], vec![169, 9], lines.clone());
        let (mut ids, mut lps, mut streamed) = (Vec::new(), Vec::new(), Vec::new());
        while let Some(d) = a.next_delta() {
            ids.push(d.token);
            lps.push(d.logprob);
            streamed.extend(d.entries);
        }
        assert_eq!(ids, vec![195u32, 169u32]); // the `T <id>` before each line (`last_t`, :1666)
                                               // The named id is absent from the first line: `_renormalised` gives `[]` and the entry
                                               // keeps its own value (:11207); the second line's chosen id takes the renormalised
                                               // one, `0 - ln(exp(0) + exp(-1))`.
        assert_eq!(lps[0], -0.1);
        assert!((lps[1] + (1.0f64 + (-1.0f64).exp()).ln()).abs() < 1e-9);
        let mut b = LogprobEntries::new(kit, &[2u32], vec![169, 9], lines);
        assert_eq!(streamed, b.take()); // the same entries, in the same order
        assert_eq!(streamed[0]["token"], json!("")); // the partial sequence waits ...
        assert_eq!(streamed[1]["token"], json!("é")); // ... the next delta finishes it
    }

    /// A stray non-protocol line on the engine's stdout (an `LP ...`, a blank) must not
    /// end the stream: the pump task `continue`s past it (`_pump` server.py:1676) and
    /// only a real EOF is the `None` sentinel. Returning `None` for a stray line
    /// is what answered "500 the engine exited" while the engine kept serving the next
    /// request warm (session 01a2b321, 01:14:40).
    #[tokio::test(flavor = "multi_thread")]
    async fn next_skips_unrecognized_lines() {
        // `tests/fake_strata_engine.sh` prints `READY 0`, an `LP x` line, a blank
        // and `T 5`: the two stray lines must not end the stream.
        let fake = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_strata_engine.sh");
        let engine = Engine::spawn(fake, &[], None, &[]).await.expect("spawn");
        assert_eq!(engine.max_context, 0);
        // The pump forwards every post-READY line (`_pump` :1634-1679); the drive skips
        // the unparseable ones. So `next_line()` yields "LP x", then "", then "T 5" —
        // none of them `None` (EOF). Drain until a Token shows; a stray line returning
        // `None` is the bug this guards.
        let mut seen_token = None;
        for _ in 0..8 {
            let line = engine.next_line().await.expect("read not EOF");
            if let Some(Event::Token(t)) = parse_line(&line) {
                seen_token = Some(t);
                break;
            }
        }
        assert_eq!(seen_token, Some(5), "a stray line must not end the stream");
    }
}
