// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! sidecar.rs — the MCP client (serve/mcp.py) and GET /v1/skills (server.py:13509-13523).
//!
//! The MCP side mirrors `StdioTransport` (mcp.py:135-268): JSON-RPC 2.0 messages one per line
//! on the server's stdin/stdout, its stderr kept as its log (the last 40 lines tail the error
//! messages). `McpServer::start` runs the handshake `initialize` -> `notifications/initialized`
//! -> `tools/list` (paged, at most 100 pages), exactly as `_start` (mcp.py:437-478) does, and
//! `servers_from`/`settings_from` mirror the config keys `"mcp_servers"` / `"mcpServers"` and
//! the `"mcp"` block (mcp.py:690-756) with the same `[xestrata] ...` messages — the caller
//! turns an `Err` into the process exit Python raises with `SystemExit`.
//!
//! The Streamable HTTP transport (`url`/`headers`, mcp.py:285-417), `tools/call`, the result
//! cap and the image cache belong to the chat's tool loop (run_with_mcp), not to this listing
//! client; `call()`/`McpCancelled` and the `/mcp` status route are not ported here.
//!
//! `Skills` mirrors serve/skills.py's built-in half only: `BUILTIN` (skills.py:31) is
//! `serve/skills` beside server.py, and serve-rs runs from the repo root (main.rs:77 spawns
//! `serve-rs/textkit.py`), so the same relative path is the default. AppState carries no
//! skills dir, so this module owns one (documented, `Skills::default`).
//! `externalize`/`_family_ids`/`_contract` (skills.py:396-483) are ported verbatim for
//! GET /v1/skills/<name> (server.py:14409-14437); `external_models` (skills.py:377-384) has no
//! image-model registry here (metrics.rs:521 `"image_models": []`), so the ctx is its
//! `images=None` shape `{"ids": [], "default": "", "families": {}}` (`ModelsCtx::default`).

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path as AxPath, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use fancy_regex::Regex;
use serde_json::{json, Map, Value};
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Mutex;

use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};

// --------------------------------------------------------------------------- MCP: config
/// `PROTOCOL` (mcp.py:47): the MCP revision Strata asks for; the server's answer is used as given.
pub const PROTOCOL: &str = "2025-06-18";

/// `McpError` (mcp.py:52): a server answered with an error, stopped, or could not be reached.
/// `McpTimeout`'s text is carried in the same string (the `{method} timed out after N s`
/// message), since this listing client has no stop button (`McpCancelled`) to distinguish.
#[derive(Debug)]
pub struct McpError(pub String);

impl std::fmt::Display for McpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// `DEFAULTS` (mcp.py:48-49) with the `"mcp"` block's overrides applied.
#[derive(Debug, Clone)]
pub struct McpSettings {
    pub timeout_s: f64,
    pub max_result_chars: i64,
    pub max_rounds: i64,
    pub start_timeout_s: f64,
    pub image_results: bool,
}

impl Default for McpSettings {
    fn default() -> Self {
        Self {
            timeout_s: 60.0,
            max_result_chars: 20000,
            max_rounds: 8,
            start_timeout_s: 120.0,
            image_results: false,
        }
    }
}

/// `settings_from` (mcp.py:735-756): the run config's optional `"mcp"` block.
pub fn settings_from(cfg: &Value) -> Result<McpSettings, String> {
    let mut out = McpSettings::default();
    let block = match cfg.get("mcp") {
        Some(v) if v.is_object() => v.as_object().unwrap(),
        None | Some(Value::Null) => return Ok(out),
        Some(v) => {
            return Err(format!(
                "[xestrata] config mcp={}: expected an object",
                py_repr(&v.to_string())
            ))
        }
    };
    for (key, value) in block {
        let number = value.is_number();
        if key == "image_results" {
            match value.as_bool() {
                Some(b) => out.image_results = b,
                None => {
                    return Err(format!(
                        "[xestrata] config mcp.{key}={}: expected a boolean",
                        json_repr(value)
                    ))
                }
            }
        } else if key == "timeout_s" || key == "start_timeout_s" {
            let n = value.as_f64();
            if !number || n.unwrap_or(0.0) <= 0.0 {
                return Err(format!(
                    "[xestrata] config mcp.{key}={}: expected a number of seconds > 0",
                    json_repr(value)
                ));
            }
            if key == "timeout_s" {
                out.timeout_s = n.unwrap();
            } else {
                out.start_timeout_s = n.unwrap();
            }
        } else if key == "max_result_chars" || key == "max_rounds" {
            let n = value.as_i64();
            if !number || n.is_none() || n.unwrap() < 1 {
                return Err(format!(
                    "[xestrata] config mcp.{key}={}: expected a positive integer",
                    json_repr(value)
                ));
            }
            if key == "max_result_chars" {
                out.max_result_chars = n.unwrap();
            } else {
                out.max_rounds = n.unwrap();
            }
        } else {
            println!(
                "[xestrata] config mcp.{key}={}: unknown key, ignored",
                json_repr(value)
            );
        }
    }
    Ok(out)
}

/// `_check_server` (mcp.py:700-720): one entry must carry `"command"` or `"url"`.
pub fn check_server(name: &str, cfg: &Value, where_: &str) -> Result<(), String> {
    let Some(obj) = cfg.as_object() else {
        return Err(format!(
            "[xestrata] {where_}: MCP server {}: expected an object with \"command\" or \"url\"",
            py_repr(name)
        ));
    };
    if has_str(obj, "url") {
        if obj.get("type").and_then(Value::as_str) == Some("sse") {
            return Err(format!(
                "[xestrata] {where_}: MCP server {}: the old SSE transport (\"type\": \"sse\"); \
                                XeStrata speaks Streamable HTTP - most servers offer it at /mcp",
                py_repr(name)
            ));
        }
        match obj.get("headers") {
            None | Some(Value::Null) => return Ok(()),
            Some(v) if v.is_object() => return Ok(()),
            Some(_) => {
                return Err(format!(
                    "[xestrata] {where_}: MCP server {}: \"headers\" must be an object",
                    py_repr(name)
                ))
            }
        }
    }
    match obj.get("command") {
        Some(v) if v.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false) => {}
        _ => {
            return Err(format!(
            "[xestrata] {where_}: MCP server {} needs \"command\" (a program to start) or \"url\"",
            py_repr(name)
        ))
        }
    }
    match obj.get("args") {
        None | Some(Value::Null) | Some(Value::Array(_)) => {}
        Some(_) => {
            return Err(format!(
                "[xestrata] {where_}: MCP server {}: \"args\" must be a list",
                py_repr(name)
            ))
        }
    }
    match obj.get("env") {
        None | Some(Value::Null) | Some(Value::Object(_)) => {}
        Some(_) => {
            return Err(format!(
                "[xestrata] {where_}: MCP server {}: \"env\" must be an object",
                py_repr(name)
            ))
        }
    }
    Ok(())
}

/// `servers_from` (mcp.py:722-733): `{"name": {...}}` with the entries checked;
/// `"disabled": true` leaves one out.
pub fn servers_from(
    block: Option<&Value>,
    where_: &str,
) -> Result<BTreeMap<String, Value>, String> {
    let Some(obj) = block else {
        return Ok(BTreeMap::new());
    };
    let Some(map) = obj.as_object() else {
        return Err(format!(
            "[xestrata] {where_}: the MCP servers must be an object {{\"name\": {{...}}}}"
        ));
    };
    let mut out = BTreeMap::new();
    for (name, cfg) in map {
        if cfg
            .as_object()
            .and_then(|o| o.get("disabled"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            continue;
        }
        check_server(name, cfg, where_)?;
        out.insert(name.clone(), cfg.clone());
    }
    Ok(out)
}

/// `hub_from_config` (mcp.py:757-777) without the `--mcp-config` file (serve-rs has no such
/// flag): the run config's `"mcp_servers"` then `"mcpServers"`, the later name winning.
/// `Ok(None)` when there are none (Python returns `None`).
pub fn hub_from_config(
    cfg: &Value,
) -> Result<Option<(BTreeMap<String, Value>, McpSettings)>, String> {
    let mut servers = servers_from(cfg.get("mcp_servers"), "config mcp_servers")?;
    servers.extend(servers_from(cfg.get("mcpServers"), "config mcpServers")?);
    if servers.is_empty() {
        return Ok(None);
    }
    Ok(Some((servers, settings_from(cfg)?)))
}

fn has_str(map: &Map<String, Value>, key: &str) -> bool {
    map.get(key)
        .and_then(Value::as_str)
        .map(|s| !s.is_empty())
        .unwrap_or(false)
}

/// Python's `{value!r}` for a string: single quotes, backslash escapes.
pub fn py_repr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        match c {
            '\'' => out.push_str("\\'"),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// `{value!r}` for a JSON scalar in the `[xestrata] config ...` lines (numbers print as Python
/// would print the parsed float).
fn json_repr(v: &Value) -> String {
    match v {
        Value::String(s) => py_repr(s),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Null => "None".to_string(),
        Value::Number(_) => v.to_string(),
        _ => v.to_string(),
    }
}

/// `f"{timeout:g}"` for the timeout message: 60.0 prints as `60`.
pub fn fmt_g(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e16 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

// --------------------------------------------------------------------------- MCP: JSON-RPC framing
/// `_send`'s request envelope (mcp.py:241): `{"jsonrpc": "2.0", "id": rid, "method", "params"}`.
pub fn frame_request(id: i64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

/// `notify` (mcp.py:248): `"params"` only when given.
pub fn frame_notification(method: &str, params: Option<Value>) -> Value {
    let mut m = Map::new();
    m.insert("jsonrpc".into(), json!("2.0"));
    m.insert("method".into(), json!(method));
    if let Some(p) = params {
        m.insert("params".into(), p);
    }
    Value::Object(m)
}

/// `_dispatch`'s ping answer (mcp.py:212): `{"jsonrpc": "2.0", "id": ..., "result": {}}`.
pub fn frame_result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// `_dispatch`'s refusal (mcp.py:215): a request for a method the client does not offer.
pub fn frame_error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// `_read` (mcp.py:165-171): a stdout line, stripped; empty lines are skipped and a line that
/// is not JSON is the server printing to stdout (the spec forbids it) — `None`, the caller
/// buckets it as stderr.
pub fn parse_line(line: &str) -> Option<Value> {
    let t = line.trim();
    if t.is_empty() {
        return None;
    }
    serde_json::from_str(t).ok()
}

/// One parsed message from the server.
pub enum Incoming {
    /// `"method"` and `"id"`: the server asks us something (we offer no client features).
    ServerRequest { id: Value, method: String },
    /// `"method"` without `"id"`: a notification; nothing to answer.
    Notification,
    /// An integer `"id"` and no `"method"`: the answer to one of our requests.
    Response { id: i64, msg: Value },
}

/// `_dispatch` (mcp.py:204-219): classify the message; anything else is ignored.
pub fn classify(m: &Value) -> Option<Incoming> {
    let obj = m.as_object()?;
    if let Some(method) = obj.get("method").and_then(Value::as_str) {
        return match obj.get("id") {
            Some(id) if !id.is_null() => Some(Incoming::ServerRequest {
                id: id.clone(),
                method: method.to_string(),
            }),
            _ => Some(Incoming::Notification),
        };
    }
    match obj.get("id") {
        Some(id) if !id.is_null() => id.as_i64().map(|i| Incoming::Response {
            id: i,
            msg: m.clone(),
        }),
        _ => None,
    }
}

/// `_wait` (mcp.py:105-108): an error object becomes `{message} (code {code})`.
pub fn error_text(err: &Value) -> String {
    let obj = err.as_object().cloned().unwrap_or_else(|| {
        let mut m = Map::new();
        m.insert(
            "message".into(),
            Value::String(err.as_str().unwrap_or("").to_string()),
        );
        m
    });
    let message = obj
        .get("message")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "error".to_string());
    let code = match obj.get("code") {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(v) if !v.is_null() => v.to_string(),
        _ => "None".to_string(),
    };
    format!("{message} (code {code})")
}

/// `_wait`'s return (mcp.py:109): `msg.get("result") or {}`.
pub fn result_of(msg: &Value) -> Value {
    match msg.get("result") {
        Some(v) if !v.is_null() => v.clone(),
        _ => json!({}),
    }
}

// --------------------------------------------------------------------------- MCP: stdio transport
/// `StdioTransport` (mcp.py:135-268) for one server Strata starts.
pub struct StdioMcp {
    pub name: String,
    pub command: String,
    child: Child,
    stdin: ChildStdin,
    out: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    next_id: i64,
    pub protocol: String,
    /// `self.stderr` (mcp.py:148): the last 40 log lines, `deque(maxlen=40)`.
    err_log: Arc<Mutex<VecDeque<String>>>,
    err_task: Option<tokio::task::JoinHandle<()>>,
    ended: bool,
}

impl StdioMcp {
    /// `start()` (mcp.py:154-177): spawn `command args...` with the config's `env` over the
    /// environment, its own process group, and pipes for stdin/stdout/stderr.
    pub async fn start(name: &str, cfg: &Value) -> Result<Self, McpError> {
        let command = cfg
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut cmd = Command::new(&command);
        if let Some(args) = cfg.get("args").and_then(Value::as_array) {
            for a in args {
                cmd.arg(
                    a.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| a.to_string()),
                );
            }
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(cwd) = cfg.get("cwd").and_then(Value::as_str) {
            if !cwd.is_empty() {
                cmd.current_dir(cwd);
            }
        }
        // `env = dict(os.environ); env.update(cfg["env"])` — the child inherits ours, plus the
        // config's entries. (`shutil.which` is what execvp already does for a bare name.)
        if let Some(env) = cfg.get("env").and_then(Value::as_object) {
            for (k, v) in env {
                cmd.env(
                    k,
                    v.as_str()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| v.to_string()),
                );
            }
        }
        #[cfg(unix)]
        cmd.process_group(0); // start_new_session: close() ends its children too
        let mut child = cmd
            .spawn()
            .map_err(|e| McpError(format!("could not start {}: {e}", py_repr(&command))))?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let err_log = Arc::new(Mutex::new(VecDeque::new()));
        let log = Arc::clone(&err_log);
        let err_task = child.stderr.take().map(move |err| {
            tokio::spawn(async move {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(raw)) = lines.next_line().await {
                    let line = raw.trim_end().to_string(); // rstrip(); the reader skips blanks
                    if line.is_empty() {
                        continue;
                    }
                    let mut g = log.lock().await;
                    if g.len() >= 40 {
                        g.pop_front();
                    }
                    g.push_back(line);
                }
            })
        });
        Ok(Self {
            name: name.to_string(),
            command,
            child,
            stdin,
            out: BufReader::new(stdout).lines(),
            next_id: 0,
            protocol: PROTOCOL.to_string(),
            err_log,
            err_task,
            ended: false,
        })
    }

    /// `_tail` (mcp.py:200): `: {last stderr line[:300]}`.
    async fn tail(&self) -> String {
        let g = self.err_log.lock().await;
        match g.back() {
            Some(line) => format!(": {}", line.chars().take(300).collect::<String>()),
            None => String::new(),
        }
    }

    /// `alive()` (mcp.py:181): started, still running, and its stdout has not closed.
    pub fn alive(&mut self) -> bool {
        !self.ended && matches!(self.child.try_wait(), Ok(None))
    }

    /// `_send` (mcp.py:226): one JSON line on stdin.
    async fn send(&mut self, msg: &Value) -> Result<(), McpError> {
        let line = format!(
            "{}\n",
            serde_json::to_string(msg).map_err(|e| McpError(e.to_string()))?
        );
        self.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| McpError(format!("could not reach the server: {e}")))?;
        self.stdin
            .flush()
            .await
            .map_err(|e| McpError(format!("could not reach the server: {e}")))
    }

    /// `request` (mcp.py:224-246): send `{method, params}` under a fresh id and read lines
    /// until the answer; a server request is answered (ping) or refused (-32601) on the way.
    /// The deadline sends `notifications/cancelled` like Python's except arm; there is no
    /// stop button here, so `McpCancelled` ("stopped") does not exist.
    pub async fn request(
        &mut self,
        method: &str,
        params: Value,
        timeout: f64,
    ) -> Result<Value, McpError> {
        if !self.alive() {
            let tail = self.tail().await;
            return Err(McpError(format!("the server is not running{tail}")));
        }
        self.next_id += 1;
        let rid = self.next_id;
        self.send(&frame_request(rid, method, params)).await?;
        let read = async {
            while let Some(line) = self
                .out
                .next_line()
                .await
                .map_err(|e| McpError(e.to_string()))?
            {
                let Some(msg) = parse_line(&line) else {
                    // a server that prints to stdout: the stderr bucket, like _read
                    let mut g = self.err_log.lock().await;
                    if g.len() >= 40 {
                        g.pop_front();
                    }
                    g.push_back(line.trim_end().to_string());
                    continue;
                };
                match classify(&msg) {
                    Some(Incoming::ServerRequest { id, method: m }) => {
                        if m == "ping" {
                            self.send(&frame_result(id, json!({}))).await?;
                        } else {
                            self.send(&frame_error(id, -32601, "Method not found"))
                                .await?;
                        }
                    }
                    Some(Incoming::Notification) => {}
                    Some(Incoming::Response { id, msg }) if id == rid => {
                        if let Some(err) = msg.get("error") {
                            return Err(McpError(error_text(err)));
                        }
                        return Ok(result_of(&msg));
                    }
                    _ => {}
                }
            }
            // the stdout pipe closed: the server stopped
            self.ended = true;
            if let Some(task) = self.err_task.take() {
                // let the stderr reader take the last log line before _tail() reads it
                let _ = tokio::time::timeout(Duration::from_secs(1), task).await;
            }
            let code = self.child.try_wait().ok().flatten();
            let tail = self.tail().await;
            let code = match code {
                Some(status) => status
                    .code()
                    .map(|c| format!(" (exit code {c})"))
                    .unwrap_or_default(),
                None => String::new(),
            };
            Err(McpError(format!("the server stopped{code}{tail}")))
        };
        match tokio::time::timeout(Duration::from_secs_f64(timeout), read).await {
            Ok(r) => r,
            Err(_) => {
                let reason = format!("{method} timed out after {} s", fmt_g(timeout));
                // the notify failure is swallowed, as Python's `except McpError: pass`
                let _ = self
                    .notify(
                        "notifications/cancelled",
                        Some(json!({"requestId": rid, "reason": reason})),
                    )
                    .await;
                Err(McpError(reason))
            }
        }
    }

    /// `notify` (mcp.py:248): one-way, no id.
    pub async fn notify(&mut self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        self.send(&frame_notification(method, params)).await
    }

    /// `close` (mcp.py:251-268): close stdin, wait 2 s, then end the process (and its group).
    pub async fn close(&mut self) {
        let _ = self.stdin.shutdown().await;
        let wait = tokio::time::timeout(Duration::from_secs(2), self.child.wait()).await;
        if wait.is_err() {
            let _ = self.child.start_kill();
        }
        if let Some(task) = self.err_task.take() {
            task.abort();
        }
    }
}

// --------------------------------------------------------------------------- MCP: one server + hub
/// `McpServer` (mcp.py:421-480): one configured server, started once, with the tools it listed.
pub struct McpServer {
    pub name: String,
    cfg: Value,
    settings: McpSettings,
    /// `idle -> starting -> ready | failed` (a failed server is left out with one log line).
    pub status: String,
    pub error: Option<String>,
    pub tools: Vec<Value>,
    /// `serverInfo`'s `name`/`title`/`version` plus the negotiated `protocol`.
    pub info: Map<String, Value>,
    transport: Option<StdioMcp>,
}

impl McpServer {
    pub fn new(name: &str, cfg: Value, settings: McpSettings) -> Self {
        Self {
            name: name.to_string(),
            cfg,
            settings,
            status: "idle".into(),
            error: None,
            tools: Vec::new(),
            info: Map::new(),
            transport: None,
        }
    }

    /// `_start` (mcp.py:437-478): the handshake `initialize` -> `notifications/initialized` ->
    /// `tools/list` (paged, cut off after 100 pages). False leaves the server out.
    pub async fn start(&mut self) -> bool {
        self.status = "starting".to_string();
        self.error = None;
        let mut t = match StdioMcp::start(&self.name, &self.cfg).await {
            Ok(t) => t,
            Err(e) => {
                self.status = "failed".to_string();
                self.error = Some(e.to_string());
                println!(
                    "[xestrata] MCP server {} did not start: {e}. Its tools are left out; \
                          the chat works without them.",
                    py_repr(&self.name)
                );
                return false;
            }
        };
        let timeout = self.settings.start_timeout_s;
        let outcome = async {
            let res = t
                .request(
                    "initialize",
                    json!({
                        "protocolVersion": PROTOCOL,
                        "capabilities": {},
                        "clientInfo": {"name": "xestrata", "title": "XeStrata", "version": "1"},
                    }),
                    timeout,
                )
                .await?;
            t.protocol = res
                .get("protocolVersion")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .unwrap_or_else(|| PROTOCOL.to_string());
            let mut info = Map::new();
            if let Some(si) = res.get("serverInfo").and_then(Value::as_object) {
                for k in ["name", "title", "version"] {
                    if let Some(v) = si.get(k) {
                        info.insert(k.to_string(), v.clone());
                    }
                }
            }
            info.insert("protocol".to_string(), json!(t.protocol));
            t.notify("notifications/initialized", None).await?;
            let mut tools: Vec<Value> = Vec::new();
            let mut cursor: Option<String> = None;
            for _ in 0..100 {
                let params = match &cursor {
                    Some(c) => json!({"cursor": c}),
                    None => json!({}),
                };
                let page = t.request("tools/list", params, timeout).await?;
                if let Some(list) = page.get("tools").and_then(Value::as_array) {
                    tools.extend(
                        list.iter()
                            .filter(|t| t.is_object() && t.get("name").is_some())
                            .cloned(),
                    );
                }
                cursor = page
                    .get("nextCursor")
                    .and_then(Value::as_str)
                    .map(|s| s.to_string());
                if cursor.is_none() {
                    break;
                }
            }
            Ok::<(Map<String, Value>, Vec<Value>), McpError>((info, tools))
        };
        match outcome.await {
            Ok((info, tools)) => {
                self.transport = Some(t);
                self.status = "ready".to_string();
                self.info = info;
                self.tools = tools;
                let names: Vec<String> = self
                    .tools
                    .iter()
                    .filter_map(|t| t.get("name").and_then(Value::as_str).map(|s| s.to_string()))
                    .collect();
                let joined = names.join(", ");
                println!(
                    "[xestrata] MCP server {}: {} tool{}{}",
                    self.name,
                    self.tools.len(),
                    if self.tools.len() == 1 { "" } else { "s" },
                    if names.is_empty() {
                        String::new()
                    } else {
                        format!(" ({joined})")
                    }
                );
                true
            }
            Err(e) => {
                // `if tools or "code -32601" not in str(e): raise` — a server without tools/list
                // still comes up with an empty list.
                if self.tools.is_empty() && !e.to_string().contains("code -32601") {
                    self.status = "failed".to_string();
                    self.error = Some(e.to_string());
                    self.tools = Vec::new();
                    t.close().await;
                    println!(
                        "[xestrata] MCP server {} did not start: {e}. Its tools are left out; \
                              the chat works without them.",
                        py_repr(&self.name)
                    );
                    return false;
                }
                self.status = "ready".to_string();
                self.transport = Some(t);
                true
            }
        }
    }

    /// `tools/list`' page (mcp.py:462-466): only dicts with `"name"` are kept.
    pub fn tools_from_page(page: &Value) -> Vec<Value> {
        page.get("tools")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter(|t| t.is_object() && t.get("name").is_some())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// `close` (mcp.py:503): end the child.
    pub async fn close(&mut self) {
        if let Some(t) = self.transport.as_mut() {
            t.close().await;
        }
    }
}

/// `_clean` (mcp.py:575): a tool name the model may see.
pub fn clean(name: &str) -> String {
    let out: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() {
        "x".to_string()
    } else {
        out
    }
}

/// `McpHub::routes` (mcp.py:644-657): `<server>__<tool>` truncated to 64, two names that
/// differ only in cleaned characters getting `_2`, `_3`, ...
pub fn routes(servers: &BTreeMap<String, McpServer>) -> BTreeMap<String, (String, String)> {
    let mut out: BTreeMap<String, (String, String)> = BTreeMap::new();
    for s in servers.values() {
        if s.status != "ready" && s.status != "stopped" {
            continue;
        }
        for t in &s.tools {
            let tool = t
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let base = format!("{}__{}", clean(&s.name), clean(&tool));
            let mut name: String = base.chars().take(64).collect();
            let mut n = 2;
            while out.contains_key(&name) {
                let prefix: String = name.chars().take(60).collect();
                name = format!("{prefix}_{n}");
                n += 1;
            }
            out.insert(name, (s.name.clone(), tool));
        }
    }
    out
}

/// `McpHub` (mcp.py:578-692): every configured server and the merged tool list. The chat's
/// `call` loop (tools/call, the result cap, image caching) is not part of this listing client.
pub struct McpHub {
    pub servers: BTreeMap<String, McpServer>,
    pub settings: McpSettings,
}

impl McpHub {
    pub fn from_config(cfg: &Value) -> Result<Option<McpHub>, String> {
        match hub_from_config(cfg)? {
            None => Ok(None),
            Some((servers, settings)) => Ok(Some(McpHub {
                servers: servers
                    .into_iter()
                    .map(|(n, c)| {
                        let s = McpServer::new(&n, c, settings.clone());
                        (n, s)
                    })
                    .collect(),
                settings,
            })),
        }
    }

    /// `start` (mcp.py:609-616): Python starts each server on its own thread; this port starts
    /// them one after another (npx's first-run download is the slow path, `start_timeout_s`).
    pub async fn start(&mut self) {
        for s in self.servers.values_mut() {
            s.start().await;
        }
    }

    /// `template_tools` (mcp.py:659-670): `{name, description, parameters}` for the chat
    /// template; the `exclude` argument (the request's own tools winning) is the chat's call.
    pub fn template_tools(&self) -> Vec<Value> {
        let mut out = Vec::new();
        for (name, (server, tool)) in routes(&self.servers) {
            let s = &self.servers[&server];
            let t = s
                .tools
                .iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some(tool.as_str()))
                .cloned()
                .unwrap_or(json!({}));
            let schema = t
                .get("inputSchema")
                .filter(|v| v.is_object())
                .cloned()
                .unwrap_or(json!({}));
            let description = t
                .get("description")
                .and_then(Value::as_str)
                .or_else(|| t.get("title").and_then(Value::as_str))
                .unwrap_or("")
                .to_string();
            out.push(json!({
                "name": name,
                "description": description,
                "parameters": if schema.as_object().map(|o| !o.is_empty()).unwrap_or(false) { schema }
                              else { json!({"type": "object", "properties": {}}) },
            }));
        }
        out
    }

    pub async fn close(&mut self) {
        for s in self.servers.values_mut() {
            s.close().await;
        }
    }
}

// --------------------------------------------------------------------------- skills (serve/skills.py)
/// `Skill` (skills.py:50-63): one SKILL.md read; `meta` is its front matter's `metadata` with
/// every value stringified.
#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub body: String,
    pub builtin: bool,
    pub meta: BTreeMap<String, String>,
}

impl Skill {
    /// `Skill.kind` (skills.py:60-62): the metadata's `kind`, else `tool` when it names a
    /// tool, else `user`. (An empty `kind`/`tool` string is falsy in Python, so it falls
    /// through the same way.)
    pub fn kind(&self) -> String {
        match self.meta.get("kind") {
            Some(k) if !k.is_empty() => k.clone(),
            _ => if self
                .meta
                .get("tool")
                .map(|v| !v.is_empty())
                .unwrap_or(false)
            {
                "tool"
            } else {
                "user"
            }
            .to_string(),
        }
    }
}

/// `Skills` (skills.py:147) with the built-in half only — AppState carries no skills dir, so
/// this module owns one. `BUILTIN` (skills.py:31) is `serve/skills` beside server.py; serve-rs
/// runs from the repo root (main.rs:77), so the same relative path is the default.
pub struct Skills {
    pub builtin_dir: PathBuf,
}

impl Default for Skills {
    fn default() -> Self {
        Self {
            builtin_dir: PathBuf::from("serve/skills"),
        }
    }
}

/// `SkillError` (skills.py:47): the front matter is missing, is not a mapping, or the name or
/// description breaks Agent Skills' rules.
#[derive(Debug)]
pub struct SkillError(pub String);

impl std::fmt::Display for SkillError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

const NAME_MAX: usize = 64;
const DESCRIPTION_MAX: usize = 1024;

/// `NAME.fullmatch` (skills.py:40): `[a-z0-9]+(?:-[a-z0-9]+)*`.
fn name_ok(name: &str) -> bool {
    let mut prev_hyphen = true; // the leading group must start with a letter or digit
    for c in name.chars() {
        if c == '-' {
            if prev_hyphen {
                return false;
            }
            prev_hyphen = true;
        } else if c.is_ascii_lowercase() || c.is_ascii_digit() {
            prev_hyphen = false;
        } else {
            return false;
        }
    }
    !name.is_empty() && !prev_hyphen
}

/// `parse`'s front-matter split (skills.py:71, `_read_external`'s copy at skills.py:127):
/// `\A﻿?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)` — the front matter lines and where the
/// body starts. `None` when the file does not start with a front matter.
pub fn front_matter(text: &str) -> Option<(Vec<&str>, usize)> {
    let rest = text.strip_prefix('\u{feff}').unwrap_or(text);
    let after_open = rest.strip_prefix("---")?;
    let open_end = after_open.trim_start_matches([' ', '\t']);
    let (open_nl, open_len) = if open_end.starts_with("\r\n") {
        (true, 2)
    } else if open_end.starts_with('\n') {
        (true, 1)
    } else {
        (false, 0)
    };
    if !open_nl {
        return None;
    }
    let body_start_base = 3 + (after_open.len() - open_end.len()) + open_len;
    // the non-greedy closing: the first "\n---[ \t]*" followed by a newline or the end
    let mut idx = body_start_base;
    while let Some(pos) = text[idx..].find("\n---") {
        let at = idx + pos + 1; // the line start of the closing "---"
        let mut j = at + 3;
        while text.as_bytes().get(j) == Some(&b' ') || text.as_bytes().get(j) == Some(&b'\t') {
            j += 1;
        }
        let next = text.as_bytes().get(j).copied();
        if next.is_none() || next == Some(b'\n') {
            return Some((
                text[body_start_base..at].lines().collect(),
                j + if next == Some(b'\n') { 1 } else { 0 },
            ));
        }
        if next == Some(b'\r') && text.as_bytes().get(j + 1) == Some(&b'\n') {
            return Some((text[body_start_base..at].lines().collect(), j + 2));
        }
        idx = at + 3; // not a closing line (e.g. "----"); keep scanning
    }
    None
}

/// The `_read_external` quoting pass (skills.py:128-133): an unquoted `name:`/`description:`
/// value becomes JSON-quoted, so a `": "` inside it does not read as a YAML mapping.
pub fn quote_external_lines(lines: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(lines.len());
    for line in lines {
        // ^(\s*)(name|description):\s+(.*?)\s*$
        let indent_len = line.len() - line.trim_start_matches([' ', '\t']).len();
        let indent = &line[..indent_len];
        let rest = &line[indent_len..];
        let key = if rest.starts_with("name:") {
            "name"
        } else if rest.starts_with("description:") {
            "description"
        } else {
            ""
        };
        if key.is_empty() {
            out.push(line.to_string());
            continue;
        }
        let value = rest[key.len() + 1..].trim_start_matches([' ', '\t']);
        if value.is_empty() || value.trim_end_matches([' ', '\t']).is_empty() {
            out.push(line.to_string()); // no value: leave the line as it is
            continue;
        }
        let value = value.trim_end_matches([' ', '\t']);
        if value.starts_with('\'') || value.starts_with('"') {
            out.push(line.to_string());
            continue;
        }
        out.push(format!("{indent}{key}: {}", json!(value)));
    }
    out
}

/// The mini-YAML the built-in front matters use (safe_load for this shape): top-level
/// `key: value` scalars and a `metadata:` mapping of `key: value`. Quoted values unquote
/// (`"..."` as JSON, `'...'` with `''` escapes); everything else keeps its trimmed text.
fn parse_front(lines: &[String]) -> Result<BTreeMap<String, FrontValue>, String> {
    let mut out: BTreeMap<String, FrontValue> = BTreeMap::new();
    // the one nested mapping the built-in front matters use: `metadata:` with `key: value`
    let mut meta: Option<(String, BTreeMap<String, String>)> = None;
    for line in lines {
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let indent_len = line.len() - line.trim_start_matches([' ', '\t']).len();
        let rest = line.trim_start_matches([' ', '\t']);
        let Some(colon) = rest.find(':') else {
            return Err("the front matter is not YAML".to_string());
        };
        let key = rest[..colon].trim();
        let value = rest[colon + 1..].trim();
        if indent_len == 0 {
            if value.is_empty() {
                meta = Some((key.to_string(), BTreeMap::new()));
            } else {
                out.insert(key.to_string(), FrontValue::Str(unquote(value)));
            }
        } else if let Some((_, m)) = meta.as_mut() {
            m.insert(key.to_string(), unquote(value));
        }
    }
    if let Some((key, m)) = meta {
        out.insert(key, FrontValue::Map(m));
    }
    Ok(out)
}

enum FrontValue {
    Str(String),
    Map(BTreeMap<String, String>),
}

fn unquote(value: &str) -> String {
    let bytes = value.as_bytes();
    if bytes.first() == Some(&b'"') {
        // the json.dumps() quoting _read_external adds reads back as JSON
        return serde_json::from_str::<String>(value).unwrap_or_else(|_| value[1..].to_string());
    }
    if bytes.first() == Some(&b'\'') {
        // YAML single quotes: '' is one literal quote
        let inner = &value[1..value.len().saturating_sub(1)];
        return inner.replace("''", "'");
    }
    value.to_string()
}

/// `check` (skills.py:81-91): Agent Skills' rules for `name` and `description`.
pub fn check(
    name: Option<&str>,
    desc: Option<&str>,
    body: &str,
) -> Result<(String, String), SkillError> {
    let Some(name) = name else {
        return Err(SkillError(format!(
            "name: lowercase letters, digits and single hyphens, at most {NAME_MAX} \
                                       characters (e.g. my-skill)"
        )));
    };
    if !name_ok(name) || name.chars().count() > NAME_MAX {
        return Err(SkillError(format!(
            "name: lowercase letters, digits and single hyphens, at most {NAME_MAX} \
                                       characters (e.g. my-skill)"
        )));
    }
    let Some(desc) = desc else {
        return Err(SkillError(format!(
            "description: what the skill does and when to read it, 1 to \
                                       {DESCRIPTION_MAX} characters"
        )));
    };
    let collapsed = desc.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() || desc.chars().count() > DESCRIPTION_MAX {
        return Err(SkillError(format!(
            "description: what the skill does and when to read it, 1 to \
                                       {DESCRIPTION_MAX} characters"
        )));
    }
    if body.is_empty() {
        return Err(SkillError(
            "the skill has no body below its front matter".to_string(),
        ));
    }
    Ok((name.to_string(), collapsed))
}

/// `body = re.sub(r"\A\s*<!--.*?-->\s*", "", text[m.end():], flags=re.S).strip()` (skills.py:77):
/// a leading license comment goes with its whitespace, then both ends trim.
pub fn clean_body(rest: &str) -> String {
    let ws_start = rest.len() - rest.trim_start().len();
    if rest[ws_start..].starts_with("<!--") {
        if let Some(end) = rest[ws_start..].find("-->") {
            let after = &rest[ws_start + end + 3..];
            return after.trim().to_string();
        }
    }
    rest.trim().to_string()
}

/// `_read_external` (skills.py:124-146): one built-in SKILL.md for GET /v1/skills, with the
/// `": "`-in-description quoting.
pub fn read_external(path: &Path) -> Result<Skill, SkillError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| SkillError(format!("{}: {e}", path.display())))?;
    let where_ = path.display().to_string();
    let (front_lines, body_start) = front_matter(&text)
        .ok_or_else(|| SkillError(format!("{where_}: it starts with a front matter")))?;
    let quoted = quote_external_lines(&front_lines);
    let front = parse_front(&quoted).map_err(|e| SkillError(format!("{where_}: {e}")))?;
    let body = clean_body(&text[body_start..]);
    let name = front.get("name").and_then(|v| match v {
        FrontValue::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let desc = front.get("description").and_then(|v| match v {
        FrontValue::Str(s) => Some(s.as_str()),
        _ => None,
    });
    let (name, description) = check(name, desc, &body)?;
    let folder = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if name != folder {
        return Err(SkillError(format!(
            "{where_}: its name '{}' is not its folder's",
            py_repr(&name)
        )));
    }
    let meta = match front.get("metadata") {
        Some(FrontValue::Map(m)) => m.clone(),
        _ => BTreeMap::new(),
    };
    Ok(Skill {
        name,
        description,
        body,
        builtin: true,
        meta,
    })
}

impl Skills {
    /// `external_all` (skills.py:188-202): every built-in skill on disk, sorted by folder,
    /// skipping unreadable ones; unlike `all()` this includes a front matter whose unquoted
    /// description has `': '` in it.
    pub fn external_all(&self) -> Vec<Skill> {
        if !self.builtin_dir.is_dir() {
            return Vec::new();
        }
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(&self.builtin_dir)
            .map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        dirs.sort();
        let mut out = Vec::new();
        for d in dirs {
            if d.file_name()
                .map(|s| s.to_string_lossy().starts_with('.'))
                .unwrap_or(true)
                || !d.is_dir()
            {
                continue;
            }
            let f = d.join("SKILL.md");
            if !f.is_file() {
                continue;
            }
            if let Ok(s) = read_external(&f) {
                out.push(s);
            }
        }
        out
    }

    /// `external_get` (skills.py:204-205): the first built-in skill whose name matches, or None.
    /// `_read_external` rejects a front matter whose name is not its folder's (skills.py:125-126),
    /// so a hit's `builtin_dir/name/SKILL.md` exists.
    pub fn external_get(&self, name: &str) -> Option<Skill> {
        self.external_all().into_iter().find(|s| s.name == name)
    }
}

// ------------------------------------------------------------------ GET /v1/skills/<name>
/// `external_models`' ctx (skills.py:377-384): the setup's image model ids in config order,
/// grouped by family — the facts A3 resolves a placeholder with. This port has no image-model
/// registry (metrics.rs:521 `"image_models": []`), so `v1_skills_one` passes the `images=None`
/// shape (`ids` empty, `default` empty, `families` empty). `families` keeps the dict's insertion
/// order, which `_family_ids` iterates.
#[derive(Debug, Default)]
pub struct ModelsCtx {
    pub ids: Vec<String>,
    pub default: String,
    pub families: Vec<(String, Vec<String>)>,
}

/// `_PLACEHOLDER` (skills.py:344).
static PLACEHOLDER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)<this setup's [^<>]*?model>").unwrap());
/// The front matter split (skills.py:436): `\A(\ufeff?---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z))(.*)\Z`
/// with `re.S` (`(?s)`; Python's `\Z` is Rust's `\z`).
static FRONT_MATTER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)\A(\u{feff}?---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\z))(.*)\z").unwrap()
});
// A1-A6 rule patterns (skills.py:344-376), applied in this fixed order, each once.
/// `_ATTACHED_SAY` (skills.py:347).
static ATTACHED_SAY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"The user's pictures are `attached:1`, `attached:2`, \.\.\. in attachment order")
        .unwrap()
});
/// `_ATTACHED` (skills.py:346).
static ATTACHED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\battached:(\d+)\b").unwrap());
/// `_EXTRA_PICS` (skills.py:350).
static EXTRA_PICS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"Without them the user's other attached pictures go in, except the control image\.")
        .unwrap()
});
/// `_MASK_LINK` (skills.py:351).
static MASK_LINK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"the marked picture and the mask's link").unwrap());
/// `_PLAN_SAY` (skills.py:353-354).
static PLAN_SAY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"two image or video steps or more get a chart of them as the first call's `plan` \(combine-tools has more\)")
        .unwrap()
});
/// `_PLAN_IDS` (skills.py:355).
static PLAN_IDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"each call gives its box's id as `step`, and the page colors the box as it runs")
        .unwrap()
});
/// `_GROUP` (skills.py:357-359).
static GROUP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"The calls of one reply run at once\. Calls whose results are joined later share a `group`: one failing stops the rest of it\. `use_text_gpu` true lends them the chat model's GPU: only when the user wants it fast, or two heavy steps of different image models stand side by side\.")
        .unwrap()
});
/// `_STUB` (skills.py:360-361).
static STUB: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"A tool given as one line: call it with the arguments its line names; its first call answers with the rest\.")
        .unwrap()
});
/// `_REPLY` (skills.py:362).
static REPLY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"The calls of one reply run at once: put together the steps that need no other step's result\.")
        .unwrap()
});
/// `_TWO_REPLIES` (skills.py:363).
static TWO_REPLIES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bin two replies\b").unwrap());
/// `_CHAIN` (skills.py:364).
static CHAIN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"Each step takes the link the step before it returned as its `image`\.").unwrap()
});
/// `_DOWNLOAD` (skills.py:366-367).
static DOWNLOAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"A result that says it is downloading: tell the user, and call it again later, in a new message\.")
        .unwrap()
});
/// `_VIDEO_UP` (skills.py:368-369).
static VIDEO_UP: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"tell the user it runs, that they follow it in the Video tab and where the video will be; do not call again to check\.")
        .unwrap()
});
/// `_VIDEO_SEG` (skills.py:370-371).
static VIDEO_SEG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"A job, as upscale_video's: tell the user, do not call again to check\. To pick one object by pointing, or fix one missed: the Video tab's Find objects\.")
        .unwrap()
});
/// `_PANEL` (skills.py:372).
static PANEL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"The training panel opens in the chat; the user does the work there\.").unwrap()
});
/// `_PANEL_HELP` (skills.py:373).
static PANEL_HELP: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"Tell the user what the panel does, briefly:").unwrap());
/// `_PANEL_WAIT` (skills.py:374).
static PANEL_WAIT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"Do not wait for it and do not call train_lora again for the same request\.")
        .unwrap()
});
/// `_PANEL_PICK` (skills.py:375).
static PANEL_PICK: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"The user picks one and registers it as a LoRA").unwrap());
/// `_SETUP` (skills.py:376) — the negative lookahead needs `fancy_regex`.
static SETUP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bthis setup\b(?!\s*\()").unwrap());

/// `_family_ids` (skills.py:387-393): the ids of the family a placeholder names —
/// `qwen-image-2.1` is the `qwen-image` family. No id is guessed: an empty `families`
/// entry is skipped, and the longest matching family key wins (`max(keys, key=len)`,
/// so the first key of equal length, as Python's `max` keeps).
fn family_ids<'a>(ctx: &'a ModelsCtx, asked: &str) -> Option<&'a [String]> {
    let mut best: Option<&'a str> = None;
    for (f, _) in &ctx.families {
        let f = f.as_str();
        if f.is_empty()
            || !(asked == f
                || asked.starts_with(&format!("{f}-"))
                || f.starts_with(&format!("{asked}-")))
        {
            continue;
        }
        if best.map_or(true, |b| f.len() > b.len()) {
            best = Some(f);
        }
    }
    best.map(|k| {
        ctx.families
            .iter()
            .find(|(f, _)| f == k)
            .map(|(_, ids)| ids.as_slice())
            .unwrap_or_default()
    })
}

/// `_contract` (skills.py:396-432): the one contract block every external skill carries, with
/// the setup's real ids and the A1-A6 REST wording.
fn contract(ctx: &ModelsCtx, base: &str) -> String {
    let qwen = family_ids(ctx, "qwen-image-2.1");
    let mut models = if ctx.ids.is_empty() {
        String::from("This setup has no image models.")
    } else {
        let mut s = String::from("Image models in this setup: ");
        s += &ctx
            .ids
            .iter()
            .map(|i| format!("`{i}`"))
            .collect::<Vec<_>>()
            .join(", ");
        if !ctx.default.is_empty() {
            s += &format!("; default `{}`.", ctx.default);
        } else {
            s += ".";
        }
        s
    };
    match qwen {
        Some(ids) => {
            models += &format!(
                " Qwen-Image-2.1 ids here: {}.",
                ids.iter()
                    .enumerate()
                    .map(|(n, i)| format!(
                        "`{i}`{}",
                        if n == 0 {
                            " (default of this family)"
                        } else {
                            ""
                        }
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        None => models += " This setup has no Qwen-Image-2.1 model; do not guess a name.",
    }
    [
        "## External REST API".to_string(),
        format!("These skills are served from {base} by GET /v1/skills. Use this REST contract, not the chat's call rules."),
        models,
        "- Input images: send the bytes as multipart `image` (`image[]` for several) or as JSON `image` / `images` with a `data:` or `http(s)` URL. A relative link `/v1/images/files/<name>` is resolved against ".to_string() + base + "; fetch it and send the bytes, or pass a link you already have as a URL. There is no general `POST /v1/images/files` upload (that POST answers 404): get a link from a `response_format=url` response of `/v1/images/edits`, `/v1/images/upscale`, `/v1/images/segmentations`, `/v1/images/remove-background`, `/v1/images/vectorize`, `/v1/images/controls` or `/v1/videos/files`.",
        "- Result links: a response's `url` is absolute; a chat tool's `/v1/images/files/...` is relative. Copy links exactly, never invent one. Only the newest files are kept, so an old link can 404. Masks and control maps are saved in the same place. `POST /v1/images/segmentations` returns a mask inline (`data[].mask`: base64 PNG with `mask_format=png`, COCO RLE with `mask_format=rle`), not a link.".to_string(),
        "- Requests with no dependency may be sent in parallel. When one depends on another, use the first response's link (as fetched bytes) for the next request; the server has no `group` and no failure cascade. A tool's definition is `GET /v1/skills/<name>`; keep at most two retries on a bad result and change the prompt or region, not only `strength`. The chat's two-stage stub call is chat only.".to_string(),
        "- A 503 with `code: weights_downloading` is not success: wait `Retry-After` seconds (default 30) and resend the same request. A video job returns an id: poll `GET /v1/videos/<id>` for `status` / `progress`, then `GET /v1/videos/<id>/content` (or `?variant=overlay|mask|object_<id>`); do not re-POST the job.".to_string(),
    ]
    .join("\n\n")
}

/// `externalize` (skills.py:434-483): one SKILL.md -> its external form — the front matter kept,
/// each A1-A6 rule applied once in this fixed order, A7 left alone — then the contract block.
pub fn externalize(text: &str, ctx: &ModelsCtx, base: &str) -> String {
    let (head, body) = match FRONT_MATTER.captures(text).unwrap() {
        Some(c) => (
            c.get(1).map(|m| m.as_str()).unwrap_or(""),
            c.get(2).map(|m| m.as_str()).unwrap_or(""),
        ),
        None => ("", text),
    };
    // `placeholder` (skills.py:439-444): the family the placeholder names resolves to its first
    // id in config order; an unknown family says so (and lists the image models, when any).
    let mut body: String = PLACEHOLDER
        .replace_all(body, |caps: &fancy_regex::Captures| -> String {
            let whole = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let inner = &whole[1..whole.len().saturating_sub(1)];
            let asked = match inner.rfind(" model") {
                Some(i) => &inner[..i],
                None => inner,
            };
            let asked = asked.replace("this setup's", "").trim().to_lowercase();
            match family_ids(ctx, &asked) {
                Some(ids) => ids.first().cloned().unwrap_or_default(),
                None => format!(
                    "no such model in this setup{}",
                    if ctx.ids.is_empty() {
                        String::new()
                    } else {
                        format!("; image models: {}", ctx.ids.join(", "))
                    }
                ),
            }
        })
        .into_owned();
    // `rules` (skills.py:447-474): one `pattern.sub(replacement, body)` per row, in order.
    for (re, rep) in [
        (&*ATTACHED_SAY, "Input pictures are the links you pass, in order"),
        (&*ATTACHED, "<input image $1 link>"),
        (&*EXTRA_PICS, "Every input picture is explicit: pass the extras in `image[]` / `images`."),
        (&*MASK_LINK, "the marked picture and the mask (a link in the chat, `data[].mask` inline in a REST `/v1/images/segmentations` response)"),
        (&*PLAN_SAY, "a chart of them drawn for the plan"),
        (&*PLAN_IDS, "the ids are for your own tracking"),
        (&*GROUP, "Requests with no dependency may be sent in parallel; when one depends on another, use the first response's link (as bytes) for the next request. There is no server-side `group` or failure cascade, and `use_text_gpu` is not an API argument."),
        (&*STUB, "A tool's definition is `GET /v1/skills/<name>` and its arguments are the REST contract."),
        (&*REPLY, "Requests with no dependency may be sent in parallel."),
        (&*TWO_REPLIES, "in two consecutive requests"),
        (&*CHAIN, "Each step takes the link the step before it returned as its `image` (fetch a relative link and send the bytes)."),
        (&*DOWNLOAD, "A 503 with `code: weights_downloading` is not success: wait `Retry-After` seconds (default 30) and resend the same request."),
        (&*VIDEO_UP, "POST returns a job id; poll `GET /v1/videos/<id>` for `status` / `progress`, then `GET /v1/videos/<id>/content` for the file. Do not re-POST the job."),
        (&*VIDEO_SEG, "A job, as upscale_video's: poll `GET /v1/videos/<id>` and use `GET .../content` with `?variant=overlay|mask|object_<id>`; do not re-POST. Pick an object by pointing, or fix one missed, with the segmentation job's `prompts`."),
        (&*PANEL, "The chat's training panel runs on the server's LoRA training API: `POST /v1/lora/jobs` and the actions under `/v1/lora/jobs/<id>`."),
        (&*PANEL_HELP, "The panel's steps, each a REST request (`POST /v1/lora/jobs`: a multipart form with `images` and the fields `name`, `kind`, `trigger`, `model`; `POST .../caption` writes the captions and `PUT .../captions` edits them; `POST .../start` takes `steps` (n) and `save_every` (k)):"),
        (&*PANEL_WAIT, "Do not wait for it and do not re-POST: a second `POST /v1/lora/jobs` makes a second job, and `.../start` refuses a job that is queued or running. Read its `status` and `progress` with `GET /v1/lora/jobs/<id>`."),
        (&*PANEL_PICK, "Pick one and register it with `POST /v1/lora/jobs/<id>/register` (JSON `step` and `name`; without `step` it takes the last version)"),
        // `_SETUP`'s f-string (skills.py:473): the base URL rides in parentheses, so the
        // replacement is the only one that interpolates `base`.
        (&*SETUP, "this setup"),
    ] {
        body = if std::ptr::eq(re, &*SETUP) {
            re.replace_all(&body, format!("this setup ({base})")).into_owned()
        } else {
            re.replace_all(&body, rep).into_owned()
        };
    }
    format!("{}{}\n\n{}\n", head, body.trim_end(), contract(ctx, base))
}

/// `_v1_skills_get`'s `{name}` half (server.py:14416-14437): the auth gate, the
/// `skill_not_found` 404, and the 200 `text/markdown` body, split out so the reply shapes are
/// testable without an `AppState` (as `skills_response` does for the index half).
pub fn skills_one_response(
    allowed: bool,
    skills: &Skills,
    name: &str,
    host: &str,
    scheme: &str,
) -> Response {
    if !allowed {
        return deny();
    }
    // `s is None or not s.builtin` (server.py:14417-14422): external_all only reads the built-in
    // dir, so a hit's `builtin` is always true and the None case is the 404.
    if skills.external_get(name).is_none() {
        return json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {"type": "invalid_request_error", "code": "skill_not_found",
                             "message": format!("no skill named {}", py_repr(name))}}),
        );
    }
    // `(builtin_dir / name / "SKILL.md").read_text(encoding="utf-8")` (server.py:14430): a read
    // error raises -> the port's usual 500 shape (external_get just proved the file reads, so this
    // is the race-only mirror).
    let text = match std::fs::read_to_string(skills.builtin_dir.join(name).join("SKILL.md")) {
        Ok(t) => t,
        Err(e) => {
            return json_resp(
                StatusCode::INTERNAL_SERVER_ERROR,
                openai::error_body(500, &e.to_string(), None, None, None),
            )
        }
    };
    let ctx = ModelsCtx::default(); // the images=None shape: no image-model registry here
    let body = externalize(&text, &ctx, &format!("{scheme}://{host}"));
    // `text/markdown; charset=utf-8` + Content-Length (server.py:14432-14434); axum sets
    // Content-Length for a `Bytes` body.
    (
        StatusCode::OK,
        [(CONTENT_TYPE, "text/markdown; charset=utf-8")],
        Bytes::from(body),
    )
        .into_response()
}

/// GET /v1/skills/<name> (server.py:11810, 14409-14437): one built-in skill's SKILL.md converted
/// for outside use, in markdown. The web page's /skills (webui.rs) is untouched.
pub async fn v1_skills_one(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(name): AxPath<String>,
) -> Response {
    // `unquote(path[len("/v1/skills/"):])` (server.py:14416): axum percent-decodes `{name}`.
    // `host` (server.py:14423): Python falls back to the bound `addr[0]:addr[1]`; AppState carries
    // no listening address, so an absent Host yields the empty host in the base URL.
    let host = headers
        .get("host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    // `scheme` (server.py:14424): "https" only when X-Forwarded-Proto says so.
    let scheme = if headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.eq_ignore_ascii_case("https"))
        .unwrap_or(false)
    {
        "https"
    } else {
        "http"
    };
    skills_one_response(
        authorized(&st, &headers),
        &Skills::default(),
        &name,
        host,
        scheme,
    )
}

// --------------------------------------------------------------------------- GET /v1/skills
/// `_v1_skills_get`'s index body (server.py:13512-13516): `{"object": "list", "data":
/// [{"name", "description", "kind", "chars"}]}`; `chars` is the body's length in characters.
pub fn skills_body(skills: &Skills) -> Value {
    let data: Vec<Value> = skills
        .external_all()
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "description": s.description,
                "kind": s.kind(),
                "chars": s.body.chars().count(),
            })
        })
        .collect();
    json!({"object": "list", "data": data})
}

/// The auth gate (server.py:11810-11811: `if self._authorized(): self._v1_skills_get(path)`)
/// and the 200 body, split out so the reply shapes are testable without an `AppState`.
pub fn skills_response(allowed: bool, body: Value) -> Response {
    if !allowed {
        return deny();
    }
    json_resp(StatusCode::OK, body)
}

/// GET /v1/skills (server.py:11810, 14409-14415): the built-in skills' index; the
/// `/v1/skills/<name>` markdown half is `v1_skills_one` above.
pub async fn v1_skills(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    skills_response(authorized(&st, &headers), skills_body(&Skills::default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // ---- JSON-RPC framing / parse
    #[test]
    fn frame_request_shape() {
        assert_eq!(
            frame_request(3, "initialize", json!({"protocolVersion": PROTOCOL})),
            json!({"jsonrpc": "2.0", "id": 3, "method": "initialize",
                          "params": {"protocolVersion": "2025-06-18"}})
        );
    }

    #[test]
    fn frame_notification_omits_missing_params() {
        assert_eq!(
            frame_notification("notifications/initialized", None),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        );
        assert_eq!(
            frame_notification("notifications/cancelled", Some(json!({"requestId": 1}))),
            json!({"jsonrpc": "2.0", "method": "notifications/cancelled",
                          "params": {"requestId": 1}})
        );
    }

    #[test]
    fn frame_result_and_error_shapes() {
        assert_eq!(
            frame_result(json!(7), json!({})),
            json!({"jsonrpc": "2.0", "id": 7, "result": {}})
        );
        assert_eq!(
            frame_error(json!(7), -32601, "Method not found"),
            json!({"jsonrpc": "2.0", "id": 7, "error": {"code": -32601, "message": "Method not found"}})
        );
    }

    #[test]
    fn parse_line_skips_blank_and_non_json() {
        assert!(parse_line("  ").is_none());
        assert!(parse_line("a server that prints to stdout").is_none());
        assert_eq!(
            parse_line(" {\"jsonrpc\": \"2.0\"} "),
            Some(json!({"jsonrpc": "2.0"}))
        );
    }

    #[test]
    fn classifies_server_requests_notifications_and_responses() {
        assert_eq!(
            match classify(&json!({"method": "ping", "id": 5})) {
                Some(Incoming::ServerRequest { id, method }) => (id, method),
                _ => panic!("not a server request"),
            },
            (json!(5), "ping".to_string())
        );
        assert!(matches!(
            classify(&json!({"method": "notifications/message"})),
            Some(Incoming::Notification)
        ));
        assert!(matches!(
            classify(&json!({"id": 2, "result": {}})),
            Some(Incoming::Response { id: 2, .. })
        ));
        // a string id is not one we issued (isinstance(m.get("id"), int))
        assert!(classify(&json!({"id": "2", "result": {}})).is_none());
        assert!(classify(&json!({"id": null, "result": {}})).is_none());
    }

    #[test]
    fn error_and_result_text_mirror_wait() {
        assert_eq!(
            error_text(&json!({"message": "no tools", "code": -32601})),
            "no tools (code -32601)"
        );
        assert_eq!(error_text(&json!("boom")), "boom (code None)");
        assert_eq!(error_text(&json!({"code": 1})), "error (code 1)");
        assert_eq!(result_of(&json!({})), json!({}));
        assert_eq!(
            result_of(&json!({"result": {"tools": []}})),
            json!({"tools": []})
        );
    }

    #[test]
    fn tools_page_filters_and_pages() {
        let page = json!({"tools": [{"name": "search"}, {"title": "no name"}, "not a dict"],
                          "nextCursor": "c1"});
        assert_eq!(
            McpServer::tools_from_page(&page),
            vec![json!({"name": "search"})]
        );
        assert_eq!(McpServer::tools_from_page(&json!({})), Vec::<Value>::new());
    }

    #[test]
    fn config_keys_and_settings_verbatim_messages() {
        let s = settings_from(&json!({})).unwrap();
        assert_eq!(
            (
                s.timeout_s,
                s.max_result_chars,
                s.max_rounds,
                s.start_timeout_s,
                s.image_results
            ),
            (60.0, 20000, 8, 120.0, false)
        );
        let s = settings_from(
            &json!({"mcp": {"timeout_s": 5, "max_rounds": 3, "image_results": true}}),
        )
        .unwrap();
        assert_eq!((s.timeout_s, s.max_rounds, s.image_results), (5.0, 3, true));
        assert_eq!(
            settings_from(&json!({"mcp": {"timeout_s": 0}})).unwrap_err(),
            "[xestrata] config mcp.timeout_s=0: expected a number of seconds > 0"
        );
        assert_eq!(
            settings_from(&json!({"mcp": {"image_results": "yes"}})).unwrap_err(),
            "[xestrata] config mcp.image_results='yes': expected a boolean"
        );
        let servers = servers_from(
            Some(&json!({"a": {"command": "x"}, "b": {"command": "y", "disabled": true}})),
            "config mcp_servers",
        )
        .unwrap();
        assert_eq!(servers.keys().collect::<Vec<_>>(), vec!["a"]);
        assert_eq!(
            servers_from(Some(&json!([])), "config mcp_servers").unwrap_err(),
            "[xestrata] config mcp_servers: the MCP servers must be an object {\"name\": {...}}"
        );
        assert_eq!(servers_from(Some(&json!({"a": {"url": "http://x", "type": "sse"}})), "config mcpServers")
            .unwrap_err(),
            "[xestrata] config mcpServers: MCP server 'a': the old SSE transport (\"type\": \"sse\"); \
             XeStrata speaks Streamable HTTP - most servers offer it at /mcp");
        assert_eq!(servers_from(Some(&json!({"a": {"command": " "}})), "config mcp_servers").unwrap_err(),
                   "[xestrata] config mcp_servers: MCP server 'a' needs \"command\" (a program to start) or \"url\"");
        // the later key wins, as hub_from_config updates the dict twice
        let (servers, _) = hub_from_config(&json!({"mcpServers": {"a": {"url": "u"}},
                                                   "mcp_servers": {"a": {"command": "c"}, "b": {"command": "d"}}}))
            .unwrap().unwrap();
        assert_eq!(servers.keys().collect::<Vec<_>>(), vec!["a", "b"]);
        assert_eq!(servers["a"].get("url").unwrap(), "u");
        assert!(hub_from_config(&json!({})).unwrap().is_none());
        assert_eq!(fmt_g(60.0), "60");
        assert_eq!(fmt_g(1.5), "1.5");
    }

    #[test]
    fn clean_namespaces_and_dedups() {
        assert_eq!(clean("web search!"), "web_search_");
        assert_eq!(clean(""), "x");
        let settings = McpSettings::default();
        let mut a = McpServer::new("web", json!({"command": "x"}), settings.clone());
        a.status = "ready".into();
        a.tools = vec![
            json!({"name": "search"}),
            json!({"name": "search!"}),
            json!({"name": "search?"}),
        ];
        let mut b = McpServer::new("other", json!({"command": "y"}), settings);
        b.status = "failed".into();
        b.tools = vec![json!({"name": "search"})];
        let servers: BTreeMap<String, McpServer> = [("a".to_string(), a), ("b".to_string(), b)]
            .into_iter()
            .collect();
        let r = routes(&servers);
        // "search!" and "search?" both clean to "search_": the second gets the _2 suffix
        assert_eq!(
            r.keys().collect::<Vec<_>>(),
            vec!["web__search", "web__search_", "web__search__2"]
        );
        assert_eq!(
            r["web__search_"],
            ("web".to_string(), "search!".to_string())
        );
        assert_eq!(
            r["web__search__2"],
            ("web".to_string(), "search?".to_string())
        );
    }

    // ---- skills: front matter, quoting, kind
    fn temp_skills(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("xestrata-sidecar-{}-{tag}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    fn write_skill(dir: &Path, name: &str, text: &str) {
        let d = dir.join(name);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("SKILL.md"), text).unwrap();
    }

    #[test]
    fn front_matter_and_body_comment() {
        let (lines, _body_start) = front_matter("---\r\nname: x\r\n---\r\nbody\n").unwrap();
        assert_eq!(lines, vec!["name: x"]);
        assert_eq!(clean_body("  <!-- SPDX -->\n\n text \n"), "text");
        assert_eq!(clean_body(" no comment\n"), "no comment");
        assert!(front_matter("no front matter\n").is_none());
        assert!(front_matter("--- name: x\n").is_none()); // the opening line must end the line
    }

    #[test]
    fn external_read_recovers_quoted_colon_description() {
        let dir = temp_skills("read");
        // the _read_external case: an unquoted description with ": " inside
        write_skill(&dir, "control", "---\nname: control\ndescription: A new image (\"in this pose\": sketch): \
                                    type, image.\nmetadata:\n  kind: tool\n  tool: control\n---\n\nbody text\n");
        let s = read_external(&dir.join("control/SKILL.md")).unwrap();
        assert_eq!(
            s.description,
            "A new image (\"in this pose\": sketch): type, image."
        );
        assert_eq!(s.kind(), "tool");
        assert_eq!(s.body, "body text");
        assert!(s.builtin);
        assert_eq!(s.meta.get("kind").map(String::as_str), Some("tool"));
        // a single-quoted YAML value and the kind/tool/user fallbacks
        write_skill(
            &dir,
            "natural",
            "---\nname: natural\ndescription: 'It''s natural.'\nmetadata:\n  kind: ''\n---\n\nb\n",
        );
        assert_eq!(
            read_external(&dir.join("natural/SKILL.md")).unwrap().kind(),
            "user"
        );
        write_skill(
            &dir,
            "always",
            "---\nname: always\ndescription: d\nmetadata:\n  kind: always\n---\nb\n",
        );
        assert_eq!(
            read_external(&dir.join("always/SKILL.md")).unwrap().kind(),
            "always"
        );
        // the name must be the folder's, and an empty body is an error
        write_skill(
            &dir,
            "mismatch",
            "---\nname: other\ndescription: d\n---\nb\n",
        );
        assert!(read_external(&dir.join("mismatch/SKILL.md")).is_err());
        write_skill(
            &dir,
            "empty",
            "---\nname: empty\ndescription: d\n---\n\n  \n",
        );
        assert_eq!(
            read_external(&dir.join("empty/SKILL.md")).unwrap_err().0,
            "the skill has no body below its front matter"
        );
    }

    #[test]
    fn external_all_sorted_skips_unreadable() {
        let dir = temp_skills("all");
        write_skill(
            &dir,
            "booru",
            "---\nname: booru\ndescription: Danbooru tags.\nmetadata:\n  kind: style\n---\nbody\n",
        );
        write_skill(&dir, "anima", "---\nname: anima\ndescription: An Anima prompt - tag order.\nmetadata:\n  kind: model\n---\n多 byte 本文\n");
        std::fs::create_dir_all(dir.join(".hidden")).unwrap();
        std::fs::write(dir.join(".hidden/SKILL.md"), "x").unwrap();
        std::fs::create_dir_all(dir.join("no-file")).unwrap();
        let skills = Skills { builtin_dir: dir };
        let all = skills.external_all();
        assert_eq!(
            all.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
            vec!["anima", "booru"]
        );
        assert_eq!(all[0].body.chars().count(), 9); // len(s.body) counts code points
        assert_eq!(all[1].kind(), "style");
        assert_eq!(Skills::default().builtin_dir, PathBuf::from("serve/skills"));
    }

    #[test]
    fn skills_body_reply_shape() {
        let dir = temp_skills("body");
        write_skill(
            &dir,
            "booru",
            "---\nname: booru\ndescription: Danbooru tags.\nmetadata:\n  kind: style\n---\nbody\n",
        );
        let body = skills_body(&Skills {
            builtin_dir: dir.clone(),
        });
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"][0]["name"], "booru");
        assert_eq!(body["data"][0]["description"], "Danbooru tags.");
        assert_eq!(body["data"][0]["kind"], "style");
        assert_eq!(body["data"][0]["chars"], 4); // len("body")
                                                 // a missing built-in dir is the empty list, as external_all returns []
        let missing = skills_body(&Skills {
            builtin_dir: dir.join("nope"),
        });
        assert_eq!(missing, json!({"object": "list", "data": []}));
    }

    #[test]
    fn externalize_front_matter_and_rules() {
        // `externalize` (skills.py:434-483): the front matter kept verbatim, the A1/A4/A6 rules
        // replaced, an unknown family's placeholder resolved, and the contract block appended.
        let text = "---\nname: demo\ndescription: A demo.\n---\n\n\
                    The user's pictures are `attached:1`, `attached:2`, ... in attachment order: attached:2.\n\
                    A tool given as one line: call it with the arguments its line names; its first call answers with the rest.\n\
                    Call <this setup's qwen-image-2.1 model> in this setup.\n\n";
        let out = externalize(text, &ModelsCtx::default(), "http://127.0.0.1:8080");
        assert!(out.starts_with("---\nname: demo\ndescription: A demo.\n---\n"));
        assert!(
            out.contains("Input pictures are the links you pass, in order: <input image 2 link>.")
        );
        assert!(out.contains("A tool's definition is `GET /v1/skills/<name>` and its arguments are the REST contract."));
        // an empty ctx has no families: the placeholder says so without the model list (skills.py:442),
        // and the later `_SETUP` rule parenthesizes every "this setup", the placeholder's too
        assert!(out.contains("Call no such model in this setup (http://127.0.0.1:8080) in this setup (http://127.0.0.1:8080)."));
        // `body.rstrip() + "\n\n" + _contract + "\n"` (skills.py:483)
        assert!(out.contains("in this setup (http://127.0.0.1:8080).\n\n## External REST API\n"));
        assert!(out.ends_with("then `GET /v1/videos/<id>/content` (or `?variant=overlay|mask|object_<id>`); do not re-POST the job.\n"));
    }

    #[test]
    fn externalize_family_ids() {
        // `_family_ids` (skills.py:387-393): `qwen-image-2.1` names the `qwen-image` family
        // (asked.startswith(f + "-")), and the longest key wins; ids[0] is the family's first id.
        let ctx = ModelsCtx {
            ids: vec!["m1".into(), "m2".into()],
            default: "m1".into(),
            families: vec![
                ("qwen-image".into(), vec!["m1".into()]),
                ("z-image".into(), vec!["m2".into()]),
            ],
        };
        let out = externalize(
            "no front matter: <this setup's qwen-image-2.1 model>\n",
            &ctx,
            "http://h:1",
        );
        assert!(out.starts_with("no front matter: m1\n"));
        // `_contract` (skills.py:399-408) lists the ids, the default and the family's ids
        assert!(out.contains("Image models in this setup: `m1`, `m2`; default `m1`."));
        assert!(out.contains("Qwen-Image-2.1 ids here: `m1` (default of this family)."));
    }

    #[test]
    fn v1_skills_one_404() {
        let dir = temp_skills("one");
        write_skill(
            &dir,
            "booru",
            "---\nname: booru\ndescription: Danbooru tags.\n---\nbody\n",
        );
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let skills = Skills { builtin_dir: dir };
            // `skill_not_found` (server.py:14417-14421), with f"...{name!r}" quoting
            let res = skills_one_response(true, &skills, "nope", "127.0.0.1:8080", "http");
            assert_eq!(res.status(), StatusCode::NOT_FOUND);
            let bytes = axum::body::to_bytes(res.into_body(), 16_384).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes).unwrap(),
                json!({"error": {"type": "invalid_request_error", "code": "skill_not_found",
                                 "message": "no skill named 'nope'"}})
            );
            // the auth gate comes first (server.py:11810-11811)
            let res = skills_one_response(false, &skills, "booru", "127.0.0.1:8080", "http");
            assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
            // a known name answers text/markdown with the front matter kept
            let res = skills_one_response(true, &skills, "booru", "127.0.0.1:8080", "http");
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(
                res.headers().get(CONTENT_TYPE).unwrap().to_str().unwrap(),
                "text/markdown; charset=utf-8"
            );
            let bytes = axum::body::to_bytes(res.into_body(), 65_536).await.unwrap();
            assert!(std::str::from_utf8(&bytes)
                .unwrap()
                .starts_with("---\nname: booru\ndescription: Danbooru tags.\n---\n"));
        });
    }

    #[test]
    fn skills_response_401_and_200_shapes() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let res = skills_response(false, json!({"object": "list", "data": []}));
            assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
            let bytes = axum::body::to_bytes(res.into_body(), 16_384).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes).unwrap(),
                json!({
                    "error": {"message": "missing or wrong API key", "type": "authentication_error",
                              "param": null, "code": null},
                })
            );
            let res = skills_response(true, json!({"object": "list", "data": [{"name": "x"}]}));
            assert_eq!(res.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(res.into_body(), 16_384).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<Value>(&bytes).unwrap(),
                json!({"object": "list", "data": [{"name": "x"}]})
            );
        });
    }
}
