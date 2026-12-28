// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! OpenAI wire shapes: request extraction, engine sampling keys, error bodies, chunks.
//!
//! Mirrors serve/server.py: `sampling_keys` (server.py:2166, the common subset), `api_error_body`
//! (server.py:11045), `stop_strings` (server.py:5835), `max limit = max_completion_tokens ||
//! max_tokens` (negative = the rest), ids `cmpl-`/`chatcmpl-` + uuid hex[:24], and
//! `system_fingerprint` (server.py:9874).

use serde_json::{json, Map, Value};
use uuid::Uuid;

pub fn new_id(prefix: &str) -> String {
    let h = Uuid::new_v4().simple().to_string();
    format!("{prefix}-{}", &h[..24])
}

pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// `system_fingerprint` (server.py:9874): names the engine build and the model, so it changes
/// when either does. (Python hashes sha256; a stable 12-hex digest is what the field promises.)
pub fn system_fingerprint(version: Option<&str>, model: &str) -> String {
    let input = format!("{}|{}", version.unwrap_or(""), model);
    let mut h: u64 = 0xcbf29ce484222325; // FNV-1a 64: stable, changes with either input
    for b in input.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("fp_{}", &format!("{h:016x}")[..12])
}

fn fnum(m: &Map<String, Value>, key: &str) -> Option<f64> {
    m.get(key).and_then(|v| v.as_f64())
}

/// The common core of `sampling_keys` (serve/server.py:2166): temperature (float > 0.0),
/// top_p (< 1.0), top_k (int clamped 0..64), min_p (0 < v <= 1), seed (int > 0), the three
/// penalties plus `penalty_last_n` (default 64 when any is set), and `cvec=0` when
/// `refusal_removal` is false. The Python server adds phase/draft/grammar keys this port omits.
pub fn sampling_keys(req: &Value) -> String {
    let m = match req.as_object() {
        Some(m) => m,
        None => return String::new(),
    };
    let mut out = String::new();
    if let Some(t) = fnum(m, "temperature") {
        if t > 0.0 {
            out.push_str(&format!(" temperature={t}"));
        }
    }
    if let Some(p) = fnum(m, "top_p") {
        if p < 1.0 {
            out.push_str(&format!(" top_p={p}"));
        }
    }
    if let Some(k) = m.get("top_k").and_then(|v| v.as_i64()) {
        let k = k.clamp(0, 64);
        if k > 0 {
            out.push_str(&format!(" top_k={k}"));
        }
    }
    if let Some(p) = fnum(m, "min_p") {
        if p > 0.0 && p <= 1.0 {
            out.push_str(&format!(" min_p={p}"));
        }
    }
    let rep = fnum(m, "repetition_penalty").filter(|v| *v != 1.0);
    let freq = fnum(m, "frequency_penalty").filter(|v| *v != 0.0);
    let pres = fnum(m, "presence_penalty").filter(|v| *v != 0.0);
    if rep.is_some() || freq.is_some() || pres.is_some() {
        if let Some(v) = rep {
            out.push_str(&format!(" penalty_repeat={v}"));
        }
        if let Some(v) = freq {
            out.push_str(&format!(" penalty_freq={v}"));
        }
        if let Some(v) = pres {
            out.push_str(&format!(" penalty_present={v}"));
        }
        match m.get("penalty_last_n").and_then(|v| v.as_i64()) {
            Some(n) if n >= 0 => out.push_str(&format!(" penalty_last_n={n}")),
            _ => out.push_str(" penalty_last_n=64"),
        }
    }
    if let Some(s) = m.get("seed").and_then(|v| v.as_i64()) {
        if s > 0 {
            out.push_str(&format!(" seed={s}"));
        }
    }
    if m.get("refusal_removal").and_then(|v| v.as_bool()) == Some(false) {
        out.push_str(" cvec=0");
    }
    out
}

/// `n` for `/v1/chat/completions` (server.py:14082-14085): 1 when absent; a bool, a non-int or
/// anything outside 1..128 raises `n must be a whole number from 1 to 128`.
pub fn n_value(req: &Value) -> Result<i64, String> {
    match req.get("n") {
        None => Ok(1),
        Some(v) if v.is_boolean() => Err("n must be a whole number from 1 to 128".into()),
        Some(v) => match v.as_i64() {
            Some(n) if (1..=128).contains(&n) => Ok(n),
            _ => Err("n must be a whole number from 1 to 128".into()),
        },
    }
}

/// `n_choices` for `POST /v1/completions` (server.py:9969-9971): only 1 is accepted.
pub fn n_only_one(req: &Value) -> Result<(), String> {
    match req.get("n") {
        None => Ok(()),
        Some(v) if v.is_boolean() || v.as_i64() != Some(1) => {
            Err("n: only 1 is supported on POST /v1/completions".into())
        }
        _ => Ok(()),
    }
}

/// `max_completion_tokens || max_tokens`; a negative value (llama.cpp's -1) means "the rest".
pub fn max_new(req: &Value) -> Option<i64> {
    let m = req.as_object()?;
    let v = m
        .get("max_completion_tokens")
        .and_then(|v| v.as_i64())
        .or_else(|| m.get("max_tokens").and_then(|v| v.as_i64()));
    match v {
        Some(v) if v >= 0 => Some(v),
        _ => None,
    }
}

/// `_history_call_names` + `with_history_tools` (server.py:9484-9525, #4663): a tool name the
/// request's own assistant turns already called - Chat Completions `tool_calls[].function.name`,
/// an Anthropic `content[].tool_use` block's `name`, or a Responses `input[]`
/// `function_call`/`custom_tool_call` item's `name` (`namespace.name` when a namespace is set) -
/// counts as declared, so a later call for it parses as a call instead of raw prose.  Nothing is
/// added when the request declared no tools at all (`null`/`[]`), for a non-object request, or
/// for a name that is already declared; a `function` that is neither absent nor an object is the
/// shape Python's `except` bails on, leaving the tools as they were.
pub fn with_history_tools(tools: &Value, req: &Value) -> Value {
    // `not tools or not isinstance(req, dict)` (server.py:9512).
    let Some(list) = tools.as_array() else {
        return tools.clone();
    };
    if list.is_empty() || !req.is_object() {
        return tools.clone();
    }
    let mut have: std::collections::HashSet<String> = list
        .iter()
        .filter_map(|t| {
            t.as_object()
                .and_then(|t| t.get("name"))
                .and_then(|v| v.as_str())
        })
        .map(str::to_string)
        .collect();
    let mut extra: Vec<Value> = Vec::new();
    for message in req
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
    {
        let Some(m) = message.as_object() else {
            continue;
        };
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        for call in m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[])
        {
            // (call.get("function") or {}).get("name") for a dict call; None for anything else.
            let name = match call.as_object() {
                Some(c) => match c.get("function") {
                    None | Some(Value::Null) => None,
                    Some(f) => match f.as_object() {
                        Some(f) => f.get("name").and_then(|v| v.as_str()),
                        None => return tools.clone(), // str.get on a non-dict: Python's bail
                    },
                },
                None => None,
            };
            push_history_name(name, &mut have, &mut extra);
        }
        for block in m
            .get("content")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[])
        {
            if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                push_history_name(
                    block.get("name").and_then(|v| v.as_str()),
                    &mut have,
                    &mut extra,
                );
            }
        }
    }
    for item in req
        .get("input")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
    {
        let Some(it) = item.as_object() else {
            continue;
        };
        let ty = it.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "function_call" && ty != "custom_tool_call" {
            continue;
        }
        let name = it.get("name").and_then(|v| v.as_str());
        let ns = it.get("namespace").and_then(|v| v.as_str());
        match name {
            // f"{item['namespace']}.{name}" only when both are non-empty strings.
            Some(n) if !n.is_empty() && ns.is_some_and(|s| !s.is_empty()) => {
                let full = format!("{}.{}", ns.unwrap(), n);
                push_history_name(Some(&full), &mut have, &mut extra);
            }
            _ => push_history_name(name, &mut have, &mut extra),
        }
    }
    if extra.is_empty() {
        return tools.clone();
    }
    let mut out = list.to_vec();
    out.extend(extra);
    Value::Array(out)
}

/// One `names.append` + dedup step of `_history_call_names` (server.py:9489-9503) feeding
/// `with_history_tools`' `have.add(name); extra.append(...)` (server.py:9517-9519): a non-str or
/// empty name is dropped, and a name already seen adds nothing.
fn push_history_name(
    name: Option<&str>,
    have: &mut std::collections::HashSet<String>,
    extra: &mut Vec<Value>,
) {
    if let Some(name) = name.filter(|s| !s.is_empty()) {
        if have.insert(name.to_string()) {
            extra.push(json!({"name": name, "parameters": {"type": "object", "properties": {}}}));
        }
    }
}

/// `stop_strings` (server.py:5835): a string or a list of up to 4 non-empty strings.
pub fn stop_strings(req: &Value) -> Result<Vec<String>, String> {
    let Some(v) = req.get("stop") else {
        return Ok(vec![]);
    };
    let list: Vec<&Value> = if v.is_string() {
        vec![v]
    } else if let Some(a) = v.as_array() {
        a.iter().collect()
    } else {
        return Err("stop must be a string or a list of strings".into());
    };
    if list.len() > 4 {
        return Err("stop takes at most 4 strings".into());
    }
    let mut out = Vec::new();
    for s in list {
        let Some(s) = s.as_str() else {
            return Err("stop must be a string or a list of strings".into());
        };
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

/// `cut` (server.py:2200): the text up to the earliest stop hit, and whether one hit.
pub fn cut(text: &str, stop: &[String]) -> (String, bool) {
    let mut best: Option<usize> = None;
    for s in stop {
        if let Some(i) = text.find(s.as_str()) {
            best = Some(best.map_or(i, |b| b.min(i)));
        }
    }
    match best {
        Some(i) => (text[..i].to_string(), true),
        None => (text.to_string(), false),
    }
}

/// `api_error_body` (server.py:11045) in the OpenAI /v1/ shape: {"error": {message, type, param, code}}.
pub fn error_body(
    status: u16,
    message: &str,
    kind: Option<&str>,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    let t = kind.unwrap_or(match status {
        401 => "authentication_error",
        s if s >= 500 => "server_error",
        _ => "invalid_request_error",
    });
    json!({"error": {"message": message, "type": t, "param": param, "code": code}})
}

pub fn usage(prompt: i64, completion: i64) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
}

pub struct ChunkIds {
    pub id: String,
    pub created: i64,
    pub model: String,
    pub fingerprint: String,
}

impl ChunkIds {
    pub fn new(model: &str, fingerprint: &str) -> Self {
        Self {
            id: new_id("chatcmpl"),
            created: now_unix(),
            model: model.to_string(),
            fingerprint: fingerprint.to_string(),
        }
    }

    /// The chunk body of `_openai_chunks` (serve/server.py:10467).
    pub fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.chunk_at(delta, finish, 0)
    }

    /// `openai_choices` (serve/server.py:10578): each choice's chunks carry the first choice's
    /// `id`/`created` (one `ChunkIds` for the whole request) under that choice's `index`.
    pub fn chunk_at(&self, delta: Value, finish: Option<&str>, index: i64) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "system_fingerprint": self.fingerprint,
               "choices": [{"index": index, "delta": delta, "finish_reason": finish}]})
    }
}
