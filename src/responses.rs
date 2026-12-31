// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/responses: OpenAI's Responses dialect (serve/responses.py), stateless on the chat path.
//! `check_request`'s 400s (serve/responses.py:703), `input_messages` (:154) -> the chat
//! template's messages, and the `Assembler`'s (:738) typed events in the official order:
//! response.created, response.in_progress, response.output_item.added, response.content_part.added,
//! the deltas, ...done events, response.output_item.done, response.completed / response.incomplete /
//! response.failed. Nothing is stored: GET/DELETE /v1/responses/{id}, POST .../cancel and
//! POST /v1/responses/compact answer OpenAI's 404 in JSON (server.py:11396-11400, 12353-12356).
//!
//! This port omits the Python server's hosted tools (image_generation/web_search), the
//! `text.format` validator, logprobs/`include`, `with_strict_defaults`/`strict_compatible`,
//! `cut_arguments`/`declared_parameters` and the shared-`settings` defaults: a truncated
//! `function_call.arguments` JSON string is kept as text, as `_arguments` does when the repair
//! does not apply.

use std::sync::Arc;

use crate::jsonbody::JiterJson;
use axum::extract::{Path as AxPath, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::engine::sampling_keys;
use crate::gen::{run_gen, GenMsg};
use crate::openai;
use crate::routes::{authorized, deny, json_resp, sidecar, sidecar_error, AppState, LastPrompt};

/// `ResponsesError` (serve/responses.py:45): a request error in the Responses format,
/// `{"error": {"message", "type", "param", "code"}}` (`error_body`, :56).
#[derive(Debug)]
pub struct ResponsesError {
    message: String,
    param: Option<String>,
    code: Option<String>,
    status: u16,
    kind: &'static str,
}

impl ResponsesError {
    /// The `{"error": {"message": ...}}` text, for the `--textkit` sidecar's error line.
    pub fn message(&self) -> &str {
        &self.message
    }

    fn new(message: impl Into<String>, param: Option<&str>, code: Option<&str>) -> Self {
        ResponsesError {
            message: message.into(),
            param: param.map(str::to_string),
            code: code.map(str::to_string),
            status: 400,
            kind: "invalid_request_error",
        }
    }
    fn body(&self) -> Value {
        openai::error_body(
            self.status,
            &self.message,
            Some(self.kind),
            self.param.as_deref(),
            self.code.as_deref(),
        )
    }
}

/// `error_body(str(e), "server_error", code="server_error")` for an engine failure
/// (server.py:14278, 14364-14366).
fn server_error(status: u16, message: &str) -> Value {
    openai::error_body(
        status,
        message,
        Some("server_error"),
        None,
        Some("server_error"),
    )
}

/// `new_id` (serve/responses.py:60): `resp_`/`msg_`/`rs_`/`fc_`/`call_` + uuid4 hex (underscore,
/// unlike the chat path's `chatcmpl-`).
fn new_id(prefix: &str) -> String {
    format!("{}_{}", prefix, Uuid::new_v4().simple())
}

/// Python truthiness for a JSON value (an empty string/0/None/false/[] is falsy).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `json.dumps(x)`: serde_json's compact form with Python's `": "`/`", "` separators.
fn py_dumps(v: &Value) -> String {
    match v {
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, x)| format!("{}: {}", json!(k), py_dumps(x)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(py_dumps).collect::<Vec<_>>().join(", ")
        ),
        other => serde_json::to_string(other).unwrap(),
    }
}

/// `{x!r}` in an error message: `None`, `True`, `'text'` (Python's repr, not JSON's).
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::String(s) => {
            if s.contains('\'') && !s.contains('"') {
                format!("\"{s}\"")
            } else {
                format!("'{}'", s.replace('\'', "\\'"))
            }
        }
        other => other.to_string(),
    }
}

/// `check_request` (serve/responses.py:703): what this stateless server cannot do, refused
/// before anything runs.
fn check_request(req: &Value) -> Result<(), ResponsesError> {
    if truthy(req.get("previous_response_id")) {
        return Err(ResponsesError::new(
            "this server keeps no responses (stateless): send the whole conversation \
                                        in input instead of previous_response_id",
            Some("previous_response_id"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(req.get("conversation")) {
        return Err(ResponsesError::new(
            "this server keeps no conversations (stateless): send the whole \
                                        conversation in input",
            Some("conversation"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(req.get("background")) {
        return Err(ResponsesError::new(
            "background responses are not supported: use stream or wait for the answer",
            Some("background"),
            Some("unsupported_parameter"),
        ));
    }
    if truthy(req.get("prompt")) {
        return Err(ResponsesError::new(
            "stored prompt templates are not supported: send instructions and input",
            Some("prompt"),
            Some("unsupported_parameter"),
        ));
    }
    // -1 and 0 mean no cap, as max_tokens does on the chat path; anything lower is a mistake.
    if let Some(n) = req.get("max_output_tokens") {
        if n.is_boolean() || !n.is_i64() || n.as_i64().unwrap() < -1 {
            return Err(ResponsesError::new(
                "max_output_tokens must be 1 or more, or -1 or 0 for no cap",
                Some("max_output_tokens"),
                None,
            ));
        }
    }
    if let Some(r) = req.get("reasoning") {
        if !r.is_object() {
            return Err(ResponsesError::new(
                "reasoning must be an object",
                Some("reasoning"),
                None,
            ));
        }
    }
    Ok(())
}

/// `_content` (serve/responses.py:65): a message's content -> the template's form: a string, or
/// text and image parts.
fn content_parts(content: Option<&Value>, param: &str) -> Result<Value, ResponsesError> {
    let Some(c) = content else {
        return Ok(json!(""));
    };
    if let Some(s) = c.as_str() {
        return Ok(json!(s));
    }
    let Some(list) = c.as_array() else {
        return Err(ResponsesError::new(
            "expected a string or an array of content parts",
            Some(param),
            None,
        ));
    };
    let mut parts: Vec<Value> = Vec::new();
    for (j, part) in list.iter().enumerate() {
        let p = format!("{param}[{j}]");
        if let Some(s) = part.as_str() {
            parts.push(json!({"type": "text", "text": s}));
            continue;
        }
        let Some(obj) = part.as_object() else {
            return Err(ResponsesError::new(
                "expected a content part object",
                Some(&p),
                None,
            ));
        };
        let kind = obj.get("type");
        match kind.and_then(|v| v.as_str()) {
            Some(
                k @ ("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text"),
            ) => {
                let _ = k;
                parts.push(json!({"type": "text",
                                  "text": obj.get("text").and_then(|v| v.as_str()).unwrap_or("")}));
            }
            Some("refusal") => {
                parts.push(json!({"type": "text",
                                  "text": obj.get("refusal").and_then(|v| v.as_str()).unwrap_or("")}));
            }
            Some("input_image") | Some("image_url") => {
                let url = obj.get("image_url");
                if !truthy(url) {
                    return Err(ResponsesError::new(
                        "only images given as image_url (a data: or http(s) URL) are \
                                                    supported; this server keeps no files",
                        Some(&p),
                        Some("unsupported_parameter"),
                    ));
                }
                let mut part = json!({"type": "input_image", "image_url": url});
                if obj.contains_key("detail") {
                    part["detail"] = obj["detail"].clone();
                }
                parts.push(part);
            }
            Some("input_file") => parts.push(file_item(part, &p)?),
            _ => {
                return Err(ResponsesError::new(
                    format!(
                        "content parts of type {} are not supported (text, images and files are)",
                        py_repr(kind.unwrap_or(&Value::Null))
                    ),
                    Some(&p),
                    Some("unsupported_parameter"),
                ));
            }
        }
    }
    Ok(Value::Array(parts))
}

/// `mimetypes.guess_type(name)[0]` for a bare-base64 `file_data` (serve/frontend.py:326).
fn guess_mime(name: &str) -> &'static str {
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "txt" | "md" => "text/plain",
        "pdf" => "application/pdf",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "csv" => "text/csv",
        "json" => "application/json",
        _ => "application/octet-stream",
    }
}

/// `file_item` (serve/frontend.py:326), wrapped by `_content` into a `ResponsesError`
/// (`file_id` needs a Files API this server does not have).
fn file_item(part: &Value, path: &str) -> Result<Value, ResponsesError> {
    let obj = part.as_object().expect("checked by the caller");
    let inner = obj.get("file");
    let src: &Map<String, Value> = if obj.get("type").and_then(|v| v.as_str()) == Some("file")
        && inner.map(|v| v.is_object()) == Some(true)
    {
        inner.unwrap().as_object().unwrap()
    } else {
        obj
    };
    if truthy(src.get("file_id")) {
        return Err(ResponsesError::new(
            format!(
                "{path}: a file_id needs a Files API, which this server does not \
                                                have: send the file itself (file_data)"
            ),
            Some(path),
            Some("unsupported_parameter"),
        ));
    }
    let data = src
        .get("file_data")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let url = src
        .get("file_url")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let name = src
        .get("filename")
        .map(|v| match v {
            Value::Null => String::new(),
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .unwrap_or_default();
    if data.is_none() && url.is_none() {
        return Err(ResponsesError::new(
            format!("{path}: a file needs file_data (a data: URL or base64) or file_url"),
            Some(path),
            Some("unsupported_parameter"),
        ));
    }
    let data = match data {
        Some(d) if d.starts_with("data:") => Some(d.to_string()),
        Some(d) => Some(format!("data:{};base64,{d}", guess_mime(&name))),
        None => None,
    };
    let mime = data
        .as_deref()
        .and_then(|d| d.strip_prefix("data:"))
        .and_then(|d| d.split(';').next())
        .map(str::to_string);
    let mut item = json!({"type": "file", "data": data,
                          "url": if data.is_some() { Value::Null } else { json!(url) },
                          "name": name, "mime": mime});
    if let Some(pages) = src.get("pages") {
        item["pages"] = pages.clone();
    }
    Ok(item)
}

/// `base64.b64decode(s, validate=True)`: strict alphabet, padded length.
fn b64_decode(s: &str) -> Result<Vec<u8>, ()> {
    fn val(c: u8) -> Result<u32, ()> {
        match c {
            b'A'..=b'Z' => Ok(u32::from(c - b'A')),
            b'a'..=b'z' => Ok(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Ok(u32::from(c - b'0') + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(()),
        }
    }
    let bytes: Vec<u8> = s.bytes().collect();
    if bytes.len() % 4 != 0 {
        return Err(());
    }
    let pad = bytes.iter().rev().take_while(|b| **b == b'=').count();
    if pad > 2 || bytes[..bytes.len() - pad].iter().any(|b| val(*b).is_err()) {
        return Err(());
    }
    let mut out: Vec<u8> = Vec::new();
    let mut acc: u32 = 0;
    let mut bits = 0;
    for b in &bytes[..bytes.len() - pad] {
        acc = (acc << 6) | val(*b)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

/// `_reasoning_text` (serve/responses.py:105): the thinking a reasoning item carries.
fn reasoning_text(item: &Value, param: &str) -> Result<String, ResponsesError> {
    let texts: Vec<&str> = item
        .get("content")
        .and_then(|v| v.as_array())
        .map(|a| a.iter())
        .into_iter()
        .flatten()
        .filter(|p| {
            p.is_object()
                && matches!(
                    p.get("type").and_then(|v| v.as_str()),
                    Some("reasoning_text") | Some("text")
                )
        })
        .map(|p| p.get("text").and_then(|v| v.as_str()).unwrap_or(""))
        .collect();
    if !texts.is_empty() {
        return Ok(texts.concat());
    }
    let summary: Vec<&str> = item
        .get("summary")
        .and_then(|v| v.as_array())
        .map(|a| a.iter())
        .into_iter()
        .flatten()
        .filter(|p| p.is_object() && p.get("type").and_then(|v| v.as_str()) == Some("summary_text"))
        .map(|p| p.get("text").and_then(|v| v.as_str()).unwrap_or(""))
        .collect();
    let enc = item.get("encrypted_content").and_then(|v| v.as_str());
    let own = enc
        .map(|e| e.starts_with(ENCRYPTED_PREFIX))
        .unwrap_or(false);
    if !summary.is_empty() && !own {
        return Ok(summary.join("\n\n"));
    }
    if own {
        let b64 = &enc.unwrap()[ENCRYPTED_PREFIX.len()..];
        let decoded =
            b64_decode(b64).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|_| ()));
        return match decoded {
            Ok(v) => Ok(v
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string()),
            Err(_) => Err(ResponsesError::new(
                "this reasoning item's encrypted_content is damaged",
                Some(&format!("{param}.encrypted_content")),
                Some("invalid_encrypted_content"),
            )),
        };
    }
    Ok(String::new())
}

const ENCRYPTED_PREFIX: &str = "strata.r1:";

/// `_arguments` (serve/responses.py:127): a function_call's arguments (a JSON string) -> the
/// mapping the template renders. A call the output ended inside is salvaged by
/// `cut_arguments` unless the tool declares an `arguments` parameter of its own (#510).
fn arguments(
    raw: Option<&Value>,
    param: &str,
    declared: Option<&std::collections::HashSet<String>>,
) -> Result<Value, ResponsesError> {
    let Some(v) = raw else {
        return Ok(json!({}));
    };
    if v.is_object() {
        return Ok(v.clone());
    }
    if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Ok(json!({}));
        }
        return match serde_json::from_str::<Value>(s) {
            Ok(parsed) if parsed.is_object() => Ok(parsed),
            Ok(parsed) => Ok(json!({"arguments": parsed})),
            Err(_) => {
                if declared.is_none() || !declared.unwrap().contains("arguments") {
                    if let Some(cut) = crate::parser::cut_arguments(s) {
                        return Ok(cut);
                    }
                }
                Ok(json!({"arguments": s}))
            }
        };
    }
    Err(ResponsesError::new(
        "function_call arguments must be a JSON string",
        Some(param),
        None,
    ))
}

/// `_tool_output` (serve/responses.py:147): a function_call_output's `output`.
fn tool_output(item: &Value, param: &str) -> Result<Value, ResponsesError> {
    let out = item.get("output");
    if let Some(o) = out {
        if o.is_object() {
            return Ok(json!(py_dumps(o)));
        }
        if o.is_string() {
            return Ok(o.clone());
        }
    }
    content_parts(out, &format!("{param}.output"))
}

/// HOSTED_ITEMS (serve/responses.py:277): a hosted tool's item -> whose turn it joins.
fn hosted_role(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "web_search_call"
        | "file_search_call"
        | "code_interpreter_call"
        | "computer_call"
        | "local_shell_call"
        | "mcp_call"
        | "mcp_list_tools"
        | "mcp_approval_request"
        | "tool_search_call" => "assistant",
        "computer_call_output"
        | "local_shell_call_output"
        | "mcp_approval_response"
        | "tool_search_output" => "user",
        _ => return None,
    })
}

/// `_hosted_note` (serve/responses.py:287): a hosted tool's item as one line of text.
fn hosted_note(item: &Value) -> String {
    fn short(v: &Value) -> Value {
        if let Some(s) = v.as_str() {
            if let Some(rest) = s.strip_prefix("data:") {
                return json!(match rest.find(';') {
                    Some(i) => format!("({} data)", &rest[..i]),
                    None => "(data)".to_string(),
                });
            }
            return json!(s);
        }
        if let Some(o) = v.as_object() {
            return Value::Object(o.iter().map(|(k, x)| (k.clone(), short(x))).collect());
        }
        if let Some(a) = v.as_array() {
            return json!(a.iter().map(short).collect::<Vec<_>>());
        }
        v.clone()
    }
    let fields: Map<String, Value> = item
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| k.as_str() != "id" && k.as_str() != "type" && k.as_str() != "status")
        .map(|(k, v)| (k.clone(), short(v)))
        .collect();
    format!(
        "[{}] {}",
        item["type"].as_str().unwrap_or(""),
        serde_json::to_string(&fields).unwrap()
    )
}

/// `_order_tool_results` (serve/responses.py:330): each run of tool messages is put in the order
/// of the calls of the model's turn before it, then the private `_call_id`s are dropped.
/// (`_name_tool_results` only names them for the Inkling template family, not ported here.)
fn order_tool_results(messages: &mut Vec<Value>) {
    let mut i = 0;
    while i < messages.len() {
        if messages[i].get("role").and_then(|v| v.as_str()) != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < messages.len() && messages[j].get("role").and_then(|v| v.as_str()) == Some("tool")
        {
            j += 1;
        }
        let mut calls: Vec<String> = Vec::new();
        let mut k = i as i64 - 1;
        while k >= 0
            && messages[k as usize].get("role").and_then(|v| v.as_str()) == Some("assistant")
        {
            let mut ids: Vec<String> = messages[k as usize]
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|c| {
                            c.get("_call_id")
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default();
            ids.extend(calls);
            calls = ids;
            k -= 1;
        }
        let rank: std::collections::HashMap<String, usize> = calls
            .iter()
            .enumerate()
            .filter(|(_, cid)| !cid.is_empty())
            .map(|(n, cid)| (cid.clone(), n))
            .collect();
        let results: Vec<String> = messages[i..j]
            .iter()
            .map(|m| {
                m.get("_call_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string()
            })
            .collect();
        let unique = results
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            == results.len();
        if results.iter().all(|cid| rank.contains_key(cid)) && unique {
            messages[i..j]
                .sort_by_key(|m| rank[m.get("_call_id").and_then(|v| v.as_str()).unwrap_or("")]);
        }
        i = j;
    }
    for m in messages.iter_mut() {
        if let Some(o) = m.as_object_mut() {
            o.remove("_call_id");
            if let Some(a) = o.get_mut("tool_calls").and_then(|v| v.as_array_mut()) {
                for c in a.iter_mut() {
                    if let Some(cm) = c.as_object_mut() {
                        cm.remove("_call_id");
                    }
                }
            }
        }
    }
}

/// `input_messages` (serve/responses.py:154): `instructions` + `input` -> the chat template's
/// messages.
pub fn input_messages(req: &Value) -> Result<Vec<Value>, ResponsesError> {
    let mut messages: Vec<Value> = Vec::new();
    if let Some(ins) = req.get("instructions") {
        if truthy(Some(ins)) && !ins.is_null() {
            let content = if ins.is_string() {
                ins.clone()
            } else {
                content_parts(Some(ins), "instructions")?
            };
            messages.push(json!({"role": "system", "content": content}));
        }
    }
    let Some(items) = req.get("input") else {
        return Err(ResponsesError::new(
            "input is required: a string or an array of input items",
            Some("input"),
            Some("missing_required_parameter"),
        ));
    };
    let items: Vec<Value> = if let Some(s) = items.as_str() {
        vec![json!({"type": "message", "role": "user", "content": s})]
    } else if let Some(a) = items.as_array() {
        a.clone()
    } else {
        return Err(ResponsesError::new(
            "input must be a string or an array of input items",
            Some("input"),
            None,
        ));
    };
    let mut thinking: Vec<String> = Vec::new();
    let mut open_turn: Option<usize> = None;

    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        let Some(obj) = item.as_object() else {
            return Err(ResponsesError::new(
                "expected an input item object",
                Some(&param),
                None,
            ));
        };
        let kind: Option<&str> = match obj.get("type") {
            Some(t) if t.is_string() => t.as_str(),
            Some(_) => None,
            None => {
                if obj.contains_key("role") {
                    Some("message")
                } else {
                    None
                }
            }
        };
        match kind {
            Some("message") => {
                let role = obj.get("role").and_then(|v| v.as_str());
                if !matches!(
                    role,
                    Some("user") | Some("assistant") | Some("system") | Some("developer")
                ) {
                    return Err(ResponsesError::new(
                        format!(
                            "unknown message role {}",
                            py_repr(obj.get("role").unwrap_or(&Value::Null))
                        ),
                        Some(&format!("{param}.role")),
                        None,
                    ));
                }
                let content = content_parts(obj.get("content"), &format!("{param}.content"))?;
                if role == Some("assistant") {
                    let text = match &content {
                        Value::String(s) => s.clone(),
                        Value::Array(parts) => parts
                            .iter()
                            .filter(|p| p.get("type").and_then(|v| v.as_str()) == Some("text"))
                            .map(|p| p.get("text").and_then(|v| v.as_str()).unwrap_or(""))
                            .collect::<Vec<_>>()
                            .concat(),
                        _ => String::new(),
                    };
                    open_turn = Some(turn(&mut messages, &mut thinking, text));
                } else {
                    open_turn = None;
                    thinking.clear();
                    messages.push(json!({"role": if role == Some("developer") { "system" } else { role.unwrap() },
                                         "content": content}));
                }
            }
            Some("reasoning") => {
                let text = reasoning_text(item, &param)?;
                if !text.is_empty() {
                    if let Some(t) = open_turn {
                        if truthy(messages[t].get("tool_calls"))
                            || truthy(messages[t].get("content"))
                        {
                            open_turn = None; // thinking starts a new model turn
                        }
                    }
                    thinking.push(text);
                }
            }
            Some("function_call") | Some("custom_tool_call") => {
                let name = obj.get("name").and_then(|v| v.as_str());
                if name.map_or(true, str::is_empty) {
                    return Err(ResponsesError::new(
                        "a function_call needs a name",
                        Some(&format!("{param}.name")),
                        None,
                    ));
                }
                let mut name = name.unwrap().to_string();
                if truthy(obj.get("namespace")) {
                    name = format!("{}.{}", obj["namespace"].as_str().unwrap_or(""), name);
                }
                let args = if kind == Some("function_call") {
                    arguments(
                        obj.get("arguments"),
                        &format!("{param}.arguments"),
                        crate::messages::declared_parameters(req.get("tools"), Some(&name))
                            .as_ref(),
                    )?
                } else {
                    json!({"input": obj.get("input").and_then(|v| v.as_str()).unwrap_or("")})
                };
                let target = match open_turn {
                    Some(t) if thinking.is_empty() => t,
                    _ => turn(&mut messages, &mut thinking, String::new()),
                };
                let entry = json!({"function": {"name": name, "arguments": args},
                                   "_call_id": obj.get("call_id").cloned().unwrap_or(Value::Null)});
                // `setdefault("tool_calls", [])`: the key appears only once a call joins.
                messages[target]
                    .as_object_mut()
                    .unwrap()
                    .entry("tool_calls")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .unwrap()
                    .push(entry);
            }
            Some("function_call_output") | Some("custom_tool_call_output") => {
                let text = tool_output(item, &param)?;
                messages.push(json!({"role": "tool", "content": text,
                                     "_call_id": obj.get("call_id").cloned().unwrap_or(Value::Null)}));
                open_turn = None;
                thinking.clear();
            }
            Some("image_generation_call") => {
                let mut text = "error: no image was made".to_string();
                if let Some(r) = obj.get("result").and_then(|v| v.as_str()) {
                    if !r.is_empty() {
                        if b64_decode(r).is_err() {
                            return Err(ResponsesError::new(
                                "an image_generation_call's result must be the image \
                                                            in base64",
                                Some(&format!("{param}.result")),
                                None,
                            ));
                        }
                        // keep_image: no image model to keep it for, so the turn only says so.
                        text = "The image is made and the user sees it.".to_string();
                    }
                }
                let mut args = Map::new();
                if let Some(p) = obj.get("revised_prompt") {
                    if let Some(s) = p.as_str() {
                        if !s.is_empty() {
                            args.insert("prompt".into(), json!(s));
                        }
                    }
                }
                let target = match open_turn {
                    Some(t) if thinking.is_empty() => t,
                    _ => turn(&mut messages, &mut thinking, String::new()),
                };
                let entry = json!({"function": {"name": if args.is_empty() { "generate_image" } else { "edit_image" },
                                                "arguments": Value::Object(args)},
                                   "_call_id": obj.get("id").cloned().unwrap_or(Value::Null)});
                messages[target]
                    .as_object_mut()
                    .unwrap()
                    .entry("tool_calls")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .unwrap()
                    .push(entry);
                messages.push(json!({"role": "tool", "content": text,
                                     "_call_id": obj.get("id").cloned().unwrap_or(Value::Null)}));
                open_turn = None;
                thinking.clear();
            }
            k if k.map(|s| hosted_role(s).is_some()).unwrap_or(false) => {
                let note = hosted_note(item);
                if hosted_role(k.unwrap()) == Some("assistant") {
                    let target = match open_turn {
                        Some(t) if thinking.is_empty() => t,
                        _ => turn(&mut messages, &mut thinking, String::new()),
                    };
                    let cur = messages[target]
                        .get("content")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    messages[target]["content"] = json!(if cur.is_empty() {
                        note
                    } else {
                        format!("{cur}\n\n{note}")
                    });
                } else {
                    open_turn = None;
                    thinking.clear();
                    messages.push(json!({"role": "user", "content": note}));
                }
            }
            Some("additional_tools") => {} // tools added as an input item: the chat path's request_tools is not ported
            Some("item_reference") => {
                return Err(ResponsesError::new(
                    "item references need stored responses, and this server keeps \
                                                none: send the items themselves",
                    Some(&param),
                    Some("unsupported_parameter"),
                ));
            }
            _ => {
                let kind_val = obj.get("type").cloned().unwrap_or(Value::Null);
                return Err(ResponsesError::new(
                    format!(
                        "input items of type {} are not supported",
                        py_repr(&kind_val)
                    ),
                    Some(&format!("{param}.type")),
                    Some("unsupported_parameter"),
                ));
            }
        }
    }
    order_tool_results(&mut messages);
    // leading system messages become one system message at the start...
    let mut lead = 0;
    while lead < messages.len()
        && messages[lead].get("role").and_then(|v| v.as_str()) == Some("system")
        && messages[lead]
            .get("content")
            .map(|c| c.is_string())
            .unwrap_or(false)
    {
        lead += 1;
    }
    if lead > 1 {
        let joined = messages[..lead]
            .iter()
            .map(|m| m["content"].as_str().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.splice(..lead, [json!({"role": "system", "content": joined})]);
    }
    // ...and later ones become user messages in place (_late_system_to_user, frontend.py:614).
    for (i, m) in messages.iter_mut().enumerate() {
        if i > 0 && m.get("role").and_then(|v| v.as_str()) == Some("system") {
            m["role"] = json!("user");
        }
    }
    Ok(messages)
}

/// `turn()` inside `input_messages`: a new assistant message; pending thinking rides it.
fn turn(messages: &mut Vec<Value>, thinking: &mut Vec<String>, content: String) -> usize {
    let mut m = json!({"role": "assistant", "content": content});
    if !thinking.is_empty() {
        m["reasoning_content"] = json!(thinking.concat());
        thinking.clear();
    }
    messages.push(m);
    messages.len() - 1
}

/// `Assembler` (serve/responses.py:738): one response's output items and typed events.
struct Assembler {
    resp: Map<String, Value>,
    seq: i64,
    item: Option<Value>,
}

impl Assembler {
    fn new(req: &Value, model: &str) -> Assembler {
        let reasoning: Map<String, Value> = req
            .get("reasoning")
            .filter(|v| v.is_object())
            .map(|v| v.as_object().unwrap().clone())
            .unwrap_or_default();
        let mut resp = Map::new();
        resp.insert("id".into(), json!(new_id("resp")));
        resp.insert("object".into(), json!("response"));
        resp.insert("created_at".into(), json!(openai::now_unix()));
        resp.insert("status".into(), json!("in_progress"));
        resp.insert("background".into(), json!(false));
        resp.insert("error".into(), Value::Null);
        resp.insert("incomplete_details".into(), Value::Null);
        resp.insert(
            "instructions".into(),
            req.get("instructions").cloned().unwrap_or(Value::Null),
        );
        resp.insert(
            "max_output_tokens".into(),
            req.get("max_output_tokens").cloned().unwrap_or(Value::Null),
        );
        resp.insert("model".into(), json!(model));
        resp.insert("output".into(), json!([]));
        resp.insert(
            "parallel_tool_calls".into(),
            req.get("parallel_tool_calls")
                .cloned()
                .unwrap_or(json!(true)),
        );
        resp.insert("previous_response_id".into(), Value::Null);
        resp.insert("reasoning".into(), json!({"effort": reasoning.get("effort").cloned().unwrap_or(Value::Null),
                                               "summary": reasoning.get("summary").cloned().unwrap_or(Value::Null)}));
        resp.insert("store".into(), json!(false));
        resp.insert(
            "temperature".into(),
            req.get("temperature").cloned().unwrap_or(Value::Null),
        );
        resp.insert(
            "text".into(),
            match req.get("text") {
                Some(t) if t.is_object() => t.clone(),
                _ => json!({"format": {"type": "text"}}),
            },
        );
        resp.insert(
            "tool_choice".into(),
            req.get("tool_choice").cloned().unwrap_or(json!("auto")),
        );
        resp.insert(
            "tools".into(),
            match truthy(req.get("tools")) {
                true => req["tools"].clone(),
                false => json!([]),
            },
        );
        resp.insert(
            "top_p".into(),
            req.get("top_p").cloned().unwrap_or(Value::Null),
        );
        resp.insert(
            "truncation".into(),
            match truthy(req.get("truncation")) {
                true => req["truncation"].clone(),
                false => json!("disabled"),
            },
        );
        resp.insert("usage".into(), Value::Null);
        resp.insert("user".into(), Value::Null);
        if let Some(m) = req.get("max_tool_calls") {
            if !m.is_null() {
                resp.insert("max_tool_calls".into(), m.clone());
            }
        }
        resp.insert(
            "metadata".into(),
            match truthy(req.get("metadata")) {
                true => req["metadata"].clone(),
                false => json!({}),
            },
        );
        Assembler {
            resp,
            seq: 0,
            item: None,
        }
    }

    fn event(&mut self, kind: &str, data: Vec<(&str, Value)>) -> Value {
        let mut e = json!({"type": kind, "sequence_number": self.seq});
        self.seq += 1;
        for (k, v) in data {
            e[k] = v;
        }
        e
    }

    fn snapshot(&self) -> Value {
        Value::Object(self.resp.clone())
    }

    fn index(&self) -> usize {
        self.resp["output"].as_array().unwrap().len() - 1
    }

    fn start(&mut self) -> Vec<Value> {
        let s = self.snapshot();
        let a = self.event("response.created", vec![("response", s.clone())]);
        let b = self.event("response.in_progress", vec![("response", s)]);
        vec![a, b]
    }

    /// A keep-alive a client counts as activity (serve/responses.py:787).
    fn in_progress(&mut self) -> Value {
        let s = self.snapshot();
        self.event("response.in_progress", vec![("response", s)])
    }

    fn open(&mut self, mut item: Value) -> Vec<Value> {
        self.resp["output"]
            .as_array_mut()
            .unwrap()
            .push(item.clone());
        let at = self.index();
        item["output_index"] = json!(at);
        self.item = Some(item.clone());
        let mut out = vec![self.event(
            "response.output_item.added",
            vec![("output_index", json!(at)), ("item", item.clone())],
        )];
        let ty = item["type"].as_str().unwrap_or("");
        if ty == "message" {
            let part =
                json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
            item["content"].as_array_mut().unwrap().push(part.clone());
            self.item = Some(item.clone());
            out.push(self.event(
                "response.content_part.added",
                vec![
                    ("item_id", item["id"].clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("part", part),
                ],
            ));
        } else if ty == "reasoning" {
            out.push(self.event(
                "response.content_part.added",
                vec![
                    ("item_id", item["id"].clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("part", item["content"][0].clone()),
                ],
            ));
        }
        out
    }

    /// `_close_item` (:826): the done events for one item, then response.output_item.done.
    fn close_item(&mut self, mut item: Value, status: Option<&str>) -> Vec<Value> {
        if item.is_null() {
            return Vec::new(); // `_close_item` (:826): nothing open, nothing to close
        }
        let at = item
            .get("output_index")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let ty = item["type"].as_str().unwrap_or("").to_string();
        let status = status.map(str::to_string).unwrap_or_else(|| {
            if ty == "function_call" {
                "incomplete".to_string()
            } else {
                "completed".to_string()
            }
        });
        item["status"] = json!(status);
        // Python shares one object between self.item and output: keep the stored copy in sync.
        self.resp["output"][at] = item.clone();
        let id = item["id"].clone();
        let mut out = Vec::new();
        if ty == "message" {
            let part = item["content"][0].clone();
            out.push(self.event(
                "response.output_text.done",
                vec![
                    ("item_id", id.clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("text", part["text"].clone()),
                    ("logprobs", part["logprobs"].clone()),
                ],
            ));
            out.push(self.event(
                "response.content_part.done",
                vec![
                    ("item_id", id),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("part", part),
                ],
            ));
        } else if ty == "reasoning" {
            out.push(self.event(
                "response.reasoning_text.done",
                vec![
                    ("item_id", id.clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("text", item["content"][0]["text"].clone()),
                ],
            ));
            out.push(self.event(
                "response.content_part.done",
                vec![
                    ("item_id", id),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("part", item["content"][0].clone()),
                ],
            ));
        } else if ty == "function_call" {
            out.push(self.event(
                "response.function_call_arguments.done",
                vec![
                    ("item_id", id),
                    ("output_index", json!(at)),
                    ("name", item["name"].clone()),
                    ("arguments", item["arguments"].clone()),
                ],
            ));
        }
        out.push(self.event(
            "response.output_item.done",
            vec![("output_index", json!(at)), ("item", item)],
        ));
        out
    }

    fn close(&mut self) -> Vec<Value> {
        let item = self.item.take();
        self.close_item(item.unwrap_or(Value::Null), None)
    }

    /// `feed` (:865): one sidecar Event -> this item's delta events, opening/closing items.
    fn feed_event(&mut self, ev: &Value) -> Vec<Value> {
        let kind = ev.get("kind").and_then(|v| v.as_str()).unwrap_or("content");
        let text = ev.get("text").and_then(|v| v.as_str()).unwrap_or("");
        if kind == "reasoning" {
            if text.is_empty() {
                return Vec::new();
            }
            let mut out = Vec::new();
            if self.item.as_ref().and_then(|i| i["type"].as_str()) != Some("reasoning") {
                out.extend(self.close());
                out.extend(self.open(
                    json!({"id": new_id("rs"), "type": "reasoning", "status": "in_progress",
                                            "summary": [],
                                            "content": [{"type": "reasoning_text", "text": ""}]}),
                ));
            }
            let item = self.item.as_mut().unwrap();
            item["content"][0]["text"] = json!(format!(
                "{}{}",
                item["content"][0]["text"].as_str().unwrap_or(""),
                text
            ));
            let at = self.index();
            out.push(self.event(
                "response.reasoning_text.delta",
                vec![
                    ("item_id", self.item.as_ref().unwrap()["id"].clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("delta", json!(text)),
                ],
            ));
            out
        } else if kind == "content" {
            if text.is_empty() {
                return Vec::new();
            }
            let mut out = Vec::new();
            if self.item.as_ref().and_then(|i| i["type"].as_str()) != Some("message") {
                out.extend(self.close());
                out.extend(self.open(
                    json!({"id": new_id("msg"), "type": "message", "status": "in_progress",
                                            "role": "assistant", "content": []}),
                ));
            }
            let item = self.item.as_mut().unwrap();
            item["content"][0]["text"] = json!(format!(
                "{}{}",
                item["content"][0]["text"].as_str().unwrap_or(""),
                text
            ));
            let at = self.index();
            out.push(self.event(
                "response.output_text.delta",
                vec![
                    ("item_id", self.item.as_ref().unwrap()["id"].clone()),
                    ("output_index", json!(at)),
                    ("content_index", json!(0)),
                    ("delta", json!(text)),
                ],
            ));
            out
        } else {
            // "tool_call": a call the parser finished in one go (no tool_start streamed).
            let call = ev.get("call").cloned().unwrap_or(json!({}));
            let mut out = self.close();
            let item = json!({"id": new_id("fc"), "type": "function_call", "status": "in_progress",
                              "call_id": call.get("call_id").cloned().filter(|v| !v.is_null())
                                  .unwrap_or(json!(new_id("call"))),
                              "name": call.get("name").cloned().unwrap_or(json!("")),
                              "arguments": ""});
            out.extend(self.open(item));
            let args = py_dumps(&call.get("arguments").cloned().unwrap_or(json!({})));
            let item = self.item.as_mut().unwrap();
            item["arguments"] = json!(args);
            let id = item["id"].clone();
            let at = self.index();
            out.push(self.event(
                "response.function_call_arguments.delta",
                vec![
                    ("item_id", id),
                    ("output_index", json!(at)),
                    ("delta", json!(args)),
                ],
            ));
            let open = self.item.take().unwrap();
            out.extend(self.close_item(open, Some("completed")));
            out
        }
    }

    fn feed(&mut self, events: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        for e in events.as_array().into_iter().flatten() {
            out.extend(self.feed_event(e));
        }
        out
    }

    /// `finish` (:1057): close what is open, then response.completed (or response.incomplete
    /// when max_output_tokens ran out). The engine's `reused`/`reasoning_tokens`/`timings` are
    /// not carried on `GenMsg::Finish`, so those usage details read 0.
    fn finish(&mut self, finish: &str, prompt: i64, generated: i64) -> Vec<Value> {
        let length = finish == "length";
        let status = if length { "incomplete" } else { "completed" };
        let open = self.item.take();
        let mut out = self.close_item(open.unwrap_or(Value::Null), Some(status));
        self.resp["usage"] = json!({"input_tokens": prompt,
                                    "input_tokens_details": {"cached_tokens": 0},
                                    "output_tokens": generated,
                                    "output_tokens_details": {"reasoning_tokens": 0},
                                    "total_tokens": prompt + generated});
        if length {
            self.resp["status"] = json!("incomplete");
            self.resp["incomplete_details"] = json!({"reason": "max_output_tokens"});
            let s = self.snapshot();
            out.push(self.event("response.incomplete", vec![("response", s)]));
        } else {
            self.resp["status"] = json!("completed");
            self.resp
                .insert("completed_at".into(), json!(openai::now_unix()));
            let s = self.snapshot();
            out.push(self.event("response.completed", vec![("response", s)]));
        }
        out
    }

    /// `error` (:1096): the error event before response.failed in a stream that started.
    fn error(&mut self, message: &str, code: &str) -> Value {
        self.event(
            "error",
            vec![
                ("code", json!(code)),
                ("message", json!(message)),
                ("param", Value::Null),
            ],
        )
    }

    /// `failed` (:1101): response.failed for an error after the stream started.
    fn failed(&mut self, message: &str, code: &str) -> Value {
        if let Some(item) = self.item.take() {
            let at = item
                .get("output_index")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let mut item = item;
            item["status"] = json!("incomplete");
            self.resp["output"][at] = item; // Python shares one object: keep output in sync
        }
        self.resp["status"] = json!("failed");
        self.resp["error"] = json!({"code": code, "message": message});
        let s = self.snapshot();
        self.event("response.failed", vec![("response", s)])
    }
}

fn sse_event(e: &Value) -> SseEvent {
    SseEvent::default()
        .event(e["type"].as_str().unwrap_or(""))
        .data(serde_json::to_string(e).unwrap())
}

/// POST /v1/responses (server.py:14253): the Responses API on the chat path; `stream` gets the
/// typed SSE events, otherwise the final `response` object.
pub async fn create(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // `Service.begin_request()` after the guard (:13473-13477): the `/api-monitor` row.
    let rec = crate::api_monitor::begin("/v1/responses", &st.model, &req);
    // the handler's `finally` (:13487-13493) closes the record: for a stream the `Guard`
    // lives in the stream task (Python's generator ends inside `run()` before its
    // `finally`); for a non-stream reply it closes when the handler returns.
    let _guard = if truthy(req.get("stream")) {
        None
    } else {
        Some(crate::api_monitor::Guard::new(&rec))
    };
    if let Err(e) = check_request(&req) {
        let body = e.body();
        crate::api_monitor::set_response(&rec, 400, &body);
        return json_resp(StatusCode::BAD_REQUEST, body);
    }
    if let Some(t) = req.get("truncation") {
        if !matches!(t.as_str(), Some("auto") | Some("disabled")) {
            let e = ResponsesError::new(
                "truncation is \"auto\" or \"disabled\"",
                Some("truncation"),
                None,
            );
            let body = e.body();
            crate::api_monitor::set_response(&rec, 400, &body);
            return json_resp(StatusCode::BAD_REQUEST, body);
        }
    }
    if let Some(m) = req.get("max_tool_calls") {
        if !m.is_null() && (m.is_boolean() || !m.is_i64() || m.as_i64().unwrap() <= 0) {
            let e = ResponsesError::new(
                "max_tool_calls must be a positive whole number",
                Some("max_tool_calls"),
                None,
            );
            let body = e.body();
            crate::api_monitor::set_response(&rec, 400, &body);
            return json_resp(StatusCode::BAD_REQUEST, body);
        }
    }
    let messages = match input_messages(&req) {
        Ok(m) => m,
        Err(e) => {
            let body = e.body();
            crate::api_monitor::set_response(&rec, e.status, &body);
            return json_resp(
                StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST),
                body,
            );
        }
    };
    let render = match sidecar(
        &st.kit,
        &json!({"op": "render", "messages": messages,
                                                "tools": req.get("tools").cloned()}),
    )
    .await
    {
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
    let ids: Vec<u32> = enc
        .get("ids")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_u64())
                .map(|v| v as u32)
                .collect()
        })
        .unwrap_or_default();
    // Service.last_prompt (server.py:5937): the resolved tuple row_offsets() reads.
    if let Ok(mut g) = st.last_request.try_lock() {
        *g = Some(LastPrompt {
            messages: render.get("messages").cloned().unwrap_or(json!([])),
            tools: render.get("tools").cloned().unwrap_or(json!([])),
            kwargs: render.get("kwargs").cloned().unwrap_or(json!({})),
            ids: ids.clone(),
        });
    }
    let keys = sampling_keys(&req);
    let max_new = req
        .get("max_output_tokens")
        .and_then(|v| v.as_i64())
        .filter(|v| *v > 0);
    let render_tools = render.get("tools").cloned();
    let mut rx = match run_gen(&st, &req, render_tools.as_ref(), &ids, &keys, max_new, None).await {
        Ok(rx) => rx,
        Err(e) => {
            let body = server_error(e.status().as_u16(), &e.message());
            crate::api_monitor::set_response(&rec, e.status().as_u16(), &body);
            return json_resp(e.status(), body);
        }
    };
    let mut asm = Assembler::new(&req, &st.model);
    if truthy(req.get("stream")) {
        let (tx, out) =
            tokio::sync::mpsc::channel::<Result<SseEvent, std::convert::Infallible>>(64);
        tokio::spawn(async move {
            let _guard = crate::api_monitor::Guard::new(&rec);
            // the record's `output` append (:14788) and `ttft_ms` (:14772)
            let began = std::time::Instant::now();
            let mut ttft_noted = false;
            for e in asm.start() {
                if tx.send(Ok(sse_event(&e))).await.is_err() {
                    crate::api_monitor::note(&rec, "outcome", json!("cancelled"));
                    return;
                }
            }
            while let Some(m) = rx.recv().await {
                let events: Vec<Value> = match m {
                    GenMsg::Events(v) => asm.feed(&v),
                    // The Responses SSE shape has no logprobs field; the drive's per-token
                    // logprob pairs ride past unobserved.
                    GenMsg::LpDelta(_) => vec![],
                    GenMsg::Progress => vec![asm.in_progress()],
                    // `rejected` is not projected here: the oracle surfaces it on
                    // /v1/chat/completions only (server.py:11440, 11574).
                    GenMsg::Finish {
                        finish,
                        events,
                        prompt_tokens,
                        generated,
                        ..
                    } => {
                        let mut out = asm.feed(&events);
                        out.extend(asm.finish(&finish, prompt_tokens, generated));
                        out
                    }
                    GenMsg::Error(msg) => {
                        crate::api_monitor::note(&rec, "error", json!(msg));
                        vec![
                            asm.error(&msg, "server_error"),
                            asm.failed(&msg, "server_error"),
                        ]
                    }
                };
                for e in events {
                    if !ttft_noted {
                        ttft_noted = true;
                        crate::api_monitor::note(
                            &rec,
                            "timings",
                            json!({"ttft_ms": (began.elapsed().as_secs_f64() * 1000.0).round()}),
                        );
                    }
                    if e.get("type").and_then(Value::as_str) == Some("response.output_text.delta") {
                        crate::api_monitor::append_text(
                            &rec,
                            "output",
                            e.get("delta").and_then(Value::as_str).unwrap_or(""),
                        );
                    }
                    if tx.send(Ok(sse_event(&e))).await.is_err() {
                        crate::api_monitor::note(&rec, "outcome", json!("cancelled"));
                        return;
                    }
                }
            }
        });
        Sse::new(ReceiverStream::new(out))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let mut err: Option<String> = None;
        let mut last: Option<Value> = None;
        while let Some(m) = rx.recv().await {
            match m {
                GenMsg::Events(v) => {
                    asm.feed(&v);
                }
                // The non-stream body renders logprobs from the `Finish.lp` deque with
                // `take()`; a streaming drive's per-delta events never arrive here.
                GenMsg::LpDelta(_) => {}
                GenMsg::Progress => {}
                // `rejected` is not projected here: the oracle surfaces it on
                // /v1/chat/completions only (server.py:11440, 11574).
                GenMsg::Finish {
                    finish,
                    events,
                    prompt_tokens,
                    generated,
                    ..
                } => {
                    asm.feed(&events);
                    let out = asm.finish(&finish, prompt_tokens, generated);
                    last = out.last().cloned();
                }
                GenMsg::Error(msg) => err = Some(msg),
            }
        }
        if let Some(msg) = err {
            let body = server_error(503, &msg);
            crate::api_monitor::set_response(&rec, 503, &body);
            return json_resp(StatusCode::SERVICE_UNAVAILABLE, body);
        }
        // `collect` (serve/responses.py:1109): the final event's `response` is the answer.
        let response = last
            .and_then(|e| e.get("response").cloned())
            .unwrap_or_else(|| Value::Object(asm.resp.clone()));
        crate::api_monitor::set_response(&rec, 200, &response);
        json_resp(StatusCode::OK, response)
    }
}

/// GET /v1/responses/{id}: nothing is stored, so do_GET has no such branch and the request
/// falls through to the generic 404 (server.py:11839).
pub async fn retrieve(State(_st): State<Arc<AppState>>, AxPath(_id): AxPath<String>) -> Response {
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(404, "Invalid URL (GET /v1/responses)", None, None, None),
    )
}

/// DELETE /v1/responses/{id} (server.py:11396-11400): nothing is stored, so there is nothing to
/// delete - OpenAI's 404, in JSON.
pub async fn delete(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(_id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(
            404,
            "this server keeps no responses (stateless): there is nothing to delete",
            Some("invalid_request_error"),
            None,
            Some("not_found"),
        ),
    )
}

/// POST /v1/responses/{id}/cancel (server.py:12353-12356): the subpath's 404 after the body's
/// shape is checked.
pub async fn cancel(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(_id): AxPath<String>,
    JiterJson(body): JiterJson,
) -> Response {
    subpath(st, headers, body).await
}

/// POST /v1/responses/compact: the same 404 - the whole conversation goes to POST /v1/responses.
pub async fn compact(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(body): JiterJson,
) -> Response {
    subpath(st, headers, body).await
}

async fn subpath(st: Arc<AppState>, headers: HeaderMap, body: Value) -> Response {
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
    json_resp(
        StatusCode::NOT_FOUND,
        openai::error_body(
            404,
            "this server keeps no responses (stateless); send the whole conversation \
                                       to POST /v1/responses",
            Some("invalid_request_error"),
            None,
            Some("not_found"),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_request_400_shapes() {
        let e = check_request(&json!({"previous_response_id": "resp_x"})).unwrap_err();
        assert_eq!(
            e.body(),
            json!({"error": {
            "message": "this server keeps no responses (stateless): send the whole conversation in input \
                        instead of previous_response_id",
            "type": "invalid_request_error", "param": "previous_response_id", "code": "unsupported_parameter"}})
        );
        let e = check_request(&json!({"max_output_tokens": -2})).unwrap_err();
        assert_eq!(
            e.body()["error"]["message"],
            "max_output_tokens must be 1 or more, or -1 or 0 for no cap"
        );
        assert_eq!(e.body()["error"]["param"], "max_output_tokens");
        assert_eq!(e.body()["error"]["code"], Value::Null);
        assert!(check_request(&json!({"max_output_tokens": -1})).is_ok());
        assert!(check_request(&json!({"max_output_tokens": 0})).is_ok());
        let e = check_request(&json!({"max_output_tokens": true})).unwrap_err();
        assert_eq!(e.body()["error"]["param"], "max_output_tokens");
        let e = check_request(&json!({"reasoning": "high"})).unwrap_err();
        assert_eq!(e.body()["error"]["message"], "reasoning must be an object");
        assert_eq!(e.body()["error"]["param"], "reasoning");
        let e = check_request(&json!({"background": true})).unwrap_err();
        assert_eq!(e.body()["error"]["param"], "background");
        assert_eq!(e.body()["error"]["code"], "unsupported_parameter");
    }

    #[test]
    fn input_messages_requires_input() {
        let e = input_messages(&json!({"instructions": "be brief"})).unwrap_err();
        assert_eq!(
            e.body(),
            json!({"error": {
            "message": "input is required: a string or an array of input items",
            "type": "invalid_request_error", "param": "input", "code": "missing_required_parameter"}})
        );
        let e = input_messages(&json!({"input": 5})).unwrap_err();
        assert_eq!(
            e.body()["error"]["message"],
            "input must be a string or an array of input items"
        );
        assert_eq!(e.body()["error"]["code"], Value::Null);
    }

    #[test]
    fn input_messages_item_errors() {
        let e =
            input_messages(&json!({"input": [{"role": "wizard", "content": "hi"}]})).unwrap_err();
        assert_eq!(
            e.body()["error"]["message"],
            "unknown message role 'wizard'"
        );
        assert_eq!(e.body()["error"]["param"], "input[0].role");
        let e = input_messages(&json!({"input": [{"type": "item_reference", "id": "msg_1"}]}))
            .unwrap_err();
        assert_eq!(e.body()["error"]["message"],
                   "item references need stored responses, and this server keeps none: send the items themselves");
        assert_eq!(e.body()["error"]["code"], "unsupported_parameter");
        let e = input_messages(&json!({"input": [{"type": "thing"}]})).unwrap_err();
        assert_eq!(
            e.body()["error"]["message"],
            "input items of type 'thing' are not supported"
        );
        assert_eq!(e.body()["error"]["param"], "input[0].type");
        let e = input_messages(&json!({"input": [{"type": "function_call", "arguments": "{}"}]}))
            .unwrap_err();
        assert_eq!(e.body()["error"]["message"], "a function_call needs a name");
        assert_eq!(e.body()["error"]["param"], "input[0].name");
    }

    #[test]
    fn input_messages_builds_chat_messages() {
        let m = input_messages(&json!({"instructions": "be brief", "input": "hi",
                                       "input_ignored": 1}))
        .unwrap();
        assert_eq!(
            Value::Array(m),
            json!([{"role": "system", "content": "be brief"},
                                          {"role": "user", "content": "hi"}])
        );
        // A function_call joins the open assistant turn; its result follows as a tool turn.
        let m = input_messages(&json!({"input": [
            {"type": "message", "role": "assistant", "content": "let me check"},
            {"type": "function_call", "name": "get_time", "arguments": "{\"city\": \"OSL\"}", "call_id": "call_9"},
            {"type": "function_call_output", "output": {"clock": "12:00"}, "call_id": "call_9"}]})).unwrap();
        assert_eq!(
            Value::Array(m),
            json!([
            {"role": "assistant", "content": "let me check",
             "tool_calls": [{"function": {"name": "get_time", "arguments": {"city": "OSL"}}}]},
            {"role": "tool", "content": "{\"clock\": \"12:00\"}"}])
        );
        // A reasoning item rides the assistant turn it precedes; a late system joins as user.
        let m = input_messages(&json!({"input": [
            {"type": "message", "role": "user", "content": "q"},
            {"type": "message", "role": "system", "content": "late"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "hmm"}], "summary": []},
            {"type": "message", "role": "assistant", "content": "a"}]})).unwrap();
        assert_eq!(
            Value::Array(m),
            json!([
            {"role": "user", "content": "q"},
            {"role": "user", "content": "late"},
            {"role": "assistant", "content": "a", "reasoning_content": "hmm"}])
        );
    }

    #[test]
    fn encrypted_reasoning_roundtrip() {
        let enc = format!("{ENCRYPTED_PREFIX}{}", base64_of(br#"{"text": "thought"}"#));
        let t = reasoning_text(&json!({"encrypted_content": enc}), "input[0]").unwrap();
        assert_eq!(t, "thought");
        let e = reasoning_text(
            &json!({"encrypted_content": format!("{ENCRYPTED_PREFIX}!!")}),
            "input[0]",
        )
        .unwrap_err();
        assert_eq!(
            e.body()["error"]["message"],
            "this reasoning item's encrypted_content is damaged"
        );
        assert_eq!(e.body()["error"]["param"], "input[0].encrypted_content");
        assert_eq!(e.body()["error"]["code"], "invalid_encrypted_content");
    }

    /// Minimal base64 encode for the test's encrypted replay string.
    fn base64_of(bytes: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b = [
                chunk[0],
                chunk.get(1).copied().unwrap_or(0),
                chunk.get(2).copied().unwrap_or(0),
            ];
            let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
            out.push(T[(n >> 18) as usize % 64] as char);
            out.push(T[(n >> 12) as usize % 64] as char);
            out.push(if chunk.len() > 1 {
                T[(n >> 6) as usize % 64] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                T[n as usize % 64] as char
            } else {
                '='
            });
        }
        out
    }

    #[test]
    fn assembler_non_stream_shape() {
        let req = json!({"instructions": "be brief", "input": "hi", "max_output_tokens": 40,
                         "temperature": 0.5, "tool_choice": "auto"});
        let mut asm = Assembler::new(&req, "xestrata");
        let started = asm.start();
        assert_eq!(started[0]["type"], "response.created");
        assert_eq!(started[0]["sequence_number"], 0);
        assert_eq!(started[1]["type"], "response.in_progress");
        assert_eq!(started[1]["sequence_number"], 1);
        asm.feed(&json!([{"kind": "content", "text": "Hel"}, {"kind": "content", "text": "lo"}]));
        let out = asm.finish("stop", 12, 3);
        let done = out.last().unwrap();
        assert_eq!(done["type"], "response.completed");
        let resp = &done["response"];
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "completed");
        assert!(resp["id"].as_str().unwrap().starts_with("resp_"));
        assert_eq!(resp["output"][0]["type"], "message");
        assert_eq!(resp["output"][0]["content"][0]["text"], "Hello");
        assert_eq!(
            resp["usage"],
            json!({"input_tokens": 12,
                                         "input_tokens_details": {"cached_tokens": 0},
                                         "output_tokens": 3,
                                         "output_tokens_details": {"reasoning_tokens": 0},
                                         "total_tokens": 15})
        );
        assert_eq!(resp["instructions"], "be brief");
        assert_eq!(resp["max_output_tokens"], 40);
    }

    #[test]
    fn assembler_length_incomplete_and_failed() {
        let mut asm = Assembler::new(&json!({"input": "hi"}), "xestrata");
        let _ = asm.start();
        asm.feed(&json!([{"kind": "content", "text": "long answer"}]));
        let out = asm.finish("length", 5, 40);
        let done = out.last().unwrap();
        assert_eq!(done["type"], "response.incomplete");
        assert_eq!(done["response"]["status"], "incomplete");
        assert_eq!(
            done["response"]["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(out[0]["type"], "response.output_text.done");

        let mut asm = Assembler::new(&json!({"input": "hi"}), "xestrata");
        let _ = asm.start();
        asm.feed(&json!([{"kind": "content", "text": "par"}]));
        let err = asm.error("the engine died", "server_error");
        assert_eq!(err["type"], "error");
        assert_eq!(err["code"], "server_error");
        let failed = asm.failed("the engine died", "server_error");
        assert_eq!(failed["type"], "response.failed");
        assert_eq!(failed["response"]["status"], "failed");
        assert_eq!(
            failed["response"]["error"],
            json!({"code": "server_error", "message": "the engine died"})
        );
        assert_eq!(failed["response"]["output"][0]["status"], "incomplete");
    }

    #[test]
    fn assembler_tool_call_events() {
        let mut asm = Assembler::new(&json!({"input": "hi"}), "xestrata");
        let _ = asm.start();
        let out = asm.feed(&json!([{"kind": "tool_call",
                                    "call": {"name": "get_time", "arguments": {"city": "OSL"},
                                             "call_id": "call_7"}}]));
        let types: Vec<&str> = out.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            types,
            [
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done"
            ]
        );
        assert_eq!(out[0]["item"]["type"], "function_call");
        assert_eq!(out[0]["item"]["call_id"], "call_7");
        assert_eq!(out[2]["arguments"], "{\"city\": \"OSL\"}");
        assert_eq!(out[3]["item"]["status"], "completed");
    }

    #[test]
    fn delete_404_body() {
        // The body the handler sends, built through the same helper.
        let body = openai::error_body(
            404,
            "this server keeps no responses (stateless): there is nothing to delete",
            Some("invalid_request_error"),
            None,
            Some("not_found"),
        );
        assert_eq!(
            body,
            json!({"error": {
            "message": "this server keeps no responses (stateless): there is nothing to delete",
            "type": "invalid_request_error", "param": null, "code": "not_found"}})
        );
    }

    #[test]
    fn subpath_404_and_400_bodies() {
        let not_found = openai::error_body(
            404,
            "this server keeps no responses (stateless); send the whole \
                                                 conversation to POST /v1/responses",
            Some("invalid_request_error"),
            None,
            Some("not_found"),
        );
        assert_eq!(not_found["error"]["code"], "not_found");
        assert_eq!(not_found["error"]["message"],
                   "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses");
        let bad = openai::error_body(
            400,
            "send a JSON object",
            Some("invalid_request_error"),
            None,
            None,
        );
        assert_eq!(bad["error"]["message"], "send a JSON object");
        assert_eq!(bad["error"]["type"], "invalid_request_error");
    }
}
