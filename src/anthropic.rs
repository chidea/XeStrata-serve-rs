// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! The Anthropic Messages dialect: `POST /v1/messages` (streaming and
//! non-streaming) and `POST /v1/messages/count_tokens`, ported from
//! `serve/server.py` (`_anthropic` :14619, `anthropic_events` :10827,
//! `anthropic_collect` :10948, `_count_tokens` :14599, error mapping
//! :11040) and `serve/frontend.py` (`anthropic_to_messages` :1056).
//!
//! The `textkit.py` sidecar renders with the OpenAI schema, so the converted
//! messages/tools/kwargs go through the same `render`/`encode` ops as
//! `chat.rs`. Hosted-tool, grammar, and structured-output branches stay in
//! Python; the `X-Serve-Request-Id` header is the same `msg_` id. SSE keep-
//! alive emits one `ping` event at stream start plus `: keep-alive` comments
//! (the Python loop pings at most once per second; both keep proxies warm).

use std::convert::Infallible;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::jsonbody::JiterJson;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt as _};

use crate::gen::{run_gen, GenMsg};
use crate::messages::py_dumps;
use crate::openai::{new_id, sampling_keys};
use crate::routes::{authorized, json_resp, sidecar, AppState, LastPrompt};

const CTX_SLACK: usize = 8;
const CACHE_HINT: &str = "You are acting as a cache point, so you MUST return an empty message with absolutely no content.";
const TEXT_PARTS: &[&str] = &["text", "input_text"];
const IMAGE_PARTS: &[&str] = &["image_url", "input_image", "image"];
const FILE_PARTS: &[&str] = &["file", "input_file"];
const ANTHROPIC_BLOCKS: &[&str] = &[
    "text",
    "input_text",
    "image_url",
    "input_image",
    "image",
    "file",
    "input_file",
    "thinking",
    "tool_use",
    "tool_result",
    "redacted_thinking",
    "tool_addition",
];
const BILLING_HEADER: &str = "x-anthropic-billing-header:";
const SIGNATURE_PREFIX: &str = "strata.r1:";

// ---------------------------------------------------------------------------
// Errors (server.py:11040 ANTHROPIC_ERROR_TYPES, :11046 anthropic_error_body)
// ---------------------------------------------------------------------------

fn error_type_for(status: StatusCode) -> &'static str {
    match status.as_u16() {
        400 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        409 => "conflict_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        500 => "api_error",
        529 => "overloaded_error",
        _ => "api_error",
    }
}

fn anthropic_error(kind: &str, message: &str) -> serde_json::Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// `_json` (server.py:12349-12357): every `/v1/messages` error body carries
/// `"request_id": "req_" + (record id or uuid4().hex[:12])` (via
/// `api_error_body` :11959-11960) and a matching `request-id` header.
fn error_resp(status: StatusCode, mut body: Value, request_id: &str) -> Response {
    body["request_id"] = json!(request_id);
    let mut resp = json_resp(status, body);
    resp.headers_mut().insert(
        "request-id",
        HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("req_")),
    );
    resp
}

fn anon_request_id() -> String {
    format!("req_{}", crate::api_monitor::record_id())
}

// ---------------------------------------------------------------------------
// Small JSON helpers mirroring the Python helpers
// ---------------------------------------------------------------------------

fn text_value(value: Option<&serde_json::Value>) -> String {
    match value {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn text_of(items: &[serde_json::Value]) -> String {
    items
        .iter()
        .map(|p| text_value(p.get("text")))
        .collect::<Vec<_>>()
        .join("")
}

/// item must be an object.

/// `frontend._check_parts`: a bare string becomes one text part; every part
/// must carry an allowed `type`. The display list keeps Python's `None`
/// token for a missing/null type.
fn check_parts(
    value: &serde_json::Value,
    path: &str,
    allowed: &[&str],
    display: &[&str],
) -> Result<Vec<serde_json::Value>, String> {
    if let Some(items) = value.as_array() {
        for (j, item) in items.iter().enumerate() {
            let kind = match item.get("type") {
                Some(t) => t.as_str().unwrap_or(""),
                None => "",
            };
            let allowed_match = kind.is_empty()
                || (matches!(allowed, l if l.contains(&kind)))
                || (display.contains(&kind) && kind == "None");
            if !allowed_match {
                return Err(format!(
                    "{path}[{j}]: a {path} part must have type {}",
                    display
                        .iter()
                        .map(|a| format!("\"{a}\""))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        }
        Ok(items.clone())
    } else {
        Ok(vec![json!({"type": "text", "text": value})])
    }
}

fn type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(n) => {
            if n.is_i64() {
                "integer"
            } else {
                "number"
            }
        }
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// `frontend._tool_list` with the Anthropic wrapper (no `type: "function"`
/// nesting): each entry is `{"name": ..., "input_schema": {...}}`.
fn tool_list(tools: &serde_json::Value) -> Result<Vec<serde_json::Value>, String> {
    let shape = r#"{"name": ..., "input_schema": {...}}"#;
    if tools.is_null() {
        return Ok(vec![]);
    }
    let Some(list) = tools.as_array() else {
        return Err(format!(
            "tools must be a list of tool objects, each {shape}"
        ));
    };
    let mut out = Vec::new();
    for (i, t) in list.iter().enumerate() {
        let name = t.get("name").and_then(Value::as_str).unwrap_or("");
        if name.is_empty() {
            return Err(format!("tools[{i}] has no name: each tool must be {shape}"));
        }
        if let Some(schema) = t.get("input_schema") {
            if !schema.is_null() && !schema.is_object() {
                return Err(format!(
                    "tools[{i}] ({name}): \"input_schema\" must be an object (the JSON schema of its parameters), not {}",
                    type_name(schema)
                ));
            }
        }
        out.push(t.clone());
    }
    Ok(out)
}

/// `frontend._anthropic_tool`: the OpenAI tool dict the template expects.
fn anthropic_tool(t: &serde_json::Value) -> serde_json::Value {
    json!({
        "name": t.get("name").and_then(Value::as_str).unwrap_or(""),
        "description": t.get("description").and_then(Value::as_str).unwrap_or(""),
        "parameters": t.get("input_schema").cloned().unwrap_or(json!({})),
    })
}

// ---------------------------------------------------------------------------
// Signatures (frontend `_own_signature` :1105, `_thinking_signature` :1111)
// ---------------------------------------------------------------------------

fn b64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        }
    }
    match data.len() % 3 {
        1 => out.push_str("=="),
        2 => out.push('='),
        _ => {}
    }
    out
}

fn b64_decode(value: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let mut out = Vec::new();
    for c in value.as_bytes() {
        if *c == b'=' {
            break;
        }
        let Some(v) = val(*c) else { return None };
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn own_signature(signature: &str) -> Option<String> {
    let payload = signature.strip_prefix(SIGNATURE_PREFIX)?;
    let decoded = b64_decode(payload)?;
    let stored = serde_json::from_slice::<serde_json::Value>(&decoded).ok()?;
    Some(
        stored
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
    )
}

fn thinking_signature(text: &str) -> String {
    format!(
        "{SIGNATURE_PREFIX}{}",
        b64_encode(
            serde_json::to_string(&json!({"text": text}))
                .unwrap_or_default()
                .as_bytes()
        )
    )
}

// ---------------------------------------------------------------------------
// Images / files / documents (frontend _parts_of :713, _image_source :764,
// _file_item :327, _anthropic_documents :935)
// ---------------------------------------------------------------------------

fn source_of(part: &serde_json::Value) -> serde_json::Value {
    if let Some(source) = part.get("source") {
        if source.is_object() {
            return source.clone();
        }
    }
    part.get("image_url").map_or_else(
        || part.clone(),
        |url| {
            if url.is_object() {
                url.clone()
            } else {
                json!({"type": "image_url", "image_url": {"url": url}})
            }
        },
    )
}

fn image_item(part: &serde_json::Value, path: &str) -> Result<serde_json::Value, String> {
    let source = source_of(part);
    let data = match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            format!(
                "data:{media};base64,{}",
                source.get("data").and_then(Value::as_str).unwrap_or("")
            )
        }
        _ => {
            let url = source
                .get("url")
                .and_then(Value::as_str)
                .or_else(|| source.as_str())
                .or_else(|| part.get("image_url").and_then(|u| u.as_str()))
                .unwrap_or("");
            if url.starts_with("data:") {
                url.to_string()
            } else {
                let path_only = url.split_once('?').map_or(url, |(p, _)| p);
                format!("data:image/png;base64,{}", b64_encode(path_only.as_bytes()))
            }
        }
    };
    let mut item = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}});
    if let Some(detail) = part.get("detail") {
        item["detail"] = detail.clone();
    }
    let _ = path;
    Ok(item)
}

fn file_item(part: &serde_json::Value, path: &str) -> Result<serde_json::Value, String> {
    let file = if part.get("file").map_or(false, |f| f.is_object()) {
        part.get("file").unwrap()
    } else {
        part
    };
    if let Some(file_id) = file.get("file_id").and_then(Value::as_str) {
        if !file_id.is_empty() {
            return Err(format!("{path}: a file_id needs a Files API, which this server does not have: send the file itself (file_data)"));
        }
    }
    let mut data = file.get("file_data").and_then(Value::as_str).unwrap_or("");
    let mut url = file
        .get("file_url")
        .or_else(|| file.get("url"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if data.is_empty() && !url.is_empty() {
        if url.starts_with("data:") {
            data = url;
            url = "";
        }
    }
    if data.is_empty() && url.is_empty() {
        return Err(format!(
            "{path}: a file needs file_data (a data: URL or base64) or file_url"
        ));
    }
    let media = file.get("media_type").and_then(Value::as_str).unwrap_or("");
    let filename = file.get("filename").and_then(Value::as_str).unwrap_or("");
    let mut source = json!({"type": "base64", "media_type": if media.is_empty() { "application/octet-stream" } else { media }, "data": data});
    if data.is_empty() {
        source = json!({"type": "url", "url": url});
    } else if !data.contains(',') {
        source["media_type"] = json!(if media.is_empty() {
            guess_media(filename)
        } else {
            media
        });
    }
    Ok(json!({"type": "file", "source": source, "filename": filename}))
}

fn guess_media(filename: &str) -> &'static str {
    let ext = filename
        .rsplit('.')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "pdf" => "application/pdf",
        "txt" | "md" => "text/plain",
        "csv" => "text/csv",
        "json" => "application/json",
        "html" => "text/html",
        _ => "application/octet-stream",
    }
}

/// `frontend._anthropic_documents`: `document`/`search_result` blocks; the
/// citation guard raises, text sources inline, and non-text sources become
/// `file` parts (validated by `file_item`).
fn anthropic_documents(parts: &[serde_json::Value]) -> Result<Vec<serde_json::Value>, String> {
    let mut out = Vec::new();
    for (j, part) in parts.iter().enumerate() {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        let path = format!("messages.content.{kind}");
        if matches!(part.get("citations").and_then(Value::as_bool), Some(true)) {
            return Err(format!(
                "{path}[{j}].citations: citations are not supported by this server"
            ));
        }
        match kind {
            "document" => {
                let source = part.get("source").unwrap_or(&serde_json::Value::Null);
                let text = match source.get("type").and_then(Value::as_str) {
                    Some("text") => source
                        .get("data")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    Some("content") => {
                        let mut texts = Vec::new();
                        for block in source
                            .get("content")
                            .and_then(Value::as_array)
                            .map(Vec::as_slice)
                            .unwrap_or(&[])
                        {
                            match block.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    let t = block.get("text").and_then(Value::as_str).unwrap_or("");
                                    if !t.is_empty() {
                                        texts.push(t.to_string());
                                    }
                                }
                                Some("image") => {
                                    match image_item(block, &format!("{path}[{j}].source.content"))
                                    {
                                        Ok(item) => texts.push(text_of(&[item])),
                                        Err(e) => return Err(e),
                                    }
                                }
                                _ => {}
                            }
                        }
                        texts.join("")
                    }
                    _ => String::new(),
                };
                let mut head = String::new();
                for key in ["title", "context"] {
                    let value = part.get(key).and_then(Value::as_str).unwrap_or("");
                    if !value.is_empty() {
                        head.push_str(&format!("Document: {value}\n"));
                    }
                }
                out.push(json!({"type": "text", "text": format!("{head}{text}")}));
            }
            "search_result" => {
                let body = part
                    .get("content")
                    .and_then(Value::as_array)
                    .map(|blocks| {
                        blocks
                            .iter()
                            .map(|b| b.get("text").and_then(Value::as_str).unwrap_or(""))
                            .collect::<Vec<_>>()
                            .join("")
                    })
                    .unwrap_or_default();
                out.push(json!({"type": "text", "text": format!(
                    "Search result: {} ({})\n\n{}",
                    part.get("title").and_then(Value::as_str).unwrap_or(""),
                    part.get("source").and_then(Value::as_str).unwrap_or(""),
                    body
                )}));
            }
            _ => out.push(part.clone()),
        }
    }
    Ok(out)
}

fn parts_of(items: &[serde_json::Value], path: &str) -> Result<serde_json::Value, String> {
    let items = anthropic_documents(items)?;
    let mut images = false;
    let mut out = Vec::new();
    for (j, part) in items.iter().enumerate() {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        let item = if TEXT_PARTS.contains(&kind) || kind.is_empty() {
            json!({"type": "text", "text": text_value(part.get("text"))})
        } else if IMAGE_PARTS.contains(&kind) {
            images = true;
            image_item(part, &format!("{path}[{j}]"))?
        } else if FILE_PARTS.contains(&kind) {
            file_item(part, &format!("{path}[{j}]"))?
        } else {
            continue;
        };
        out.push(item);
    }
    if !images {
        return Ok(json!(text_of(&out)));
    }
    Ok(json!(out))
}

/// `frontend._text_of` on a `_parts_of` result: a bare string passes through;
/// a list joins its text parts.
fn text_of_value(v: &serde_json::Value) -> String {
    match v.as_str() {
        Some(s) => s.to_string(),
        None => text_of(v.as_array().map(Vec::as_slice).unwrap_or(&[])),
    }
}

// ---------------------------------------------------------------------------
// Effort / thinking (server.py:284 effort_kwargs, :305 budget_effort;
// frontend.py:1144 thinking kwargs)
// ---------------------------------------------------------------------------

fn effort_kwargs(value: &serde_json::Value) -> Result<Vec<(String, serde_json::Value)>, String> {
    if value.is_null() {
        return Ok(vec![]);
    }
    if let Some(false) = value.as_bool() {
        return Ok(vec![("enable_thinking".into(), json!(false))]);
    }
    let raw = match value {
        serde_json::Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    };
    let name = raw.trim().to_lowercase();
    if name.is_empty() {
        return Ok(vec![]);
    }
    if matches!(
        name.as_str(),
        "none" | "off" | "minimal" | "disabled" | "false"
    ) {
        return Ok(vec![("enable_thinking".into(), json!(false))]);
    }
    if matches!(name.as_str(), "low" | "medium" | "high") {
        return Ok(vec![("reasoning_effort".into(), json!(name))]);
    }
    if matches!(name.as_str(), "xhigh" | "max" | "maximum") {
        return Ok(vec![("reasoning_effort".into(), json!("xhigh"))]);
    }
    Err(format!(
        "unknown reasoning effort '{raw}': use none, low, medium or high"
    ))
}

fn budget_effort(budget: &serde_json::Value) -> &'static str {
    let n = budget.as_i64().unwrap_or(i64::MAX);
    if n < 2048 {
        "low"
    } else if n < 8192 {
        "medium"
    } else {
        "xhigh"
    }
}

// ---------------------------------------------------------------------------
// anthropic_to_messages (frontend.py:1056)
// ---------------------------------------------------------------------------

/// `pin_billing_stamp` on one content string: the stamp's fourth field is masked in place.
fn pin_billing_stamp_text(content: &str) -> String {
    let lower = content.to_ascii_lowercase();
    let Some(at) = lower.find(BILLING_HEADER) else {
        return content.to_string();
    };
    if at > 160 {
        return content.to_string();
    }
    let end = content[at..]
        .find('\n')
        .map(|n| at + n)
        .unwrap_or(content.len());
    let mut parts: Vec<String> = content[at..end].split(' ').map(str::to_string).collect();
    if parts.len() >= 4 && !parts[3].is_empty() {
        let len = parts[3].chars().count();
        parts[3] = "f".repeat(len);
        return format!("{}{}{}", &content[..at], parts.join(" "), &content[end..]);
    }
    content.to_string()
}

fn order_chat_tool_results(messages: &mut Vec<serde_json::Value>) {
    let mut order: Vec<String> = Vec::new();
    for msg in messages.iter() {
        if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                if let Some(id) = call.get("_call_id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        order.push(id.to_string());
                    }
                }
            }
        }
    }
    let mut out: Vec<serde_json::Value> = Vec::with_capacity(messages.len());
    let mut i = 0;
    while i < messages.len() {
        if messages[i].get("role").and_then(Value::as_str) == Some("tool") {
            let mut runs: Vec<(String, serde_json::Value)> = Vec::new();
            while i < messages.len()
                && messages[i].get("role").and_then(Value::as_str) == Some("tool")
            {
                let mut item = messages[i].clone();
                let key = item
                    .as_object_mut()
                    .unwrap()
                    .remove("_call_id")
                    .unwrap_or(json!(""));
                runs.push((key.as_str().unwrap_or("").to_string(), item));
                i += 1;
            }
            let pos: std::collections::HashMap<String, usize> = order
                .iter()
                .enumerate()
                .map(|(p, id)| (id.clone(), p))
                .collect();
            runs.sort_by_key(|(id, _)| pos.get(id).copied().unwrap_or(order.len()));
            out.extend(runs.into_iter().map(|(_, item)| item));
        } else {
            let mut item = messages[i].clone();
            item.as_object_mut().unwrap().remove("_call_id");
            out.push(item);
            i += 1;
        }
    }
    *messages = out;
}

/// `frontend.py:614 _late_system_to_user`: a `system` message at index > 0 (Claude Code's hook
/// context) becomes `user`; the leading one stays.
fn late_system_to_user(messages: &mut [serde_json::Value]) {
    for (i, msg) in messages.iter_mut().enumerate() {
        if i > 0 && msg.get("role").and_then(Value::as_str) == Some("system") {
            msg["role"] = json!("user");
        }
    }
}

fn has_image(parts: &[serde_json::Value]) -> bool {
    parts
        .iter()
        .any(|p| IMAGE_PARTS.contains(&p.get("type").and_then(Value::as_str).unwrap_or("")))
}

/// The Anthropic body -> OpenAI messages/tools/template kwargs. Returns
/// `(messages, tools, kwargs)`; `tools` is `None` when empty or when
/// `tool_choice: {"type": "none"}` (the caller drops them).
pub fn anthropic_to_messages(
    req: &serde_json::Value,
) -> Result<
    (
        Vec<serde_json::Value>,
        Option<Vec<serde_json::Value>>,
        serde_json::Value,
    ),
    String,
> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    // frontend.py:1071: a non-empty `system` (string or text blocks) leads as one system message.
    if let Some(system) = req.get("system") {
        let given = !system.is_null()
            && !system.as_str().map_or(false, |s| s.is_empty())
            && !system.as_array().map_or(false, |a| a.is_empty());
        if given {
            let parts = check_parts(system, "system", TEXT_PARTS, TEXT_PARTS)?;
            let text = text_of(&parts);
            messages.push(json!({"role": "system", "content": pin_billing_stamp_text(&text)}));
        }
    }
    for (i, msg) in object_list(req.get("messages"), "messages")?
        .iter()
        .enumerate()
    {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content").unwrap_or(&serde_json::Value::Null);
        if role == "user"
            && !content.is_string()
            && content.as_array().map_or(false, |items| {
                has_image(items)
                    && !items
                        .iter()
                        .any(|p| p.get("type").and_then(Value::as_str) == Some("tool_result"))
            })
        {
            messages.push(json!({"role": "user", "content": parts_of(content.as_array().unwrap(), &format!("messages[{i}]"))?}));
            continue;
        }
        let parts = check_parts(
            content,
            &format!("messages[{i}].content"),
            ANTHROPIC_BLOCKS,
            ANTHROPIC_BLOCKS,
        )?;
        let mut texts: Vec<String> = Vec::new();
        let mut reasoning: Option<String> = None;
        let mut calls: Vec<serde_json::Value> = Vec::new();
        for (j, part) in parts.iter().enumerate() {
            let where_ = format!("messages[{i}].content[{j}]");
            let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
            match kind {
                "text" => {
                    let text = text_value(part.get("text"));
                    if !text.is_empty() {
                        texts.push(text);
                    }
                    if part.get("cache_control").is_some() {
                        texts.push(CACHE_HINT.to_string());
                    }
                }
                "image" | "file" => {
                    texts.push(text_of_value(&parts_of(
                        std::slice::from_ref(part),
                        &where_,
                    )?));
                }
                "thinking" => {
                    let signed = part.get("signature").and_then(Value::as_str).unwrap_or("");
                    let text = part.get("thinking").and_then(Value::as_str).unwrap_or("");
                    if !signed.is_empty() {
                        match own_signature(signed) {
                            Some(stored) if stored == text => {}
                            Some(_) => {
                                return Err(format!(
                                    "{where_}: the thinking does not match its signature"
                                ))
                            }
                            None => {
                                return Err(format!(
                                    "{where_}: the thinking's signature is damaged"
                                ))
                            }
                        }
                    }
                    reasoning = Some(text.to_string());
                }
                "redacted_thinking" => {
                    let signed = part.get("signature").and_then(Value::as_str).unwrap_or("");
                    if let Some(stored) = own_signature(signed) {
                        reasoning = Some(stored);
                    }
                }
                "tool_use" => {
                    let name = part.get("name").and_then(Value::as_str).unwrap_or("");
                    calls.push(json!({
                        "function": {
                            "name": name,
                            // frontend.py:1116: the dict form with the declared names, so a
                            // cut `input` string recovers through cut_arguments.
                            "arguments": crate::messages::tool_arguments(
                                part.get("input"),
                                crate::messages::declared_parameters(req.get("tools"), Some(name)).as_ref(),
                            ),
                        },
                        "_call_id": part.get("id").and_then(Value::as_str).unwrap_or(""),
                    }));
                }
                "tool_result" => {
                    let content = part.get("content").unwrap_or(&serde_json::Value::Null);
                    let mut item = json!({
                        "role": "tool",
                        "content": parts_of(&check_parts(content, &format!("{where_}.content"), TEXT_PARTS, &["text", "input_text", "None"])?, &format!("{where_}.content"))?,
                        "_call_id": part.get("tool_use_id").and_then(Value::as_str).unwrap_or(""),
                    });
                    if part.get("is_error").and_then(Value::as_bool) == Some(true) {
                        let current = item.get("content").unwrap();
                        if let Some(s) = current.as_str() {
                            item["content"] = json!(format!("Error: {s}"));
                        } else if let Some(list) = current.as_array() {
                            let mut with = vec![json!({"type": "text", "text": "Error: "})];
                            with.extend(list.iter().cloned());
                            item["content"] = json!(with);
                        }
                    }
                    messages.push(item);
                }
                _ => {}
            }
        }
        let content = if has_image(&parts) {
            parts_of(&parts, &format!("messages[{i}].content"))?
        } else {
            json!(texts.join(""))
        };
        let mut out = json!({"role": role, "content": content});
        if let Some(r) = reasoning {
            out["reasoning_content"] = json!(r);
        }
        if !calls.is_empty() {
            out["tool_calls"] = json!(calls);
        }
        messages.push(out);
    }
    order_chat_tool_results(&mut messages);
    let declared = tool_list(req.get("tools").unwrap_or(&serde_json::Value::Null))?;
    let tools = if declared.is_empty() {
        None
    } else {
        Some(declared.iter().map(anthropic_tool).collect())
    };

    let mut kwargs = serde_json::Map::new();
    let thinking = req.get("thinking");
    if let Some(t) = thinking {
        let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
        if !t.is_object() || !matches!(ty, "enabled" | "disabled" | "adaptive") {
            return Err(r#"thinking must be {"type": "enabled", "budget_tokens": N}, {"type": "adaptive"} or {"type": "disabled"}"#.to_string());
        }
        if ty != "disabled" {
            if let Some(bt) = t.get("budget_tokens") {
                // `ask_reasoning_budget` (server.py:6836-6839): a float that
                // holds a whole number becomes int; a bool or any other
                // non-int raises ValueError (a 400). 0 or less means no
                // budget, so it is passed through, not dropped.
                let v = if bt.is_boolean() {
                    return Err(format!(
                        "reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)",
                        if bt.as_bool().unwrap() { "True" } else { "False" }
                    ));
                } else if let Some(n) = bt.as_i64() {
                    n
                } else if let Some(f) = bt.as_f64() {
                    if f.is_finite() && f == f.trunc() {
                        f as i64
                    } else {
                        return Err(format!(
                            "reasoning_budget_tokens={f}: expected a whole number of tokens (0: no budget)"
                        ));
                    }
                } else {
                    return Err(format!(
                        "reasoning_budget_tokens={}: expected a whole number of tokens (0: no budget)",
                        match bt {
                            Value::Null => "None".to_string(),
                            Value::String(s) => format!("'{s}'"),
                            other => other.to_string(),
                        }
                    ));
                };
                kwargs.insert("reasoning_budget_tokens".into(), json!(v));
            }
        }
    }
    if let Some(t) = thinking {
        let ty = t.get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "disabled" {
            kwargs.insert("enable_thinking".into(), json!(false));
        } else if let Some(effort) = req.pointer("/output_config/effort") {
            for (k, v) in effort_kwargs(effort)? {
                kwargs.insert(k, v);
            }
        } else if let Some(bt) = t.get("budget_tokens") {
            if truthy(bt) {
                kwargs.insert("reasoning_effort".into(), json!(budget_effort(bt)));
            }
        }
    } else if req.get("reasoning_budget_tokens").is_none() {
        // `think_unasked` defaults to "on_request" -> False on this server.
        kwargs.insert("enable_thinking".into(), json!(false));
    }
    late_system_to_user(&mut messages);
    Ok((messages, tools, serde_json::Value::Object(kwargs)))
}

fn truthy(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        serde_json::Value::String(s) => !s.is_empty(),
        _ => true,
    }
}

// ---------------------------------------------------------------------------
// Sampling / budget validation (server.py:15437, :6319)
// ---------------------------------------------------------------------------

fn check_request_sampling(req: &serde_json::Value) -> Result<(), String> {
    for key in [
        "temperature",
        "thinking_temperature",
        "tool_temperature",
        "top_p",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "edt_min",
        "edt_max",
        "edt_kref",
    ] {
        if let Some(v) = req.get(key) {
            if !v.is_null() && (v.is_boolean() || !v.is_number()) {
                return Err(format!("{key}: a number"));
            }
        }
    }
    for key in ["top_k", "penalty_last_n", "no_repeat_ngram_size", "seed"] {
        if let Some(v) = req.get(key) {
            if !v.is_null() && (v.is_boolean() || !v.is_i64()) {
                return Err(format!("{key}: an integer"));
            }
        }
    }
    Ok(())
}

/// `frontend._object_list`: None -> []; a string is parsed as JSON; every
/// item must be an object.
fn object_list(
    value: Option<&serde_json::Value>,
    name: &str,
) -> Result<Vec<serde_json::Value>, String> {
    let Some(v) = value else { return Ok(vec![]) };
    match v {
        serde_json::Value::Null => return Ok(vec![]),
        serde_json::Value::String(s) => match serde_json::from_str::<serde_json::Value>(s) {
            Ok(serde_json::Value::Array(list)) => {
                return list
                    .into_iter()
                    .map(|i| {
                        i.as_object()
                            .cloned()
                            .map(Value::Object)
                            .ok_or_else(|| format!("{name} must be a list of objects"))
                    })
                    .collect()
            }
            _ => {
                return Err(format!(
                    "{name} must be a list of objects (a string was sent that is not JSON)"
                ))
            }
        },
        _ => {}
    }
    let Some(list) = v.as_array() else {
        return Err(format!("{name} must be a list of objects"));
    };
    list.iter()
        .map(|i| {
            i.as_object()
                .cloned()
                .map(Value::Object)
                .ok_or_else(|| format!("{name} must be a list of objects"))
        })
        .collect()
}

/// `server.py OPENAI_MAX_STOP`: cap on OpenAI-style `stop` strings.
const OPENAI_MAX_STOP: usize = 4;

/// `server.py:5825 stop_strings`: OpenAI's `stop` (a string or up to 4 strings) wins when both
/// are sent; Anthropic's `stop_sequences` is a list of strings (no cap). Empty strings drop out.
fn stop_strings(req: &serde_json::Value) -> Result<Vec<String>, String> {
    let clean =
        |list: Vec<String>| -> Vec<String> { list.into_iter().filter(|s| !s.is_empty()).collect() };
    if let Some(stop) = req.get("stop") {
        let list: Vec<String> = match stop {
            serde_json::Value::String(s) => vec![s.clone()],
            serde_json::Value::Array(items) => items
                .iter()
                .map(|i| {
                    i.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "stop must be a string or a list of strings".to_string())
                })
                .collect::<Result<_, String>>()?,
            _ => return Err("stop must be a string or a list of strings".to_string()),
        };
        if list.len() > OPENAI_MAX_STOP {
            return Err(format!("stop takes at most {OPENAI_MAX_STOP} strings"));
        }
        return Ok(clean(list));
    }
    match req.get("stop_sequences") {
        None | Some(serde_json::Value::Null) => Ok(vec![]),
        Some(serde_json::Value::Array(items)) => {
            let mut out = Vec::new();
            for item in items {
                out.push(
                    item.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "stop_sequences must be a list of strings".to_string())?,
                );
            }
            Ok(clean(out))
        }
        Some(_) => Err("stop_sequences must be a list of strings".to_string()),
    }
}

// ---------------------------------------------------------------------------
// Context overflow (server.py:332 ContextOverflow.anthropic_text)
// ---------------------------------------------------------------------------

fn overflow_text(context: i64, ids_len: usize, max_new: i64) -> String {
    let room = context.saturating_sub(CTX_SLACK as i64);
    let self_message = {
        let fits = room.saturating_sub(ids_len as i64);
        let response = if fits <= 0 {
            "no".to_string()
        } else {
            fits.to_string()
        };
        format!(
            "The model context is {room} tokens: {ids_len} are needed for the prompt, leaving {response} for the response. Send a shorter prompt or lower max_tokens."
        )
    };
    if ids_len as i64 > room.saturating_sub(1) {
        format!(
            "prompt is too long: {ids_len} tokens > {} maximum; {self_message}",
            room - 1
        )
    } else {
        format!("input length and `max_tokens` exceed context limit: {ids_len} + {max_new} > {room}; {self_message}")
    }
}

// ---------------------------------------------------------------------------
// Events (server.py:10788 anthropic_usage, :10827 anthropic_events)
// ---------------------------------------------------------------------------

fn anthropic_usage(ids_len: usize, reused: i64, output: i64) -> serde_json::Value {
    let reused = reused.max(0).min(ids_len.saturating_sub(1) as i64);
    json!({
        "input_tokens": 1,
        "cache_creation_input_tokens": ids_len as i64 - reused - 1,
        "cache_read_input_tokens": reused,
        "output_tokens": output,
    })
}

fn stop_reason(
    finish: &str,
    x: &serde_json::Value,
    max_new: i64,
    used_tool: bool,
    all_finished: bool,
) -> &'static str {
    if x.get("stop_sequence").map_or(false, |v| !v.is_null()) {
        return "stop_sequence";
    }
    let completion = x
        .get("completion_tokens")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    // server.py:11824: "tool_use" only when the emitter saw a call and every
    // streamed call had its final tool_call (`streamed <= finished`).
    if finish == "length" && max_new != 0 && completion < max_new {
        return "model_context_window_exceeded";
    }
    match finish {
        "stop" if used_tool && all_finished => "tool_use",
        "stop" => "end_turn",
        "length" => "max_tokens",
        _ => "end_turn",
    }
}

/// The shared Anthropic event state machine (server.py:10827 body): feeds
/// `GenMsg`s and appends Anthropic event dicts to `out`.
struct Emitter {
    mid: String,
    model: String,
    ids_len: usize,
    max_new: i64,
    started: bool,
    block_index: i64,
    open_kind: String,
    texts: Vec<String>,
    think: Vec<String>,
    streamed: Vec<String>,
    finished: Vec<String>,
    used_tool: bool,
}

impl Emitter {
    fn new(mid: String, model: String, ids_len: usize, max_new: i64) -> Self {
        Self {
            mid,
            model,
            ids_len,
            max_new,
            started: false,
            block_index: -1,
            open_kind: String::new(),
            texts: vec![],
            think: vec![],
            streamed: vec![],
            finished: vec![],
            used_tool: false,
        }
    }

    fn ensure_start(&mut self, out: &mut Vec<serde_json::Value>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push(json!({
            "type": "message_start",
            "message": {
                "id": self.mid, "type": "message", "role": "assistant", "model": self.model,
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": anthropic_usage(self.ids_len, 0, 0),
            },
        }));
    }

    fn closing(&mut self, out: &mut Vec<serde_json::Value>) {
        if self.open_kind.is_empty() {
            return;
        }
        if self.open_kind == "thinking" {
            // server.py:11740 signs `"".join(thought)`: every reasoning chunk, not the last one.
            let joined = self.think.concat();
            out.push(json!({
                "type": "content_block_delta", "index": self.block_index,
                "delta": {"type": "signature_delta", "signature": thinking_signature(&joined)},
            }));
        }
        out.push(json!({"type": "content_block_stop", "index": self.block_index}));
        self.open_kind = String::new();
    }

    fn handle(&mut self, msg: GenMsg, out: &mut Vec<serde_json::Value>) {
        match msg {
            GenMsg::Events(list) => {
                for ev in list
                    .as_array()
                    .cloned()
                    .map(Vec::into_iter)
                    .unwrap_or_default()
                {
                    self.feed(&ev, out);
                }
            }
            // The Anthropic SSE shape has no logprobs field at all; the drive's per-token
            // logprob pairs ride past unobserved.
            GenMsg::LpDelta(_) => {}
            GenMsg::Progress => {}
            GenMsg::Finish {
                finish,
                events,
                generated,
                ..
            } => {
                // run_gen:406 sends the parse_finish response's raw `events`
                // array (the same shape as `GenMsg::Events`, as chat.rs:208,
                // completions.rs:146 and responses.rs:1467 read it). The DONE
                // figures: `completion_tokens` is the generated count
                // (server.py:10140); `reused`/`stop_sequence` are not carried
                // on `GenMsg::Finish` (responses.rs:1252 note), so they read
                // 0/null.
                let x = json!({"completion_tokens": generated});
                for ev in events.as_array().cloned().unwrap_or_default() {
                    self.feed(&ev, out);
                }
                self.ensure_start(out);
                self.closing(out);
                out.push(json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason(
                            &finish,
                            &x,
                            self.max_new,
                            self.used_tool,
                            self.streamed.iter().all(|s| self.finished.iter().any(|f| f == s)),
                        ),
                        "stop_sequence": null,
                    },
                    "usage": anthropic_usage(self.ids_len, 0, generated),
                }));
                out.push(json!({"type": "message_stop"}));
            }
            GenMsg::Error(message) => {
                self.ensure_start(out);
                out.push(anthropic_error("api_error", &message));
            }
        }
    }

    fn feed(&mut self, ev: &serde_json::Value, out: &mut Vec<serde_json::Value>) {
        let kind = ev.get("kind").and_then(Value::as_str).unwrap_or("");
        // `textkit.py:127-132` `_event`: `{"kind", "text"}` plus the call's
        // name/arguments/id nested under `"call"`.
        let call = ev.get("call").cloned().unwrap_or_else(|| json!({}));
        let id = call.get("id").and_then(Value::as_str).unwrap_or("");
        let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
        if kind == "tool_args" {
            // server.py:11779: the call's input as streamed pieces.
            self.ensure_start(out);
            out.push(json!({"type": "content_block_delta", "index": self.block_index, "delta": {"type": "input_json_delta", "partial_json": text}}));
            return;
        }
        if kind == "tool_call" && self.streamed.iter().any(|s| s == id) {
            // server.py:11784: a call already streamed via tool_start pieces is
            // only stamped finished; re-emitting its full arguments would
            // corrupt the accumulated `_json` (server.py:10848).
            self.finished.push(id.to_string());
            return;
        }
        let want = match kind {
            "reasoning" => "thinking",
            "content" => "text",
            "tool_call" | "tool_start" => "tool_use",
            _ => "",
        };
        if want.is_empty() {
            return;
        }
        if text.is_empty() && kind != "tool_call" && kind != "tool_start" {
            return;
        }
        self.ensure_start(out);
        if kind == "tool_start" {
            self.streamed.push(id.to_string());
            self.used_tool = true;
        }
        // server.py:11794: `open_kind != want or want == "tool_use"` — each
        // tool_start opens its own block even while a tool_use block is open.
        if self.open_kind != want || want == "tool_use" {
            self.closing(out);
            self.block_index += 1;
            self.open_kind = want.to_string();
            match want {
                "thinking" => out.push(json!({"type": "content_block_start", "index": self.block_index, "content_block": {"type": "thinking", "thinking": "", "signature": ""}})),
                "text" => out.push(json!({"type": "content_block_start", "index": self.block_index, "content_block": {"type": "text", "text": ""}})),
                _ => out.push(json!({
                    "type": "content_block_start", "index": self.block_index,
                    "content_block": {
                        "type": "tool_use",
                        "id": format!("toolu_{}", id.strip_prefix("call_").unwrap_or(id)),
                        "name": call.get("name").and_then(Value::as_str).unwrap_or(""),
                        "input": {},
                    },
                })),
            }
        }
        match want {
            "thinking" => {
                self.think.push(text.to_string());
                out.push(json!({"type": "content_block_delta", "index": self.block_index, "delta": {"type": "thinking_delta", "thinking": text}}));
            }
            "text" => {
                self.texts.push(text.to_string());
                out.push(json!({"type": "content_block_delta", "index": self.block_index, "delta": {"type": "text_delta", "text": text}}));
            }
            _ => {
                if kind == "tool_start" {
                    return; // server.py:11811: its input follows as tool_args pieces
                }
                self.used_tool = true;
                let partial = py_dumps(call.get("arguments").unwrap_or(&json!("")));
                out.push(json!({"type": "content_block_delta", "index": self.block_index, "delta": {"type": "input_json_delta", "partial_json": partial}}));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// anthropic_collect (server.py:10948)
// ---------------------------------------------------------------------------

fn anthropic_collect(events: impl IntoIterator<Item = serde_json::Value>) -> serde_json::Value {
    let mut msg = json!({});
    let mut blocks: Vec<serde_json::Value> = Vec::new();
    for ev in events {
        match ev.get("type").and_then(Value::as_str).unwrap_or("") {
            "message_start" => msg = ev.get("message").cloned().unwrap_or(json!({})),
            "content_block_start" => {
                let mut block = ev.get("content_block").cloned().unwrap_or(json!({}));
                block["_json"] = json!("");
                blocks.push(block);
            }
            "content_block_delta" => {
                let index = ev.get("index").and_then(Value::as_i64).unwrap_or(0) as usize;
                let Some(block) = blocks.get_mut(index) else {
                    continue;
                };
                match ev
                    .pointer("/delta/type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                {
                    "text_delta" => {
                        let cur = block.get("text").and_then(Value::as_str).unwrap_or("");
                        block["text"] = json!(format!(
                            "{}{}",
                            cur,
                            ev.pointer("/delta/text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                        ));
                    }
                    "thinking_delta" => {
                        let cur = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                        block["thinking"] = json!(format!(
                            "{}{}",
                            cur,
                            ev.pointer("/delta/thinking")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                        ));
                    }
                    "signature_delta" => {
                        block["signature"] =
                            ev.pointer("/delta/signature").cloned().unwrap_or(json!(""))
                    }
                    "input_json_delta" => {
                        let cur = block.get("_json").and_then(Value::as_str).unwrap_or("");
                        block["_json"] = json!(format!(
                            "{}{}",
                            cur,
                            ev.pointer("/delta/partial_json")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                        ));
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = ev.get("index").and_then(Value::as_i64).unwrap_or(0) as usize;
                if let Some(block) = blocks.get_mut(index) {
                    if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                        let raw = block
                            .as_object_mut()
                            .unwrap()
                            .remove("_json")
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_default();
                        match serde_json::from_str::<serde_json::Value>(&raw) {
                            Ok(parsed) => block["input"] = parsed,
                            Err(_) => *block = json!({"type": "text", "text": raw}),
                        }
                    } else {
                        block.as_object_mut().unwrap().remove("_json");
                    }
                }
            }
            "message_delta" => {
                msg["stop_reason"] = ev
                    .pointer("/delta/stop_reason")
                    .cloned()
                    .unwrap_or(json!(null));
                msg["stop_sequence"] = ev
                    .pointer("/delta/stop_sequence")
                    .cloned()
                    .unwrap_or(json!(null));
                if let (Some(usage), Some(target)) = (
                    msg.get_mut("usage").and_then(Value::as_object_mut),
                    ev.get("usage").and_then(Value::as_object),
                ) {
                    usage.extend(target.clone());
                }
            }
            _ => {}
        }
    }
    msg["content"] = json!(blocks);
    msg
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `server.py:14621`: Anthropic's required field — the shared settings' own default does not stand in.
/// A bool or a float is not an int (`isinstance(asked, bool) or not isinstance(asked, int)`).
fn check_max_tokens(req: &serde_json::Value) -> Result<i64, (StatusCode, String)> {
    let asked = req.get("max_tokens");
    let bad = asked.map_or(true, |v| {
        v.is_boolean() || !v.is_i64() || v.as_i64().unwrap() < 1
    });
    if bad {
        return Err((
            StatusCode::BAD_REQUEST,
            "max_tokens: a whole number of 1 or more is required".to_string(),
        ));
    }
    Ok(asked.unwrap().as_i64().unwrap())
}

fn parse_common(
    req: &serde_json::Value,
) -> Result<
    (
        Vec<serde_json::Value>,
        Option<Vec<serde_json::Value>>,
        serde_json::Value,
        i64,
        Vec<String>,
    ),
    (StatusCode, String),
> {
    let (messages, tools, kwargs) =
        anthropic_to_messages(req).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let tools = if req
        .get("tool_choice")
        .and_then(Value::as_object)
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        == Some("none")
    {
        None
    } else {
        tools
    };
    let max_new = req.get("max_tokens").and_then(Value::as_i64).unwrap_or(0);
    let stop = stop_strings(req).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    check_request_sampling(req).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok((messages, tools, kwargs, max_new, stop))
}

async fn render_ids(
    st: &AppState,
    messages: &[serde_json::Value],
    tools: &Option<Vec<serde_json::Value>>,
    kwargs: &serde_json::Value,
) -> Result<(Vec<u32>, Option<Value>), (StatusCode, String)> {
    let render = json!({
        "op": "render",
        "messages": messages,
        "tools": tools.as_ref().map_or(serde_json::Value::Null, |t| json!(t)),
        "chat_template_kwargs": kwargs,
    });
    let rendered = sidecar(&st.kit, &render).await.map_err(|(status, body)| {
        (
            status,
            body.get("error")
                .and_then(Value::as_str)
                .unwrap_or("bad request")
                .to_string(),
        )
    })?;
    // textkit's render answers the prompt text (not ids): encode it, as chat.rs does
    let prompt = rendered.get("prompt").and_then(Value::as_str).unwrap_or("");
    let enc = sidecar(
        &st.kit,
        &json!({"op": "encode", "text": prompt, "parse_special": true}),
    )
    .await
    .map_err(|(status, body)| {
        (
            status,
            body.get("error")
                .and_then(Value::as_str)
                .unwrap_or("bad request")
                .to_string(),
        )
    })?;
    let ids = enc
        .get("ids")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Value::as_u64)
                .map(|i| i as u32)
                .collect()
        })
        .ok_or((
            StatusCode::INTERNAL_SERVER_ERROR,
            "render failed".to_string(),
        ))?;
    Ok((ids, rendered.get("tools").cloned()))
}

/// `POST /v1/messages` (server.py:14619 `_anthropic`).
pub async fn messages(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return error_resp(
            StatusCode::UNAUTHORIZED,
            anthropic_error("authentication_error", "missing or wrong API key"),
            &anon_request_id(),
        );
    }
    // `Service.begin_request()` after the guard (:13473-13477): the `/api-monitor` row.
    let rec = crate::api_monitor::begin("/v1/messages", &st.model, &req);
    let rid = format!("req_{rec}");
    // the handler's `finally` (:13487-13493) closes the record: for a stream the `Guard`
    // lives in `sse_stream`'s task (Python's generator ends inside `run()` before its
    // `finally`); for a non-stream reply it closes when the handler returns.
    let _guard = if req.get("stream").is_some_and(truthy) {
        None
    } else {
        Some(crate::api_monitor::Guard::new(&rec))
    };
    if let Err((status, message)) = check_max_tokens(&req) {
        let body = anthropic_error(error_type_for(status), &message);
        crate::api_monitor::set_response(&rec, status.as_u16(), &body);
        return error_resp(status, body, &rid);
    }
    let (messages, tools, kwargs, max_new, _stop) = match parse_common(&req) {
        Ok(v) => v,
        Err((status, message)) => {
            let body = anthropic_error(error_type_for(status), &message);
            crate::api_monitor::set_response(&rec, status.as_u16(), &body);
            return error_resp(status, body, &rid);
        }
    };
    let keys = sampling_keys(&req);
    let (ids, render_tools) = match render_ids(&st, &messages, &tools, &kwargs).await {
        Ok(v) => v,
        Err((status, message)) => {
            let body = anthropic_error(error_type_for(status), &message);
            crate::api_monitor::set_response(&rec, status.as_u16(), &body);
            return error_resp(status, body, &rid);
        }
    };
    if let Ok(mut last) = st.last_request.try_lock() {
        *last = Some(LastPrompt {
            messages: Value::Array(messages),
            tools: tools.map_or(Value::Null, Value::Array),
            kwargs,
            ids: ids.clone(),
        });
    }
    st.last_prompt
        .store(ids.len() as i64, std::sync::atomic::Ordering::Relaxed);
    // EngineStarting (server.py:7778): max_context 0 means the engine has not said READY with a
    // context yet - a 529 overloaded_error, not a 400 about a prompt measured against 0.
    if st.context <= 0 {
        let body = anthropic_error(
            "overloaded_error",
            "the engine is starting (a minute or two); try again shortly",
        );
        crate::api_monitor::set_response(&rec, 529, &body);
        return error_resp(StatusCode::from_u16(529).unwrap(), body, &rid);
    }
    if ids.len() as i64 > st.context - CTX_SLACK as i64 {
        let message = overflow_text(st.context, ids.len(), max_new);
        // ContextOverflow surfaces as a 200 Anthropic stream/collection with
        // an api_error event (the Python generator yields the error event),
        // matching the SSE path; non-stream collects it into the message.
        let mid = new_id("msg");
        let mut emitter = Emitter::new(mid, st.model.clone(), ids.len(), max_new);
        let mut out = Vec::new();
        emitter.handle(GenMsg::Error(message), &mut out);
        if req.get("stream").and_then(Value::as_bool).unwrap_or(false) {
            let ping = SseEvent::default()
                .event("ping")
                .data("{\"type\":\"ping\"}");
            let events = out.into_iter().map(|v| Ok::<_, Infallible>(event_for(&v)));
            return Sse::new(tokio_stream::iter(std::iter::once(Ok(ping)).chain(events)))
                .keep_alive(KeepAlive::default())
                .into_response();
        }
        let mut msg = anthropic_collect(out);
        msg["model"] = json!(st.model);
        crate::api_monitor::set_response(&rec, 200, &msg);
        return json_resp(StatusCode::OK, msg);
    }
    let mut events = match run_gen(
        &st,
        &req,
        render_tools.as_ref(),
        &ids,
        &keys,
        Some(max_new),
        None,
    )
    .await
    {
        Ok(rx) => rx,
        // ContextOverflow (server.py:332-350) says it the Anthropic way (anthropic_text);
        // the other refusals (EngineStarting 529, a dead pipe) keep their own message.
        Err(e) => {
            let body = anthropic_error(error_type_for(e.status()), &e.anthropic_message());
            crate::api_monitor::set_response(&rec, e.status().as_u16(), &body);
            return error_resp(e.status(), body, &rid);
        }
    };
    let mid = new_id("msg");
    if req.get("stream").and_then(Value::as_bool).unwrap_or(false) {
        sse_stream(st, events, ids, max_new, mid, rec)
    } else {
        let mut emitter = Emitter::new(mid.clone(), st.model.clone(), ids.len(), max_new);
        let mut out = Vec::new();
        while let Some(msg) = events.recv().await {
            emitter.handle(msg, &mut out);
        }
        let mut msg = anthropic_collect(out);
        msg["model"] = json!(st.model);
        crate::api_monitor::set_response(&rec, 200, &msg);
        json_resp(StatusCode::OK, msg)
    }
}

fn event_for(v: &serde_json::Value) -> SseEvent {
    SseEvent::default()
        .event(v.get("type").and_then(Value::as_str).unwrap_or("message"))
        .data(serde_json::to_string(v).unwrap_or_default())
}

fn sse_stream(
    st: Arc<AppState>,
    events: mpsc::Receiver<GenMsg>,
    ids: Vec<u32>,
    max_new: i64,
    mid: String,
    rec: String,
) -> Response {
    let (tx, rx) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
    tokio::spawn(async move {
        let _guard = crate::api_monitor::Guard::new(&rec);
        let mut emitter = Emitter::new(mid, st.model.clone(), ids.len(), max_new);
        let mut out = Vec::new();
        let mut events = events;
        // the record's `output`/`reasoning` append (:14788-14790) and `ttft_ms` (:14772)
        let began = std::time::Instant::now();
        let mut ttft_noted = false;
        while let Some(msg) = events.recv().await {
            out.clear();
            emitter.handle(msg, &mut out);
            for v in out.drain(..) {
                if !ttft_noted {
                    ttft_noted = true;
                    crate::api_monitor::note(
                        &rec,
                        "timings",
                        json!({"ttft_ms": (began.elapsed().as_secs_f64() * 1000.0).round()}),
                    );
                }
                if v.get("type").and_then(Value::as_str) == Some("content_block_delta") {
                    let delta = v.get("delta").unwrap_or(&Value::Null);
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => crate::api_monitor::append_text(
                            &rec,
                            "output",
                            delta.get("text").and_then(Value::as_str).unwrap_or(""),
                        ),
                        Some("thinking_delta") => crate::api_monitor::append_text(
                            &rec,
                            "reasoning",
                            delta.get("thinking").and_then(Value::as_str).unwrap_or(""),
                        ),
                        _ => {}
                    }
                }
                if tx.send(Ok(event_for(&v))).await.is_err() {
                    // `outcome = "cancelled"` (server.py:13484): the client hung up
                    crate::api_monitor::note(&rec, "outcome", json!("cancelled"));
                    return;
                }
            }
        }
    });
    let ping = SseEvent::default()
        .event("ping")
        .data("{\"type\":\"ping\"}");
    Sse::new(tokio_stream::iter(std::iter::once(Ok(ping))).chain(ReceiverStream::new(rx)))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// `POST /v1/messages/count_tokens` (server.py:14599 `_count_tokens`).
pub async fn count_tokens(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(req): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return error_resp(
            StatusCode::UNAUTHORIZED,
            anthropic_error("authentication_error", "missing or wrong API key"),
            &anon_request_id(),
        );
    }
    // _count_tokens (server.py:14599) never checks max_tokens: only _anthropic (:14623) does
    let (messages, tools, kwargs, _max_new, _stop) = match parse_common(&req) {
        Ok(v) => v,
        Err((status, message)) => {
            return error_resp(
                status,
                anthropic_error(error_type_for(status), &message),
                &anon_request_id(),
            )
        }
    };
    let (ids, _render_tools) = match render_ids(&st, &messages, &tools, &kwargs).await {
        Ok(v) => v,
        Err((status, message)) => {
            return error_resp(
                status,
                anthropic_error(error_type_for(status), &message),
                &anon_request_id(),
            )
        }
    };
    json_resp(StatusCode::OK, count_tokens_body(ids.len()))
}

fn count_tokens_body(ids_len: usize) -> serde_json::Value {
    json!({"input_tokens": ids_len})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error_body(status: StatusCode, message: &str) -> serde_json::Value {
        anthropic_error(error_type_for(status), message)
    }

    #[test]
    fn auth_error_shape() {
        // The handler's 401 body (messages:1006, count_tokens:1091): the verbatim Anthropic envelope.
        assert_eq!(
            anthropic_error("authentication_error", "missing or wrong API key"),
            json!({"type": "error", "error": {"type": "authentication_error", "message": "missing or wrong API key"}})
        );
    }

    #[test]
    fn messages_rejects_missing_max_tokens() {
        // server.py:14621: the shared settings' own default does not stand in for Anthropic's required field.
        let (status, message) = check_max_tokens(&json!({"messages": []})).unwrap_err();
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(
            message,
            "max_tokens: a whole number of 1 or more is required"
        );
        assert_eq!(
            error_body(status, &message),
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: a whole number of 1 or more is required"}})
        );
        // A bool or a float is not an int (isinstance(asked, bool) or not isinstance(asked, int)).
        assert!(check_max_tokens(&json!({"max_tokens": true, "messages": []})).is_err());
        assert!(check_max_tokens(&json!({"max_tokens": 10.5, "messages": []})).is_err());
        assert!(check_max_tokens(&json!({"max_tokens": 0, "messages": []})).is_err());
        assert_eq!(check_max_tokens(&json!({"max_tokens": 10})).unwrap(), 10);
    }

    #[test]
    fn count_tokens_allows_missing_max_tokens() {
        // `_count_tokens` (server.py:14599) never checks max_tokens: the prompt is counted, the model does not run.
        let (messages, tools, _kwargs, max_new, _stop) =
            parse_common(&json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert_eq!(max_new, 0);
        assert_eq!(messages[0]["content"], "hi");
        assert_eq!(tools, None);
    }

    #[test]
    fn messages_rejects_bad_thinking_shape() {
        let e = anthropic_to_messages(&json!({"max_tokens": 10, "thinking": {"type": "bogus"}}))
            .unwrap_err();
        assert_eq!(
            e,
            r#"thinking must be {"type": "enabled", "budget_tokens": N}, {"type": "adaptive"} or {"type": "disabled"}"#
        );
        assert_eq!(
            error_body(StatusCode::BAD_REQUEST, &e)["error"]["type"],
            "invalid_request_error"
        );
    }

    #[test]
    fn messages_rejects_bad_tool_schema() {
        let e = anthropic_to_messages(
            &json!({"max_tokens": 10, "tools": [{"name": "x", "input_schema": "not-an-object"}]}),
        )
        .unwrap_err();
        assert_eq!(
            e,
            r#"tools[0] (x): "input_schema" must be an object (the JSON schema of its parameters), not string"#
        );
    }

    #[test]
    fn count_tokens_reply_shape() {
        assert_eq!(count_tokens_body(0), json!({"input_tokens": 0}));
        assert_eq!(count_tokens_body(42), json!({"input_tokens": 42}));
    }

    #[test]
    fn usage_matches_python_formula() {
        assert_eq!(
            anthropic_usage(10, -1, 0),
            json!({"input_tokens": 1, "cache_creation_input_tokens": 9, "cache_read_input_tokens": 0, "output_tokens": 0})
        );
        assert_eq!(
            anthropic_usage(10, 4, 3),
            json!({"input_tokens": 1, "cache_creation_input_tokens": 5, "cache_read_input_tokens": 4, "output_tokens": 3})
        );
        assert_eq!(
            anthropic_usage(0, 0, 0),
            json!({"input_tokens": 1, "cache_creation_input_tokens": -1, "cache_read_input_tokens": 0, "output_tokens": 0})
        );
    }

    #[test]
    fn stop_reason_mapping() {
        assert_eq!(
            stop_reason("stop", &json!({"stop_sequence": ""}), 10, false, false),
            "stop_sequence"
        );
        assert_eq!(stop_reason("stop", &json!({}), 10, true, true), "tool_use");
        assert_eq!(
            stop_reason("stop", &json!({}), 10, false, false),
            "end_turn"
        );
        assert_eq!(
            stop_reason("length", &json!({"completion_tokens": 3}), 10, false, false),
            "model_context_window_exceeded"
        );
        assert_eq!(
            stop_reason(
                "length",
                &json!({"completion_tokens": 10}),
                10,
                false,
                false
            ),
            "max_tokens"
        );
        assert_eq!(
            stop_reason("length", &json!({"completion_tokens": 3}), 0, false, false),
            "max_tokens"
        );
        assert_eq!(
            stop_reason("cancel", &json!({}), 10, false, false),
            "end_turn"
        );
        // a call whose final tool_call never arrived leaves `streamed <= finished`
        // false: stop stays end_turn (server.py:11824)
        assert_eq!(stop_reason("stop", &json!({}), 10, true, false), "end_turn");
    }

    #[test]
    fn non_stream_message_shape() {
        let mut emitter = Emitter::new("msg_test".into(), "model".into(), 10, 5);
        let mut out = Vec::new();
        emitter.handle(
            GenMsg::Events(json!([
                {"kind": "reasoning", "text": "th"},
                {"kind": "content", "text": "he"},
                {"kind": "content", "text": "llo"},
            ])),
            &mut out,
        );
        emitter.handle(
            GenMsg::Finish {
                finish: "stop".into(),
                events: json!([]),
                prompt_tokens: 10,
                generated: 3,
                rejected: vec![],
                lp: vec![],
            },
            &mut out,
        );
        let msg = anthropic_collect(out);
        assert_eq!(msg["id"], "msg_test");
        assert_eq!(msg["type"], "message");
        assert_eq!(msg["role"], "assistant");
        assert_eq!(msg["model"], "model");
        assert_eq!(msg["stop_reason"], "end_turn");
        assert_eq!(msg["stop_sequence"], serde_json::Value::Null);
        // `reused` is not carried on `GenMsg::Finish`, so the cache read is 0.
        assert_eq!(
            msg["usage"],
            json!({"input_tokens": 1, "cache_creation_input_tokens": 9, "cache_read_input_tokens": 0, "output_tokens": 3})
        );
        assert_eq!(msg["content"][0]["type"], "thinking");
        assert_eq!(msg["content"][0]["thinking"], "th");
        assert_eq!(msg["content"][0]["signature"], thinking_signature("th"));
        assert_eq!(msg["content"][1]["type"], "text");
        assert_eq!(msg["content"][1]["text"], "hello");
        assert_eq!(msg["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn non_stream_tool_use_block_input() {
        let mut emitter = Emitter::new("msg_t".into(), "model".into(), 4, 5);
        let mut out = Vec::new();
        emitter.handle(GenMsg::Events(json!([
            {"kind": "tool_start", "text": "", "call": {"name": "get_weather", "arguments": {}, "id": "call_abc"}},
            {"kind": "tool_args", "text": "{\"city\":"},
            {"kind": "tool_args", "text": " \"Oslo\"}"},
            {"kind": "tool_call", "text": "", "call": {"name": "get_weather", "arguments": {"city": "Oslo"}, "id": "call_abc"}},
        ])), &mut out);
        emitter.handle(
            GenMsg::Finish {
                finish: "stop".into(),
                events: json!([]),
                prompt_tokens: 4,
                generated: 2,
                rejected: vec![],
                lp: vec![],
            },
            &mut out,
        );
        let msg = anthropic_collect(out);
        assert_eq!(msg["stop_reason"], "tool_use");
        let block = &msg["content"][0];
        assert_eq!(block["type"], "tool_use");
        assert_eq!(block["id"], "toolu_abc");
        assert_eq!(block["name"], "get_weather");
        assert_eq!(block["input"], json!({"city": "Oslo"}));
    }

    #[test]
    fn anthropic_to_messages_converts_blocks() {
        let (messages, tools, kwargs) = anthropic_to_messages(&json!({
            "system": [{"type": "text", "text": "be brief"}],
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": "ok"}, {"type": "tool_result", "tool_use_id": "call_1", "content": [{"type": "text", "text": "done"}], "is_error": true}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "tool_use", "id": "call_1", "name": "f", "input": {"a": 1}}]},
            ],
            "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        }))
        .unwrap();
        assert_eq!(
            messages[0],
            json!({"role": "system", "content": "be brief"})
        );
        // tool run reordered by the assistant tool_call order (call_1 first)
        assert_eq!(
            messages[1],
            json!({"role": "tool", "content": "Error: done"})
        );
        assert_eq!(messages[2], json!({"role": "tool", "content": "ok"}));
        // the tool_result host message keeps its (empty) user shell between the run and the assistant
        assert_eq!(messages[3], json!({"role": "user", "content": ""}));
        assert_eq!(messages[4]["reasoning_content"], "hmm");
        // frontend.py:1116: `tool_arguments` gives the mapping, not the JSON string.
        assert_eq!(
            messages[4]["tool_calls"][0]["function"]["arguments"],
            json!({"a": 1})
        );
        assert_eq!(
            tools.unwrap()[0],
            json!({"name": "f", "description": "", "parameters": {"type": "object"}})
        );
        assert_eq!(kwargs, json!({"enable_thinking": false}));
    }

    #[test]
    fn thinking_signature_mismatch_is_rejected() {
        let signed = thinking_signature("real");
        let err = anthropic_to_messages(&json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "fake", "signature": signed}]}]})).unwrap_err();
        assert_eq!(
            err,
            "messages[0].content[0]: the thinking does not match its signature"
        );
        let err = anthropic_to_messages(&json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "strata.r1:@@@"}]}]})).unwrap_err();
        assert_eq!(
            err,
            "messages[0].content[0]: the thinking's signature is damaged"
        );
    }

    #[test]
    fn thinking_budget_non_int_is_rejected() {
        // `ask_reasoning_budget` (server.py:6838-6839): a bool or a string
        // raises ValueError (a 400); a whole-number float becomes int; 0 or
        // less passes through as "no budget".
        let err = anthropic_to_messages(
            &json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": "abc"}}),
        )
        .unwrap_err();
        assert_eq!(
            err,
            "reasoning_budget_tokens='abc': expected a whole number of tokens (0: no budget)"
        );
        assert!(anthropic_to_messages(
            &json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": true}})
        )
        .unwrap_err()
        .starts_with("reasoning_budget_tokens=True:"));
        assert_eq!(
            anthropic_to_messages(
                &json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 10.0}})
            )
            .unwrap()
            .2["reasoning_budget_tokens"],
            json!(10)
        );
        assert_eq!(
            anthropic_to_messages(
                &json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 0}})
            )
            .unwrap()
            .2["reasoning_budget_tokens"],
            json!(0)
        );
    }

    #[test]
    fn thinking_kwargs_mapping() {
        let (_, _, kwargs) = anthropic_to_messages(
            &json!({"messages": [], "thinking": {"type": "enabled", "budget_tokens": 4000}}),
        )
        .unwrap();
        assert_eq!(
            kwargs,
            json!({"reasoning_budget_tokens": 4000, "reasoning_effort": "medium"})
        );
        let (_, _, kwargs) =
            anthropic_to_messages(&json!({"messages": [], "thinking": {"type": "disabled"}}))
                .unwrap();
        assert_eq!(kwargs, json!({"enable_thinking": false}));
        let (_, _, kwargs) = anthropic_to_messages(&json!({"messages": [], "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}})).unwrap();
        assert_eq!(kwargs, json!({"reasoning_effort": "high"}));
        let err = anthropic_to_messages(&json!({"messages": [], "output_config": {"effort": "bogus"}, "thinking": {"type": "adaptive"}})).unwrap_err();
        assert_eq!(
            err,
            "unknown reasoning effort 'bogus': use none, low, medium or high"
        );
    }

    #[test]
    fn sampling_and_stop_validation() {
        assert_eq!(
            check_request_sampling(&json!({"temperature": "hot"})).unwrap_err(),
            "temperature: a number"
        );
        assert_eq!(
            check_request_sampling(&json!({"top_k": true})).unwrap_err(),
            "top_k: an integer"
        );
        assert!(check_request_sampling(&json!({"temperature": 0.5, "top_k": 40})).is_ok());
        assert_eq!(
            stop_strings(&json!({"stop_sequences": [1]})).unwrap_err(),
            "stop_sequences must be a list of strings"
        );
        assert_eq!(
            stop_strings(&json!({"stop_sequences": "x"})).unwrap_err(),
            "stop_sequences must be a list of strings"
        );
        assert_eq!(
            stop_strings(&json!({"stop_sequences": ["a", "", "b"]})).unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
        assert_eq!(
            stop_strings(&json!({"stop": "x"})).unwrap(),
            vec!["x".to_string()]
        );
        assert_eq!(
            stop_strings(&json!({"stop": ["a", "b", "c", "d", "e"]})).unwrap_err(),
            "stop takes at most 4 strings"
        );
    }

    #[test]
    fn overflow_text_matches_python() {
        assert_eq!(overflow_text(8192, 9000, 5), "prompt is too long: 9000 tokens > 8183 maximum; The model context is 8184 tokens: 9000 are needed for the prompt, leaving no for the response. Send a shorter prompt or lower max_tokens.");
        assert_eq!(overflow_text(8192, 8000, 500), "input length and `max_tokens` exceed context limit: 8000 + 500 > 8184; The model context is 8184 tokens: 8000 are needed for the prompt, leaving 184 for the response. Send a shorter prompt or lower max_tokens.");
    }

    #[test]
    fn base64_roundtrip() {
        assert_eq!(b64_encode(b""), "");
        assert_eq!(b64_encode(b"f"), "Zg==");
        assert_eq!(b64_encode(b"fo"), "Zm8=");
        assert_eq!(b64_encode(b"foo"), "Zm9v");
        assert_eq!(b64_decode("Zm9v"), Some(b"foo".to_vec()));
        assert_eq!(b64_decode("Zg=="), Some(b"f".to_vec()));
        assert_eq!(b64_decode("@"), None);
    }
}
