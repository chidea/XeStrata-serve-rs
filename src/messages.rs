// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! serve-rs/messages.rs - request conversion, ported from `serve/frontend.py`
//! (:256-1175): `openai_to_messages` (:801) -> (template messages, template
//! tools, template kwargs), the `mark_think_literals`/`unmark_think_literals`
//! literal-tag dance (:525/:558, `textkit.py` `head_ids`), and the content /
//! tool / effort helpers they share (`_text_of`, `file_item`, `effort_kwargs`,
//! `tool_arguments`, `_stable_tool_order`, `pin_billing_stamp`).
//!
//! Parity is `serde_json::Value` equality against the golden vectors in
//! `tests/golden/messages.jsonl`, captured from the real Python; every
//! `ValueError`/`TypeError` text is exact, since it becomes the client's 400
//! body. `keep_thinking_switch`/`TEMPLATE_DEFAULTS` (:44/:54) live in
//! `template.rs` and are not duplicated here.

use regex::Regex;
use serde_json::{Map, Number, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

pub const TEXT_PARTS: &[&str] = &["text", "input_text"]; // :253 (+ a part with no "type")
pub const IMAGE_PARTS: &[&str] = &["image_url", "input_image", "image"]; // :265
/// `IMAGE_PAD` (server.py:172): the template's per-image marker token's text (the literal
/// `IMAGE_PAD` (server.py:172): the template's `<|im_start|>` marker pad (pack id
/// 248056); `_prepare` expands one marker pad to one per vision row
/// (server.py:8404-8419). Built from parts so no tool transport can strip the
/// special-token literal.
pub const IMAGE_PAD: &str = concat!("<", "|", "image_pad", "|", ">");
/// `VISION_START` (server.py:236): only a pad written right after this marker
/// (`<|im_start|>`, pack id 248053) is an image.
pub const VISION_START: &str = concat!("<", "|", "vision_start", "|", ">");
const IMAGE_DETAILS: [&str; 3] = ["low", "high", "xhigh"]; // :266
const FILE_PARTS: &[&str] = &["file", "input_file"]; // :317

/// `EFFORT` (:272): a client's spelling of a thinking level -> the template's.
static EFFORT: LazyLock<HashMap<&str, Option<&str>>> = LazyLock::new(|| {
    [
        ("none", None),
        ("off", None),
        ("minimal", None),
        ("disabled", None),
        ("false", None),
        ("low", Some("low")),
        ("medium", Some("medium")),
        ("high", Some("high")),
        ("xhigh", Some("xhigh")),
        ("max", Some("xhigh")),
        ("maximum", Some("xhigh")),
    ]
    .into_iter()
    .collect()
});

/// `CLIENT_DEFAULT_THINKING_BUDGET` (:300): only this exact budget marks a client default (#7133).
pub const CLIENT_DEFAULT_THINKING_BUDGET: i64 = 31999;

// ------------------------------------------------------------------------------------------------ the two globals
// `_FAMILY` (:277, `set_family`) and `_TOOL_ORDERS` (:660): Python module globals; the
// sidecar is single-threaded, and serve-rs sets the family once at start-up.
static FAMILY: LazyLock<Mutex<Option<String>>> = LazyLock::new(|| Mutex::new(None));

fn family() -> Option<String> {
    FAMILY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// `set_family(family)` (:279): the active model family (e.g. "inkling2") for the frontend's dialect rules.
pub fn set_family(family: Option<&str>) {
    *FAMILY
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = family.map(str::to_string);
}

/// `_TOOL_ORDERS: OrderedDict[frozenset, tuple]` (:660) with `_TOOL_ORDERS_MAX = 64`:
/// a set of tool names -> the order it first came in (an LRU: `move_to_end`, oldest dropped).
static TOOL_ORDERS: LazyLock<Mutex<Vec<(BTreeSet<String>, Vec<String>)>>> =
    LazyLock::new(|| Mutex::new(Vec::new()));
const TOOL_ORDERS_MAX: usize = 64;

// ------------------------------------------------------------------------------------------------ scalars as Python prints them
/// Python's truthiness of a JSON value (`if value:` / `value or default`).
fn truthy(v: &Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map_or(true, |f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

fn get_or<'a>(obj: &'a Map<String, Value>, key: &str, default: &'a Value) -> &'a Value {
    obj.get(key).unwrap_or(default)
}

static NULL: Value = Value::Null; // a shared `None` for the falsy chains

/// `str(x)` of a scalar (:335 `str(src.get("filename") or "")`, :849 `str(... or "")`).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => num_str(n),
        Value::String(s) => s.clone(),
        Value::Array(_) | Value::Object(_) => py_repr(v),
    }
}

/// `str()` of a number: an integer exactly, a float as Python prints it (`repr`'s shortest form).
fn num_str(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    let f = n.as_f64().unwrap_or(0.0);
    if f.is_nan() {
        return "nan".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if f.fract() == 0.0 && f.abs() < 1e16 {
        return format!("{f:.1}"); // str(100000.0) == "100000.0"
    }
    let s = format!("{f}"); // Rust's shortest round-trip matches Python's repr below 1e16
    if s.contains('e') {
        // Python prints exponents as 1e+20 / 1e-20 with a signed two-digit minimum.
        let (m, e) = s.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    s
}

/// `{value!r}` in the effort errors (:289): Python's `repr`.
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => num_str(n),
        Value::String(s) => py_repr_str(s),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `repr()` of a string: `'...'`, or `"..."` when it holds a `'` but no `"`.
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `json.dumps(x, ensure_ascii=False)` (:711, :1097): the default `", "`/`": "` separators.
pub(crate) fn py_dumps(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => num_str(n),
        Value::String(s) => serde_json::to_string(s).unwrap_or_default(),
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(py_dumps).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!(
                    "{}: {}",
                    serde_json::to_string(k).unwrap_or_default(),
                    py_dumps(v)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `type(v).__name__` in the `_tool_list` schema error (:707).
fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `mimetypes.guess_type(name)[0]` (:341), the same small table `responses.rs:260` carries.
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

// ------------------------------------------------------------------------------------------------ content parts
/// `_text_of` (:256): the content as one string. A content that is neither `None`,
/// a string nor a list raises the Python `TypeError` text (row 14: `'int' object is
/// not iterable`), which textkit answers as a 400.
fn text_of(content: Option<&Value>) -> Result<String, String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(obj) = part.as_object() {
                    match obj.get("type") {
                        None | Some(Value::Null) => {}
                        Some(Value::String(t)) if t == "text" || t == "input_text" => {}
                        _ => continue,
                    }
                    out.push_str(obj.get("text").and_then(Value::as_str).unwrap_or(""));
                }
            }
            Ok(out)
        }
        // `for part in content`: a dict iterates its str keys (`part.get` is then an
        // AttributeError, an empty dict joins as ""); scalars are not iterable.
        Some(Value::Object(o)) if o.is_empty() => Ok(String::new()),
        Some(Value::Object(_)) => Err("'str' object has no attribute 'get'".to_string()),
        Some(v) => Err(format!("'{}' object is not iterable", type_name(v))),
    }
}

/// `_has_image` (:322): content that must stay a list of parts.
fn has_image(content: Option<&Value>) -> bool {
    matches!(content, Some(Value::Array(parts)) if parts.iter().any(|p| {
        p.as_object().is_some_and(|o| {
            o.get("type").and_then(Value::as_str)
                .is_some_and(|t| IMAGE_PARTS.contains(&t) || FILE_PARTS.contains(&t))
        })
    }))
}

/// `file_item` (:326): a file part -> the template's `{"type": "file", ...}` item.
pub fn file_item(part: &Value, path: &str) -> Result<Value, String> {
    let obj = part.as_object().expect("a dict part");
    let inner = obj.get("file");
    let src: &Map<String, Value> = if obj.get("type").and_then(Value::as_str) == Some("file")
        && inner.is_some_and(Value::is_object)
    {
        inner.unwrap().as_object().unwrap()
    } else {
        obj
    };
    if truthy(&src.get("file_id")) {
        return Err(format!(
            "{path}: a file_id needs a Files API, which this server does not have: send the file itself (file_data)"
        ));
    }
    let data = src.get("file_data");
    let url = src.get("file_url");
    let name = match src.get("filename") {
        None | Some(Value::Null) => String::new(),
        Some(v) => py_str(v),
    };
    let data_str = data.filter(|d| d.is_string() && !d.as_str().unwrap().is_empty());
    let url_str = url.filter(|u| u.is_string() && !u.as_str().unwrap().is_empty());
    if data_str.is_none() && url_str.is_none() {
        return Err(format!(
            "{path}: a file needs file_data (a data: URL or base64) or file_url"
        ));
    }
    let mut data = data_str.map(|d| d.as_str().unwrap().to_string());
    if let Some(d) = &data {
        if !d.starts_with("data:") {
            // bare base64: the name's type
            data = Some(format!("data:{};base64,{d}", guess_mime(&name)));
        }
    }
    let mime = data.as_deref().and_then(|d| match d[5..].find(';') {
        Some(k) => Some(d[5..5 + k].to_string()),
        None => None,
    });
    let mut item = Map::new();
    item.insert("type".into(), Value::String("file".into()));
    item.insert(
        "data".into(),
        data.map(Value::String).unwrap_or(Value::Null),
    );
    item.insert(
        "url".into(),
        if item["data"].is_string() {
            Value::Null
        } else {
            url_str
                .map(|u| Value::String(u.as_str().unwrap().to_string()))
                .unwrap_or(Value::Null)
        },
    );
    item.insert("name".into(), Value::String(name));
    item.insert(
        "mime".into(),
        mime.map(Value::String).unwrap_or(Value::Null),
    );
    if let Some(p) = src.get("pages") {
        if !p.is_null() {
            item.insert("pages".into(), p.clone());
        }
    }
    Ok(Value::Object(item))
}

/// `_image_source` (:349): an image part's source as one value.
fn image_source(part: &Map<String, Value>) -> Value {
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let src = match part.get("source") {
            Some(v) if truthy(&Some(v)) => v.clone(),
            _ => Value::Object(Map::new()),
        };
        let src = src.as_object().cloned().unwrap_or_default();
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let default_media = Value::String("image/png".into());
            let default_empty = Value::String(String::new());
            let media = match get_or(&src, "media_type", &default_media) {
                Value::Null => "image/png".to_string(),
                v => py_str(v),
            };
            let data = match get_or(&src, "data", &default_empty) {
                Value::Null => String::new(),
                v => py_str(v),
            };
            return Value::String(format!("data:{media};base64,{data}"));
        }
        for key in ["url", "path"] {
            if let Some(v) = src.get(key) {
                if truthy(&Some(v)) {
                    return v.clone();
                }
            }
        }
        return Value::String(String::new());
    }
    let url = part.get("image_url");
    let url = match url {
        Some(o) if o.is_object() => o.get("url").cloned(),
        other => other.cloned(),
    };
    match url {
        Some(v) if truthy(&Some(&v)) => v,
        _ => Value::String(String::new()),
    }
}

/// `_parts_of` (:359): content for the template - a string when there is no image,
/// otherwise the list of text/image/file items in order.
fn parts_of(content: Option<&Value>) -> Result<Value, String> {
    if !has_image(content) {
        return Ok(Value::String(text_of(content)?));
    }
    let parts = content.unwrap().as_array().unwrap();
    let mut items: Vec<Value> = Vec::new();
    for part in parts {
        let obj = match part.as_object() {
            Some(o) => o,
            None => continue,
        };
        let kind = obj.get("type");
        if kind
            .and_then(Value::as_str)
            .is_some_and(|t| FILE_PARTS.contains(&t))
        {
            items.push(file_item(part, "content")?);
        } else if kind
            .and_then(Value::as_str)
            .is_some_and(|t| IMAGE_PARTS.contains(&t))
        {
            let mut item = Map::new();
            item.insert("type".into(), Value::String("image".into()));
            item.insert("source".into(), image_source(obj));
            let url = obj.get("image_url");
            let raw_detail = match url {
                Some(o) if o.is_object() => o.get("detail"),
                _ => obj.get("detail"),
            };
            if let Some(d) = raw_detail.and_then(Value::as_str) {
                let d = d.trim().to_ascii_lowercase();
                if IMAGE_DETAILS.contains(&d.as_str()) {
                    item.insert("detail".into(), Value::String(d));
                }
            }
            items.push(Value::Object(item));
        } else if matches!(kind, None | Some(Value::Null))
            || kind
                .and_then(Value::as_str)
                .is_some_and(|t| TEXT_PARTS.contains(&t))
        {
            if let Some(text) = obj.get("text") {
                let mut item = Map::new();
                item.insert("type".into(), Value::String("text".into()));
                item.insert("text".into(), text.clone());
                items.push(Value::Object(item));
            }
        }
    }
    Ok(Value::Array(items))
}

/// `_check_parts` (:393): content that is not a list passes through; a part that is
/// not an object passes through; a "refusal" part reads as its `refusal or ""` text;
/// any other kind outside `kinds` is left in place (its debug line is a log only).
fn check_parts(content: Option<&Value>, _path: &str, _kinds: &[&str]) -> Option<Value> {
    let parts = match content {
        Some(Value::Array(parts)) => parts,
        other => return other.cloned(),
    };
    let mut out: Option<Vec<Value>> = None;
    for (j, part) in parts.iter().enumerate() {
        let obj = match part.as_object() {
            Some(o) => o,
            None => continue,
        };
        let kind = obj.get("type");
        if kind.and_then(Value::as_str) == Some("refusal") {
            let text = match obj.get("refusal") {
                Some(v) if truthy(&Some(v)) => v.clone(),
                _ => Value::String(String::new()),
            };
            let out = out.get_or_insert_with(|| parts.clone());
            out[j] = Value::Object(Map::from_iter([
                ("type".to_string(), Value::String("text".into())),
                ("text".to_string(), text),
            ]));
        }
        // any other kind (or a missing type) outside `kinds`: left in the list as always, with a debug line
        let _ = kind;
    }
    Some(
        out.map(Value::Array)
            .unwrap_or_else(|| Value::Array(parts.clone())),
    )
}

/// `images_of` (:406): the image sources of the rendered conversation, in prompt order.
pub fn images_of(messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(Value::Array(content)) = m.get("content") {
            for item in content {
                if item.get("type").and_then(Value::as_str) == Some("image") {
                    out.push(item.get("source").cloned().unwrap_or(Value::Null));
                }
            }
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------ literal tags (#537/#554/#2026)
/// `THINK_TAGS` (:525 area): a literal `<think>`/`</think>` (the zero-width is real) -> a mark.
pub const THINK_TAGS: [(&str, char); 2] = [
    ("<\u{200b}think>", '\u{F0E01}'),
    ("<\u{200b}/think>", '\u{F0E02}'),
];
/// `VISION_TAGS` (#554).
pub const VISION_TAGS: [(&str, char); 4] = [
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
];
/// `TOOL_LITERAL_TAGS` (#2026, 0.1.44).
pub const TOOL_LITERAL_TAGS: [(&str, char); 4] = [
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];
/// `LITERAL_TAGS`: all ten, in the dict's insertion order (`_mark` replaces in it).
pub const LITERAL_TAGS: [(&str, char); 10] = [
    ("<\u{200b}think>", '\u{F0E01}'),
    ("<\u{200b}/think>", '\u{F0E02}'),
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];
/// `CONTROL_MARK0` (:531): the control tokens' marks start here, clear of the sets above.
pub const CONTROL_MARK0: u32 = 0xF0E10;

/// `literal_tags(controls)` (:533): `LITERAL_TAGS` plus a mark for each control token's
/// text, longest first (as the tokenizer matches them).
pub fn literal_tags(controls: &[String]) -> Vec<(String, char)> {
    let mut tags: Vec<(String, char)> = LITERAL_TAGS
        .iter()
        .map(|(t, m)| (t.to_string(), *m))
        .collect();
    let mut k = 0u32;
    for c in controls {
        if !LITERAL_TAGS.iter().any(|(t, _)| t == c) {
            tags.push((c.clone(), char::from_u32(CONTROL_MARK0 + k).unwrap()));
            k += 1;
        }
    }
    tags.sort_by_key(|(t, _)| std::cmp::Reverse(t.chars().count())); // stable, as Python's sorted
    tags
}

/// `_mark` (:541): every tag in `text` swapped for its mark, in the tags' order.
fn mark(text: &str, tags: &[(String, char)]) -> String {
    let mut out = text.to_string();
    for (tag, m) in tags {
        out = out.replace(tag, &m.to_string());
    }
    out
}

/// `_mark_deep` (:546): mark every string in a nested value.
fn mark_deep(v: &Value, tags: &[(String, char)]) -> Value {
    match v {
        Value::String(s) => Value::String(mark(s, tags)),
        Value::Array(a) => Value::Array(a.iter().map(|x| mark_deep(x, tags)).collect()),
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, x)| (k.clone(), mark_deep(x, tags)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `_has_tag` (:555): any tag text anywhere in a nested value.
fn has_tag(v: &Value, tags: &[&str]) -> bool {
    match v {
        Value::String(s) => tags.iter().any(|t| s.contains(t)),
        Value::Array(a) => a.iter().any(|x| has_tag(x, tags)),
        Value::Object(o) => o.values().any(|x| has_tag(x, tags)),
        _ => false,
    }
}

const TOOL_RESULT_OPEN: &str = "<tool_response>";
const TOOL_RESULT_CLOSE: &str = "</tool_response>";

/// `_keep_tool_result_wrap` (:495): a user message whose whole text is
/// `<tool_response>...</tool_response>` keeps that outer pair unmarked.
fn keep_tool_result_wrap(content: Option<&Value>, tags: &[(String, char)]) -> Option<Value> {
    let o = TOOL_RESULT_OPEN;
    let c = TOOL_RESULT_CLOSE;

    let wrap = |text: &str, first: bool, last: bool| -> String {
        let chars: Vec<char> = text.chars().collect();
        let o_len = o.chars().count();
        let c_len = c.chars().count();
        let i = if first {
            find_char_sub(&chars, o, 0).unwrap() + o_len
        } else {
            0
        };
        let j = if last {
            rfind_char_sub(&chars, c, chars.len()).unwrap()
        } else {
            chars.len()
        };
        let mut out = String::new();
        if first {
            out.push_str(&mark(&chars[..i - o_len].iter().collect::<String>(), tags));
            out.push_str(o);
        }
        out.push_str(&mark(&chars[i..j].iter().collect::<String>(), tags));
        if last {
            out.push_str(c);
            out.push_str(&mark(&chars[j + c_len..].iter().collect::<String>(), tags));
        }
        out
    };

    match content {
        Some(Value::String(s)) => {
            let body = s.trim();
            if body.chars().count() >= o.chars().count() + c.chars().count()
                && body.starts_with(o)
                && body.ends_with(c)
            {
                return Some(Value::String(wrap(s, true, true)));
            }
            None
        }
        Some(Value::Array(content)) if !content.is_empty() => {
            let mut texts: Vec<&str> = Vec::new();
            for x in content {
                match x.as_object().and_then(|o| o.get("text")) {
                    Some(Value::String(t)) => texts.push(t),
                    _ => return None,
                }
            }
            let body: String = texts.concat();
            let body = body.trim();
            if !(body.chars().count() >= o.chars().count() + c.chars().count()
                && body.starts_with(o)
                && body.ends_with(c))
            {
                return None;
            }
            if !(texts[0].trim_start().starts_with(o)
                && texts[texts.len() - 1].trim_end().ends_with(c))
            {
                return None; // the pair is split across parts: mark it all, as before
            }
            if content.len() == 1 {
                let mut m = content[0].as_object().unwrap().clone();
                m.insert("text".into(), Value::String(wrap(texts[0], true, true)));
                return Some(Value::Array(vec![Value::Object(m)]));
            }
            let mut out: Vec<Value> = Vec::new();
            let mut first = content[0].as_object().unwrap().clone();
            first.insert("text".into(), Value::String(wrap(texts[0], true, false)));
            out.push(Value::Object(first));
            for x in &content[1..content.len() - 1] {
                out.push(mark_deep(x, tags));
            }
            let mut last = content[content.len() - 1].as_object().unwrap().clone();
            last.insert(
                "text".into(),
                Value::String(wrap(texts[texts.len() - 1], false, true)),
            );
            out.push(Value::Object(last));
            Some(Value::Array(out))
        }
        _ => None,
    }
}

/// `str.index(sub)` / `str.rindex(sub)` on char vectors: the byte-free char index.
fn find_char_sub(hay: &[char], needle: &str, from: usize) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    if n.is_empty() {
        return Some(from);
    }
    (from..=hay.len().checked_sub(n.len())?).find(|&k| hay[k..k + n.len()] == n[..])
}

fn rfind_char_sub(hay: &[char], needle: &str, upto: usize) -> Option<usize> {
    let n: Vec<char> = needle.chars().collect();
    if n.is_empty() {
        return Some(upto);
    }
    (0..=upto.min(hay.len()).checked_sub(n.len())?)
        .rev()
        .find(|&k| hay[k..k + n.len()] == n[..])
}

/// `mark_think_literals` (:525): (messages, tools) with every literal tag in their
/// text swapped for its mark, and whether there was one (false: the same objects
/// back). An assistant message that opens with a whole `<think>...</think>` block
/// keeps that one block as the model's markers; a user message whose whole text is
/// `<tool_response>...</tool_response>` keeps that pair.
pub fn mark_think_literals(
    messages: &[Value],
    tools: Option<&Value>,
) -> (Vec<Value>, Option<Value>, bool) {
    let tags: Vec<(String, char)> = LITERAL_TAGS
        .iter()
        .map(|(t, m)| (t.to_string(), *m))
        .collect();
    mark_think_literals_with(messages, tools, &tags)
}

fn mark_think_literals_with(
    messages: &[Value],
    tools: Option<&Value>,
    tags: &[(String, char)],
) -> (Vec<Value>, Option<Value>, bool) {
    let tag_texts: Vec<&str> = tags.iter().map(|(t, _)| t.as_str()).collect();
    if !has_tag(&Value::Array(messages.to_vec()), &tag_texts)
        && !(tools.is_some() && has_tag(tools.unwrap(), &tag_texts))
    {
        return (messages.to_vec(), tools.cloned(), false);
    }
    // what an assistant message keeps as written: the tags outside TOOL_LITERAL_TAGS
    let own: Vec<(String, char)> = tags
        .iter()
        .filter(|(t, _)| !TOOL_LITERAL_TAGS.iter().any(|(o, _)| o == t))
        .cloned()
        .collect();
    let think_open = "<\u{200b}think>";
    let think_close = "<\u{200b}/think>";
    let mut out: Vec<Value> = Vec::new();
    for m in messages {
        let mut m = m
            .as_object()
            .expect("openai_to_messages builds object messages")
            .clone();
        let content = m.get("content").cloned();
        let mine: &[(String, char)] = if m.get("role").and_then(Value::as_str) == Some("assistant")
        {
            &own
        } else {
            tags
        };
        for (k, v) in m.iter_mut() {
            if k != "role" {
                *v = mark_deep(v, mine);
            }
        }
        if m.get("role").and_then(Value::as_str) == Some("user") {
            if let Some(kept) = keep_tool_result_wrap(content.as_ref(), tags) {
                m.insert("content".into(), kept);
            }
        }
        if m.get("role").and_then(Value::as_str) == Some("assistant")
            && content
                .as_ref()
                .and_then(Value::as_str)
                .is_some_and(|s| s.trim_start().starts_with(think_open))
            && content
                .as_ref()
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains(think_close))
        {
            let s = content.unwrap().as_str().unwrap().to_string();
            let chars: Vec<char> = s.chars().collect();
            let i = find_char_sub(&chars, think_open, 0).unwrap() + think_open.chars().count();
            let j = find_char_sub(&chars, think_close, 0).unwrap();
            let close_len = think_close.chars().count();
            let mut marked = chars[..i].iter().collect::<String>();
            marked.push_str(&mark(&chars[i..j].iter().collect::<String>(), &own));
            marked.push_str(think_close);
            marked.push_str(&mark(
                &chars[j + close_len..].iter().collect::<String>(),
                &own,
            ));
            m.insert("content".into(), Value::String(marked));
        }
        out.push(Value::Object(m));
    }
    (out, tools.map(|t| mark_deep(t, tags)), true)
}

/// `unmark_think_literals` (:558): the rendered prompt with the marks turned back
/// into the tags' text, and the (start, end) character spans of those tags in it -
/// `head_ids` encodes them as ordinary text (`Tokenizer::encode(.., plain)`).
pub fn unmark_think_literals(prompt: &str) -> (String, Vec<(usize, usize)>) {
    unmark_with(
        prompt,
        &LITERAL_TAGS.iter().map(|(_, m)| *m).collect::<Vec<char>>(),
    )
}

fn unmark_with(prompt: &str, marks: &[char]) -> (String, Vec<(usize, usize)>) {
    let mut out = String::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut n = 0usize; // character position in the output
    for c in prompt.chars() {
        match marks.iter().position(|m| *m == c) {
            Some(k) => {
                let tag = LITERAL_TAGS[k].0; // marks index the same order as LITERAL_TAGS
                out.push_str(tag);
                spans.push((n, n + tag.chars().count()));
                n += tag.chars().count();
            }
            None => {
                out.push(c);
                n += 1;
            }
        }
    }
    (out, spans)
}

// ------------------------------------------------------------------------------------------------ env / late system
/// `envvars.get(name)` (serve/envvars.py, as `template.rs:632` mirrors): `XESTRATA_<name>`, else `STRATA_<name>`.
fn envvar(name: &str) -> Option<String> {
    std::env::var(format!("XESTRATA_{name}"))
        .or_else(|_| std::env::var(format!("STRATA_{name}")))
        .ok()
}

/// `ENV_TO_USER` (:582, the config's "env_to_user" opt-in; `server.py:16734` sets it).
pub static ENV_TO_USER: LazyLock<bool> =
    LazyLock::new(|| matches!(envvar("ENV_TO_USER").as_deref(), Some("1") | Some("true")));

/// `_ENV_BLOCK` (:583).
static ENV_BLOCK: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)(?:[^\n]*environment you are running in:\n)?<env>\n.*?\n</env>\n?")
        .expect("ENV_BLOCK")
});

/// `_env_to_user` (:586): the system message's `<env>` block moved to the front of
/// the first user message, so the system turn (and the tools in it) stays identical
/// across sessions for the disk prefix cache.
fn env_to_user(messages: Vec<Value>) -> Vec<Value> {
    if !*ENV_TO_USER || messages.is_empty() {
        return messages;
    }
    if messages[0].get("role").and_then(Value::as_str) != Some("system") {
        return messages;
    }
    let sys_text = match messages[0].get("content") {
        Some(Value::String(s)) => s.clone(),
        _ => return messages,
    };
    let m = match ENV_BLOCK.find(&sys_text) {
        Some(m) => m,
        None => return messages,
    };
    let block = m.as_str().trim_end_matches('\n').to_string();
    for i in 1..messages.len() {
        if messages[i].get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let nc = match messages[i].get("content") {
            Some(Value::String(c)) => Value::String(format!("{block}\n\n{c}")),
            Some(Value::Array(c)) => {
                let mut head = vec![Value::Object(Map::from_iter([
                    ("type".to_string(), Value::String("text".into())),
                    ("text".to_string(), Value::String(format!("{block}\n\n"))),
                ]))];
                head.extend(c.clone());
                Value::Array(head)
            }
            _ => return messages,
        };
        let mut out = messages.clone();
        let mut sys = out[0].as_object().unwrap().clone();
        let head: String = sys_text
            .chars()
            .take(char_pos(&sys_text, m.start()))
            .collect();
        let tail: String = sys_text
            .chars()
            .skip(char_pos(&sys_text, m.end()))
            .collect();
        sys.insert("content".into(), Value::String(format!("{head}{tail}")));
        out[0] = Value::Object(sys);
        let mut um = out[i].as_object().unwrap().clone();
        um.insert("content".into(), nc);
        out[i] = Value::Object(um);
        return out;
    }
    messages
}

fn char_pos(text: &str, byte_idx: usize) -> usize {
    text[..byte_idx].chars().count()
}

/// `_late_system_to_user` (:607): a system message after the first turn becomes a
/// user message in place (the template only takes system at the start).
fn late_system_to_user(messages: Vec<Value>) -> Vec<Value> {
    messages
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            if i > 0 && m.get("role").and_then(Value::as_str) == Some("system") {
                let mut m = m.as_object().unwrap().clone();
                m.insert("role".into(), Value::String("user".into()));
                Value::Object(m)
            } else {
                m
            }
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------ object / tool lists
/// `_object_list` (:620): a request's "messages"/"tools"/"tool_calls" as a list of
/// objects; a double-encoded JSON string is decoded; anything else names the field.
fn object_list(value: Option<&Value>, name: &str) -> Result<Vec<Value>, String> {
    let value = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) => v,
            Err(_) => {
                return Err(format!(
                    "{name} must be a list of objects (a string was sent that is not JSON)"
                ))
            }
        },
        Some(v) => v.clone(),
    };
    match value.as_array() {
        Some(list) if list.iter().all(Value::is_object) => Ok(list.clone()),
        _ => Err(format!("{name} must be a list of objects")),
    }
}

/// `_stable_tool_order` (:662): the same set of tools comes back in the order it was
/// first seen (a request's first sight of a tool set is untouched; later requests
/// with the same names in another order are put back in that first order).
fn stable_tool_order(tools: Vec<Value>, wrapper: Option<&str>) -> Vec<Value> {
    if tools.len() < 2 {
        return tools;
    }
    let names: Vec<String> = tools
        .iter()
        .map(|t| {
            tool_fn(t, wrapper)
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        })
        .collect();
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return tools; // duplicate names: left as sent
    }
    let key: BTreeSet<String> = names.iter().cloned().collect();
    let mut orders = TOOL_ORDERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let order = match orders.iter().position(|(k, _)| *k == key) {
        Some(p) => {
            let (_, order) = orders.remove(p); // move_to_end
            orders.push((key, order.clone()));
            order
        }
        None => {
            orders.push((key, names.clone()));
            while orders.len() > TOOL_ORDERS_MAX {
                orders.remove(0);
            }
            return tools; // the first sight of this set: untouched
        }
    };
    drop(orders);
    let pos: HashMap<&str, usize> = order
        .iter()
        .enumerate()
        .map(|(k, n)| (n.as_str(), k))
        .collect();
    let mut tools = tools;
    tools.sort_by_key(|t| {
        pos.get(
            tool_fn(t, wrapper)
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        )
        .copied()
        .unwrap_or(0)
    });
    tools
}

/// `t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t` (:697).
fn tool_fn<'a>(t: &'a Value, wrapper: Option<&str>) -> &'a Map<String, Value> {
    let obj = t
        .as_object()
        .expect("_object_list checked every tool is an object");
    match wrapper {
        Some(w) if obj.get("type").and_then(Value::as_str) == Some(w) => {
            obj.get(w).and_then(Value::as_object).unwrap_or(obj)
        }
        _ => obj,
    }
}

/// `_tool_list` (:690): a request's "tools" as a list of named tool objects.
fn tool_list(value: Option<&Value>, wrapper: Option<&str>) -> Result<Vec<Value>, String> {
    if !truthy(&value) {
        return Ok(Vec::new());
    }
    let shape = if wrapper.is_some() {
        r#"{"type": "function", "function": {"name": ..., "parameters": {...}}}"#
    } else {
        r#"{"name": ..., "input_schema": {...}}"#
    };
    let tools = match object_list(value, "tools") {
        Ok(t) => t,
        Err(_) => {
            return Err(format!(
                "tools must be a list of tool objects, each {shape}"
            ))
        }
    };
    let key = if wrapper.is_some() {
        "parameters"
    } else {
        "input_schema"
    };
    for (i, t) in tools.iter().enumerate() {
        let fn_map = tool_fn(t, wrapper);
        let name = fn_map.get("name");
        if name
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .is_none()
        {
            return Err(format!("tools[{i}] has no name: each tool must be {shape}"));
        }
        if let Some(schema) = fn_map.get(key) {
            if !schema.is_null() && !schema.is_object() {
                return Err(format!(
                    "tools[{i}] ({}): \"{key}\" must be an object (the JSON schema of its parameters), not {}",
                    name.and_then(Value::as_str).unwrap(),
                    type_name(schema)
                ));
            }
        }
    }
    Ok(stable_tool_order(tools, wrapper))
}

// ------------------------------------------------------------------------------------------------ lenient cut arguments
const LENIENT_MAX: usize = 1 << 20; // frontend.py:1673

/// `_Lenient` (:1676): the JSON reader `cut_arguments` uses for a call whose
/// arguments were cut off by `max_tokens` (a string cut short is kept as-is).
struct Lenient<'a> {
    s: &'a [char],
    i: usize,
    cut_ok: bool,
    cut: bool,
}

impl Lenient<'_> {
    fn peek(&mut self) -> Option<char> {
        while self.i < self.s.len() && matches!(self.s[self.i], ' ' | '\t' | '\r' | '\n') {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }

    fn string(&mut self) -> Result<String, ()> {
        let q = self.s[self.i];
        self.i += 1;
        let mut out = String::new();
        while self.i < self.s.len() {
            let c = self.s[self.i];
            if c == q {
                self.i += 1;
                return Ok(out);
            }
            if c == '\\' {
                self.i += 1;
                let e = self.s.get(self.i).copied();
                if self.cut_ok
                    && (e.is_none()
                        || (e == Some('u')
                            && self.s.len().saturating_sub(self.i + 1) < 4
                            && self.s[self.i + 1..].iter().all(|c| c.is_ascii_hexdigit())))
                {
                    self.i = self.s.len();
                    self.cut = true;
                    return Ok(out);
                }
                if e == Some('u')
                    && self.s[self.i + 1..]
                        .iter()
                        .take(4)
                        .all(|c| c.is_ascii_hexdigit())
                    && self.i + 5 <= self.s.len()
                {
                    let hex: String = self.s[self.i + 1..self.i + 5].iter().collect();
                    out.push(
                        char::from_u32(u32::from_str_radix(&hex, 16).unwrap())
                            .unwrap_or('\u{fffd}'),
                    );
                    self.i += 5;
                    continue;
                }
                let esc = match e {
                    Some('"') => '"',
                    Some('\'') => '\'',
                    Some('\\') => '\\',
                    Some('/') => '/',
                    Some('b') => '\u{8}',
                    Some('f') => '\u{c}',
                    Some('n') => '\n',
                    Some('r') => '\r',
                    Some('t') => '\t',
                    _ => return Err(()),
                };
                out.push(esc);
                self.i += 1;
            } else {
                out.push(c);
                self.i += 1;
            }
        }
        if self.cut_ok {
            self.cut = true;
            return Ok(out);
        }
        Err(()) // "string not closed"
    }

    fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(()); // "too deep"
        }
        let c = self.peek();
        if c == Some('{') {
            return self.obj(depth + 1);
        }
        if c == Some('[') {
            return self.arr(depth + 1);
        }
        if c == Some('"') || c == Some('\'') {
            return Ok(Value::String(self.string()?));
        }
        let start = self.i;
        while self.i < self.s.len()
            && !matches!(
                self.s[self.i],
                ' ' | '\t' | '\r' | '\n' | ',' | ']' | '}' | ':'
            )
        {
            self.i += 1;
        }
        if start == self.i {
            return Err(()); // "no value"
        }
        let token: String = self.s[start..self.i].iter().collect();
        match token.as_str() {
            "true" | "True" => return Ok(Value::Bool(true)),
            "false" | "False" => return Ok(Value::Bool(false)),
            "null" | "None" => return Ok(Value::Null),
            _ => {}
        }
        // json.loads(token): a strict JSON number, or ValueError
        if JSON_NUMBER.is_match(&token) {
            if let Ok(v) = serde_json::from_str::<Value>(&token) {
                return Ok(v);
            }
        }
        Err(())
    }

    fn obj(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out = Map::new();
        loop {
            let c = self.peek();
            if c.is_none() || c == Some('}') {
                self.i += 1;
                return Ok(Value::Object(out));
            }
            if c == Some(',') {
                self.i += 1;
                continue;
            }
            if c != Some('"') && c != Some('\'') {
                return Err(()); // "object member"
            }
            let key = self.string()?;
            if self.peek() == Some(':') {
                self.i += 1;
                out.insert(key, self.value(depth)?);
            } else if !matches!(self.peek(), Some(',') | Some('}') | None) {
                return Err(()); // a bare string where a member belongs
            }
        }
    }

    fn arr(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out: Vec<Value> = Vec::new();
        loop {
            let c = self.peek();
            if c.is_none() || c == Some(']') {
                self.i += 1;
                return Ok(Value::Array(out));
            }
            if c == Some(',') {
                self.i += 1;
                continue;
            }
            out.push(self.value(depth)?);
            if !matches!(self.peek(), Some(',') | Some(']') | None) {
                return Err(()); // "array element"
            }
        }
    }
}

static JSON_NUMBER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?$").expect("JSON_NUMBER")
});

/// `cut_arguments` (:1801): the readable members of a call cut off by `max_tokens`;
/// `None` when the text is not a cut object.
fn cut_arguments(text: &str) -> Option<Value> {
    let t = text.trim();
    if !t.starts_with('{') || t.chars().count() > LENIENT_MAX {
        return None;
    }
    let chars: Vec<char> = t.chars().collect();
    let mut r = Lenient {
        s: &chars,
        i: 1,
        cut_ok: true,
        cut: false,
    };
    let first = r.peek();
    if first.is_some() && first != Some('"') && first != Some('\'') {
        return None;
    }
    let mut out = Map::new();
    loop {
        let c = r.peek();
        if c.is_none() || c == Some('}') {
            break;
        }
        if c == Some(',') {
            r.i += 1;
            continue;
        }
        if c != Some('"') && c != Some('\'') {
            break;
        }
        let key = match r.string() {
            Ok(k) => k,
            Err(_) => break,
        };
        if r.cut || r.peek() != Some(':') {
            break;
        }
        r.i += 1;
        let value = match r.value(0) {
            Ok(v) => v,
            Err(_) => break,
        };
        if r.cut {
            if value.is_string() {
                out.insert(key, value);
            }
            break;
        }
        if r.i >= chars.len() && !value.is_string() {
            break;
        }
        out.insert(key, value);
    }
    Some(Value::Object(out))
}

/// `declared_parameters` (:1843): the parameter names of a request's declared tool
/// `name` (its namespaces included); `None` when the tool was not declared.
pub fn declared_parameters(tools: Option<&Value>, name: Option<&str>) -> Option<HashSet<String>> {
    let list = tools.and_then(Value::as_array)?;
    for t in list {
        let obj = t.as_object()?;
        let inner = obj.get("function");
        let fn_map: &Map<String, Value> = if inner.is_some_and(Value::is_object) {
            inner.unwrap().as_object().unwrap()
        } else {
            obj
        };
        if let Some(nested) = obj.get("tools").filter(|v| v.is_array()) {
            if let Some(found) = declared_parameters(Some(nested), name) {
                return Some(found);
            }
        }
        let fn_name = fn_map.get("name").and_then(Value::as_str);
        if let (Some(name), Some(fn_name)) = (name, fn_name) {
            if !name.is_empty() && (fn_name == name || name.ends_with(&format!(".{fn_name}"))) {
                let schema = match fn_map.get("parameters") {
                    Some(v) if truthy(&Some(v)) => v,
                    _ => fn_map.get("input_schema").unwrap_or(&NULL),
                };
                let props = schema.as_object().and_then(|s| s.get("properties"));
                return Some(
                    props
                        .and_then(|p| p.as_object())
                        .map(|p| p.keys().cloned().collect())
                        .unwrap_or_default(),
                );
            }
        }
    }
    None
}

/// `tool_arguments` (:714): a call's arguments from a client's history -> the mapping
/// the template renders. Malformed or cut-off JSON is kept as text under "arguments"
/// (#510), or salvaged by `cut_arguments` when the tool declares no `arguments` of its own.
pub fn tool_arguments(raw: Option<&Value>, declared: Option<&HashSet<String>>) -> Value {
    match raw {
        None | Some(Value::Null) => return Value::Object(Map::new()),
        Some(Value::String(s)) if s.trim().is_empty() => return Value::Object(Map::new()),
        Some(Value::Object(_)) => return raw.unwrap().clone(),
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(v) if v.is_object() => return v,
            Ok(_) => {
                return Value::Object(Map::from_iter([(
                    "arguments".to_string(),
                    raw.unwrap().clone(),
                )]))
            }
            Err(_) => {
                if declared.is_none() || !declared.unwrap().contains("arguments") {
                    if let Some(cut) = cut_arguments(s) {
                        return cut;
                    }
                }
                Value::Object(Map::from_iter([(
                    "arguments".to_string(),
                    raw.unwrap().clone(),
                )]))
            }
        },
        Some(v) => Value::Object(Map::from_iter([(
            "arguments".to_string(),
            Value::String(py_dumps(v)),
        )])),
    }
}

/// `require_messages` (:731): a chat request with no message at all is a 400.
pub fn require_messages(messages: &[Value]) -> Result<(), String> {
    if messages.is_empty() {
        return Err("messages must be a non-empty list: send at least one message".to_string());
    }
    Ok(())
}

/// `_name_tool_results` (:738): each tool result takes the name of the function whose
/// call it answers (#7051); only Inkling's template reads it.
fn name_tool_results(messages: &mut [Value]) {
    if family().as_deref() != Some("inkling2") {
        return;
    }
    for i in 0..messages.len() {
        let role = messages[i].get("role").and_then(Value::as_str);
        if role != Some("tool") || truthy(&messages[i].as_object().unwrap().get("name")) {
            continue;
        }
        let mut j = i;
        while j > 0 && messages[j - 1].get("role").and_then(Value::as_str) == Some("tool") {
            j -= 1;
        }
        let prev = if j > 0 { &messages[j - 1] } else { &NULL };
        if prev.get("role").and_then(Value::as_str) != Some("assistant")
            || !truthy(
                &prev
                    .get("_call_id")
                    .or_else(|| messages[i].as_object().unwrap().get("_call_id")),
            )
        {
            continue;
        }
        let call_id = messages[i].as_object().unwrap().get("_call_id").cloned();
        let named: Vec<Option<String>> = prev
            .get("tool_calls")
            .filter(|v| truthy(&Some(v)))
            .and_then(Value::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .filter(|c| c.as_object().unwrap().get("_call_id") == call_id.as_ref())
                    .map(|c| {
                        c.as_object()
                            .unwrap()
                            .get("function")
                            .filter(|f| truthy(&Some(f)))
                            .and_then(|f| {
                                f.as_object()
                                    .and_then(|f| f.get("name"))
                                    .and_then(Value::as_str)
                            })
                            .map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if named.len() == 1 && named[0].as_deref().is_some_and(|n| !n.is_empty()) {
            messages[i]
                .as_object_mut()
                .unwrap()
                .insert("name".into(), Value::String(named[0].clone().unwrap()));
        }
    }
}

/// `_order_chat_tool_results` (:757): a run of tool results the client returned in
/// another order is put back in the order of the calls while their ids are still
/// there; the `_call_id` keys are private to this conversion and popped at the end.
fn order_chat_tool_results(messages: &mut Vec<Value>) {
    name_tool_results(messages);
    let mut i = 0;
    while i < messages.len() {
        if messages[i].get("role").and_then(Value::as_str) != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < messages.len() && messages[j].get("role").and_then(Value::as_str) == Some("tool")
        {
            j += 1;
        }
        let prev = if i > 0 { &messages[i - 1] } else { &NULL };
        let calls: Vec<Option<String>> =
            if prev.get("role").and_then(Value::as_str) == Some("assistant") {
                prev.get("tool_calls")
                    .filter(|v| truthy(&Some(v)))
                    .and_then(Value::as_array)
                    .map(|cs| {
                        cs.iter()
                            .map(|c| {
                                c.as_object()
                                    .unwrap()
                                    .get("_call_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        let results: Vec<Option<String>> = messages[i..j]
            .iter()
            .map(|m| {
                m.as_object()
                    .unwrap()
                    .get("_call_id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect();
        if calls.len() == results.len()
            && calls
                .iter()
                .chain(results.iter())
                .all(|cid| cid.as_deref().map(|s| !s.is_empty()).unwrap_or(false))
        {
            let call_ids: Vec<&str> = calls.iter().map(|c| c.as_deref().unwrap()).collect();
            let result_ids: Vec<&str> = results.iter().map(|r| r.as_deref().unwrap()).collect();
            let unique = |ids: &[&str]| ids.iter().collect::<HashSet<_>>().len() == ids.len();
            let same_set: HashSet<&str> = call_ids.iter().copied().collect();
            if unique(&call_ids)
                && unique(&result_ids)
                && result_ids.iter().copied().collect::<HashSet<_>>() == same_set
            {
                let rank: HashMap<&str, usize> = call_ids
                    .iter()
                    .enumerate()
                    .map(|(n, cid)| (*cid, n))
                    .collect();
                messages[i..j].sort_by_key(|m| {
                    rank.get(
                        m.as_object()
                            .unwrap()
                            .get("_call_id")
                            .unwrap()
                            .as_str()
                            .unwrap(),
                    )
                    .copied()
                    .unwrap_or(0)
                });
            }
        }
        i = j;
    }
    for message in messages.iter_mut() {
        message.as_object_mut().unwrap().remove("_call_id");
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls.iter_mut() {
                call.as_object_mut().unwrap().remove("_call_id");
            }
        }
    }
}

/// `custom_tool_names` (:780): the names of a request's custom tools.
pub fn custom_tool_names(req: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        for t in tools {
            if let Some(c) = t
                .as_object()
                .filter(|t| t.get("type").and_then(Value::as_str) == Some("custom"))
                .and_then(|t| t.get("custom"))
                .and_then(Value::as_object)
            {
                if let Some(n) = c.get("name").and_then(Value::as_str) {
                    if !out.iter().any(|x| x == n) {
                        out.push(n.to_string());
                    }
                }
            }
        }
    }
    out
}

/// `_chat_tool` (:785): a Chat Completions tool -> the template's (a custom tool
/// takes free text in an `input` parameter).
pub fn chat_tool(t: &Value) -> Value {
    let obj = match t.as_object() {
        Some(o) => o,
        None => return t.clone(),
    };
    let custom = obj
        .get("custom")
        .filter(|c| c.is_object())
        .and_then(Value::as_object);
    if obj.get("type").and_then(Value::as_str) != Some("custom") || custom.is_none() {
        if obj.get("type").and_then(Value::as_str) == Some("function") {
            return obj.get("function").cloned().unwrap_or_else(|| t.clone());
        }
        return t.clone();
    }
    let c = custom.unwrap();
    let mut description = match get_or(c, "description", &NULL) {
        v if truthy(&Some(v)) => py_str(v),
        _ => String::new(),
    };
    let empty = Value::Object(Map::new());
    let fmt = get_or(c, "format", &empty);
    let fmt_map = Map::new();
    let fmt = fmt.as_object().unwrap_or(&fmt_map);
    let grammar = fmt
        .get("grammar")
        .filter(|g| g.is_object())
        .and_then(Value::as_object)
        .unwrap_or(fmt);
    if fmt.get("type").and_then(Value::as_str) == Some("grammar")
        && truthy(&grammar.get("definition"))
    {
        let syntax = get_or(grammar, "syntax", &NULL);
        let syntax = if syntax.is_null() {
            String::new()
        } else {
            py_str(syntax)
        };
        description += &format!(
            "\n\nThe input must follow this {syntax} grammar:\n{}",
            py_str(grammar.get("definition").unwrap())
        );
    }
    let mut params = Map::new();
    params.insert("type".into(), Value::String("object".into()));
    params.insert(
        "required".into(),
        Value::Array(vec![Value::String("input".into())]),
    );
    params.insert(
        "properties".into(),
        Value::Object(Map::from_iter([(
            "input".to_string(),
            Value::Object(Map::from_iter([
                ("type".to_string(), Value::String("string".into())),
                (
                    "description".to_string(),
                    Value::String("the raw input".into()),
                ),
            ])),
        )])),
    );
    let mut out = Map::new();
    out.insert("name".into(), c.get("name").cloned().unwrap_or(Value::Null));
    out.insert("description".into(), Value::String(description));
    out.insert("parameters".into(), Value::Object(params));
    Value::Object(out)
}

// ------------------------------------------------------------------------------------------------ effort
/// `normalize_effort` (inkling_dialect.py:416), only for `effort_kwargs`' inkling2 branch.
fn normalize_effort(value: Option<&Value>) -> Result<Value, String> {
    let env = envvar("INKLING_EFFORT").unwrap_or_default();
    let env = env.trim().to_ascii_lowercase();
    let default = if env.is_empty() {
        "low".to_string()
    } else {
        env.clone()
    };
    let level = |v: &str| ["none", "minimal", "low", "medium", "high", "xhigh", "max"].contains(&v);
    let default = if level(&default) {
        default
    } else {
        "low".to_string()
    };
    let value = match value {
        None | Some(Value::Null) => {
            return Ok(Value::String(if level(&env) { env } else { default }))
        }
        Some(v) => v,
    };
    if let Some(s) = value.as_str() {
        if s.trim().is_empty() {
            return Ok(Value::String(if level(&env) { env } else { default }));
        }
    }
    match value {
        Value::Bool(false) => return Ok(Value::String("none".into())),
        Value::Bool(true) => return normalize_effort(None),
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(0.0);
            if f <= 0.0 {
                return Ok(Value::String("none".into()));
            }
            if f > 0.99 {
                return Ok(Value::String("max".into()));
            }
            return Ok(Value::from(f));
        }
        _ => {}
    }
    let key = py_str(value).trim().to_ascii_lowercase();
    let mapped = match key.as_str() {
        "none" | "off" | "no_think" | "disabled" | "false" | "0" | "0.0" => Some("none"),
        "minimal" | "min" => Some("minimal"),
        "low" => Some("low"),
        "medium" | "med" => Some("medium"),
        "high" => Some("high"),
        "auto" | "default" => Some("high"),
        "xhigh" => Some("xhigh"),
        "max" | "maximum" => Some("max"),
        _ => None,
    };
    if let Some(m) = mapped {
        return Ok(Value::String(m.into()));
    }
    if let Ok(f) = key.parse::<f64>() {
        return normalize_effort(Some(&Value::from(f)));
    }
    Err(format!(
        "unknown reasoning effort {}: use none, minimal, low, medium, high or max (or 0 to 0.99)",
        py_repr(value)
    ))
}

/// `effort_kwargs` (:283): a reasoning effort as given by a client -> the template's
/// kwargs. Unknown values are a 400, not a crash.
pub fn effort_kwargs(value: Option<&Value>) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    let value = match value {
        None | Some(Value::Null) => return Ok(out),
        Some(v) => v,
    };
    if value.as_str().is_some_and(|s| s.is_empty()) {
        return Ok(out);
    }
    if value == &Value::Bool(false) {
        out.insert("enable_thinking".into(), Value::Bool(false));
        return Ok(out);
    }
    if family().as_deref() == Some("inkling2") {
        let level = normalize_effort(Some(value))?;
        if level.as_str() == Some("none") {
            out.insert("enable_thinking".into(), Value::Bool(false));
        } else {
            out.insert("reasoning_effort".into(), level);
        }
        return Ok(out);
    }
    let key = py_str(value).trim().to_ascii_lowercase();
    let level = match EFFORT.get(key.as_str()) {
        Some(l) => *l,
        None => {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium or high",
                py_repr(value)
            ))
        }
    };
    match level {
        None => out.insert("enable_thinking".into(), Value::Bool(false)),
        Some(l) => out.insert("reasoning_effort".into(), Value::String(l.into())),
    };
    Ok(out)
}

/// `budget_effort` (:303): Anthropic's thinking budget -> a level.
pub fn budget_effort(tokens: &Value) -> Map<String, Value> {
    let n: Option<i64> = match tokens {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => n.as_f64().map(|f| f as i64), // int(100.7) == 100
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    };
    let mut out = Map::new();
    if let Some(n) = n {
        out.insert(
            "reasoning_effort".into(),
            Value::String(
                if n < 2048 {
                    "low"
                } else if n < 8192 {
                    "medium"
                } else {
                    "xhigh"
                }
                .into(),
            ),
        );
    }
    out
}

// ------------------------------------------------------------------------------------------------ billing / signature
pub const BILLING_HEADER: &str = "x-anthropic-billing-header:"; // :886

/// `pin_billing_stamp` (:888): Claude Code's per-request `cch=`/`cc_version=` stamps
/// pinned to f's, so the prompt's start (and the conversation cache) survives.
pub fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system.to_string();
    }
    let mut s: Vec<char> = system.chars().collect();
    let header_len = BILLING_HEADER.chars().count();
    let cch = find_sub(&s, "cch=", header_len);
    if let Some(cch) = cch.filter(|c| *c <= 160) {
        let v = cch + 4;
        if let Some(end) = find_sub(&s, ";", v).filter(|e| *e > v && e - v <= 16) {
            for k in v..end {
                s[k] = 'f';
            }
        }
    }
    let cv = find_sub(&s, "cc_version=", 0);
    if let Some(cv) = cv.filter(|c| *c <= 160) {
        let v = cv + 11;
        if let Some(end) = find_sub(&s, ";", cv).filter(|e| v < *e && e - v <= 64) {
            let seg: String = s[v..end].iter().collect();
            let parts: Vec<&str> = seg.split('.').collect();
            if parts.len() > 3 {
                let tail = v + parts[..3].join(".").chars().count() + 1;
                for k in tail..end {
                    s[k] = 'f';
                }
            }
        }
    }
    s.into_iter().collect()
}

fn find_sub(hay: &[char], needle: &str, from: usize) -> Option<usize> {
    find_char_sub(hay, needle, from)
}

pub const THINKING_PREFIX: &str = "strata.r1:"; // :912

/// `thinking_signature` (:914): the thinking's text as base64 of `{"text": ...}`.
pub fn thinking_signature(text: &str) -> String {
    let body = Value::Object(Map::from_iter([(
        "text".to_string(),
        Value::String(text.to_string()),
    )]));
    format!(
        "{THINKING_PREFIX}{}",
        b64_encode(py_dumps(&body).as_bytes())
    )
}

/// `_signed_thinking` (:920): the text a signature of this server's carries;
/// `None` for another server's (or none).
pub fn signed_thinking(signature: Option<&Value>, where_: &str) -> Result<Option<String>, String> {
    let sig = match signature {
        Some(Value::String(s)) if s.starts_with(THINKING_PREFIX) => s,
        _ => return Ok(None),
    };
    let damaged = || Err(format!("{where_}: the thinking's signature is damaged"));
    let json = match b64_decode_validate(&sig[THINKING_PREFIX.len()..]) {
        Some(bytes) => bytes,
        None => return damaged(),
    };
    let text = match String::from_utf8(json).map_err(|_| ()).and_then(|s| {
        serde_json::from_str::<Value>(&s)
            .map_err(|_| ())
            .and_then(|v| {
                v.get("text")
                    .map(|t| Ok(py_str(t)))
                    .unwrap_or_else(|| Err(()))
            })
    }) {
        Ok(t) => t,
        Err(_) => return damaged(),
    };
    Ok(Some(text))
}

/// `base64.b64encode`: standard alphabet, `=` padding.
fn b64_encode(data: &[u8]) -> String {
    const CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(CHARS[(n >> 18 & 63) as usize] as char);
        out.push(CHARS[(n >> 12 & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            CHARS[(n >> 6 & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            CHARS[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// `base64.b64decode(s, validate=True)`: strict alphabet, padded length.
fn b64_decode_validate(s: &str) -> Option<Vec<u8>> {
    let bytes = s.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let val = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let pad = bytes.iter().rev().take_while(|b| **b == b'=').count();
    if pad > 2 || bytes[..bytes.len() - pad].iter().any(|b| val(*b).is_none()) {
        return None;
    }
    let mut out: Vec<u8> = Vec::new();
    let mut acc: u32 = 0;
    let mut bits = 0;
    for &b in &bytes[..bytes.len() - pad] {
        acc = (acc << 6) | val(b).unwrap();
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

// ------------------------------------------------------------------------------------------------ openai_to_messages
/// `openai_to_messages` (:801): OpenAI Chat Completions -> (template messages,
/// template tools, template kwargs). The `Err` text is the Python `ValueError`/
/// `TypeError` message verbatim; textkit answers it as a 400 (`bad_request`).
pub fn openai_to_messages(
    req: &Value,
) -> Result<(Vec<Value>, Option<Vec<Value>>, Option<Map<String, Value>>), String> {
    let mut messages: Vec<Value> = Vec::new();
    for (i, m) in object_list(req.get("messages"), "messages")?
        .into_iter()
        .enumerate()
    {
        let m = m.as_object().unwrap();
        let mut role = m.get("role").cloned().unwrap_or(Value::Null);
        if role.as_str() == Some("developer") {
            role = Value::String("system".into());
        }
        if role.as_str() == Some("function") {
            role = Value::String("tool".into());
        }
        let raw_content = m.get("content");
        if let Some(Value::Array(parts)) = raw_content {
            for (j, part) in parts.iter().enumerate() {
                if part.get("type").and_then(Value::as_str) == Some("input_audio") {
                    return Err(format!(
                        "messages[{i}].content[{j}]: input_audio is not supported: this model does not read audio"
                    ));
                }
                if part.get("type").and_then(Value::as_str) == Some("file") {
                    file_item(part, &format!("messages[{i}].content[{j}]"))?; // a file_id or no data is a 400 here
                }
            }
        }
        // an image (or a file) is read in a user, tool or assistant message; the system prompt takes text only
        let images = matches!(
            role.as_str(),
            Some("user") | Some("tool") | Some("assistant")
        );
        let all_kinds = [TEXT_PARTS, IMAGE_PARTS, FILE_PARTS].concat();
        let content = check_parts(
            raw_content,
            &format!("messages[{i}].content"),
            if images { &all_kinds } else { TEXT_PARTS },
        );
        let mut content = content;
        if role.as_str() == Some("assistant")
            && matches!(content, Some(Value::Null) | Some(Value::String(_)) if
                content.as_ref().map(|c| c.is_null() || (c.is_string() && c.as_str().unwrap().is_empty())).unwrap_or(false))
            && m.get("refusal").is_some_and(Value::is_string)
        {
            content = m.get("refusal").cloned(); // a refusal the client sends back is what the model said
        }
        let mut out = Map::new();
        out.insert("role".into(), role.clone());
        out.insert(
            "content".into(),
            if images {
                parts_of(content.as_ref())?
            } else {
                Value::String(text_of(content.as_ref())?)
            },
        );
        if let Some(name) = m.get("name").and_then(Value::as_str) {
            if matches!(role.as_str(), Some("user") | Some("system")) && !name.is_empty() {
                // the speaker's name, which the template has no place for: written before what they said
                let said = &out["content"];
                let replaced = if let Some(s) = said.as_str() {
                    Value::String(format!("{name}: {s}"))
                } else if let Some(list) = said.as_array() {
                    let mut head = vec![Value::Object(Map::from_iter([
                        ("type".to_string(), Value::String("text".into())),
                        ("text".to_string(), Value::String(format!("{name}: "))),
                    ]))];
                    head.extend(list.clone());
                    Value::Array(head)
                } else {
                    let list: Vec<Value> = if truthy(&Some(said)) {
                        said.as_array().unwrap().clone()
                    } else {
                        Vec::new()
                    };
                    let mut head = vec![Value::Object(Map::from_iter([
                        ("type".to_string(), Value::String("text".into())),
                        ("text".to_string(), Value::String(format!("{name}: "))),
                    ]))];
                    head.extend(list);
                    Value::Array(head)
                };
                out.insert("content".into(), replaced);
            }
        }
        if role.as_str() == Some("tool") {
            out.insert(
                "_call_id".into(),
                m.get("tool_call_id").cloned().unwrap_or(Value::Null),
            );
        }
        if truthy(&m.get("reasoning_content")) {
            out.insert(
                "reasoning_content".into(),
                m.get("reasoning_content").unwrap().clone(),
            );
        }
        let raw = m.get("tool_calls");
        let raw = if !truthy(&raw) && m.get("function_call").is_some_and(Value::is_object) {
            Some(Value::Array(vec![Value::Object(Map::from_iter([(
                "function".to_string(),
                m.get("function_call").unwrap().clone(),
            )]))]))
        } else {
            raw.cloned()
        };
        if truthy(&raw.as_ref()) {
            let mut calls: Vec<Value> = Vec::new();
            for c in object_list(raw.as_ref(), "tool_calls")? {
                let c = c.as_object().unwrap();
                if c.get("type").and_then(Value::as_str) == Some("custom")
                    && c.get("custom").is_some_and(Value::is_object)
                {
                    let custom = c.get("custom").unwrap().as_object().unwrap();
                    let input = match custom.get("input") {
                        Some(v) if truthy(&Some(v)) => py_str(v),
                        _ => String::new(),
                    };
                    let mut fn_map = Map::new();
                    fn_map.insert(
                        "name".into(),
                        custom.get("name").cloned().unwrap_or(Value::Null),
                    );
                    fn_map.insert(
                        "arguments".into(),
                        Value::Object(Map::from_iter([(
                            "input".to_string(),
                            Value::String(input),
                        )])),
                    );
                    let mut call = Map::new();
                    call.insert("function".into(), Value::Object(fn_map));
                    call.insert(
                        "_call_id".into(),
                        c.get("id").cloned().unwrap_or(Value::Null),
                    );
                    calls.push(Value::Object(call));
                    continue;
                }
                // `fn = c.get("function", c)`: the key's value, or the call itself when absent
                let fn_val: &Value = match c.get("function") {
                    Some(v) => v,
                    None => &Value::Object(c.clone()),
                };
                let fn_map = match fn_val.as_object() {
                    Some(o) => o,
                    None => return Err(
                        "tool_calls must be a list of objects (each with a \"function\" object)"
                            .to_string(),
                    ),
                };
                let name = fn_map.get("name").and_then(Value::as_str);
                let declared = declared_parameters(req.get("tools"), name);
                let mut call_fn = Map::new();
                call_fn.insert(
                    "name".into(),
                    fn_map.get("name").cloned().unwrap_or(Value::Null),
                );
                call_fn.insert(
                    "arguments".into(),
                    tool_arguments(fn_map.get("arguments"), declared.as_ref()),
                );
                let mut call = Map::new();
                call.insert("function".into(), Value::Object(call_fn));
                call.insert(
                    "_call_id".into(),
                    c.get("id").cloned().unwrap_or(Value::Null),
                );
                calls.push(Value::Object(call));
            }
            out.insert("tool_calls".into(), Value::Array(calls));
        }
        messages.push(Value::Object(out));
    }
    order_chat_tool_results(&mut messages);
    let given = req.get("tools");
    let plain: Option<Value> = match given {
        Some(Value::Array(list)) => Some(Value::Array(
            list.iter()
                .filter(|t| {
                    !(t.is_object() && t.get("type").and_then(Value::as_str) == Some("custom"))
                })
                .cloned()
                .collect(),
        )),
        other => other.cloned(),
    };
    let mut listed: Vec<Value> = tool_list(plain.as_ref(), Some("function"))?
        .iter()
        .map(chat_tool)
        .collect();
    if let Some(Value::Array(given)) = given {
        // the custom tools, after the function tools
        for t in given {
            if let Some(c) = t
                .as_object()
                .filter(|t| t.get("type").and_then(Value::as_str) == Some("custom"))
                .and_then(|t| t.get("custom"))
                .and_then(Value::as_object)
            {
                if c.get("name").map(Value::is_string).unwrap_or(false) {
                    listed.push(chat_tool(t));
                }
            }
        }
    }
    let tools = if listed.is_empty() {
        None
    } else {
        Some(listed)
    };
    let mut kwargs = Map::new();
    // OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    let reasoning = req
        .get("reasoning")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or(Value::Object(Map::new()));
    let given_effort = req.get("reasoning_effort");
    // `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    let effort = if given_effort.is_some()
        && given_effort != Some(&Value::Null)
        && given_effort.and_then(Value::as_str) != Some("")
    {
        given_effort
    } else {
        reasoning.get("effort")
    };
    kwargs.extend(effort_kwargs(effort)?);
    // the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, ...}}
    let ctk = req
        .get("chat_template_kwargs")
        .filter(|v| v.is_object())
        .cloned()
        .unwrap_or(Value::Object(Map::new()));
    for (k, v) in ctk.as_object().unwrap() {
        if k == "enable_thinking" && !truthy(&Some(v)) {
            kwargs = Map::new();
            kwargs.insert("enable_thinking".into(), Value::Bool(false));
        } else if k == "reasoning" && v.is_boolean() {
            kwargs = Map::new();
            kwargs.insert("enable_thinking".into(), v.clone());
        } else if k == "reasoning_effort" && !kwargs.contains_key("enable_thinking") {
            kwargs.extend(effort_kwargs(Some(v))?);
        }
    }
    // the earlier turns' thinking, where the template takes the switch (TEMPLATE_DEFAULTS keeps it otherwise)
    if let Some(keep) = ctk.get("preserve_thinking") {
        if keep.is_boolean() {
            kwargs.insert("preserve_thinking".into(), keep.clone());
        }
    }
    Ok((
        env_to_user(late_system_to_user(messages)),
        tools,
        Some(kwargs),
    ))
}
