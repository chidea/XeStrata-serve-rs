// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! serve-rs/template.rs - the chat template, ported from `serve/frontend.py`'s
//! `ChatTemplate` (:68-199), `TEMPLATE_DEFAULTS` (:44), `keep_thinking_switch`
//! (:54) and `TemplateRequestError` (:63) onto `minijinja`, following
//! RustingStrata's `src/chat.rs` environment pattern (`Environment` +
//! `tojson`/`raise_exception`/`strftime_now` + `no_generation`).
//!
//! Parity is byte-exact against the golden vectors in
//! `tests/golden/{render,template_info}.jsonl`, captured from the real Python
//! against the rad pack's embedded template.

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value as MjValue};
use regex::Regex;
use serde_json::{Map, Number, Value as Json};
use std::path::Path;
use std::sync::Arc;
use std::sync::LazyLock;

// serve/frontend.py:1208/2064/2065 and the call-format tags (:1195-1206).
const THINK_END: &str = "</think>";
const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
/// `const` byte-array to `&str` (see parser.rs: the invoke closer is assembled from byte
/// values so no call-argument writer can rewrite a contiguous literal in the source).
const fn const_bytes(b: &[u8]) -> &str {
    // Safe: all bytes are ASCII.
    unsafe { std::str::from_utf8_unchecked(b) }
}
const PARAM_START: &str = "<parameter=";
const PARAM_END: &str = "</parameter>";
const FUNC_START: &str = "<function=";
const FUNC_END: &str = const_bytes(&[
    0x3c, 0x2f, 0x66, 0x75, 0x6e, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x3e,
]);
const CLOSE_LOOKAHEAD_CHARS: usize = 1500; // frontend.py:1240
const HARMONY_TURN: &str = "<|start|>assistant"; // frontend.py:2064
const HARMONY_NO_THINKING: &str = "<|channel|>analysis<|message|><|end|>"; // :2065
const GLM_KEY: &str = "<arg_key>";

/// `TEMPLATE_DEFAULTS = {"preserve_thinking": True}` (frontend.py:44).
pub const TEMPLATE_DEFAULTS: (&str, bool) = ("preserve_thinking", true);

/// `TemplateRequestError(jinja2.exceptions.TemplateError, ValueError)` (:63):
/// the template refused the request's messages; textkit answers 400.
#[derive(Debug, Clone)]
pub struct TemplateRequestError {
    pub message: String,
}

impl std::fmt::Display for TemplateRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TemplateRequestError {}

// ------------------------------------------------------------------------------------------------ regexes
// keep_thinking_switch's switch site (_DROPS_THINKING, frontend.py:50-51) and
// HF's {% generation %} markers (:85, removed like Python's re.sub).
static DROPS_THINKING: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(\{%-?\s*if\s+)(loop\.index0\s*>\s*ns\.last_query_index)(\s*-?%\}[^\n]*\n[^\n]*<think>[^\n]*reasoning_content)")
        .expect("DROPS_THINKING")
});
static GENERATION_TAG: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\{%-?\s*(?:end)?generation\s*-?%\}").expect("GENERATION_TAG"));
// `wrapped_tools` (:93): the template unwraps OpenAI's {"function": ...} itself.
static WRAPPED_TOOLS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"tool\.function\b|tool\[['"]function['"]\]"#).expect("WRAPPED_TOOLS")
});
// #4078's quoted-open gate (_QUOTED_OPEN, frontend.py:1238) and _close_verdict's
// leading `</function></tool_call>` scan (:1250).
static QUOTED_OPEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)").expect("QUOTED_OPEN")
});
static CLOSE_MATCH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:</function>)?\s*<\|im_end\|>").expect("CLOSE_MATCH"));
// _detect_caps' probe bodies (:225-230) and glm_call_body's arguments (:1434).
static QWEN_BODIES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>")
        .expect("QWEN_BODIES")
});
static GLM_BODIES: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<tool_call>(strata_caps_call_\d+.*?)</tool_call>").expect("GLM_BODIES")
});
static GLM_ARGS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>").expect("GLM_ARGS")
});

// ------------------------------------------------------------------------------------------------ ordered JSON
// RustingStrata chat.rs:12: a JSON value that keeps object key order, so
// `tojson` prints tools and arguments in the client's order.

/// A JSON value that keeps object key order.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonOrder {
    Null,
    Bool(bool),
    Num(Number),
    Str(String),
    Arr(Vec<JsonOrder>),
    Obj(Vec<(String, JsonOrder)>),
}

static NULL: JsonOrder = JsonOrder::Null;

impl JsonOrder {
    /// Field `k` of an object; null when missing or not an object.
    pub fn get(&self, k: &str) -> &JsonOrder {
        match self {
            JsonOrder::Obj(o) => o.iter().find(|(x, _)| x == k).map_or(&NULL, |x| &x.1),
            _ => &NULL,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let JsonOrder::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    /// Jinja's `tojson` as the template prints it: `", "` and `": "` separators,
    /// non-ASCII kept, floats as C `%g`.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        self.write_json(&mut s, num);
        s
    }
    fn write_json(&self, s: &mut String, number: fn(&Number) -> String) {
        let key = |k: &str| serde_json::to_string(k).unwrap();
        match self {
            JsonOrder::Null => s.push_str("null"),
            JsonOrder::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            JsonOrder::Num(n) => s.push_str(&number(n)),
            JsonOrder::Str(x) => s.push_str(&key(x)),
            JsonOrder::Arr(a) => {
                s.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    x.write_json(s, number);
                }
                s.push(']');
            }
            JsonOrder::Obj(o) => {
                s.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    if i > 0 {
                        s.push_str(", ");
                    }
                    s.push_str(&key(k));
                    s.push_str(": ");
                    x.write_json(s, number);
                }
                s.push('}');
            }
        }
    }
}

/// `serde_json::Value` (already key-ordered with `preserve_order`) -> `JsonOrder`.
fn ordered(v: &Json) -> JsonOrder {
    match v {
        Json::Null => JsonOrder::Null,
        Json::Bool(b) => JsonOrder::Bool(*b),
        Json::Number(n) => JsonOrder::Num(n.clone()),
        Json::String(s) => JsonOrder::Str(s.clone()),
        Json::Array(a) => JsonOrder::Arr(a.iter().map(ordered).collect()),
        Json::Object(o) => JsonOrder::Obj(o.iter().map(|(k, x)| (k.clone(), ordered(x))).collect()),
    }
}

/// A number as Python prints it: an integer exactly, a float as C's `%g`.
pub fn num(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    let f = n.as_f64().unwrap_or(0.0);
    if f.is_infinite() || f.is_nan() {
        return "null".to_string(); // json.dumps prints null for them
    }
    if f.fract() == 0.0 && (f.abs() < 1e15 || f == 0.0) {
        return format!("{f:.0}");
    }
    // C's %g: six significant digits, fixed in [-4, 5), exponent form outside.
    let e = format!("{f:.5e}");
    let (m, x) = e.split_once('e').unwrap();
    let x: i32 = x.parse().unwrap();
    let strip = |s: &str| -> String {
        let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
        if s.is_empty() {
            "0".to_string()
        } else {
            s
        }
    };
    if (-4..6).contains(&x) {
        strip(&format!("{f:.*}", (5 - x) as usize))
    } else {
        format!(
            "{}e{}{:02}",
            strip(m),
            if x < 0 { '-' } else { '+' },
            x.abs()
        )
    }
}

/// An object minijinja iterates in the client's key order (a `BTreeMap`
/// `Value::from` would sort them).
#[derive(Debug)]
struct OrderedObj {
    entries: Vec<(String, MjValue)>,
}

impl minijinja::value::Object for OrderedObj {
    fn get_value(self: &Arc<Self>, key: &MjValue) -> Option<MjValue> {
        key.as_str().and_then(|k| {
            self.entries
                .iter()
                .find(|(x, _)| x == k)
                .map(|(_, v)| v.clone())
        })
    }
    fn enumerate(self: &Arc<Self>) -> minijinja::value::Enumerator {
        let keys: Vec<String> = self.entries.iter().map(|(k, _)| k.clone()).collect();
        minijinja::value::Enumerator::Iter(Box::new(keys.into_iter().map(MjValue::from)))
    }
}

/// A `JsonOrder` as minijinja sees it (an object keeps its key order).
fn jinja_value(j: &JsonOrder) -> MjValue {
    match j {
        JsonOrder::Null => MjValue::from(()),
        JsonOrder::Bool(b) => MjValue::from(*b),
        JsonOrder::Num(n) => {
            if let Some(i) = n.as_i64() {
                MjValue::from(i)
            } else if let Some(u) = n.as_u64() {
                MjValue::from(u)
            } else {
                MjValue::from(n.as_f64().unwrap_or(0.0))
            }
        }
        JsonOrder::Str(s) => MjValue::from(s.clone()),
        JsonOrder::Arr(a) => MjValue::from(a.iter().map(jinja_value).collect::<Vec<_>>()),
        JsonOrder::Obj(o) => MjValue::from_object(OrderedObj {
            entries: o.iter().map(|(k, x)| (k.clone(), jinja_value(x))).collect(),
        }),
    }
}

/// A minijinja value as `JsonOrder` (for the `tojson` filter).
fn to_json(v: &MjValue) -> JsonOrder {
    match v.kind() {
        ValueKind::Undefined | ValueKind::None => JsonOrder::Null,
        ValueKind::Bool => JsonOrder::Bool(v.is_true()),
        ValueKind::Number => match v.as_i64() {
            Some(i) => JsonOrder::Num(i.into()),
            // minijinja 2.24 has no `as_f64`; its `Display` round-trips a float.
            None => JsonOrder::Num(
                Number::from_f64(v.to_string().parse().unwrap_or(0.0)).unwrap_or_else(|| 0.into()),
            ),
        },
        ValueKind::String => JsonOrder::Str(v.as_str().unwrap_or_default().to_string()),
        ValueKind::Map => {
            let mut o = Vec::new();
            if let Ok(it) = v.try_iter() {
                for k in it {
                    let key = k.as_str().unwrap_or_default().to_string();
                    o.push((
                        key.clone(),
                        to_json(&v.get_item(&k).unwrap_or(MjValue::UNDEFINED)),
                    ));
                }
            }
            JsonOrder::Obj(o)
        }
        ValueKind::Seq | ValueKind::Iterable => match v.try_iter() {
            Ok(it) => JsonOrder::Arr(it.map(|x| to_json(&x)).collect()),
            Err(_) => JsonOrder::Arr(Vec::new()),
        },
        _ => JsonOrder::Str(v.to_string()),
    }
}

/// `str()` of a scalar the way Python prints it (None -> "None", True/False).
fn py_str(j: &JsonOrder) -> String {
    match j {
        JsonOrder::Null => "None".to_string(),
        JsonOrder::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        JsonOrder::Num(n) => num(n),
        JsonOrder::Str(s) => s.clone(),
        other => serde_json::to_string(&other_to_serde(other)).unwrap_or_default(),
    }
}

fn other_to_serde(j: &JsonOrder) -> Json {
    match j {
        JsonOrder::Null => Json::Null,
        JsonOrder::Bool(b) => Json::Bool(*b),
        JsonOrder::Num(n) => Json::Number(n.clone()),
        JsonOrder::Str(s) => Json::String(s.clone()),
        JsonOrder::Arr(a) => Json::Array(a.iter().map(other_to_serde).collect()),
        JsonOrder::Obj(o) => {
            let mut m = Map::new();
            for (k, x) in o {
                m.insert(k.clone(), other_to_serde(x));
            }
            Json::Object(m)
        }
    }
}

/// `minijinja.Value` as Python prints it in `{{ }}` (None prints as nothing).
fn py(v: &MjValue) -> Option<&'static str> {
    match v.kind() {
        ValueKind::Bool => Some(if v.is_true() { "True" } else { "False" }),
        ValueKind::None | ValueKind::Undefined => Some("None"),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ messages
// `_text_of` (:256) and `_has_image` (:320): the content-part readers.
fn text_of(content: Option<&Json>) -> String {
    match content {
        None | Some(Json::Null) => String::new(),
        Some(Json::String(s)) => s.clone(),
        Some(Json::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.as_object().map(|o| (o.get("type"), o.get("text"))))
            .filter(|(t, _)| match t {
                Some(Json::String(x)) => x == "text" || x == "input_text",
                Some(Json::Null) | None => true, // ("text", "input_text", None)
                _ => false,
            })
            .map(|(_, text)| text.and_then(Json::as_str).unwrap_or_default().to_string())
            .collect(),
        Some(_) => String::new(),
    }
}

const IMAGE_PARTS: [&str; 3] = ["image_url", "input_image", "image"]; // :265
const FILE_PARTS: [&str; 2] = ["file", "input_file"]; // :317

fn has_image(content: Option<&Json>) -> bool {
    matches!(content, Some(Json::Array(parts)) if parts.iter().any(|p| {
        p.as_object().is_some_and(|o| {
            matches!(o.get("type"), Some(Json::String(t)) if IMAGE_PARTS.contains(&t.as_str()) || FILE_PARTS.contains(&t.as_str()))
        })
    }))
}

// ------------------------------------------------------------------------------------------------ source rewrite
/// `keep_thinking_switch(source)` (:54): the thinking switch in a template's
/// dropping branch, so `TEMPLATE_DEFAULTS` reaches it; only that branch, only
/// when the template has no `preserve_thinking` of its own.
pub fn keep_thinking_switch(source: &str) -> String {
    if source.contains("preserve_thinking") {
        return source.to_string();
    }
    DROPS_THINKING
        .replacen(
            source,
            1,
            "$1(preserve_thinking is defined and preserve_thinking is true) or ($2)$3",
        )
        .into_owned()
}

/// HF's `{% generation %}` / `{% endgeneration %}` markers removed as Python's
/// `re.sub` does (:85): they only mark the assistant's tokens for training and
/// rendering needs nothing of them. (RustingStrata rewrites them to
/// `{% if true %}`; the regex follows frontend.py byte for byte.)
fn no_generation(source: &str) -> String {
    GENERATION_TAG.replace_all(source, "").into_owned()
}

// ------------------------------------------------------------------------------------------------ call bodies
// The capability probe parses its own calls with the same body parser as
// OutputParser (frontend.py:224). The schema paths (`_properties`,
// `_nonstring_type`, `_leaked_boundary`, `lenient_json`) belong to
// `parser.rs` (plan phase 1.4); the probe calls `parse_tool_call(body)` with
// no schema, where they all answer empty/false/-1.
#[derive(Debug, PartialEq)]
struct ToolCall {
    name: String,
    arguments: Map<String, Json>,
}

fn count_of(text: &str, needle: &str, before: usize) -> usize {
    let mut n = 0;
    let mut at = 0;
    while let Some(k) = text[at..before].find(needle) {
        n += 1;
        at += k + needle.len();
    }
    n
}

/// `_nested_close(text, at)` (:1334).
fn nested_close(text: &str, at: usize) -> bool {
    let mut opens = 0usize;
    let mut last = 0usize;
    let mut k = 0;
    while let Some(p) = text[k..at].find(PARAM_START) {
        opens += 1;
        last = k + p;
        k = last + PARAM_START.len();
    }
    if opens <= count_of(text, PARAM_END, at) {
        return false;
    }
    !text[last..at].contains('\n')
}

/// `_close_len(text, at)` (:1343).
fn close_len(text: &str, at: i64) -> usize {
    let a = at as usize;
    if a >= PARAM_END.len()
        && text[a - PARAM_END.len()..].starts_with(PARAM_END)
        && nested_close(text, a - PARAM_END.len())
    {
        return 0;
    }
    PARAM_END.len()
}
fn starts_any(s: &str, tags: &[&str]) -> bool {
    tags.iter().any(|t| s.starts_with(t))
}

/// `_close_verdict(after, is_final)` (:1235): "end" / "continue" / "hold".
fn close_verdict(after: &str, is_final: bool) -> &'static str {
    let m = CLOSE_MATCH.find(after).filter(|m| m.start() == 0);
    if m.is_none() {
        let tail = if after.starts_with(FUNC_END) {
            after[FUNC_END.len()..].trim_start()
        } else {
            after
        };
        if !is_final && CALL_END.starts_with(tail) {
            return "hold"; // #5040: `</tool_call>` is still arriving
        }
        if !after.starts_with(FUNC_END) || starts_any(tail, &[CALL_START, FUNC_START]) {
            return "end";
        }
        if !is_final && (CALL_START.starts_with(tail) || FUNC_START.starts_with(tail)) {
            return "hold";
        }
        if tail.contains(PARAM_END) || tail.contains(FUNC_END) || tail.contains(CALL_END) {
            return "continue";
        }
        if is_final || tail.chars().count() > CLOSE_LOOKAHEAD_CHARS {
            return "end";
        }
        return "hold";
    }
    let rest = after[m.unwrap().end()..].trim_start();
    if rest.is_empty() {
        return if is_final { "end" } else { "hold" };
    }
    if rest.starts_with(CALL_START) {
        return "end";
    }
    if !is_final && CALL_START.starts_with(rest) {
        return "hold";
    }
    if rest.contains(CALL_START) {
        return "end";
    }
    if rest.contains(PARAM_END) || rest.contains(CALL_END) || rest.contains(FUNC_END) {
        return "continue";
    }
    if is_final || rest.chars().count() > CLOSE_LOOKAHEAD_CHARS {
        return "end";
    }
    "hold"
}

/// `param_end(text, final=True, name=..)` (:1285) as `parse_tool_call` calls it
/// (`hold=True`, `split_repeats=False`): -2 hold, -1 not ended, else the index.
fn param_end(text: &str, is_final: bool, name: Option<&str>) -> i64 {
    let mut at = match text.find(PARAM_END) {
        Some(a) => a as i64,
        None => return -1,
    };
    while at >= 0 {
        let a = at as usize;
        // #4078: a close inside a call the value itself quotes (more
        // _QUOTED_OPEN opens than `</function>`s before it) is part of the value.
        if QUOTED_OPEN.find_iter(&text[..a]).count() <= count_of(text, FUNC_END, a) {
            // 859f0da47 (#5756): a same-line `<parameter=X>...</parameter>` inside
            // a value ends the value when the value's own close was left out.
            if nested_close(text, a) {
                let skip_to = a + PARAM_END.len();
                let nafter = text[skip_to..].trim_start();
                if nafter.starts_with(FUNC_END) || nafter.starts_with(CALL_END) {
                    match close_verdict(nafter, is_final) {
                        "end" => return skip_to as i64,
                        "hold" => return -2,
                        _ => {}
                    }
                } else if nafter.starts_with(PARAM_START) {
                    match nafter.find('>') {
                        None => return if is_final { skip_to as i64 } else { -2 },
                        Some(_) => return skip_to as i64,
                    }
                } else if nafter.is_empty() && !is_final {
                    return -2;
                }
            }
            let after = text[a + PARAM_END.len()..].trim_start();
            if after.starts_with(PARAM_START) {
                match after.find('>') {
                    None => return if is_final { at } else { -2 },
                    Some(gt) => {
                        // 0863: the same parameter written again is one write
                        // (`split_repeats=False`); a different name ends it.
                        if name.map_or(true, |n| n != after[PARAM_START.len()..gt].trim()) {
                            return at;
                        }
                    }
                }
            } else if after.starts_with(FUNC_END) || after.starts_with(CALL_END) {
                // #4427: the model left out its own `</function>`.
                match close_verdict(after, is_final) {
                    "end" => return at,
                    "hold" => return -2,
                    _ => {}
                }
            } else if after.is_empty()
                || PARAM_START.starts_with(after)
                || FUNC_END.starts_with(after)
                || CALL_END.starts_with(after)
            {
                return if is_final { at } else { -2 };
            }
        }
        at = text[a + 1..]
            .find(PARAM_END)
            .map_or(-1, |k| a as i64 + 1 + k as i64);
    }
    -1
}

/// `glm_call_body(body)` (:1434): `<arg_key>K</arg_key><arg_value>V</arg_value>`
/// pairs as the qwen body the parser reads.
fn glm_call_body(body: &str) -> String {
    let head = match body.find(GLM_KEY) {
        Some(k) => &body[..k],
        None => body,
    };
    let mut out = format!("{FUNC_START}{}\n", head.trim());
    for c in GLM_ARGS.captures_iter(body) {
        out.push_str(&format!(
            "<parameter={}>\n{}\n{PARAM_END}\n",
            c[1].trim(),
            &c[2]
        ));
    }
    out.push_str(FUNC_END);
    out
}

/// `param_value(text, None)` (:1942) on the probe's schema-less path: JSON when
/// it parses, the raw text otherwise (`lenient_json` arrives with `parser.rs`).
fn param_value(text: &str) -> Json {
    serde_json::from_str::<Json>(text).unwrap_or_else(|_| Json::String(text.to_string()))
}

/// `parse_tool_call(body)` (:2004) on the probe's schema-less path.
fn parse_tool_call(body: &str) -> Result<ToolCall, String> {
    let body = body.trim();
    if !body.starts_with(FUNC_START) || !body.contains('>') {
        let cut = body.len().min(80);
        return Err(format!("malformed tool call: {}", &body[..cut]));
    }
    let gt = body.find('>').unwrap();
    let name = body[FUNC_START.len()..gt].trim().to_string();
    let mut rest = &body[gt + 1..];
    let mut args = Map::new();
    while let Some(p) = rest.find(PARAM_START) {
        rest = &rest[p + PARAM_START.len()..];
        let gt = match rest.find('>') {
            Some(g) => g,
            None => return Err("malformed tool call: <parameter= without >".to_string()),
        };
        let pname = &rest[..gt];
        rest = &rest[gt + 1..];
        // `cut` stays -1: `_leaked_boundary(value, {}, ..)` never matches an
        // undeclared name, and `_nonstring_type(None)` says false.
        let end = param_end(rest, true, Some(pname.trim()));
        let value = if end >= 0 {
            &rest[..end as usize]
        } else {
            rest
        };
        rest = if end >= 0 {
            &rest[end as usize + close_len(rest, end)..]
        } else {
            ""
        };
        let value = value
            .strip_prefix('\n')
            .unwrap_or(value)
            .strip_suffix('\n')
            .unwrap_or(value);
        args.insert(pname.to_string(), param_value(value));
    }
    Ok(ToolCall {
        name,
        arguments: args,
    })
}

// ------------------------------------------------------------------------------------------------ environment
/// `jinja_err(name, e)`: a single-line `name: line N: detail`, the message the
/// sidecar answers as a 400 (`bad_request`).
fn jinja_err(name: &str, e: &Error) -> TemplateRequestError {
    // `raise_exception(msg)` (:72) raises `TemplateRequestError(msg)` in
    // Python: its message stays bare.  A real jinja error keeps the
    // single-line `name: line N: detail` spelling (RustingStrata chat.rs:1030).
    if e.kind() == ErrorKind::InvalidOperation {
        return TemplateRequestError {
            message: e.detail().unwrap_or_default().to_string(),
        };
    }
    let what = e
        .detail()
        .map_or_else(|| format!("{:?}", e.kind()), |d| d.to_string());
    match e.line() {
        Some(l) => TemplateRequestError {
            message: format!("chat template {name} line {l}: {what}"),
        },
        None => TemplateRequestError {
            message: format!("chat template {name}: {what}"),
        },
    }
}

/// `strftime_now(fmt)` (:80, transformers' global for templates that write
// today's date): `datetime.now().strftime` for the directives a template uses.
// ponytail: UTC, like RustingStrata chat.rs:1079; a template's own date rarely
// decides the prompt.
fn strftime_now(fmt: &str) -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let (days, secs) = (t.div_euclid(86400), t.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's days_from_civil, inverted).
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let month = MONTHS[(m - 1) as usize];
    let mut s = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            s.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => s += &y.to_string(),
            Some('m') => s += &format!("{m:02}"),
            Some('d') => s += &format!("{d:02}"),
            Some('e') => s += &format!("{d:2}"),
            Some('b') => s += &month[..3],
            Some('B') => s += month,
            Some('H') => s += &format!("{:02}", secs / 3600),
            Some('M') => s += &format!("{:02}", secs / 60 % 60),
            Some('S') => s += &format!("{:02}", secs % 60),
            Some(x) => {
                s.push('%');
                if x != '%' {
                    s.push(x);
                }
            }
            None => s.push('%'),
        }
    }
    s
}

/// `envvars.get(name)` (serve/envvars.py): `XESTRATA_<name>`, else `STRATA_<name>`.
fn envvar(name: &str) -> Option<String> {
    std::env::var(format!("XESTRATA_{name}"))
        .or_else(|_| std::env::var(format!("STRATA_{name}")))
        .ok()
}

/// The model's chat template, rendered with the same Jinja settings as
/// transformers' `apply_chat_template` (frontend.py:68-199).
pub struct ChatTemplate {
    env: Environment<'static>,
    name: String,
    /// `self.source`: `keep_thinking_switch`'s output with the `{% generation %}`
    /// markers removed (`template_info`'s `source`).
    pub source: String,
    /// `self.harmony` (:92): the reply format is `<|channel|>` channels.
    pub harmony: bool,
    /// `self.wrapped_tools` (:94): the template reads OpenAI's `tool.function`.
    pub wrapped_tools: bool,
    /// `self.call_form` (:98): `"glm"` (`<arg_key>`) or `"qwen"` (`<function=`).
    pub call_form: &'static str,
    /// `self.inkling` (:100): Inkling-2-Mini's channel dialect.
    pub inkling: bool,
    /// `self.reasoning_switch` (:101): the template's own `reasoning` guard.
    pub reasoning_switch: bool,
    /// `self.qwen4_efforts` (:102): the template's effort tuple.
    pub qwen4_efforts: bool,
    /// `self.caps` (:199): llama.cpp's capability names, probed at load.
    pub caps: Map<String, Json>,
    /// `self.thinking` (:104): the effort names and the default.
    pub thinking: Json,
    /// `getattr(template, "think_open", None)` (textkit.py:195): ChatTemplate
    /// carries no thinking markers; only `OutputParser` and server.py do.
    pub think_open: Option<String>,
    /// `getattr(template, "think_close", None)` (textkit.py:196).
    pub think_close: Option<String>,
}

impl ChatTemplate {
    /// `ChatTemplate(path)`: the template file as UTF-8.
    pub fn from_file(path: impl AsRef<Path>) -> Result<ChatTemplate, TemplateRequestError> {
        let raw = std::fs::read_to_string(path.as_ref()).map_err(|e| TemplateRequestError {
            message: format!("{}: {e}", path.as_ref().display()),
        })?;
        Self::build(&raw)
    }

    /// `ChatTemplate(source=rad_tpl)`: the rad pack's embedded template.
    pub fn from_source(source: &str) -> Result<ChatTemplate, TemplateRequestError> {
        Self::build(source)
    }

    fn build(raw_src: &str) -> Result<ChatTemplate, TemplateRequestError> {
        let source = no_generation(&keep_thinking_switch(raw_src));
        let mut env = Environment::new();
        // RustingStrata chat.rs:963-968: transformers and llama.cpp render chat
        // templates with both on. (minijinja 2.24's `SyntaxConfig::builder` has
        // no `trim_blocks`; its `Environment` setters are the same settings.)
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Chainable);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // jinja2 prints none as nothing and booleans as Python does.
        env.set_formatter(|out, state, v| match py(v) {
            Some(s) => {
                let s = if v.is_none() { "" } else { s };
                out.write_str(s)
                    .map_err(|_| Error::from(ErrorKind::WriteFailure))
            }
            None => minijinja::escape_formatter(out, state, v),
        });
        // `raise_exception(message)` (:71): the template refuses the request.
        env.add_function("raise_exception", |msg: String| -> Result<MjValue, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
        // `tojson` (:74): `json.dumps(ensure_ascii=False, sort_keys=False)`;
        // `indent`/`separators` are ignored, as in RustingStrata chat.rs:977.
        env.add_filter("tojson", |v: MjValue, _: Kwargs| to_json(&v).dump());
        env.add_filter("string", |v: MjValue| {
            py(&v).map_or_else(|| v.to_string(), str::to_string)
        });
        let name = "chat_template";
        env.add_template_owned(name.to_string(), source.clone())
            .map_err(|e| jinja_err(name, &e))?;

        let harmony = source.contains("<|channel|>");
        let wrapped_tools = WRAPPED_TOOLS.is_match(&source);
        let call_form = if source.contains("<arg_key>") {
            "glm"
        } else {
            "qwen"
        };
        let inkling = source.contains("<|content_invoke_tool_json|>");
        let reasoning_switch = source.contains("if reasoning is not defined");
        let qwen4_efforts = source.contains("('xhigh', 'high', 'low', 'off')");
        let mut t = ChatTemplate {
            env,
            name: name.to_string(),
            source,
            harmony,
            wrapped_tools,
            call_form,
            inkling,
            reasoning_switch,
            qwen4_efforts,
            caps: Map::new(),
            thinking: Json::Null,
            think_open: None,
            think_close: None,
        };
        t.caps = t.detect_caps();
        t.thinking = t.thinking_levels();
        Ok(t)
    }

    /// `_detect_caps()` (:199): the capability probes; a probe that throws turns
    /// its hint off (`""`), never the server.
    fn detect_caps(&self) -> Map<String, Json> {
        let probe = |messages: &[Json], tools: Option<&[Json]>| -> String {
            self.render(messages, tools, &Map::new())
                .unwrap_or_default()
        };
        let user = json_map(&[
            ("role", Json::String("user".into())),
            ("content", Json::String("strata_caps_user".into())),
        ]);
        let tools: Vec<Json> = (0..2)
            .map(|i| {
                json_map(&[
                    ("name", Json::String(format!("strata_caps_call_{i}"))),
                    (
                        "description",
                        Json::String("strata_caps_description".into()),
                    ),
                    (
                        "parameters",
                        json_map(&[
                            ("type", Json::String("object".into())),
                            (
                                "properties",
                                json_map(&[(
                                    "arg",
                                    json_map(&[("type", Json::String("string".into()))]),
                                )]),
                            ),
                        ]),
                    ),
                ])
            })
            .collect();
        let tool_prompt = probe(&[user.clone()], Some(&tools));

        let calls_supported = |count: usize| -> bool {
            let calls: Vec<(String, Map<String, Json>)> = (0..count)
                .map(|i| {
                    (
                        format!("strata_caps_call_{i}"),
                        json_obj(&[("arg", Json::String(format!("strata_caps_arg_{i}")))]),
                    )
                })
                .collect();
            let calls_json: Vec<Json> = calls
                .iter()
                .map(|(n, a)| {
                    json_map(&[
                        ("name", Json::String(n.clone())),
                        ("arguments", Json::Object(a.clone())),
                    ])
                })
                .collect();
            let mut messages = vec![user.clone()];
            messages.push(json_map(&[
                ("role", Json::String("assistant".into())),
                ("content", Json::String(String::new())),
                (
                    "tool_calls",
                    Json::Array(
                        calls_json
                            .iter()
                            .map(|c| json_map(&[("function", c.clone())]))
                            .collect(),
                    ),
                ),
            ]));
            for i in 0..count {
                messages.push(json_map(&[
                    ("role", Json::String("tool".into())),
                    ("content", Json::String(format!("strata_caps_result_{i}"))),
                ]));
            }
            messages.push(user.clone());
            let prompt = probe(&messages, Some(&tools));
            let bodies: Vec<String> = if self.call_form == "glm" {
                GLM_BODIES
                    .captures_iter(&prompt)
                    .map(|c| glm_call_body(&c[1]))
                    .collect()
            } else {
                QWEN_BODIES
                    .captures_iter(&prompt)
                    .map(|c| c[1].to_string())
                    .collect()
            };
            let parsed: Result<Vec<ToolCall>, String> =
                bodies.iter().map(|b| parse_tool_call(b)).collect();
            let parsed = match parsed {
                Ok(p) => p,
                Err(_) => return false,
            };
            let expected: Vec<ToolCall> = calls
                .into_iter()
                .map(|(name, arguments)| ToolCall { name, arguments })
                .collect();
            parsed == expected
                && (0..count).all(|i| prompt.contains(&format!("strata_caps_result_{i}")))
        };

        let history = vec![
            user.clone(),
            json_map(&[
                ("role", Json::String("assistant".into())),
                ("content", Json::String("strata_caps_answer".into())),
                (
                    "reasoning_content",
                    Json::String("strata_caps_reasoning".into()),
                ),
            ]),
            user.clone(),
        ];
        let form_tag = if self.call_form == "glm" {
            "<arg_key>"
        } else {
            "<function="
        };
        let mut caps = Map::new();
        caps.insert(
            "supports_tools".to_string(),
            Json::Bool(
                tool_prompt.contains("strata_caps_call_0")
                    && tool_prompt.contains("strata_caps_description")
                    && tool_prompt.contains("<tool_call>")
                    && tool_prompt.contains(form_tag),
            ),
        );
        caps.insert(
            "supports_tool_calls".to_string(),
            Json::Bool(calls_supported(1)),
        );
        caps.insert(
            "supports_system_role".to_string(),
            Json::Bool(
                probe(
                    &[
                        json_map(&[
                            ("role", Json::String("system".into())),
                            ("content", Json::String("strata_caps_system".into())),
                        ]),
                        user.clone(),
                    ],
                    None,
                )
                .contains("strata_caps_system"),
            ),
        );
        caps.insert(
            "supports_parallel_tool_calls".to_string(),
            Json::Bool(calls_supported(2)),
        );
        caps.insert(
            "supports_preserve_reasoning".to_string(),
            Json::Bool(probe(&history, None).contains("strata_caps_reasoning")),
        );
        caps
    }

    /// `_thinking_levels()` (:104): the effort names and the default.
    fn thinking_levels(&self) -> Json {
        let levels = |v: &[&str], default: Option<&str>| {
            json_map(&[
                (
                    "levels",
                    Json::Array(v.iter().map(|s| Json::String((*s).into())).collect()),
                ),
                (
                    "default",
                    default.map_or(Json::Null, |d| Json::String(d.into())),
                ),
            ])
        };
        if self.inkling {
            // `inkling_dialect.normalize_effort(None)` (:416): the env's level
            // when it names one, else "low".
            let env = envvar("INKLING_EFFORT")
                .map(|v| v.trim().to_lowercase())
                .unwrap_or_default();
            let default = match env.as_str() {
                "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => env.clone(),
                _ => "low".to_string(),
            };
            return levels(&["none", "low", "medium", "high"], Some(&default));
        }
        if self.call_form == "glm" {
            return levels(&["none", "low", "high", "max"], Some("max"));
        }
        if self.harmony {
            return levels(&["none", "low", "medium", "high"], Some("medium"));
        }
        if self.qwen4_efforts {
            return levels(&["none", "low", "high", "xhigh"], Some("high"));
        }
        if self.source.contains("reasoning_effort") {
            return levels(&["none", "low", "medium", "high"], Some("high"));
        }
        if self.source.contains("enable_thinking") || self.reasoning_switch {
            return levels(&["none", "on"], Some("on"));
        }
        levels(&[], None)
    }

    /// `render(messages, tools, add_generation_prompt, **kwargs)` (:131-199),
    /// `kwargs` merged over `TEMPLATE_DEFAULTS` by the caller or here.
    pub fn render(
        &self,
        messages: &[Json],
        tools: Option<&[Json]>,
        kwargs: &Map<String, Json>,
    ) -> Result<String, String> {
        // Do not use completed empty assistant turns as examples (#843;
        // XESTRATA_KEEP_EMPTY_TURNS=1 keeps them).
        let keep_empty = envvar("KEEP_EMPTY_TURNS").as_deref() == Some("1");
        let mut kept: Vec<Json> = messages
            .iter()
            .enumerate()
            .filter(|(i, m)| {
                *i == messages.len() - 1
                    || keep_empty
                    || !(m.get("role").and_then(Json::as_str) == Some("assistant")
                        && text_of(m.get("content")).trim().is_empty()
                        && !has_image(m.get("content"))
                        && !m.get("tool_calls").is_some_and(|t| {
                            !t.is_null() && t != &Json::Bool(false) && t != &Json::Array(vec![])
                        }))
            })
            .map(|(_, m)| m.clone())
            .collect();
        if self.harmony {
            // as llama.cpp's LLM-jp-4.1 path: `reasoning_content` under the field
            // the template reads, and no content beside the calls of a turn.
            kept = kept
                .iter()
                .map(|m| {
                    let mut m = m.clone();
                    if let Some(o) = m.as_object_mut() {
                        if let Some(rc) = o.get("reasoning_content") {
                            if rc.is_string() {
                                o.insert("thinking".into(), rc.clone());
                                if o.get("tool_calls")
                                    .is_some_and(|t| !t.is_null() && t != &Json::Array(vec![]))
                                {
                                    o.remove("content");
                                }
                            }
                        }
                    }
                    m
                })
                .collect();
        }
        let mut kwargs = kwargs.clone();
        // the inkling keys never reach the template even when inkling is off
        let _inkling_tail = kwargs.remove("_inkling_tail").map_or_else(
            || String::new(),
            |v| v.as_str().unwrap_or_default().to_string(),
        );
        let _inkling_forced = kwargs
            .remove("_inkling_forced")
            .is_some_and(|v| v.is_boolean() && v != Json::Bool(false));
        let _inkling_think_opt = kwargs.remove("_inkling_think");
        if self.inkling {
            // serve/inkling_dialect (template_kwargs, prepare_messages,
            // finish_prompt) is not ported yet; the rad pack's template is not
            // an inkling one, and the golden set has none.
            return Err(format!(
                "{}: inkling templates need serve/inkling_dialect (not ported)",
                self.name
            ));
        }
        let tools: Option<Vec<Json>> = tools.map(|t| {
            if self.wrapped_tools && !t.is_empty() {
                t.iter()
                    .map(|x| {
                        if x.get("function").is_some() {
                            x.clone()
                        } else {
                            json_map(&[
                                ("type", Json::String("function".into())),
                                ("function", x.clone()),
                            ])
                        }
                    })
                    .collect()
            } else {
                t.to_vec()
            }
        });
        if self.call_form == "glm" {
            let mapped = kwargs
                .get("reasoning_effort")
                .filter(|e| !e.is_null())
                .and_then(|e| match py_str(&ordered(e)).as_str() {
                    "low" => Some("low"),
                    "medium" => Some("high"),
                    "high" => Some("high"),
                    _ => None,
                });
            kwargs.insert(
                "reasoning_effort".into(),
                mapped.map_or(Json::Null, |m| Json::String(m.into())),
            );
        }
        if self.harmony && kwargs.get("reasoning_effort").and_then(Json::as_str) == Some("xhigh") {
            kwargs.insert("reasoning_effort".into(), Json::String("high".into()));
        }
        if self.qwen4_efforts && kwargs.contains_key("reasoning_effort") {
            let off = kwargs.get("enable_thinking") == Some(&Json::Bool(false))
                || matches!(kwargs.get("reasoning_effort"), Some(Json::String(e)) if e == "off" || e == "none");
            if off {
                kwargs.insert("enable_thinking".into(), Json::Bool(false));
                kwargs.insert("reasoning_effort".into(), Json::String("off".into()));
            } else {
                let effort = kwargs.get("reasoning_effort");
                let mapped = match effort.and_then(Json::as_str) {
                    Some("low") => Some("low"),
                    Some("medium") => Some("high"),
                    Some("high") => Some("high"),
                    Some("xhigh") => Some("xhigh"),
                    _ => None,
                };
                kwargs.remove("reasoning_effort");
                if let Some(m) = mapped {
                    kwargs.insert("reasoning_effort".into(), Json::String(m.into()));
                }
            }
        }
        if self.reasoning_switch
            && !kwargs.contains_key("reasoning")
            && kwargs.contains_key("enable_thinking")
        {
            kwargs.insert(
                "reasoning".into(),
                Json::Bool(kwargs.get("enable_thinking") != Some(&Json::Bool(false))),
            );
        }
        let add_generation_prompt = kwargs
            .remove("add_generation_prompt")
            .map(|v| !v.is_null() && v != Json::Bool(false))
            .unwrap_or(true);
        // `{**TEMPLATE_DEFAULTS, **kwargs}` (:191): preserve_thinking defaults on.
        let mut ctx = Map::new();
        ctx.insert(
            TEMPLATE_DEFAULTS.0.to_string(),
            Json::Bool(TEMPLATE_DEFAULTS.1),
        );
        for (k, v) in kwargs.iter() {
            ctx.insert(k.clone(), v.clone());
        }
        ctx.insert("messages".into(), Json::Array(kept));
        ctx.insert("tools".into(), tools.map_or(Json::Null, |t| Json::Array(t)));
        ctx.insert(
            "add_generation_prompt".into(),
            Json::Bool(add_generation_prompt),
        );
        let tmpl = self
            .env
            .get_template(&self.name)
            .map_err(|e| jinja_err(&self.name, &e).message)?;
        let text = tmpl
            .render(jinja_value(&ordered(&Json::Object(ctx))))
            .map_err(|e| jinja_err(&self.name, &e).message)?;
        if self.call_form == "glm"
            && add_generation_prompt
            && kwargs.get("enable_thinking") == Some(&Json::Bool(false))
            && text.ends_with("<think>")
        {
            return Ok(text + THINK_END); // GLM's template always opens the thinking
        }
        if self.harmony
            && add_generation_prompt
            && kwargs.get("enable_thinking") == Some(&Json::Bool(false))
            && text.ends_with(HARMONY_TURN)
        {
            // Harmony has no switch: an empty analysis message before the turn.
            return Ok(text + HARMONY_NO_THINKING + HARMONY_TURN);
        }
        Ok(text)
    }
}

/// A small literal object with ordered keys.
fn json_map(items: &[(&str, Json)]) -> Json {
    Json::Object(json_obj(items))
}

fn json_obj(items: &[(&str, Json)]) -> Map<String, Json> {
    let mut m = Map::new();
    for (k, v) in items {
        m.insert((*k).to_string(), v.clone());
    }
    m
}

// ------------------------------------------------------------------------------------------------ fake
/// `textkit.py:58` `FakeTemplate` (`--fake`): `thinking = None`, a plain
/// `role: content` line per message.
#[derive(Debug, Default)]
pub struct FakeTemplate;

impl FakeTemplate {
    pub fn render(
        &self,
        messages: &[Json],
        _tools: Option<&[Json]>,
        _kwargs: &Map<String, Json>,
    ) -> String {
        let out: Vec<String> = messages
            .iter()
            .map(|m| {
                let role = m
                    .get("role")
                    .map(ordered)
                    .map_or_else(|| "user".to_string(), |r| py_str(&r));
                let content = m
                    .get("content")
                    .map(ordered)
                    .map_or_else(|| String::new(), |c| py_str(&c));
                format!("{role}: {content}")
            })
            .collect();
        out.join("\n") + "\nassistant:"
    }

    /// `FakeTemplate.thinking = None` (:59).
    pub fn thinking(&self) -> Option<&Json> {
        None
    }
}
