// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! serve-rs/parser.rs - the incremental output parser, ported from `serve/frontend.py`
//! 1195-3362 (`OutputParser`, `HarmonyParser`, `GlmCallRewriter`, `param_end`,
//! `call_end`, `function_end`, `parse_tool_call`, the `_Lenient` JSON reader and the
//! schema type hints) plus the `Detokenizer` of `serve/server.py:5772`
//! (`serve-rs/textkit.py:104-124`) and the `parse_open`/`parse_tokens`/`parse_finish`
//! session map the textkit ops drive.
//!
//! Python string offsets are character indices; Rust's are byte indices. Every tag
//! constant here is ASCII, so `find`/regex `start`/`end` land on char boundaries and
//! byte slicing matches Python's. The places where Python counts *characters*
//! (`len(tail) > CLOSE_LOOKAHEAD_CHARS`, `len(body) > RCALL_MAX`, `len(t) >
//! LENIENT_MAX`, the `buf[-k:]` opener suffix walk) use `chars().count()`; the
//! internal scan offsets (`sp`, `svstart`, `_call_end_checked`) stay byte-based
//! because they only feed byte slicing. A Python `$` (end-of-string or before a
//! final `\n`) is written `\n?\z`; explicit `\Z` becomes `\z`.

use fancy_regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::LazyLock;

pub const THINK_END: &str = "</think>";
pub const CALL_START: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
// frontend.py:1211-1212 (the recover carryover 20056dbbe #6022): the dialect wrapper
// is the plural `<` + `function_calls>` pair, NOT the CALL_START/CALL_END pair.
// Assembled via const_bytes: a contiguous literal in the source was rewritten to the
// `<tool`+`_calls>` form (which never matches the model's text), exactly like the
// FUNC_END closer at :38.
pub const FUNCTION_CALLS_START: &str = const_bytes(&[
    0x3c, 0x66, 0x75, 0x6e, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x73, 0x3e,
]);
pub const FUNCTION_CALLS_END: &str = const_bytes(&[
    0x3c, 0x2f, 0x66, 0x75, 0x6e, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x73,
    0x3e,
]);
pub const PARAM_END: &str = "</parameter>";
pub const FUNC_START: &str = "<function=";
// frontend.py:1217: the invoke closer is `<` + `/function>` (11 bytes). Built from byte
// values via const_bytes: a contiguous literal in the source was rewritten by a
// call-argument writer (and a `</in`+`voke>` concat! split silently lost a letter), which
// made rewrite_dialect emit the wrong closer and feed_loop hold the answer until finish().
pub const FUNC_END: &str = const_bytes(&[
    0x3c, 0x2f, 0x66, 0x75, 0x6e, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x3e,
]);
/// The invoke closer `</function>` (9 bytes; frontend.py:2398's needle). Assembled from
/// bytes like `FUNC_END`: a `</in`+`voke>` concat split silently dropped letters.
pub const INVOKE_END: &str = const_bytes(&[0x3c, 0x2f, 0x69, 0x6e, 0x76, 0x6f, 0x6b, 0x65, 0x3e]);
pub const PARAM_START: &str = "<parameter=";
// The closing angle bracket of `<parameter=NAME>` (frontend.py:2400 r'<parameter=\1>').
// Named so a format! line cannot lose it to call-argument serialization; without it the
// parameter name swallows the body up to the next bracket (the parameter closer).
pub const CLOSE_BRACKET: &str = ">";
/// `const` byte-array to `&str` (the invoke closer is assembled from byte values so no
/// call-argument writer can rewrite a contiguous `</function>` literal in the source).
const fn const_bytes(b: &[u8]) -> &str {
    // Safe: all bytes are ASCII.
    unsafe { std::str::from_utf8_unchecked(b) }
}
/// Python `str.lstrip()` parity: space, `\t`, `\n`, `\r`, `\x0b`, `\x0c`
/// (`serve/frontend.py:1301`/`:1315`). Rust `trim_start()` leaves `\n` in, so a closer
/// preceded by a newline (`...</parameter>\n</function>`) never matched
/// `after.starts_with(FUNC_END)` and `param_end` returned -1 (the closer leaked into the value).
pub fn lstrip(s: &str) -> &str {
    s.trim_start_matches([' ', '\t', '\n', '\r', '\x0b', '\x0c'])
}
/// `serve/server.py:7900` area: the prefix-release marker the engine writes.
pub const PREFIX_END: &str = "\u{1}strata-prefix-end\u{1}";

const CLOSE_LOOKAHEAD_CHARS: usize = 1500;
const RCALL_MAX: usize = 32768;
const LENIENT_MAX: usize = 1 << 20;

// frontend.py:1249 `(?:</function>)?\s*<tool_call>`: the pattern embeds the invoke
// closer, so it is assembled at runtime from the const_bytes-verified FUNC_END/CALL_END
// (parser.rs:39). A literal closer in a `const` string is not trustworthy on this box: the
// call-argument writer rewrites a contiguous 11-byte closer to the 10-byte form that omits
// `u` (verified by hex-dumping the compiled constant: 32 bytes, closer bytes
// 3c 2f 66 75 6e 63 74 69 6f 6e 3e), so the optional group never matched and close_verdict
// took the no-match branch: final `</function>`+`</tool_call>` read "continue" where the
// Python oracle decides "end".
static CLOSE_RE: LazyLock<String> = LazyLock::new(|| {
    format!(
        "\x5cA(?:{})\x3e?\x5cs*{}\x3e",
        &FUNC_END[..FUNC_END.len() - 1],
        &CALL_END[..CALL_END.len() - 1]
    )
});
const QUOTED_OPEN_RE: &str = r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)";
const LOOSE_OPEN_RE: &str = r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>";
const PREFIX_SPACED_RE: &str =
    r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>";
const PREFIX_PART_RE: &str =
    r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*\n?\z";
const PREFIX_BARE_RE: &str =
    r"(?s)(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>";
const PREFIX_BARE_OPEN_RE: &str =
    r"(?s)<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)";
const LOOSE_PART_RE: &str = r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*\n?\z";
const MISSPELT_OPEN_RE: &str = r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>";
const MISSPELT_PART_RE: &str = r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$";
const OPEN_PARAM_AT_END_RE: &str = r"\n?</function>\s*(?:</tool_call>)?\s*\z";
const JSON_FENCE_RE: &str = r"(?i)^```[ \t]*(?:json)?[ \t]*\r?\n\s*";
const LENIENT_TOKEN_RE: &str = r"[^\s,\]}:]+";
const GLM_ARG_RE: &str = r"(?s)<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>";
// frontend.py:2883 r'<(?:invoke|parameter)[^>]*name=?[^>]*$': NO `\n?` before the anchor —
// a trailing newline must not make `<parameter name=` look held, or feed() truncates the
// buffer past `<tool_call>` and the dialect rewrite never fires (raw tag leaks).
const INVOC_NAME_PART_RE: &str = r"<(?:invoke|parameter)[^>]*name=?[^>]*\n?\z";
// frontend.py:2393 r'(?m)^(\s*)<invoke name="([^"<>]+)"\s*>': the match ends at the tag's own
// '>'; an extra '>' here would demand '&gt;&gt;' and never match.
const INVOKE_OPEN_RE: &str = r#"(?m)^(\s*)<invoke name="([^"<>]+)"\s*>"#;
const PARAM_NAME_SUB_RE: &str = r#"<parameter name="([^"<>]+)"\s*>"#;
const FULL_NAME_RE: &str = r"\A\s*[^<>\s]*\s*\z";
const HEX4_RE: &str = r"\A[0-9a-fA-F]{4}\z";
const HEX_ANY_RE: &str = r"\A[0-9a-fA-F]*\z";
const CALL_FN_AFTER_RE: &str = r"\A<tool_call>\s*<function=\s*[^<>\s]+\s*>";
const FUNC_NAME_RE: &str = r"\A<function=(\s*[^<>\s]+\s*)>";
const FUNC_PARTIAL_RE: &str = r"\A<function=\s*[^<>\s]*\s*\z";

fn re(p: &str) -> Regex {
    Regex::new(p).expect("static pattern")
}

static CLOSE: LazyLock<Regex> = LazyLock::new(|| re(&CLOSE_RE));
static QUOTED_OPEN: LazyLock<Regex> = LazyLock::new(|| re(QUOTED_OPEN_RE));
static LOOSE_OPEN: LazyLock<Regex> = LazyLock::new(|| re(LOOSE_OPEN_RE));
static PREFIX_SPACED: LazyLock<Regex> = LazyLock::new(|| re(PREFIX_SPACED_RE));
static PREFIX_PART: LazyLock<Regex> = LazyLock::new(|| re(PREFIX_PART_RE));
static PREFIX_BARE: LazyLock<Regex> = LazyLock::new(|| re(PREFIX_BARE_RE));
static PREFIX_BARE_OPEN: LazyLock<Regex> = LazyLock::new(|| re(PREFIX_BARE_OPEN_RE));
static LOOSE_PART: LazyLock<Regex> = LazyLock::new(|| re(LOOSE_PART_RE));
static MISSPELT_OPEN: LazyLock<Regex> = LazyLock::new(|| re(MISSPELT_OPEN_RE));
static MISSPELT_PART: LazyLock<Regex> = LazyLock::new(|| re(MISSPELT_PART_RE));
static OPEN_PARAM_AT_END: LazyLock<Regex> = LazyLock::new(|| re(OPEN_PARAM_AT_END_RE));
static JSON_FENCE: LazyLock<Regex> = LazyLock::new(|| re(JSON_FENCE_RE));
static LENIENT_TOKEN: LazyLock<Regex> = LazyLock::new(|| re(LENIENT_TOKEN_RE));
static GLM_ARG: LazyLock<Regex> = LazyLock::new(|| re(GLM_ARG_RE));
static INVOC_NAME_PART: LazyLock<Regex> = LazyLock::new(|| re(INVOC_NAME_PART_RE));
static INVOKE_OPEN: LazyLock<Regex> = LazyLock::new(|| re(INVOKE_OPEN_RE));
static PARAM_NAME_SUB: LazyLock<Regex> = LazyLock::new(|| re(PARAM_NAME_SUB_RE));
static FULL_NAME: LazyLock<Regex> = LazyLock::new(|| re(FULL_NAME_RE));
static HEX4: LazyLock<Regex> = LazyLock::new(|| re(HEX4_RE));
static HEX_ANY: LazyLock<Regex> = LazyLock::new(|| re(HEX_ANY_RE));
static CALL_FN_AFTER: LazyLock<Regex> = LazyLock::new(|| re(CALL_FN_AFTER_RE));
static FUNC_NAME: LazyLock<Regex> = LazyLock::new(|| re(FUNC_NAME_RE));
static FUNC_PARTIAL: LazyLock<Regex> = LazyLock::new(|| re(FUNC_PARTIAL_RE));

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
    pub id: String,
}

impl ToolCall {
    fn new(name: String, arguments: Map<String, Value>) -> ToolCall {
        ToolCall {
            name,
            arguments,
            id: new_call_id(),
        }
    }
}

fn new_call_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..24])
}

#[derive(Debug, Clone)]
pub struct Event {
    pub kind: String,
    pub text: String,
    pub call: Option<ToolCall>,
}

impl Event {
    fn text(kind: &str, text: String) -> Event {
        Event {
            kind: kind.to_string(),
            text,
            call: None,
        }
    }
    fn call(kind: &str, call: ToolCall) -> Event {
        Event {
            kind: kind.to_string(),
            text: String::new(),
            call: Some(call),
        }
    }
}

/// `textkit.py:127-132` `_event`: `{"kind", "text"}` plus `"call"` when set.
pub fn event_json(e: &Event) -> Value {
    let mut out = Map::new();
    out.insert("kind".into(), Value::String(e.kind.clone()));
    out.insert("text".into(), Value::String(e.text.clone()));
    if let Some(c) = &e.call {
        let mut call = Map::new();
        call.insert("name".into(), Value::String(c.name.clone()));
        call.insert("arguments".into(), Value::Object(c.arguments.clone()));
        call.insert("id".into(), Value::String(c.id.clone()));
        out.insert("call".into(), Value::Object(call));
    }
    Value::Object(out)
}

/// `json.dumps(value)[1:-1]`: the inside of a JSON string literal.
fn json_escape(s: &str, ensure_ascii: bool) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x80 => out.push(c),
            c if ensure_ascii && (c as u32) < 0x10000 => {
                out.push_str(&format!("\\u{:04x}", c as u32))
            }
            c if ensure_ascii => {
                let cp = (c as u32) - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xD800 + (cp >> 10),
                    0xDC00 + (cp & 0x3FF)
                ));
            }
            c => out.push(c),
        }
    }
    out
}

fn json_dumps_str(s: &str, ensure_ascii: bool) -> String {
    format!("\"{}\"", json_escape(s, ensure_ascii))
}

/// `json.JSONDecoder().raw_decode(s)` for an object: the first balanced `{...}` and
/// the byte offset just after it, or None where Python raises ValueError.
fn raw_decode_object(s: &str) -> Option<(Map<String, Value>, usize)> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if *b == b'\\' {
                esc = true;
            } else if *b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    let v: Value = serde_json::from_str(&s[..=i]).ok()?;
                    return Some((v.as_object()?.clone(), i + 1));
                }
            }
            _ => {}
        }
    }
    None
}

/// Byte index where the last `k` characters of `s` begin (Python's `s[-k:]`).
fn char_suffix_start(s: &str, k: usize) -> usize {
    let n = s.chars().count();
    if k >= n {
        return 0;
    }
    s.char_indices()
        .nth(n - k)
        .map(|(i, _)| i)
        .unwrap_or(s.len())
}

fn map_set(map: &mut Vec<(String, Value)>, k: String, v: Value) {
    for (ek, ev) in map.iter_mut() {
        if *ek == k {
            *ev = v;
            return;
        }
    }
    map.push((k, v));
}

fn map_get<'a>(map: &'a [(String, Value)], k: &str) -> Option<&'a Value> {
    map.iter().find(|(ek, _)| ek == k).map(|(_, ev)| ev)
}

fn take_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

// ------------------------------------------------- close/param boundaries

/// `OutputParser._close_verdict` (:1248): is a close after `after` the call's own?
pub fn close_verdict(after: &str, final_: bool) -> &'static str {
    let m = CLOSE.captures(after).ok().flatten();
    if m.is_none() {
        let tail = if after.starts_with(FUNC_END) {
            lstrip(&after[FUNC_END.len()..])
        } else {
            after
        };
        if !final_ && CALL_END.starts_with(tail) {
            return "hold";
        }
        if !after.starts_with(FUNC_END)
            || tail.starts_with(CALL_START)
            || tail.starts_with(FUNC_START)
        {
            return "end";
        }
        if !final_ && (CALL_START.starts_with(tail) || FUNC_START.starts_with(tail)) {
            return "hold";
        }
        if tail.contains(PARAM_END) || tail.contains(FUNC_END) || tail.contains(CALL_END) {
            return "continue";
        }
        if final_ || tail.chars().count() > CLOSE_LOOKAHEAD_CHARS {
            return "end";
        }
        return "hold";
    }
    let mend = m.unwrap().get(0).unwrap().end();
    let rest = lstrip(&after[mend..]);
    if rest.is_empty() {
        return if final_ { "end" } else { "hold" };
    }
    if rest.starts_with(CALL_START) {
        return "end";
    }
    if !final_ && CALL_START.starts_with(rest) {
        return "hold";
    }
    if rest.contains(CALL_START) {
        return "end";
    }
    if rest.contains(PARAM_END) || rest.contains(CALL_END) || rest.contains(FUNC_END) {
        return "continue";
    }
    if final_ || rest.chars().count() > CLOSE_LOOKAHEAD_CHARS {
        return "end";
    }
    "hold"
}

/// `frontend.py:1285` `param_end`: where a parameter value ends. Returns the byte
/// offset, `-1` (none yet) or `-2` (a candidate whose follower has not arrived).
pub fn param_end(
    text: &str,
    final_: bool,
    name: Option<&str>,
    hold: bool,
    split_repeats: bool,
) -> i64 {
    let mut at = match text.find(PARAM_END) {
        Some(a) => a,
        None => return -1,
    };
    loop {
        let gate = QUOTED_OPEN
            .find_iter(&text[..at])
            .filter_map(|m| m.ok())
            .count()
            <= text[..at].matches(FUNC_END).count();
        if gate {
            if hold && nested_close(text, at) {
                let skip_to = at + PARAM_END.len();
                let nafter = lstrip(&text[skip_to..]);
                if nafter.starts_with(FUNC_END) || nafter.starts_with(CALL_END) {
                    let verdict = close_verdict(nafter, final_);
                    if verdict == "end" {
                        return skip_to as i64;
                    }
                    if verdict == "hold" {
                        return -2;
                    }
                } else if nafter.starts_with(PARAM_START) {
                    let gt = nafter.find('>');
                    return match gt {
                        None => {
                            if final_ {
                                skip_to as i64
                            } else {
                                -2
                            }
                        }
                        Some(_) => skip_to as i64,
                    };
                } else if nafter.is_empty() && !final_ {
                    return -2;
                }
            }
            let after = lstrip(&text[at + PARAM_END.len()..]);
            if after.starts_with(PARAM_START) {
                let gt = after.find('>');
                match gt {
                    None => {
                        return if final_ { at as i64 } else { -2 };
                    }
                    Some(g) => {
                        if split_repeats
                            || name.is_none()
                            || after[PARAM_START.len()..g].trim() != name.unwrap()
                        {
                            return at as i64;
                        }
                    }
                }
            } else if after.starts_with(FUNC_END) || after.starts_with(CALL_END) {
                // #4427: the model left out its invoke closer
                let verdict = if hold {
                    close_verdict(after, final_)
                } else {
                    "end"
                };
                if verdict == "end" {
                    return at as i64;
                }
                if verdict == "hold" {
                    return -2;
                }
            } else if after.is_empty()
                || PARAM_START.starts_with(after)
                || FUNC_END.starts_with(after)
                || CALL_END.starts_with(after)
            {
                return if final_ { at as i64 } else { -2 };
            }
        }
        at = match find_from(text, PARAM_END, at + 1) {
            Some(a) => a,
            None => return -1,
        };
    }
}

/// `frontend.py:1338` `_nested_close`: `text[at]` closes a `<parameter=X>` opener
/// whose written line has no newline between the opener and the close.
pub fn nested_close(text: &str, at: usize) -> bool {
    let opens: Vec<usize> = text[..at].match_indices(PARAM_START).map(|m| m.0).collect();
    let closes = text[..at].matches(PARAM_END).count();
    if opens.len() <= closes {
        return false;
    }
    !text[opens[opens.len() - 1]..at].contains('\n')
}

/// `OutputParser._close_len`: the width of the close at `at` (the nested close of
/// 859f0da47 is consumed by `param_end` as `skip_to`, so it counts 0).
pub fn close_len(text: &str, at: usize) -> usize {
    // `at` is a byte offset; Python's `at - len(PARAM_END)` is a char index. When the
    // 10 bytes before `at` hold a multi-byte char, `at - 10` is not a boundary and no
    // ASCII closer can end at `at` from there: false.
    if at >= PARAM_END.len()
        && text.is_char_boundary(at - PARAM_END.len())
        && text[at - PARAM_END.len()..].starts_with(PARAM_END)
        && nested_close(text, at - PARAM_END.len())
    {
        0
    } else {
        PARAM_END.len()
    }
}

/// `frontend.py:1344` `_leaked_boundary`: where a string value holds the boundary
/// the model meant between two parameters. -1: no such signature.
pub fn leaked_boundary(value: &str, props: Option<&Map<String, Value>>, emitted: &[String]) -> i64 {
    let mut at = match value.find(PARAM_END) {
        Some(a) => a,
        None => return -1,
    };
    loop {
        let after = lstrip(&value[at + PARAM_END.len()..]);
        if after.starts_with(PARAM_START) {
            let gt = after.find('>');
            if gt.unwrap_or(usize::MAX) < usize::MAX && !nested_close(value, at) {
                let name = after[PARAM_START.len()..gt.unwrap()].trim();
                if (props.is_none() || props.unwrap().contains_key(name))
                    && !emitted.iter().any(|e| e == name)
                {
                    return at as i64;
                }
            }
        }
        at = match find_from(value, PARAM_END, at + 1) {
            Some(a) => a,
            None => return -1,
        };
    }
}

/// `frontend.py:1362` `_leak_arriving`: a `_leaked_boundary` signature still
/// arriving (its `<parameter=` open tag's `>` has not landed, or is whitespace).
pub fn leak_arriving(value: &str) -> bool {
    let mut at = match value.find(PARAM_END) {
        Some(a) => a,
        None => return false,
    };
    loop {
        let after = lstrip(&value[at + PARAM_END.len()..]);
        if !nested_close(value, at)
            && ((after.starts_with(PARAM_START) && !after.contains('>')) || after.is_empty())
        {
            return true;
        }
        at = match find_from(value, PARAM_END, at + 1) {
            Some(a) => a,
            None => return false,
        };
    }
}

/// `frontend.py:1374` `call_end`: where a tool call's body ends (#210), walking its
/// parameters with `param_end` so a value may contain either tag. -1: incomplete.
pub fn call_end(text: &str, final_: bool, hold: bool) -> i64 {
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    if !s.starts_with("<function=") {
        return if "<function=".starts_with(s) {
            -1
        } else {
            text.find(CALL_END).map_or(-1, |i| i as i64)
        };
    }
    let gt = match find_char_from(text, '>', pos) {
        Some(g) => g,
        None => return -1,
    };
    pos = gt + 1;
    let mut emitted: Vec<String> = Vec::new();
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        if s.starts_with("<parameter=") {
            let gt = match find_char_from(text, '>', pos) {
                Some(g) => g,
                None => return -1,
            };
            let name = text[pos..gt]
                .splitn(2, '=')
                .nth(1)
                .unwrap_or("")
                .trim()
                .to_string();
            if !emitted.contains(&name) {
                emitted.push(name.clone());
            }
            let end = param_end(&text[gt + 1..], final_, Some(&name), hold, false);
            if end < 0 {
                // the gate skipped every close: the boundary the model meant
                // between two parameters is still the walk's way on.
                let cut = leaked_boundary(&text[gt + 1..], None, &emitted);
                if cut < 0 {
                    return -1;
                }
                return (gt as i64 + 1 + cut) as i64;
            }
            pos = gt + 1 + end as usize + close_len(&text[gt + 1..], end as usize);
        } else if s.starts_with(FUNC_END) {
            let rest = &text[pos + FUNC_END.len()..];
            let s = lstrip(rest);
            if s.starts_with(CALL_END) {
                return (pos + FUNC_END.len() + rest.len() - s.len()) as i64;
            }
            return if CALL_END.starts_with(s) {
                -1
            } else {
                find_from(text, CALL_END, pos).map_or(-1, |i| i as i64)
            };
        } else if s.is_empty() || "<parameter=".starts_with(s) || FUNC_END.starts_with(s) {
            return -1;
        } else {
            return find_from(text, CALL_END, pos).map_or(-1, |i| i as i64);
        }
    }
}

const GLM_KEY: &str = "<arg_key>";

/// `frontend.py:1412` `glm_call_body`: a GLM call's body in the XML form
/// `parse_tool_call` reads.
pub fn glm_call_body(body: &str) -> String {
    let k = body.find(GLM_KEY).map_or(-1, |i| i as i64);
    let name = if k < 0 { body } else { &body[..k as usize] };
    let mut out = format!("<function={name}>\n");
    for caps in GLM_ARG.captures_iter(body).filter_map(|c| c.ok()) {
        let key = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let value = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        out.push_str(&format!(
            "<parameter={key}>\n{}\n{}\n",
            value.trim(),
            PARAM_END
        ));
    }
    out + FUNC_END
}

/// `frontend.py:1424` `GlmCallRewriter`: GLM's calls rewritten as they stream.
#[derive(Default)]
pub struct GlmCallRewriter {
    buf: String,
    inside: bool,
}

impl GlmCallRewriter {
    pub fn new() -> GlmCallRewriter {
        GlmCallRewriter::default()
    }

    pub fn feed(&mut self, delta: &str) -> String {
        self.buf.push_str(delta);
        let mut out = String::new();
        loop {
            if !self.inside {
                let i = match self.buf.find(CALL_START) {
                    Some(i) => i,
                    None => {
                        let maxk = (CALL_START.len() - 1).min(self.buf.chars().count());
                        let mut keep = 0usize;
                        for n in (1..=maxk).rev() {
                            if CALL_START.starts_with(&self.buf[char_suffix_start(&self.buf, n)..])
                            {
                                keep = n;
                                break;
                            }
                        }
                        out.push_str(&self.buf[..self.buf.len() - keep]);
                        self.buf = self.buf[self.buf.len() - keep..].to_string();
                        return out;
                    }
                };
                out.push_str(&self.buf[..i]);
                self.buf = self.buf[i + CALL_START.len()..].to_string();
                self.inside = true;
            }
            let end = self.buf.find(CALL_END).map_or(-1, |i| i as i64);
            let think = self.buf.find(THINK_END).map_or(-1, |i| i as i64);
            if end >= 0 && (think < 0 || think > end) {
                out.push_str(CALL_START);
                out.push('\n');
                out.push_str(&glm_call_body(&self.buf[..end as usize]));
                out.push('\n');
                out.push_str(CALL_END);
                self.buf = self.buf[end as usize + CALL_END.len()..].to_string();
                self.inside = false;
            } else if think >= 0 || self.buf.chars().count() > RCALL_MAX {
                out.push_str(CALL_START);
                self.inside = false;
            } else {
                return out;
            }
        }
    }

    pub fn flush(&mut self) -> String {
        let text = if self.inside {
            format!("{CALL_START}{}", self.buf)
        } else {
            std::mem::take(&mut self.buf)
        };
        self.buf = String::new();
        self.inside = false;
        text
    }
}

/// `frontend.py:1620` `function_end`: where a `<function=NAME>...</function>` at the
/// start of `text` ends; -1: not complete (or not in the call format).
pub fn function_end(text: &str) -> i64 {
    let s = lstrip(text);
    let mut pos = text.len() - s.len();
    if !s.starts_with(FUNC_START) {
        return -1;
    }
    let gt = match find_char_from(text, '>', pos) {
        Some(g) => g,
        None => return -1,
    };
    pos = gt + 1;
    loop {
        let rest = &text[pos..];
        let s = lstrip(rest);
        pos += rest.len() - s.len();
        if s.starts_with(PARAM_START) {
            let gt = match find_char_from(text, '>', pos) {
                Some(g) => g,
                None => return -1,
            };
            let name = text[pos..gt]
                .splitn(2, '=')
                .nth(1)
                .unwrap_or("")
                .trim()
                .to_string();
            let end = param_end(&text[gt + 1..], false, Some(&name), false, false);
            if end < 0 {
                return -1;
            }
            pos = gt + 1 + end as usize + close_len(&text[gt + 1..], end as usize);
        } else if s.starts_with(FUNC_END) {
            return (pos + FUNC_END.len()) as i64;
        } else {
            return -1;
        }
    }
}

/// `_Lenient._WORDS` + number reading: `json.loads(token)` for a bare word.
fn lenient_word(w: &str) -> Option<Value> {
    match w {
        "true" | "True" => Some(Value::Bool(true)),
        "false" | "False" => Some(Value::Bool(false)),
        "null" | "None" => Some(Value::Null),
        _ => None,
    }
}

/// `_Lenient._ESC`.
fn lenient_esc(e: char) -> Option<char> {
    match e {
        '"' => Some('"'),
        '\'' => Some('\''),
        '\\' => Some('\\'),
        '/' => Some('/'),
        'b' => Some('\u{8}'),
        'f' => Some('\u{c}'),
        'n' => Some('\n'),
        'r' => Some('\r'),
        't' => Some('\t'),
        _ => None,
    }
}

/// `frontend.py:1666` `_Lenient`: a JSON reader for the slips a model makes inside
/// an array or object argument (#4427). Char-indexed like Python.
struct Lenient {
    s: Vec<char>,
    i: usize,
    cut_ok: bool,
    cut: bool,
}

impl Lenient {
    fn new(text: &str) -> Lenient {
        Lenient {
            s: text.chars().collect(),
            i: 0,
            cut_ok: false,
            cut: false,
        }
    }

    fn peek(&mut self) -> char {
        let n = self.s.len();
        while self.i < n && matches!(self.s[self.i], ' ' | '\t' | '\r' | '\n') {
            self.i += 1;
        }
        if self.i < n {
            self.s[self.i]
        } else {
            '\0'
        }
    }

    fn string(&mut self) -> Result<String, String> {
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
                let e = if self.i < self.s.len() {
                    self.s[self.i]
                } else {
                    '\0'
                };
                if self.cut_ok
                    && (e == '\0'
                        || (e == 'u'
                            && self.s.len().saturating_sub(self.i + 1) < 4
                            && HEX_ANY
                                .is_match(&self.chars_at(self.i + 1))
                                .unwrap_or(false)))
                {
                    self.i = self.s.len();
                    self.cut = true;
                    return Ok(out);
                }
                if e == 'u'
                    && HEX4
                        .is_match(&self.chars_at(self.i + 1)[..4.min(self.s.len() - self.i - 1)])
                        .unwrap_or(false)
                {
                    let hex: String = self.s[self.i + 1..self.i + 5].iter().collect();
                    let cp = u32::from_str_radix(&hex, 16).map_err(|_| "bad escape".to_string())?;
                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                    self.i += 5;
                    continue;
                }
                match lenient_esc(e) {
                    Some(c) => out.push(c),
                    None => return Err("bad escape".to_string()),
                }
            } else {
                out.push(c);
            }
            self.i += 1;
        }
        if self.cut_ok {
            self.cut = true;
            return Ok(out);
        }
        Err("string not closed".to_string())
    }

    fn chars_at(&self, from: usize) -> String {
        self.s[from.min(self.s.len())..].iter().collect()
    }

    fn value(&mut self, depth: usize) -> Result<Value, String> {
        if depth > 64 {
            return Err("too deep".to_string());
        }
        let c = self.peek();
        if c == '{' {
            return self.obj(depth + 1).map(Value::Object);
        }
        if c == '[' {
            return self.arr(depth + 1).map(Value::Array);
        }
        if c == '"' || c == '\'' {
            return self.string().map(Value::String);
        }
        let rest = self.chars_at(self.i);
        let m = match LENIENT_TOKEN.find(&rest).ok().flatten() {
            Some(m) if m.start() == 0 => m,
            _ => return Err("no value".to_string()),
        };
        let word = m.as_str();
        self.i += word.chars().count();
        if let Some(v) = lenient_word(word) {
            return Ok(v);
        }
        serde_json::from_str::<Value>(word).map_err(|_| format!("no value: {word}"))
    }

    fn obj(&mut self, depth: usize) -> Result<Map<String, Value>, String> {
        self.i += 1;
        let mut out: Vec<(String, Value)> = Vec::new();
        loop {
            let c = self.peek();
            if c == '\0' || c == '}' {
                self.i += 1;
                return Ok(out.into_iter().collect());
            }
            if c == ',' {
                self.i += 1;
                continue;
            }
            if c != '"' && c != '\'' {
                return Err("object member".to_string());
            }
            let key = self.string()?;
            let p = self.peek();
            if p == ':' {
                self.i += 1;
                map_set(&mut out, key, self.value(depth)?);
            } else if p != ',' && p != '}' && p != '\0' {
                return Err("object member".to_string());
            }
        }
    }

    fn arr(&mut self, depth: usize) -> Result<Vec<Value>, String> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = self.peek();
            if c == '\0' || c == ']' {
                self.i += 1;
                return Ok(out);
            }
            if c == ',' {
                self.i += 1;
                continue;
            }
            out.push(self.value(depth)?);
            let p = self.peek();
            if p != ',' && p != ']' && p != '\0' {
                return Err("array element".to_string());
            }
        }
    }
}

/// `_JSON_FENCE.match(t)` at the start of the stripped text.
fn strip_fence(t: &str) -> String {
    let m = JSON_FENCE.find(t).ok().flatten();
    match m {
        Some(m) if m.start() == 0 => {
            let mut body = t[m.end()..].trim_end().to_string();
            if body.ends_with("```") {
                body.truncate(body.len() - 3);
            }
            body
        }
        _ => t.to_string(),
    }
}

/// `frontend.py:1782` `lenient_json`: the JSON array or object `text` was meant to
/// be; Err for anything else.
pub fn lenient_json(text: &str) -> Result<Value, String> {
    let mut t = text.trim();
    let fenced = strip_fence(t);
    if fenced != t {
        t = fenced.trim_end();
    }
    if !(t.starts_with('[') || t.starts_with('{')) || t.chars().count() > LENIENT_MAX {
        return Err("not an array or object".to_string());
    }
    let mut r = Lenient::new(t);
    let v = r.value(0)?;
    if !r
        .chars_at(r.i)
        .trim_matches(|c| {
            c == ']' || c == '}' || c == ')' || c == ' ' || c == '\t' || c == '\r' || c == '\n'
        })
        .is_empty()
    {
        return Err("text after the value".to_string());
    }
    Ok(v)
}

/// `frontend.py:1801` `cut_arguments`: the complete members of a `max_tokens`-cut
/// call's arguments (a string cut mid-value is kept to there).
pub fn cut_arguments(text: &str) -> Option<Value> {
    let t = text.trim();
    if !t.starts_with('{') || t.chars().count() > LENIENT_MAX {
        return None;
    }
    let mut r = Lenient::new(t);
    r.cut_ok = true;
    r.i = 1;
    let first = r.peek();
    if first != '\0' && first != '"' && first != '\'' {
        return None;
    }
    let mut out: Vec<(String, Value)> = Vec::new();
    loop {
        let c = r.peek();
        if c == '\0' || c == '}' {
            break;
        }
        if c == ',' {
            r.i += 1;
            continue;
        }
        if c != '"' && c != '\'' {
            break;
        }
        let step = (|| -> Result<(String, Value), String> {
            let key = r.string()?;
            if r.cut || r.peek() != ':' {
                return Err("cut".to_string());
            }
            r.i += 1;
            let value = r.value(0)?;
            Ok((key, value))
        })();
        let (key, value) = match step {
            Ok(v) => v,
            Err(_) => break,
        };
        if r.cut {
            if let Value::String(s) = value {
                map_set(&mut out, key, Value::String(s));
            }
            break;
        }
        if r.i >= t.chars().count() && !matches!(value, Value::String(_)) {
            break;
        }
        map_set(&mut out, key, value);
    }
    Some(Value::Object(out.into_iter().collect()))
}

/// `frontend.py:1659` `json_tool_call`: `{"name": N, "arguments": {...}}` of a
/// declared tool -> its call; anything else -> None.
pub fn json_tool_call(body: &str, schemas: &Map<String, Value>) -> Option<ToolCall> {
    let mut body = body.trim();
    let fenced = strip_fence(body);
    if fenced != body {
        body = &fenced;
    }
    let obj: Value = serde_json::from_str(body).ok()?;
    let obj = obj.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if !schemas.contains_key(name) {
        return None;
    }
    let empty = Value::Object(Map::new());
    let mut args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .unwrap_or(&empty);
    let parsed;
    if let Some(s) = args.as_str() {
        parsed = serde_json::from_str::<Value>(s).ok()?;
        args = &parsed;
    }
    if args.is_null() {
        return Some(ToolCall::new(name.to_string(), Map::new()));
    }
    Some(ToolCall::new(name.to_string(), args.as_object()?.clone()))
}

/// `frontend.py:1846` `_json_type`.
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() || n.as_f64().map(|f| f.fract() == 0.0).unwrap_or(false) {
                "integer"
            } else {
                "number"
            }
        }
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn types_of<'a>(values: impl Iterator<Item = &'a str>) -> HashSet<String> {
    let mut kinds: HashSet<String> = values.map(|s| s.to_string()).collect();
    if kinds.contains("number") {
        kinds.insert("integer".to_string());
    }
    kinds
}

/// `urllib.parse.unquote`: percent-decode as UTF-8.
fn unquote(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h = &bytes[i + 1..i + 3];
            match (hex_val(h[0]), hex_val(h[1])) {
                (Some(a), Some(b)) => {
                    out.push(a * 16 + b);
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn intersect(a: Option<HashSet<String>>, b: Option<HashSet<String>>) -> Option<HashSet<String>> {
    match (a, b) {
        (None, b) => b,
        (a, None) => a,
        (Some(a), Some(b)) => Some(a.intersection(&b).cloned().collect()),
    }
}

fn merge_hints(
    a: (Option<HashSet<String>>, Option<HashSet<String>>),
    b: (Option<HashSet<String>>, Option<HashSet<String>>),
) -> (Option<HashSet<String>>, Option<HashSet<String>>) {
    (intersect(a.0, b.0), intersect(a.1, b.1))
}

/// `frontend.py:1853` `_schema_hints`: upper bounds on JSON types and string
/// enum/const values; `(types, strings)`, `None` unconstrained.
fn schema_hints(
    schema: &Value,
    root: Option<&Value>,
    depth: usize,
    refs: &[String],
) -> (Option<HashSet<String>>, Option<HashSet<String>>) {
    if schema == &Value::Bool(false) {
        return (Some(HashSet::new()), Some(HashSet::new()));
    }
    let schema = match schema.as_object() {
        Some(o) => o,
        None => return (None, None),
    };
    if depth > 8 {
        return (None, None);
    }
    let mut root = root;
    if schema.contains_key("$id") {
        root = None; // a nested resource changes the base of its references
    }
    let t = schema.get("type");
    let types = match t {
        Some(Value::String(s)) => Some(types_of(std::iter::once(s.as_str()))),
        Some(Value::Array(list)) if list.iter().all(|x| x.is_string()) => {
            Some(types_of(list.iter().map(|x| x.as_str().unwrap())))
        }
        _ => None,
    };
    let mut hint = (types, None);
    for key in ["enum", "const"] {
        let values = if key == "enum" {
            schema.get("enum")
        } else if schema.contains_key("const") {
            Some(&schema["const"])
        } else {
            None
        };
        if let Some(Value::Array(values)) = values {
            let vt = types_of(values.iter().map(|v| json_type(v)));
            let vs: HashSet<String> = values
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
            hint = merge_hints(hint, (Some(vt), Some(vs)));
        }
    }
    if let Some(Value::String(ref_)) = schema.get("$ref") {
        if root.is_some()
            && !refs.iter().any(|r| r == ref_)
            && (ref_ == "#" || ref_.starts_with("#/"))
        {
            let mut target: Option<&Value> = root;
            if ref_ != "#" {
                let path = unquote(&ref_[2..]);
                for part in path.split('/') {
                    let part = part.replace("~1", "/").replace("~0", "~");
                    if let Some(t) = target.as_ref().and_then(|t| t.as_object()) {
                        let is_root = root
                            .unwrap()
                            .as_object()
                            .map(|r| std::ptr::eq(t, r))
                            .unwrap_or(false);
                        if is_root || !t.get("$id").map(|v| v.is_string()).unwrap_or(false) {
                            target = t.get(&part);
                        } else {
                            target = None;
                            break;
                        }
                    } else if let Some(list) = target.as_ref().and_then(|t| t.as_array()) {
                        let len_str = list.len().to_string();
                        if part.len() <= len_str.len()
                            && !part.is_empty()
                            && part.chars().all(|c| c.is_ascii_digit())
                            && part
                                .parse::<usize>()
                                .map(|p| p.to_string() == part && p < list.len())
                                .unwrap_or(false)
                        {
                            target = list
                                .get(part.parse::<usize>().unwrap())
                                .map(|v| v as &Value);
                        } else {
                            target = None;
                            break;
                        }
                    } else {
                        target = None;
                        break;
                    }
                }
            }
            let more = schema_hints(target.unwrap_or(&Value::Null), root, depth + 1, refs);
            hint = merge_hints(hint, more);
        }
    }
    for key in ["allOf", "anyOf", "oneOf"] {
        let branches = match schema.get(key) {
            Some(Value::Array(b)) => b,
            _ => continue,
        };
        let mut combined: (Option<HashSet<String>>, Option<HashSet<String>>) = if key == "allOf" {
            (None, None)
        } else {
            (Some(HashSet::new()), Some(HashSet::new()))
        };
        for branch in branches {
            let more = schema_hints(branch, root, depth + 1, refs);
            if key == "allOf" {
                combined = merge_hints(combined, more);
            } else {
                combined = (
                    match (combined.0, more.0) {
                        (Some(a), Some(b)) => Some(a.union(&b).cloned().collect()),
                        _ => None,
                    },
                    match (combined.1, more.1) {
                        (Some(a), Some(b)) => Some(a.union(&b).cloned().collect()),
                        _ => None,
                    },
                );
            }
        }
        hint = merge_hints(hint, combined);
    }
    hint
}

/// `frontend.py:1915` `_text_only`.
fn text_only(schema: &Value, root: Option<&Value>) -> bool {
    let (types, strings) = schema_hints(schema, root, 0, &[]);
    types
        .map(|t| t.len() == 1 && t.contains("string"))
        .unwrap_or(false)
        && strings.is_none()
}

/// `frontend.py:1921` `param_value`: restore parameter types, not validity.
fn param_value(text: &str, schema: &Value, root: Option<&Value>, notes: &mut Vec<String>) -> Value {
    let (types, strings) = schema_hints(schema, root, 0, &[]);
    if types
        .as_ref()
        .map(|t| t.len() == 1 && t.contains("string"))
        .unwrap_or(false)
        && (strings.is_none() || strings.as_ref().unwrap().contains(text))
    {
        return Value::String(text.to_string());
    }
    if types
        .as_ref()
        .map(|t| t.contains("boolean") && !t.contains("string"))
        .unwrap_or(false)
        && matches!(text.trim().to_lowercase().as_str(), "true" | "false")
    {
        return Value::Bool(text.trim().to_lowercase() == "true");
    }
    let value: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => {
            let ls = text.trim_start();
            if !(ls.starts_with('[') || ls.starts_with('{') || ls.starts_with('`'))
                || types
                    .as_ref()
                    .map(|t| t.contains("string"))
                    .unwrap_or(false)
            {
                return Value::String(text.to_string());
            }
            let value = match lenient_json(text) {
                Ok(v) => v,
                Err(_) => return Value::String(text.to_string()),
            };
            notes.push(format!(
                "a damaged JSON {} argument was read as written",
                if value.is_array() { "array" } else { "object" }
            ));
            return value;
        }
    };
    let kind = json_type(&value);
    if kind == "string"
        && types
            .as_ref()
            .map(|t| !t.is_empty() && t.iter().all(|x| x == "array" || x == "object"))
            .unwrap_or(false)
        && value
            .as_str()
            .map(|s| s.trim_start().starts_with('[') || s.trim_start().starts_with('{'))
            .unwrap_or(false)
    {
        return param_value(value.as_str().unwrap(), schema, root, notes);
    }
    if kind == "string"
        && strings.is_some()
        && (strings.as_ref().unwrap().contains(text)
            || !strings
                .as_ref()
                .unwrap()
                .contains(value.as_str().unwrap_or("")))
    {
        return Value::String(text.to_string());
    }
    if types
        .as_ref()
        .map(|t| t.contains("string"))
        .unwrap_or(false)
        && !types.as_ref().unwrap().contains(kind)
    {
        return Value::String(text.to_string());
    }
    value
}

/// `frontend.py:1963` `_nonstring_type`.
fn nonstring_type(schema: &Value, root: Option<&Value>) -> bool {
    match schema_hints(schema, root, 0, &[]).0 {
        Some(t) => !t.contains("string"),
        None => false,
    }
}

/// `frontend.py:1970` `_argument_value`: `Ok(None)` = JSON null, `Err(())` = `_SKIP`
/// (leave the parameter out).
fn argument_value(
    text: &str,
    schema: &Value,
    root: Option<&Value>,
    notes: &mut Vec<String>,
) -> Result<Option<Value>, ()> {
    let types = schema_hints(schema, root, 0, &[]).0;
    let s = text.trim();
    if types
        .as_ref()
        .map(|t| {
            !t.contains("string")
                && (s.is_empty() || matches!(s.to_lowercase().as_str(), "null" | "none"))
        })
        .unwrap_or(false)
    {
        return if types.unwrap().contains("null") {
            Ok(None)
        } else {
            Err(())
        };
    }
    Ok(Some(param_value(text, schema, root, notes)))
}

/// `frontend.py:1984` `_properties`.
fn properties(schema: Option<&Value>) -> Map<String, Value> {
    let params = schema.and_then(|s| s.get("parameters"));
    params
        .and_then(|p| p.get("properties"))
        .and_then(|p| p.as_object())
        .cloned()
        .unwrap_or_default()
}

/// `frontend.py:2004` `parse_tool_call`: the XML call form -> `ToolCall`.
pub fn parse_tool_call(
    body: &str,
    schema: Option<&Value>,
    notes: &mut Vec<String>,
    recover: bool,
) -> Result<ToolCall, String> {
    let body = body.trim();
    if !body.starts_with("<function=") || !body.contains('>') {
        return Err(format!("malformed tool call: {}", take_chars(body, 80)));
    }
    let gt = body.find('>').unwrap();
    let name = body["<function=".len()..gt].trim().to_string();
    let mut rest = &body[gt + 1..];
    let props = properties(schema);
    let root = schema.and_then(|s| s.get("parameters"));
    let mut args: Vec<(String, Value)> = Vec::new();
    if recover && rest.trim_start().starts_with('{') {
        let ls = rest.trim_start();
        if let Some((value, at)) = raw_decode_object(ls) {
            let tail = ls[at..].trim_start();
            if tail.is_empty() || tail.starts_with(FUNC_END) || tail.starts_with(CALL_END) {
                for (k, v) in value {
                    map_set(&mut args, k, v);
                }
                rest = "";
            }
        }
    }
    while let Some(at) = rest.find("<parameter=") {
        rest = &rest[at + "<parameter=".len()..];
        let pgt = match rest.find('>') {
            Some(g) => g,
            None => return Err(format!("malformed tool call: {}", take_chars(body, 80))),
        };
        let pname = &rest[..pgt];
        rest = &rest[pgt + 1..];
        let declared = props.get(pname).cloned().unwrap_or(Value::Null);
        let repeats = nonstring_type(&declared, root);
        let end = param_end(rest, true, Some(pname.trim()), true, repeats);
        let mut value = if end >= 0 {
            &rest[..end as usize]
        } else {
            rest
        };
        let emitted: Vec<String> = {
            let mut e: Vec<String> = args.iter().map(|(k, _)| k.trim().to_string()).collect();
            let p = pname.trim().to_string();
            if !e.contains(&p) {
                e.push(p);
            }
            e
        };
        let cut = if repeats {
            -1
        } else {
            leaked_boundary(value, Some(&props), &emitted)
        };
        if cut >= 0 {
            value = &value[..cut as usize];
            rest = &rest[cut as usize..];
        } else {
            rest = if end >= 0 {
                &rest[end as usize + close_len(rest, end as usize)..]
            } else {
                ""
            };
        }
        if value.starts_with('\n') {
            value = &value[1..];
        }
        if value.ends_with('\n') {
            value = &value[..value.len() - 1];
        }
        match argument_value(value, &declared, root, notes) {
            Ok(Some(v)) => map_set(&mut args, pname.to_string(), v),
            Ok(None) => map_set(&mut args, pname.to_string(), Value::Null),
            Err(()) => {}
        }
    }
    if recover && unwrap_arguments(&args, &props) {
        let inner = map_get(&args, "arguments")
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        args = inner.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    }
    Ok(ToolCall::new(name, args.into_iter().collect()))
}

/// `frontend.py:2046` `unwrap_arguments`.
fn unwrap_arguments(args: &[(String, Value)], props: &Map<String, Value>) -> bool {
    args.len() == 1
        && args[0].0 == "arguments"
        && args[0].1.is_object()
        && !props.contains_key("arguments")
}

/// `frontend.py:2190` `OutputParser`: incremental parser of the model's text.
pub struct OutputParser {
    pub state: String,
    pub buf: String,
    lead: bool,
    schemas: Map<String, Value>,
    deferred: bool,
    declared_only: bool,
    aliases: std::collections::HashMap<String, String>,
    pub unread: usize,
    unread_names: Vec<String>,
    stream_tools: bool,
    pending: Vec<(String, Option<ToolCall>)>,
    rescued: usize,
    pub notes: Vec<String>,
    after_think: bool,
    stray_think: usize,
    refused: usize,
    fence: String,
    line_parts: Vec<String>,
    line_blocks: Option<Vec<String>>,
    ticks: usize,
    prev_blank: bool,
    indented: bool,
    recover: bool,
    bare: bool,
    rbare: bool,
    dialect_call: bool,
    dialect_wrapped: bool,
    batch: bool,
    final_: bool,
    held: String,
    call_end_checked: i64,
    function_end_checked: i64,
    scan_parts: Vec<String>,
    sp: usize,
    ss: String,
    scall: Option<ToolCall>,
    sfirst: bool,
    sval_started: bool,
    sprops: Map<String, Value>,
    sroot: Option<Value>,
    spname: String,
    sraw_pname: String,
    sheld: Vec<(String, Value)>,
    svstart: usize,
    semitted: HashSet<String>,
}

impl OutputParser {
    /// `OutputParser.__init__` (:2215).
    pub fn new(
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        recover: bool,
        declared_only: bool,
        deferred: bool,
    ) -> OutputParser {
        let mut schemas = Map::new();
        for t in tools.unwrap_or(&[]) {
            if let Some(o) = t.as_object() {
                if let Some(Value::String(n)) = o.get("name") {
                    schemas.insert(n.clone(), Value::Object(o.clone()));
                }
            }
        }
        let mut aliases: std::collections::HashMap<String, std::collections::HashSet<String>> =
            std::collections::HashMap::new();
        let names: Vec<String> = schemas.keys().cloned().collect();
        for name in &names {
            if let Some(dot) = name.rfind('.') {
                let namespace = &name[..dot];
                let member = &name[dot + 1..];
                for alias in [
                    format!("{namespace}__{member}"),
                    format!("{namespace}={member}"),
                    format!("{namespace}_{member}"),
                    member.to_string(),
                ] {
                    aliases.entry(alias).or_default().insert(name.clone());
                }
            }
        }
        for name in &names {
            if name.contains("__") {
                aliases
                    .entry(name.replace("__", "_"))
                    .or_default()
                    .insert(name.clone());
                let last = name.rsplit("__").next().unwrap_or("");
                if !last.is_empty() {
                    aliases
                        .entry(last.to_string())
                        .or_default()
                        .insert(name.clone());
                }
            }
        }
        for name in &names {
            if !name.is_empty() {
                for prefix in ["tools.", "functions.", "default_api."] {
                    aliases
                        .entry(format!("{prefix}{name}"))
                        .or_default()
                        .insert(name.clone());
                }
            }
        }
        let aliases: std::collections::HashMap<String, String> = aliases
            .into_iter()
            .filter(|(alias, names)| names.len() == 1 && !schemas.contains_key(alias))
            .map(|(alias, names)| (alias, names.into_iter().next().unwrap()))
            .collect();
        let mut p = OutputParser {
            state: if thinking {
                "reasoning".into()
            } else {
                "content".into()
            },
            buf: String::new(),
            lead: false,
            schemas,
            deferred,
            declared_only,
            aliases,
            unread: 0,
            unread_names: Vec::new(),
            stream_tools,
            pending: Vec::new(),
            rescued: 0,
            notes: Vec::new(),
            after_think: false,
            stray_think: 0,
            refused: 0,
            fence: String::new(),
            line_parts: Vec::new(),
            line_blocks: None,
            ticks: 0,
            prev_blank: false,
            indented: false,
            recover,
            bare: false,
            rbare: false,
            dialect_call: false,
            dialect_wrapped: false,
            batch: false,
            final_: false,
            held: String::new(),
            call_end_checked: 0,
            function_end_checked: 0,
            scan_parts: Vec::new(),
            sp: 0,
            ss: "name".into(),
            scall: None,
            sfirst: true,
            sval_started: false,
            sprops: Map::new(),
            sroot: None,
            spname: String::new(),
            sraw_pname: String::new(),
            sheld: Vec::new(),
            svstart: 0,
            semitted: HashSet::new(),
        };
        p.reset_scan();
        p
    }

    /// `self.buf[p]` would open a call: at the start of a line, outside a code fence
    /// and inline code.
    fn ok_at(&mut self, p: usize) -> bool {
        let snap = self.snap();
        let prefix = self.buf[..p].to_string();
        self.track(&prefix);
        let ok = self.opener_ok();
        self.restore(snap);
        ok
    }

    /// `self.buf[p]` would open a call as `<tool_call>` does: in the reasoning at
    /// the start of a line outside code, in the answer anywhere outside code.
    fn opens_at(&mut self, p: usize) -> bool {
        if self.state == "reasoning" {
            return self.ok_at(p);
        }
        let snap = self.snap();
        let prefix = self.buf[..p].to_string();
        self.track(&prefix);
        let ok = !self.in_code();
        self.restore(snap);
        ok
    }

    /// #5276: `<toolcall>` / `<tool-call>` followed by `<function=NAME>` of a
    /// declared tool is `<tool_call>`. Returns the tail of an opener still arriving.
    fn opener(&mut self) -> Option<String> {
        let buf = self.buf.clone();
        if !buf.contains("<tool") {
            return None;
        }
        let mut pos = 0usize;
        let mut out = String::new();
        for m in MISSPELT_OPEN.captures_iter(&buf).filter_map(|c| c.ok()) {
            let start = m.get(0).unwrap().start();
            let end = m.get(0).unwrap().end();
            let name = m.get(2).unwrap().as_str().trim().to_string();
            let name = self.aliases.get(&name).cloned().unwrap_or(name);
            if self.schemas.contains_key(&name) && self.opens_at(start) {
                out.push_str(&buf[pos..start]);
                out.push_str(CALL_START);
                out.push_str(m.get(1).unwrap().as_str());
                out.push_str(FUNC_START);
                out.push_str(m.get(2).unwrap().as_str());
                out.push('>');
                pos = end;
            }
        }
        let buf = out + &buf[pos..];
        let mut tail: Option<String> = None;
        if let Some(m) = MISSPELT_PART.captures(&buf).ok().flatten() {
            tail = Some(m.get(0).unwrap().as_str().to_string());
        }
        if tail.is_none() {
            // the opener itself still arriving: a prefix of `<toolcall>`
            let nchars = buf.chars().count().min(11);
            for k in (6..=nchars).rev() {
                let sfx = &buf[char_suffix_start(&buf, k)..];
                if ("<toolcall>".starts_with(sfx) || "<tool-call>".starts_with(sfx))
                    && sfx != "<tool_"
                {
                    tail = Some(sfx.to_string());
                    break;
                }
            }
        }
        if let Some(t) = tail {
            let cut = buf.len() - t.len();
            self.buf = buf[..cut].to_string();
            return Some(t);
        }
        self.buf = buf;
        None
    }

    /// #3075: may a call for `name` be a call?
    fn callable(&self, name: &str) -> bool {
        if self.schemas.is_empty() {
            return !self.declared_only;
        }
        self.schemas.contains_key(name) || self.aliases.contains_key(name) || self.deferred
    }

    /// #3441: `after` opens a call in a drifted form naming a declared tool.
    fn loose_open(&self, after: &str) -> LooseOpen {
        if let Some(c) = LOOSE_OPEN.captures(after).ok().flatten() {
            if c.get(0).unwrap().start() == 0 {
                let name = c.get(1).unwrap().as_str();
                return if self.callable(name) {
                    LooseOpen::Open(name.to_string(), c.get(0).unwrap().end())
                } else {
                    LooseOpen::No
                };
            }
        }
        if after.contains('>') || after.contains('\n') || !after.starts_with('<') {
            return LooseOpen::No;
        }
        if LOOSE_PART.is_match(after).unwrap_or(false) {
            let bare = after[1..].trim().trim_start_matches('=').trim();
            if after[1..].trim_start().starts_with('=')
                || after[1..].trim_start().starts_with("function")
            {
                return LooseOpen::Wait;
            }
            if self
                .schemas
                .keys()
                .chain(self.aliases.keys())
                .any(|k| k.starts_with(bare))
            {
                return LooseOpen::Wait;
            }
        }
        LooseOpen::No
    }

    /// recover: what a `<tool_call>` followed by `after` opens.
    fn follower(&self, after: &str) -> &'static str {
        if after.starts_with(FUNC_START) {
            return "call";
        }
        if after.starts_with(PARAM_START) {
            let gt = after.find('>');
            match gt {
                None => return if after.contains('\n') { "text" } else { "wait" },
                Some(g) => {
                    return if self.schemas.contains_key(&after[PARAM_START.len()..g]) {
                        "param"
                    } else {
                        "text"
                    };
                }
            }
        }
        if after.starts_with('{') {
            return if self.schemas.is_empty() {
                "text"
            } else {
                "json"
            };
        }
        if after.starts_with("```") || (!after.is_empty() && "```".starts_with(after)) {
            // #2037: the JSON call inside a Markdown fence
            if let Some(m) = JSON_FENCE.captures(after).ok().flatten() {
                let m = m.get(0).unwrap();
                if m.start() == 0 {
                    let rest = &after[m.end()..];
                    if rest.starts_with('{') {
                        return if self.schemas.is_empty() {
                            "text"
                        } else {
                            "json"
                        };
                    }
                    return if rest.is_empty() { "wait" } else { "text" };
                }
            }
            return if after.contains('\n') { "text" } else { "wait" };
        }
        if after.is_empty() || FUNC_START.starts_with(after) || PARAM_START.starts_with(after) {
            return "wait";
        }
        "text"
    }

    /// recover: the first `<function=` in buf that opens a call without the wrapper
    /// -> (position, decided); (-1, false) for none.
    fn bare_opener(&mut self) -> (i64, bool) {
        let mut p = match self.buf.find(FUNC_START) {
            Some(p) => p as i64,
            None => return (-1, false),
        };
        while p >= 0 {
            if self.ok_at(p as usize) {
                let gt = find_char_from(&self.buf, '>', p as usize)
                    .map(|g| g as i64)
                    .unwrap_or(-1);
                let raw_name = if gt >= 0 {
                    self.buf[p as usize + FUNC_START.len()..gt as usize].to_string()
                } else {
                    self.buf[p as usize + FUNC_START.len()..].to_string()
                };
                let name = raw_name.trim().to_string();
                let name = self.aliases.get(&name).cloned().unwrap_or(name);
                if gt < 0 && FULL_NAME.is_match(&raw_name).unwrap_or(false) {
                    return (p, false);
                }
                if gt >= 0 && self.schemas.contains_key(&name) {
                    return (p, true);
                }
            }
            p = match find_from(&self.buf, FUNC_START, p as usize + 1) {
                Some(p) => p as i64,
                None => return (-1, false),
            };
        }
        (-1, false)
    }

    /// recover: Claude's `<tool_call><invoke name=T>` dialect rewritten to the
    /// XeStrata call form (only declared tools).
    fn rewrite_dialect(&mut self) {
        if !self.recover || self.schemas.is_empty() {
            return;
        }
        let mut text = self.buf.clone();
        if !text.contains(FUNCTION_CALLS_START)
            && !text.contains(FUNCTION_CALLS_END)
            && !text.contains("<invoke name=")
            && !text.contains("<parameter name=")
            // frontend.py:2388: the guard tests the invoke closer (9 bytes,
            // INVOKE_END), not the 11-byte FUNC_END.
            && !text.contains(INVOKE_END)
        {
            return;
        }
        let had_start = text.contains(FUNCTION_CALLS_START);
        let had_end = text.contains(FUNCTION_CALLS_END);
        let wrapped = had_start || had_end;
        if wrapped {
            text = text.replace(FUNCTION_CALLS_START, CALL_START);
            text = text.replace(FUNCTION_CALLS_END, CALL_END);
        }
        let schemas = &self.schemas;
        let aliases = &self.aliases;
        let callable = |name: &str| -> bool {
            schemas.contains_key(name) || aliases.contains_key(name) || self.deferred
        };
        let mut out = String::new();
        let mut last = 0usize;
        for m in INVOKE_OPEN.captures_iter(&text).filter_map(|c| c.ok()) {
            let whole = m.get(0).unwrap();
            out.push_str(&text[last..whole.start()]);
            let name = m.get(2).unwrap().as_str();
            if callable(name) {
                out.push_str(m.get(1).unwrap().as_str());
                out.push_str(FUNC_START);
                out.push_str(name);
                out.push('>');
            } else {
                out.push_str(whole.as_str());
            }
            last = whole.end();
        }
        out.push_str(&text[last..]);
        text = out;
        // frontend.py:2398 `text.replace("</function>", "</function>")`: the needle is the
        // invoke closer INVOKE_END (9 bytes, const_bytes:43 — a `</in`+`voke>` split omitted
        // `fu`, so the replace never fired and the raw dialect tag leaked into content);
        // the replacement is the 11-byte FUNC_END.
        text = text.replace(INVOKE_END, FUNC_END);
        text = PARAM_NAME_SUB
            .replace_all(&text, |caps: &fancy_regex::Captures| {
                // frontend.py:2399 r'<parameter=\1>': the closing '>' is part of the
                // replacement; without it the parameter name swallows the whole body.
                // frontend.py:2400 r'<parameter=\1>': the closing bracket is part of
                // the replacement; without it the parameter name swallows the body up to
                // the next bracket (the parameter closer).
                format!("{PARAM_START}{}", caps.get(1).unwrap().as_str()) + CLOSE_BRACKET
            })
            .into_owned();
        let _ = wrapped;
        self.dialect_wrapped |= had_start;
        self.dialect_call = true;
        self.buf = text;
    }

    /// reasoning の中の宣言済み工具の裸の `<function=NAME>` を (位置, 決定済み) で返す。
    fn bare_in_reasoning(&mut self) -> Option<(i64, bool)> {
        let (b, decided) = self.bare_opener();
        if b >= 0 {
            Some((b, decided))
        } else {
            None
        }
    }

    /// The current line materialized (`line` property).
    fn line(&mut self) -> String {
        if self.line_blocks.is_some() {
            let blocks = self.line_blocks.take().unwrap();
            let mut joined = blocks.join("");
            joined.push_str(&self.line_parts.join(""));
            self.line_parts = vec![joined.clone()];
            joined
        } else if self.line_parts.len() > 1 {
            self.line_parts = vec![self.line_parts.join("")];
            self.line_parts[0].clone()
        } else {
            self.line_parts.first().cloned().unwrap_or_default()
        }
    }

    fn set_line(&mut self, text: &str) {
        self.line_parts = if text.is_empty() {
            Vec::new()
        } else {
            vec![text.to_string()]
        };
        self.line_blocks = None;
    }

    /// Follow the reasoning text that has gone out: the open code fence, the current
    /// line, and the backticks of the current paragraph.
    fn track(&mut self, text: &str) -> String {
        if !text.contains('\n') {
            if !text.is_empty() {
                self.line_parts.push(text.to_string());
                if self.line_parts.len() == 64 {
                    if self.line_blocks.is_none() {
                        self.line_blocks = Some(Vec::new());
                    }
                    let joined = self.line_parts.join("");
                    self.line_blocks.as_mut().unwrap().push(joined);
                    self.line_parts.clear();
                }
            }
            return text.to_string();
        }
        let parts: Vec<&str> = text.split('\n').collect();
        let n = parts.len();
        for (k, part) in parts.iter().enumerate() {
            if k < n - 1 {
                let has = !self.line_parts.is_empty() || self.line_blocks.is_some();
                let line = if has {
                    format!("{}{}", self.line(), part)
                } else {
                    part.to_string()
                };
                self.line_parts.clear();
                self.line_blocks = None;
                let s = line.trim_start();
                let was_fenced = !self.fence.is_empty();
                if !self.fence.is_empty() {
                    // #4702: a fence is closed only by a line of at least as many of
                    // the same character as opened it (CommonMark)
                    let fc = self.fence.chars().next().unwrap();
                    let run = s.chars().take_while(|c| *c == fc).count();
                    if run >= self.fence.chars().count() {
                        self.fence = String::new();
                    }
                } else if (s.starts_with("```") || s.starts_with("~~~"))
                    && !s[3..].contains(&s[..3])
                {
                    let fc = s.chars().next().unwrap();
                    self.fence = std::iter::repeat(fc)
                        .take(s.chars().take_while(|c| *c == fc).count())
                        .collect();
                } else if s.is_empty() {
                    self.ticks = 0;
                } else if self.ticks % 2 == 1 {
                    self.ticks = (self.ticks + line.matches('`').count()) % 2;
                } else {
                    // 1 行の孤立した backtick でその後の tool call が全部引用扱いにならないようにする
                    let last = line.rfind('`');
                    let rest = last.map(|l| line[l + 1..].trim()).unwrap_or("");
                    let first = rest.chars().next().map(|c| c.to_string());
                    self.ticks = if line.matches('`').count() % 2 == 1
                        && (rest.is_empty() || first.as_deref() == Some("<"))
                    {
                        1
                    } else {
                        0
                    };
                }
                // #4703: an indented (4 spaces or a tab) code block starts after a blank line
                if was_fenced || !self.fence.is_empty() {
                    self.prev_blank = false;
                    self.indented = false;
                } else if s.is_empty() {
                    self.prev_blank = true;
                } else if line.starts_with("    ") || line.starts_with('\t') {
                    self.indented = self.prev_blank || self.indented;
                    self.prev_blank = false;
                } else {
                    self.prev_blank = false;
                    self.indented = false;
                }
            } else if !part.is_empty() {
                self.line_parts.push(part.to_string());
            }
        }
        text.to_string()
    }

    fn opener_ok(&mut self) -> bool {
        self.fence.is_empty()
            && self.line().trim().is_empty()
            && self.ticks % 2 == 0
            && !self.in_indented_block()
    }

    fn in_indented_block(&mut self) -> bool {
        (self.prev_blank || self.indented)
            && (self.line().starts_with("    ") || self.line().starts_with('\t'))
    }

    fn snap(&mut self) -> (String, String, usize, bool, bool) {
        let l = self.line();
        (
            self.fence.clone(),
            l,
            self.ticks,
            self.prev_blank,
            self.indented,
        )
    }

    fn restore(&mut self, snap: (String, String, usize, bool, bool)) {
        self.fence = snap.0;
        self.set_line(&snap.1);
        self.ticks = snap.2;
        self.prev_blank = snap.3;
        self.indented = snap.4;
    }

    fn reset_track(&mut self) {
        self.fence = String::new();
        self.set_line("");
        self.ticks = 0;
        self.prev_blank = false;
        self.indented = false;
    }

    fn in_code(&mut self) -> bool {
        let l = self.line();
        !self.fence.is_empty()
            || (self.ticks + l.matches('`').count()) % 2 == 1
            || self.in_indented_block()
    }

    /// #537: the `</think>` at buf[i] is the model quoting the tag, not the end.
    /// `Ok(false)`/`Ok(true)`, `Err(())` while the character after the tag has not
    /// arrived (Python's None).
    fn quoted_think_end(&mut self, i: usize) -> Result<bool, ()> {
        let before = if i > 0 {
            self.buf[..i].chars().last().unwrap()
        } else {
            let l = self.line();
            match l.chars().last() {
                Some(c) => c,
                None => '\0', // self.line[-1:] == ""
            }
        };
        if before != '"' && before != '\'' && before != '`' {
            return Ok(false);
        }
        let after = &self.buf[i + THINK_END.len()..];
        if after.is_empty() {
            return Err(());
        }
        Ok(after.chars().next().unwrap() != '\r' && after.chars().next().unwrap() != '\n')
    }

    /// #4077: where buf has a `</think>` at the start of a line in the answer of a
    /// turn whose reasoning already ended at one; -1 for none.
    fn stray_think_at(&mut self) -> i64 {
        let mut k = match self.buf.find(THINK_END) {
            Some(k) => k as i64,
            None => return -1,
        };
        while k >= 0 {
            let before = self.buf[..k as usize].to_string();
            let start = match before.rfind('\n') {
                Some(n) => before[n + 1..].to_string(),
                None => format!("{}{}", self.line(), before),
            };
            if start.trim().is_empty() {
                return k;
            }
            k = match find_from(&self.buf, THINK_END, k as usize + 1) {
                Some(k) => k as i64,
                None => return -1,
            };
        }
        -1
    }

    /// Settle the calls waiting in pending: events for real calls, or all of it
    /// back as reasoning text.
    fn release(&mut self, deliver: bool) -> Vec<Event> {
        let mut out = Vec::new();
        for (raw, call) in std::mem::take(&mut self.pending) {
            if let Some(c) = call {
                if deliver {
                    out.push(Event::call("tool_call", c));
                    self.rescued += 1;
                } else {
                    self.refused += 1;
                    if !raw.is_empty() {
                        let t = self.track(&raw);
                        out.push(Event::text("reasoning", t));
                    }
                }
            } else if !raw.is_empty() {
                let t = self.track(&raw);
                out.push(Event::text("reasoning", t));
            }
        }
        out
    }

    fn reset_scan(&mut self) {
        self.call_end_checked = 0;
        self.function_end_checked = 0;
        self.scan_parts.clear();
        self.sp = 0;
        self.ss = "name".into();
        self.scall = None;
        self.sfirst = true;
        self.sval_started = false;
        self.sprops = Map::new();
        self.sroot = None;
        self.spname = String::new();
        self.sraw_pname = String::new();
        self.sheld = Vec::new();
        self.svstart = 0;
        self.semitted = HashSet::new();
    }

    /// Put the compacted call text back before a structural walk or the final parse.
    fn restore_scan_body(&mut self) {
        if self.scan_parts.is_empty() {
            return;
        }
        let prefix: String = self.scan_parts.iter().map(|s| s.as_str()).collect();
        let shift = prefix.len();
        self.buf = format!("{prefix}{}", self.buf);
        self.sp += shift;
        if self.ss == "str" && self.sval_started {
            self.svstart += shift;
        }
        if self.call_end_checked >= 0 {
            self.call_end_checked += shift as i64;
        }
        if self.function_end_checked >= 0 {
            self.function_end_checked += shift as i64;
        }
        self.scan_parts.clear();
    }
}

enum LooseOpen {
    Open(String, usize),
    Wait,
    No,
}

const PARAM_FIND_RE: &str = r"<parameter=\s*([^<>\s]+?)\s*>";
static PARAM_FIND: LazyLock<Regex> = LazyLock::new(|| re(PARAM_FIND_RE));

impl OutputParser {
    /// Move consumed call text out of the string that grows on every token.
    fn compact_scan_body(&mut self) {
        if self.sp < 4096 {
            return;
        }
        let cut = self.sp;
        self.scan_parts.push(self.buf[..cut].to_string());
        self.buf = self.buf[cut..].to_string();
        self.sp = 0;
        if self.ss == "str" && self.sval_started {
            self.svstart = self.svstart.saturating_sub(cut);
        }
        if self.call_end_checked >= 0 {
            self.call_end_checked = (self.call_end_checked - cut as i64).max(0);
        }
        if self.function_end_checked >= 0 {
            self.function_end_checked = (self.function_end_checked - cut as i64).max(0);
        }
    }

    /// Run the full function walk only when newly appended text contains a possible closer.
    fn function_end_walk(&mut self) -> i64 {
        let start = (self.function_end_checked - FUNC_END.len() as i64 + 1).max(0) as usize;
        if find_from(&self.buf, FUNC_END, start).is_none() {
            self.function_end_checked = self.buf.len() as i64;
            return -1;
        }
        self.restore_scan_body();
        let end = function_end(&self.buf);
        self.function_end_checked = if end >= 0 { -1 } else { self.buf.len() as i64 };
        end
    }

    /// The `</tool_call>` of a wrapped call, searched only in newly appended text.
    fn wrapped_call_end(&mut self) -> i64 {
        if self.call_end_checked >= 0 {
            let start = (self.call_end_checked - CALL_END.len() as i64 + 1).max(0) as usize;
            if find_from(&self.buf, CALL_END, start).is_none() {
                self.call_end_checked = self.buf.len() as i64;
                return -1;
            }
        }
        self.restore_scan_body();
        let end = call_end(&self.buf, self.final_, true);
        let pending = end < 0 && !self.final_ && call_end(&self.buf, true, true) >= 0;
        self.call_end_checked = if end >= 0 || pending {
            -1
        } else {
            self.buf.len() as i64
        };
        end
    }

    /// Advance the streaming view of the call body in buf (see stream_tools).
    fn scan(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            let rest: String = self.buf[self.sp..].to_string();
            if self.ss == "name" {
                let a = rest.find("<function=").map(|a| a as i64).unwrap_or(-1);
                let b = if a >= 0 {
                    find_char_from(&rest, '>', a as usize + 10)
                        .map(|b| b as i64)
                        .unwrap_or(-1)
                } else {
                    -1
                };
                if b < 0 {
                    return out;
                }
                let raw_name = &rest[a as usize + 10..b as usize];
                let trimmed = raw_name.trim().to_string();
                let name = self
                    .aliases
                    .get(&trimmed)
                    .cloned()
                    .unwrap_or(trimmed.clone());
                if raw_name != trimmed && !self.schemas.contains_key(&name) {
                    return out;
                }
                self.scall = Some(ToolCall::new(name.clone(), Map::new()));
                let tool = self.schemas.get(&name).cloned();
                self.sprops = properties(tool.as_ref());
                self.sroot = tool.as_ref().and_then(|t| t.get("parameters")).cloned();
                out.push(Event::call("tool_start", self.scall.clone().unwrap()));
                scan_args(&mut out, self.scall.clone(), "{");
                self.sp += b as usize + 1;
                self.ss = "between".into();
            } else if self.ss == "between" {
                let stripped = rest.trim_start();
                self.sp += rest.len() - stripped.len();
                if self.recover && stripped.starts_with('{') {
                    let (value, used) = match raw_decode_object(stripped) {
                        Some(v) => v,
                        None => return out,
                    };
                    let tail = stripped[used..].trim_start();
                    if tail.is_empty() || tail.starts_with(FUNC_END) || FUNC_END.starts_with(tail) {
                        for (k, v) in value {
                            map_set(&mut self.sheld, k, v);
                        }
                        self.sp += used;
                        self.ss = "between".into();
                        continue;
                    }
                    return out;
                }
                if stripped.starts_with("<parameter=") {
                    let b = match stripped.find('>') {
                        Some(b) => b,
                        None => return out,
                    };
                    let pname = stripped[11..b].to_string();
                    self.spname = pname.clone();
                    self.sraw_pname = pname.clone();
                    self.semitted.insert(pname.trim().to_string());
                    self.sp += b + 1;
                    let declared = self.sprops.get(&pname).cloned().unwrap_or(Value::Null);
                    let held = nonstring_type(&declared, self.sroot.as_ref())
                        || (self.recover && pname.trim() == "arguments");
                    if !held {
                        let key = json_dumps_str(&pname, true);
                        scan_args(
                            &mut out,
                            self.scall.clone(),
                            &format!("{}{key}:", if self.sfirst { "" } else { "," }),
                        );
                        self.sfirst = false;
                    }
                    if text_only(&declared, self.sroot.as_ref()) {
                        scan_args(&mut out, self.scall.clone(), "\"");
                        self.ss = "str".into();
                        self.sval_started = false;
                    } else {
                        // a declared non-string is held until the call closes, so a later write wins
                        self.ss = "raw".into();
                    }
                } else if stripped.starts_with("</function>") {
                    self.sp += FUNC_END.len();
                    self.ss = "function_done".into();
                } else {
                    return out; // a tag still arriving (or trailing text): wait
                }
            } else if self.ss == "str" {
                if !self.sval_started {
                    if rest.is_empty() {
                        return out;
                    }
                    if rest.starts_with('\n') {
                        self.sp += 1;
                    }
                    self.sval_started = true;
                    self.svstart = self.sp;
                }
                let value_buf = self.buf[self.svstart..].to_string();
                let rest: String = self.buf[self.sp..].to_string();
                let end = if value_buf.contains(PARAM_END) {
                    let e = param_end(
                        &value_buf,
                        self.final_,
                        Some(self.spname.trim()),
                        true,
                        false,
                    );
                    if e >= 0 {
                        e - (self.sp - self.svstart) as i64
                    } else {
                        e
                    }
                } else {
                    -1
                };
                let cut = leaked_boundary(
                    &value_buf,
                    Some(&self.sprops),
                    &self.semitted.iter().cloned().collect::<Vec<String>>(),
                ) - (self.sp - self.svstart) as i64;
                let mut end = end;
                if end == -1 && cut >= 0 {
                    // the quoted-open gate skipped every close, yet the boundary the
                    // model meant sits in the value: end the string at that close.
                    end = cut;
                }
                if end >= 0 {
                    if cut >= 0 && cut < end {
                        let mut value = rest[..cut as usize].to_string();
                        if value.ends_with('\n') {
                            value.pop();
                        }
                        scan_args(
                            &mut out,
                            self.scall.clone(),
                            &format!("{}\"", json_escape(&value, true)),
                        );
                        self.sp += cut as usize + PARAM_END.len();
                        self.ss = "between".into();
                        continue;
                    }
                    let mut value = rest[..end as usize].to_string();
                    if value.ends_with('\n') {
                        value.pop();
                    }
                    scan_args(
                        &mut out,
                        self.scall.clone(),
                        &format!("{}\"", json_escape(&value, true)),
                    );
                    self.sp += end as usize + close_len(&rest, end as usize);
                    self.ss = "between".into();
                    continue;
                }
                // an undecided </parameter> (-2) is held from its start; so is a
                // </function>; so is a close the gate skipped (-1) while the next
                // parameter's open tag is still arriving (_leak_arriving).
                let mut safe: i64 = if end == -2 || (end == -1 && leak_arriving(&value_buf)) {
                    rest.find(PARAM_END).map_or(0, |i| i as i64)
                } else {
                    // `hold` counts bytes; Python's `len(rest)` counts characters, so the
                    // subtraction has to use `rest.len()` here.
                    (rest.len() - self.hold(&rest, &[PARAM_END, FUNC_END])) as i64
                };
                let f = rest.find(FUNC_END).map_or(-1, |i| i as i64);
                if f >= 0 {
                    safe = safe.min(f);
                }
                if safe > 0 && rest.as_bytes()[safe as usize - 1] == b'\n' {
                    safe -= 1;
                }
                if safe > 0 {
                    scan_args(
                        &mut out,
                        self.scall.clone(),
                        &json_escape(&rest[..safe as usize], true),
                    );
                    self.sp += safe as usize;
                }
                return out;
            } else if self.ss == "raw" {
                let declared = self
                    .sprops
                    .get(&self.spname)
                    .cloned()
                    .unwrap_or(Value::Null);
                let end = param_end(
                    &rest,
                    self.final_,
                    Some(self.spname.trim()),
                    true,
                    nonstring_type(&declared, self.sroot.as_ref()),
                );
                if end < 0 {
                    return out;
                }
                let mut value = rest[..end as usize].to_string();
                if value.starts_with('\n') {
                    value = value[1..].to_string();
                }
                if value.ends_with('\n') {
                    value.pop();
                }
                let v =
                    match argument_value(&value, &declared, self.sroot.as_ref(), &mut Vec::new()) {
                        Ok(v) => v,
                        Err(()) => None,
                    };
                let skip = argument_value(&value, &declared, self.sroot.as_ref(), &mut Vec::new())
                    .is_err();
                if nonstring_type(&declared, self.sroot.as_ref())
                    || (self.recover && self.sraw_pname.trim() == "arguments")
                {
                    if !skip {
                        map_set(
                            &mut self.sheld,
                            self.sraw_pname.clone(),
                            v.unwrap_or(Value::Null),
                        );
                    }
                } else if !skip {
                    scan_args(
                        &mut out,
                        self.scall.clone(),
                        &serde_json::to_string(&v.unwrap_or(Value::Null)).unwrap(),
                    );
                }
                self.sp += end as usize + close_len(&rest, end as usize);
                self.ss = "between".into();
            } else {
                return out;
            }
        }
    }

    /// Close streamed JSON only after its call boundary has been confirmed.
    fn close_scan(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.scall.is_none() || self.ss == "done" {
            return out;
        }
        let mut tail = String::new();
        if self.ss == "str" {
            tail.push('"');
        } else if self.ss == "raw" {
            let declared = self
                .sprops
                .get(&self.spname)
                .cloned()
                .unwrap_or(Value::Null);
            let body = self.buf[self.sp..].trim_matches('\n').to_string();
            let res = argument_value(&body, &declared, self.sroot.as_ref(), &mut Vec::new());
            let skip = res.is_err();
            let v = res.unwrap_or(None).unwrap_or(Value::Null);
            if nonstring_type(&declared, self.sroot.as_ref())
                || (self.recover && self.sraw_pname.trim() == "arguments")
            {
                if !skip {
                    map_set(&mut self.sheld, self.sraw_pname.clone(), v);
                }
            } else if !skip {
                tail.push_str(&serde_json::to_string(&v).unwrap());
            }
        }
        let mut held = std::mem::take(&mut self.sheld);
        if self.recover && self.sfirst && unwrap_arguments(&held, &self.sprops) {
            held = map_get(&held, "arguments")
                .unwrap()
                .as_object()
                .unwrap()
                .clone()
                .into_iter()
                .collect();
        }
        for (k, v) in held {
            tail.push_str(&format!(
                "{}{}:{} ",
                if self.sfirst { "" } else { "," },
                json_dumps_str(&k, true),
                serde_json::to_string(&v).unwrap()
            ));
            self.sfirst = false;
        }
        self.sheld = Vec::new();
        tail.push('}');
        out.push(Event::call("tool_args", self.scall.clone().unwrap()));
        if let Some(e) = out.last_mut() {
            e.text = tail;
        }
        self.ss = "done".into();
        out
    }

    /// The call body as the output's end leaves it: a parameter left open whose
    /// value runs into the call's own `</function>`; None when not that case.
    fn closed_at_end(body: &str) -> Option<String> {
        let m = OPEN_PARAM_AT_END.captures(body).ok().flatten();
        let m = match m {
            Some(m) => m.get(0).unwrap().start(),
            None => return None,
        };
        if function_end(body) >= 0 {
            return None;
        }
        let fixed = format!("{}\n{}\n{}", &body[..m], PARAM_END, FUNC_END);
        if function_end(&fixed) >= 0 {
            Some(fixed)
        } else {
            None
        }
    }

    /// Length of the longest suffix of `text` that is a proper prefix of a tag
    /// (`_hold`, in bytes: `char_find_from` returns byte offsets).
    fn hold(&self, text: &str, tags: &[&str]) -> usize {
        let mut best = 0usize;
        let chars = text.chars().count();
        for tag in tags {
            if tag.chars().count() <= 1 {
                continue;
            }
            let first = tag.chars().next().unwrap();
            let from = chars.saturating_sub(tag.chars().count() - 1);
            let mut start = char_find_from(text, first, from);
            while start >= 0 {
                let held = text.len() - start as usize;
                if held > best {
                    if tag.starts_with(&text[start as usize..]) {
                        best = held;
                        break;
                    }
                    start = char_find_from(text, first, start as usize + 1);
                } else {
                    break;
                }
            }
        }
        best
    }

    /// #5409: `<function=tools NAME>` (a space for the dot) is the call NAME;
    /// `<function=tools>` is the one declared tool taking the call's parameters.
    fn prefixed(&mut self) -> Option<String> {
        let buf = self.buf.clone();
        if !buf.contains("<function=") {
            return None;
        }
        let schemas = &self.schemas;
        let mut buf = PREFIX_SPACED
            .replace_all(&buf, |caps: &fancy_regex::Captures| {
                let name = caps.get(2).unwrap().as_str().trim();
                if schemas.contains_key(name) {
                    format!("{FUNC_START}{name}>")
                } else {
                    caps.get(0).unwrap().as_str().to_string()
                }
            })
            .into_owned();
        let mut held: Option<String> = None;
        if let Some(m) = PREFIX_PART.captures(&buf).ok().flatten() {
            let start = m.get(0).unwrap().start();
            held = Some(buf[start..].to_string());
            buf = buf[..start].to_string();
        }
        if self.recover {
            let schemas = &self.schemas;
            let sprops_root = self.sroot.clone();
            let _ = sprops_root;
            buf = PREFIX_BARE
                .replace_all(&buf, |caps: &fancy_regex::Captures| {
                    let prefix = caps.get(1).unwrap().as_str();
                    let name = caps.get(2).unwrap().as_str();
                    let body = caps.get(3).unwrap().as_str();
                    let tool = if schemas.contains_key(name) {
                        None
                    } else {
                        let names: Vec<String> = PARAM_FIND
                            .captures_iter(body)
                            .filter_map(|c| c.ok())
                            .map(|c| c.get(1).unwrap().as_str().to_string())
                            .collect();
                        Self::tool_by_params_map(schemas, &names)
                    };
                    match tool {
                        Some(t) => format!("{prefix}{FUNC_START}{t}>{body}{FUNC_END}"),
                        None => caps.get(0).unwrap().as_str().to_string(),
                    }
                })
                .into_owned();
            if let Some(m) = PREFIX_BARE_OPEN.captures(&buf).ok().flatten() {
                let g1 = m.get(1).unwrap().as_str();
                let start = m.get(0).unwrap().start();
                if !self.schemas.contains_key(g1)
                    && held.is_none()
                    && buf.chars().count() - buf[..start].chars().count() <= RCALL_MAX
                {
                    held = Some(buf[start..].to_string());
                    buf = buf[..start].to_string();
                }
            }
        }
        self.buf = buf;
        held
    }

    /// The one declared tool whose properties hold every name and whose required
    /// parameters are all in them.
    fn tool_by_params_map(schemas: &Map<String, Value>, names: &[String]) -> Option<String> {
        let mut found: Vec<String> = Vec::new();
        for (tname, schema) in schemas {
            let params = schema
                .get("parameters")
                .and_then(|p| p.as_object())
                .cloned()
                .unwrap_or_default();
            let props = params
                .get("properties")
                .and_then(|p| p.as_object())
                .cloned()
                .unwrap_or_default();
            let required: Vec<String> = params
                .get("required")
                .and_then(|r| r.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            if !names.is_empty()
                && names.iter().all(|n| props.contains_key(n))
                && required.iter().all(|r| names.iter().any(|n| n == r))
            {
                found.push(tname.clone());
            }
        }
        if found.len() == 1 {
            Some(found.remove(0))
        } else {
            None
        }
    }
}

/// `Event("tool_args", s, call=self.scall)`.
fn scan_args(out: &mut Vec<Event>, scall: Option<ToolCall>, s: &str) {
    out.push(Event {
        kind: "tool_args".into(),
        text: s.to_string(),
        call: scall,
    });
}

/// Python `str.find(x, from)`: byte index of the first `pat` at or after byte
/// offset `from`; -1 when absent. `from` sits on a char boundary at every call
/// site (all tags start with ASCII `<`).
fn find_from(text: &str, pat: &str, from: usize) -> Option<usize> {
    text.get(from..).and_then(|t| t.find(pat)).map(|i| from + i)
}

fn find_char_from(text: &str, c: char, from: usize) -> Option<usize> {
    text.get(from..).and_then(|t| t.find(c)).map(|i| from + i)
}

/// Byte index of the first `c` at or after char offset `from` (`str.find(ch, start)` returns
/// the first index `>= start`; frontend.py:2822).
fn char_find_from(text: &str, c: char, from: usize) -> i64 {
    let mut cnt = 0usize;
    for (i, ch) in text.char_indices() {
        if cnt >= from && ch == c {
            return i as i64;
        }
        cnt += 1;
    }
    -1
}

impl OutputParser {
    fn finish_call(&mut self, body: &str) -> Vec<Event> {
        let raw_name = body.trim()[FUNC_START.len()..]
            .split('>')
            .next()
            .unwrap_or("");
        let name0 = raw_name.trim();
        let name = self
            .aliases
            .get(name0)
            .cloned()
            .unwrap_or_else(|| name0.to_string());
        let bare = std::mem::take(&mut self.bare);
        let call = (|| -> Result<ToolCall, ()> {
            if raw_name != raw_name.trim() && !self.schemas.contains_key(&name) {
                return Err(());
            }
            let mut call =
                parse_tool_call(body, self.schemas.get(&name), &mut self.notes, self.recover)
                    .map_err(|_| ())?;
            call.name = name.clone();
            Ok(call)
        })();
        let call = match call {
            Ok(call) => call,
            Err(()) => {
                if !self.recover {
                    return vec![]; // ValueError propagates: textkit replies 500 (no golden path hits it)
                }
                self.reset_scan();
                self.state = "content".to_string();
                return vec![Event::text(
                    "content",
                    self.track(
                        &(if bare {
                            body.to_string()
                        } else {
                            format!("{CALL_START}{body}{CALL_END}")
                        }),
                    ),
                )];
            }
        };
        if let Some(sc) = self.scall.as_ref() {
            let mut call = call;
            call.id = sc.id.clone();
            self.reset_scan();
            self.state = "content".to_string();
            self.lead = true;
            return vec![Event::call("tool_call", call)];
        }
        self.reset_scan();
        self.state = "content".to_string();
        self.lead = true;
        vec![Event::call("tool_call", call)]
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let mut delta = delta.to_string();
        if !self.held.is_empty() {
            delta = std::mem::replace(&mut self.held, String::new()) + &delta;
        }
        self.buf += &delta;
        if !self.schemas.is_empty() && !delta.is_empty() {
            self.held = self.opener().unwrap_or_default();
        }
        let mut held = if !self.schemas.is_empty() {
            self.prefixed()
        } else {
            None
        };
        if self.recover && !self.schemas.is_empty() {
            let mut more = self.hold(
                &self.buf,
                &[
                    FUNCTION_CALLS_START,
                    FUNCTION_CALLS_END,
                    "<invoke name=",
                    // frontend.py:2879: the invoke closer (FUNC_END, 11 bytes).
                    FUNC_END,
                    "<parameter name=",
                ],
            );
            if let Ok(Some(m)) = INVOC_NAME_PART.captures(&self.buf) {
                let start = m.get(0).unwrap().start();
                more = more.max(self.buf.len() - start);
            }
            if more > 0 {
                held =
                    Some(self.buf[self.buf.len() - more..].to_string() + &held.unwrap_or_default());
                self.buf = self.buf[..self.buf.len() - more].to_string();
            }
            self.rewrite_dialect();
        }
        let out = self.feed_loop();
        if let Some(h) = held {
            self.buf += &h;
        }
        out
    }

    fn feed_loop(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        loop {
            match self.state.as_str() {
                "rcall" => {
                    let lead = if self.rbare { 0 } else { CALL_START.len() };
                    let body = self.buf[lead..].to_string();
                    let mut end = call_end(&body, false, false);
                    let think = body.find(THINK_END).map(|x| x as i64).unwrap_or(-1);
                    let mut drop = CALL_END.len();
                    let f = function_end(&body);
                    if f >= 0
                        && (end < 0 || f < end)
                        && CALL_FN_AFTER
                            .captures(body[f as usize..].trim_start())
                            .ok()
                            .flatten()
                            .map(|m| m.get(0).unwrap().start() == 0)
                            .unwrap_or(false)
                    {
                        end = f;
                        drop = 0;
                    }
                    if self.rbare {
                        end = f;
                        drop = 0;
                    }
                    if end >= 0 && (think < 0 || think >= end) {
                        let mut call: Option<ToolCall> = None;
                        let name = body[..end as usize].trim()[10..]
                            .split('>')
                            .next()
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let name = self.aliases.get(&name).cloned().unwrap_or(name);
                        if self.callable(&name) {
                            call = parse_tool_call(
                                &body[..end as usize],
                                self.schemas.get(&name),
                                &mut self.notes,
                                self.recover,
                            )
                            .ok();
                            if let Some(c) = call.as_mut() {
                                c.name = name.clone();
                            }
                        }
                        let raw = self.buf[..lead + end as usize + drop].to_string();
                        if call.is_some() || !self.pending.is_empty() {
                            self.pending.push((raw, call));
                        } else {
                            out.push(Event::text("reasoning", self.track(&raw)));
                        }
                        self.buf = body[end as usize + drop..].to_string();
                        self.state = "reasoning".to_string();
                        self.rbare = false;
                    } else if think >= 0 {
                        out.extend(self.release(false));
                        let part = self.buf[..lead + think as usize].to_string();
                        out.push(Event::text("reasoning", self.track(&part)));
                        self.buf = body[think as usize..].to_string();
                        self.state = "reasoning".to_string();
                        self.rbare = false;
                    } else if body.chars().count() > RCALL_MAX {
                        out.extend(self.release(false));
                        let b = std::mem::take(&mut self.buf);
                        out.push(Event::text("reasoning", self.track(&b)));
                        self.state = "reasoning".to_string();
                        self.rbare = false;
                    } else {
                        return out;
                    }
                }
                "reasoning" => {
                    if !self.pending.is_empty() {
                        let stripped = self.buf.trim_start();
                        if stripped.len() < self.buf.len() {
                            let ws = self.buf[..self.buf.len() - stripped.len()].to_string();
                            self.pending.last_mut().unwrap().0 += &ws;
                            self.buf = stripped.to_string();
                        }
                        if self.buf.is_empty() {
                            return out;
                        }
                        let bare = if self.recover && !self.schemas.is_empty() {
                            self.bare_in_reasoning()
                        } else {
                            None
                        };
                        if self.buf.starts_with(CALL_START) {
                            self.state = "rcall".to_string();
                        } else if let Some((b0, decided)) = bare {
                            if b0 == 0 {
                                if !decided {
                                    return out;
                                }
                                self.state = "rcall".to_string();
                                self.rbare = true;
                            } else if self.buf.starts_with(THINK_END) {
                                out.extend(self.release(true));
                            } else if CALL_START.starts_with(&self.buf)
                                || THINK_END.starts_with(&self.buf)
                            {
                                return out;
                            } else {
                                out.extend(self.release(false));
                            }
                        } else if self.buf.starts_with(THINK_END) {
                            out.extend(self.release(true));
                        } else if CALL_START.starts_with(&self.buf)
                            || THINK_END.starts_with(&self.buf)
                            || (bare.is_none()
                                && self.recover
                                && !self.schemas.is_empty()
                                && FUNC_START.starts_with(&self.buf))
                        {
                            return out;
                        } else {
                            out.extend(self.release(false));
                        }
                        continue;
                    }
                    let i = self.buf.find(THINK_END).map(|x| x as i64).unwrap_or(-1);
                    let tool = if !self.schemas.is_empty() {
                        self.buf.find(CALL_START).map(|x| x as i64).unwrap_or(-1)
                    } else {
                        -1
                    };
                    let bare = if self.recover && !self.schemas.is_empty() {
                        self.bare_in_reasoning()
                    } else {
                        None
                    };
                    if let Some((b0, decided)) = bare {
                        if (i < 0 || b0 < i) && (tool < 0 || b0 < tool) {
                            if b0 > 0 {
                                let part = self.buf[..b0 as usize].to_string();
                                out.push(Event::text("reasoning", self.track(&part)));
                                self.buf = self.buf[b0 as usize..].to_string();
                            }
                            if !decided {
                                return out;
                            }
                            self.state = "rcall".to_string();
                            self.rbare = true;
                            continue;
                        }
                    }
                    if tool >= 0 && (i < 0 || tool < i) {
                        if tool > 0 {
                            let part = self.buf[..tool as usize].to_string();
                            out.push(Event::text("reasoning", self.track(&part)));
                        }
                        if self.opener_ok() {
                            self.buf = self.buf[tool as usize..].to_string();
                            self.state = "rcall".to_string();
                        } else {
                            out.push(Event::text("reasoning", self.track(CALL_START)));
                            self.buf = self.buf[tool as usize + CALL_START.len()..].to_string();
                        }
                        continue;
                    }
                    if i < 0 {
                        let tags: Vec<&str> = if !self.schemas.is_empty() {
                            if self.recover {
                                vec![THINK_END, CALL_START, FUNC_START]
                            } else {
                                vec![THINK_END, CALL_START]
                            }
                        } else {
                            vec![THINK_END]
                        };
                        let keep = self.hold(&self.buf, &tags);
                        if self.buf.len() > keep {
                            let part = self.buf[..self.buf.len() - keep].to_string();
                            out.push(Event::text("reasoning", self.track(&part)));
                            self.buf = self.buf[self.buf.len() - keep..].to_string();
                        }
                        return out;
                    }
                    match self.quoted_think_end(i as usize) {
                        Err(()) => {
                            if i > 0 {
                                let part = self.buf[..i as usize].to_string();
                                out.push(Event::text("reasoning", self.track(&part)));
                                self.buf = self.buf[i as usize..].to_string();
                            }
                            return out;
                        }
                        Ok(true) => {
                            let part = self.buf[..i as usize + THINK_END.len()].to_string();
                            out.push(Event::text("reasoning", self.track(&part)));
                            self.buf = self.buf[i as usize + THINK_END.len()..].to_string();
                            continue;
                        }
                        Ok(false) => {}
                    }
                    if i > 0 {
                        let part = self.buf[..i as usize].to_string();
                        out.push(Event::text("reasoning", self.track(&part)));
                    }
                    self.buf = self.buf[i as usize + THINK_END.len()..].to_string();
                    self.state = "content".to_string();
                    self.lead = true;
                    self.after_think = true;
                    self.reset_track();
                }
                "content" => {
                    if self.recover && self.dialect_wrapped && !self.buf.contains(CALL_END) {
                        return out;
                    }
                    if self.lead {
                        let stripped = self.buf.trim_start_matches('\n');
                        if stripped.is_empty() {
                            self.buf = String::new();
                            return out;
                        }
                        self.buf = stripped.to_string();
                        self.lead = false;
                    }
                    let i = self.buf.find(CALL_START).map(|x| x as i64).unwrap_or(-1);
                    let stray = if self.after_think {
                        self.stray_think_at()
                    } else {
                        -1
                    };
                    if stray >= 0 && (i < 0 || stray < i) {
                        if stray > 0 {
                            let part = self.buf[..stray as usize].to_string();
                            out.push(Event::text("content", self.track(&part)));
                        }
                        self.buf = self.buf[stray as usize + THINK_END.len()..].to_string();
                        self.reset_track();
                        self.lead = true;
                        self.stray_think += 1;
                        continue;
                    }
                    let (b, decided) = if self.recover && !self.schemas.is_empty() {
                        self.bare_opener()
                    } else {
                        (-1, false)
                    };
                    if b >= 0 && (i < 0 || b < i) {
                        let mut j = b as usize;
                        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                            j -= 1;
                        }
                        if j > 0 && !self.buf[..j].trim().is_empty() {
                            let part = self.buf[..j].to_string();
                            out.push(Event::text("content", self.track(&part)));
                        }
                        if !decided {
                            self.buf = self.buf[j..].to_string();
                            return out;
                        }
                        self.buf = self.buf[b as usize..].to_string();
                        self.state = "call".to_string();
                        self.bare = true;
                        continue;
                    }
                    if i < 0 {
                        let mut tags: Vec<&str> = if self.after_think {
                            vec![CALL_START, THINK_END]
                        } else {
                            vec![CALL_START]
                        };
                        if self.recover && !self.schemas.is_empty() {
                            tags.extend([
                                FUNCTION_CALLS_START,
                                FUNCTION_CALLS_END,
                                "<invoke name=",
                                // frontend.py:3054: the invoke closer (FUNC_END, 11 bytes).
                                FUNC_END,
                                "<parameter name=",
                            ]);
                        }
                        let mut j = self.buf.len() - self.hold(&self.buf, &tags);
                        if self.recover && !self.schemas.is_empty() {
                            let k = self.buf.rfind('\n').map(|x| x + 1).unwrap_or(0);
                            let tail = &self.buf[k..];
                            if !tail.is_empty() && FUNC_START.starts_with(tail) && self.ok_at(k) {
                                j = j.min(k);
                            }
                        }
                        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                            j -= 1;
                        }
                        if j > 0 {
                            let part = self.buf[..j].to_string();
                            out.push(Event::text("content", self.track(&part)));
                            self.buf = self.buf[j..].to_string();
                        }
                        return out;
                    }
                    let snap = self.snap();
                    let part = self.buf[..i as usize].to_string();
                    self.track(&part);
                    let in_code = self.in_code();
                    self.restore(snap);
                    if in_code {
                        let part = self.buf[..i as usize + CALL_START.len()].to_string();
                        out.push(Event::text("content", self.track(&part)));
                        self.buf = self.buf[i as usize + CALL_START.len()..].to_string();
                        continue;
                    }
                    let after = self.buf[i as usize + CALL_START.len()..]
                        .trim_start()
                        .to_string();
                    if !self.schemas.is_empty() && !after.starts_with(FUNC_START) {
                        match self.loose_open(&after) {
                            LooseOpen::Wait => {
                                let mut j = i as usize;
                                while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                                    j -= 1;
                                }
                                if j > 0 {
                                    let part = self.buf[..j].to_string();
                                    out.push(Event::text("content", self.track(&part)));
                                    self.buf = self.buf[j..].to_string();
                                }
                                return out;
                            }
                            LooseOpen::Open(bare, skip) => {
                                let at = self.buf.len() - after.len();
                                self.buf = format!(
                                    "{}{}{}{}{}",
                                    &self.buf[..at],
                                    FUNC_START,
                                    bare,
                                    CLOSE_BRACKET,
                                    &after[skip..]
                                );
                                continue;
                            }
                            LooseOpen::No => {}
                        }
                    }
                    let kind = if self.recover {
                        Some(self.follower(&after))
                    } else {
                        None
                    };
                    if after.starts_with('<')
                        && kind.is_none()
                        && !FUNC_START.starts_with(&after)
                        && !after.starts_with(FUNC_START)
                    {
                        self.unread += 1;
                    }
                    if kind.as_deref() == Some("param") || kind.as_deref() == Some("json") {
                        if i > 0 && !self.buf[..i as usize].trim().is_empty() {
                            let part = self.buf[..i as usize].trim_end_matches('\n').to_string();
                            out.push(Event::text("content", self.track(&part)));
                        }
                        let mut rest = self.buf[i as usize + CALL_START.len()..].to_string();
                        if kind.as_deref() == Some("param") {
                            let at = rest.len() - after.len();
                            rest = format!(
                                "{}{}{}",
                                &rest[..at],
                                FUNC_START,
                                &after[PARAM_START.len()..]
                            );
                        }
                        self.buf = rest;
                        self.state = if kind.as_deref() == Some("param") {
                            "call".to_string()
                        } else {
                            "json".to_string()
                        };
                        continue;
                    }
                    let mut after = after;
                    if kind.as_deref() == Some("wait") {
                        after = String::new();
                    }
                    let is_call = FUNC_NAME
                        .captures(&after)
                        .ok()
                        .flatten()
                        .map(|m| m.get(1).unwrap().as_str().to_string());
                    let mut is_call = is_call.is_some();
                    if is_call {
                        let raw_name = FUNC_NAME
                            .captures(&after)
                            .ok()
                            .flatten()
                            .unwrap()
                            .get(1)
                            .unwrap()
                            .as_str();
                        let name0 = raw_name.trim();
                        let name = self
                            .aliases
                            .get(name0)
                            .cloned()
                            .unwrap_or_else(|| name0.to_string());
                        if raw_name != raw_name.trim() && !self.schemas.contains_key(&name) {
                            is_call = false;
                        }
                    }
                    let is_partial = FUNC_START.starts_with(&after)
                        || FUNC_PARTIAL
                            .captures(&after)
                            .ok()
                            .flatten()
                            .map(|m| {
                                m.get(0).unwrap().start() == 0
                                    && m.get(0).unwrap().end() == after.len()
                            })
                            .unwrap_or(false);
                    if !is_call && !is_partial {
                        let part = self.buf[..i as usize + CALL_START.len()].to_string();
                        out.push(Event::text("content", self.track(&part)));
                        self.buf = self.buf[i as usize + CALL_START.len()..].to_string();
                        continue;
                    }
                    if !is_call {
                        let mut j = i as usize;
                        while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                            j -= 1;
                        }
                        if j > 0 {
                            let part = self.buf[..j].to_string();
                            out.push(Event::text("content", self.track(&part)));
                            self.buf = self.buf[j..].to_string();
                        }
                        return out;
                    }
                    if !self.schemas.is_empty() || self.declared_only {
                        let gt = after.find('>');
                        let nl = after.find('\n');
                        if gt.is_none() && nl.is_none() {
                            let mut j = i as usize;
                            while j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                                j -= 1;
                            }
                            if j > 0 {
                                let part = self.buf[..j].to_string();
                                out.push(Event::text("content", self.track(&part)));
                                self.buf = self.buf[j..].to_string();
                            }
                            return out;
                        }
                        if gt
                            .map(|g| nl.map(|n| g < n).unwrap_or(true))
                            .unwrap_or(false)
                            && !self.callable(&after[FUNC_START.len()..gt.unwrap()])
                        {
                            self.unread += 1;
                            if self.unread_names.len() < 5 {
                                self.unread_names.push(
                                    after[FUNC_START.len()..gt.unwrap()].trim()[..80
                                        .min(after[FUNC_START.len()..gt.unwrap()].trim().len())]
                                        .to_string(),
                                );
                            }
                            let part = self.buf[..i as usize + CALL_START.len()].to_string();
                            out.push(Event::text("content", self.track(&part)));
                            self.buf = self.buf[i as usize + CALL_START.len()..].to_string();
                            continue;
                        }
                    }
                    if i > 0 && !self.buf[..i as usize].trim().is_empty() {
                        let part = self.buf[..i as usize].trim_end_matches('\n').to_string();
                        out.push(Event::text("content", self.track(&part)));
                    }
                    self.buf = self.buf[i as usize + CALL_START.len()..].to_string();
                    // frontend.py:3153-3154: the wrapper was consumed but the call stays WRAPPED
                    // (bare=False): its end is the `</tool_call>` the call_end walk finds, and
                    // finish's #4701 re-feed (final_=true) closes a value that quotes the
                    // closer tags. bare=true here made the "call" arm use function_end's
                    // old-rule walk, which stopped at the first `</parameter>\n</function>`
                    // pair inside the value (session 4701 corpus: content truncated).
                    self.state = "call".to_string();
                }
                "json" => {
                    let i = match self.buf.find(CALL_END) {
                        Some(i) => i,
                        None => return out,
                    };
                    let call = json_tool_call(self.buf[..i].trim(), &self.schemas);
                    let ok = call.is_some();
                    match call {
                        Some(call) => out.push(Event::call("tool_call", call)),
                        None => {
                            let t =
                                format!("{CALL_START}{}{}", &self.buf[..i + CALL_END.len()], "");
                            out.push(Event::text("content", self.track(&t)));
                        }
                    }
                    self.buf = self.buf[i + CALL_END.len()..].to_string();
                    self.state = "content".to_string();
                    self.lead = ok;
                }
                _ => {
                    // "call"
                    let mut drop: Option<usize> = None;
                    let mut i: i64;
                    if self.bare {
                        i = self.function_end_walk();
                        if i >= 0 {
                            let after = self.buf[i as usize..].trim_start().to_string();
                            if after.starts_with(CALL_END) {
                                drop = Some(
                                    self.buf[i as usize..].len() - after.len() + CALL_END.len(),
                                );
                            } else if !after.is_empty() && !CALL_END.starts_with(&after) {
                                drop = Some(0);
                            }
                        }
                    } else {
                        i = self.wrapped_call_end();
                        if i >= 0 {
                            drop = Some(CALL_END.len());
                        }
                        let f = self.function_end_walk();
                        let nxt = if f >= 0 {
                            self.buf[f as usize..].trim_start().to_string()
                        } else {
                            String::new()
                        };
                        if CALL_FN_AFTER
                            .captures(&nxt)
                            .ok()
                            .flatten()
                            .map(|m| m.get(0).unwrap().start() == 0)
                            .unwrap_or(false)
                        {
                            i = f;
                            drop = Some(0);
                        }
                        if self.recover {
                            if nxt.starts_with(PARAM_START) && self.follower(&nxt) == "param" {
                                let at = self.buf.len() - nxt.len();
                                self.buf = format!(
                                    "{}{}{}",
                                    &self.buf[..at],
                                    FUNC_START,
                                    &nxt[PARAM_START.len()..]
                                );
                            }
                            let at = self.buf.len() - nxt.len();
                            let nxt = self.buf[at..].to_string();
                            if nxt.starts_with(FUNC_START) {
                                i = f;
                                drop = Some(0);
                                self.batch = true;
                            }
                        }
                    }
                    if self.stream_tools {
                        if i >= 0 {
                            let whole = std::mem::take(&mut self.buf);
                            self.buf = whole[..i as usize].to_string();
                            let final_old = std::mem::replace(&mut self.final_, true);
                            out.extend(self.scan());
                            out.extend(self.close_scan());
                            self.buf = whole;
                            self.final_ = final_old;
                        } else {
                            out.extend(self.scan());
                        }
                    }
                    if i < 0 || drop.is_none() {
                        if self.stream_tools {
                            self.compact_scan_body();
                        }
                        return out;
                    }
                    let drop = drop.unwrap();
                    let body = self.buf[..i as usize].to_string();
                    self.buf = self.buf[i as usize + drop..].to_string();
                    let batch = std::mem::replace(&mut self.batch, false);
                    out.extend(self.finish_call(&body));
                    if batch && out.last().map(|e| e.kind == "tool_call").unwrap_or(false) {
                        self.state = "call".to_string();
                        self.lead = false;
                    }
                }
            }
        }
    }

    pub fn finish(&mut self, reason: Option<&str>) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if !self.held.is_empty() {
            let h = std::mem::take(&mut self.held);
            self.buf += &h;
        }
        if !self.buf.is_empty() && (self.state == "call" || self.state == "rcall") {
            self.final_ = true;
            out.extend(self.feed(""));
        }
        self.restore_scan_body();
        self.rewrite_dialect();
        if self.recover && self.dialect_wrapped && self.buf.trim_end().ends_with(FUNC_END) {
            let body = self.buf.trim_end()[CALL_START.len()..].to_string();
            self.buf = String::new();
            self.state = "content".to_string();
            self.dialect_call = false;
            self.dialect_wrapped = false;
            out.extend(self.finish_call(&body));
            return out;
        }
        let natural = reason.is_none() || reason == Some("stop");
        if self.state == "rcall" && natural {
            let body = self.buf[if self.rbare { 0 } else { CALL_START.len() }..].to_string();
            let f = function_end(&body);
            let name0 = if f >= 0 {
                body.trim_start()[FUNC_START.len()..]
                    .split('>')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string()
            } else {
                String::new()
            };
            let name = self.aliases.get(&name0).cloned().unwrap_or(name0);
            if f >= 0 && body[f as usize..].trim().is_empty() && self.callable(&name) {
                if let Ok(mut call) = parse_tool_call(
                    &body[..f as usize],
                    self.schemas.get(&name),
                    &mut self.notes,
                    self.recover,
                ) {
                    call.name = name.clone();
                    self.pending.push((self.buf.clone(), Some(call)));
                    self.buf = String::new();
                    self.state = "reasoning".to_string();
                    self.rbare = false;
                }
            }
        }
        if !self.pending.is_empty() {
            out.extend(self.release(natural && self.state == "reasoning" && self.buf.is_empty()));
        }
        if self.state == "call" && self.bare && function_end(&self.buf) >= 0 {
            let i = self.function_end_walk();
            let body = self.buf[..i as usize].to_string();
            let rest = self.buf[i as usize..].trim().to_string();
            self.buf = String::new();
            out.extend(self.finish_call(&body));
            if !rest.is_empty() && !CALL_END.starts_with(&rest) {
                out.push(Event::text("content", self.track(&rest)));
            }
            return out;
        }
        if self.state == "call" && self.stream_tools && self.scall.is_some() {
            out.extend(self.scan());
            let fixed = if (self.ss == "str" || self.ss == "raw") && natural {
                OutputParser::closed_at_end(&self.buf)
            } else {
                None
            };
            let closer = fixed.as_ref().and_then(|_| {
                OPEN_PARAM_AT_END
                    .captures(&self.buf)
                    .ok()
                    .flatten()
                    .map(|m| m.get(0).unwrap().start())
            });
            if let (Some(fixed), Some(closer)) = (fixed, closer) {
                let mut rest = self.buf[self.sp..closer].to_string();
                let mut tail = if self.ss == "str" {
                    if !self.sval_started && rest.starts_with('\n') {
                        rest = rest[1..].to_string();
                    }
                    let esc = Value::String(rest).to_string();
                    format!("{}", &esc[1..esc.len() - 1]) + "\""
                } else {
                    let value = if rest.starts_with('\n') {
                        rest[1..].to_string()
                    } else {
                        rest
                    };
                    let declared = self
                        .sprops
                        .get(&self.spname)
                        .cloned()
                        .unwrap_or(Value::Null);
                    let v = argument_value(&value, &declared, self.sroot.as_ref(), &mut Vec::new());
                    if nonstring_type(&declared, self.sroot.as_ref())
                        || (self.recover && self.sraw_pname.trim() == "arguments")
                    {
                        if let Ok(vv) = v {
                            map_set(
                                &mut self.sheld,
                                self.sraw_pname.clone(),
                                vv.unwrap_or(Value::Null),
                            );
                        }
                        String::new()
                    } else {
                        match v {
                            Ok(vv) => vv.unwrap_or(Value::Null).to_string(),
                            Err(()) => String::new(),
                        }
                    }
                };
                for (k, v) in std::mem::take(&mut self.sheld) {
                    tail += &format!(
                        "{}{}:{}",
                        if self.sfirst { "" } else { "," },
                        Value::String(k).to_string(),
                        v
                    );
                    self.sfirst = false;
                }
                let scall = self.scall.clone().unwrap();
                out.push(Event {
                    kind: "tool_args".to_string(),
                    text: format!("{tail}}}"),
                    call: Some(scall),
                });
                self.ss = "done".to_string();
                let mut call = self.scall.clone().unwrap();
                if let Ok(mut c) = parse_tool_call(
                    &fixed,
                    self.schemas.get(&call.name),
                    &mut self.notes,
                    self.recover,
                ) {
                    c.name = call.name.clone();
                    c.id = call.id.clone();
                    call = c;
                }
                out.push(Event::call("tool_call", call));
                self.buf = String::new();
                self.reset_scan();
                return out;
            }
            if self.ss == "function_done" && self.buf[self.sp..].trim().is_empty() && natural {
                out.extend(self.close_scan());
                let mut call = self.scall.clone().unwrap();
                if let Ok(c) = parse_tool_call(
                    &self.buf,
                    self.schemas.get(&call.name),
                    &mut self.notes,
                    self.recover,
                ) {
                    let (name, id) = (call.name.clone(), call.id.clone());
                    let mut c = c;
                    c.name = name;
                    c.id = id;
                    call = c;
                }
                out.push(Event::call("tool_call", call));
            } else if self.ss == "function_done" {
                let b = std::mem::take(&mut self.buf);
                out.push(Event::text(
                    "content",
                    self.track(&format!("{CALL_START}{b}")),
                ));
            }
            self.buf = String::new();
            self.reset_scan();
            return out;
        }
        if self.state == "call" && !self.bare && natural {
            if let Some(fixed) = OutputParser::closed_at_end(&self.buf) {
                self.buf = String::new();
                out.extend(self.finish_call(&fixed));
                return out;
            }
        }
        if self.state == "reasoning" && self.buf == THINK_END {
            self.buf = String::new();
            self.state = "content".to_string();
        }
        if !self.buf.is_empty() {
            let kind = match self.state.as_str() {
                "reasoning" | "rcall" => "reasoning",
                _ => "content",
            };
            let text = if (self.state == "call" || self.state == "json") && !self.bare {
                format!("{CALL_START}{}", self.buf)
            } else {
                self.buf.clone()
            };
            out.push(Event::text(kind, text));
            self.buf = String::new();
        }
        out
    }
}

/// OutputParser for GLM's call form (frontend.py:3345): the output rewritten as it streams.
pub struct GlmOutputParser {
    parser: OutputParser,
    rewriter: GlmCallRewriter,
}

impl GlmOutputParser {
    pub fn new(
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        recover: bool,
        declared_only: bool,
        deferred: bool,
    ) -> Self {
        Self {
            parser: OutputParser::new(
                thinking,
                tools,
                stream_tools,
                recover,
                declared_only,
                deferred,
            ),
            rewriter: GlmCallRewriter::new(),
        }
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let text = self.rewriter.feed(delta);
        self.parser.feed(&text)
    }

    pub fn finish(&mut self, reason: Option<&str>) -> Vec<Event> {
        let text = self.rewriter.flush();
        let mut out = self.parser.feed(&text);
        out.extend(self.parser.finish(reason));
        out
    }
}

/// `textkit.py:104-112` `Detokenizer` (mirrors `serve/server.py:5772`): incremental UTF-8 across tokens.
/// `codecs.getincrementaldecoder("utf-8")(errors="replace")` holds a trailing partial multi-byte
/// sequence across pushes and replaces invalid bytes with U+FFFD (one per bad byte).
pub struct Detokenizer {
    tok: std::sync::Arc<crate::tokenizer::Tokenizer>,
    pending: Vec<u8>,
}

impl Detokenizer {
    pub fn new(tok: std::sync::Arc<crate::tokenizer::Tokenizer>) -> Self {
        Self {
            tok,
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, t: i32) -> String {
        let raw = self.tok.token_bytes(t).unwrap_or_default();
        decode_incremental(&mut self.pending, &raw)
    }
}

/// CPython's incremental UTF-8 decoder with `errors="replace"`: each invalid byte yields one
/// U+FFFD and resyncs as a fresh lead; a valid-but-incomplete lead at the end is buffered.
fn decode_incremental(pending: &mut Vec<u8>, raw: &[u8]) -> String {
    let data = if pending.is_empty() {
        raw.to_vec()
    } else {
        let mut v = std::mem::take(pending);
        v.extend_from_slice(raw);
        v
    };
    let mut out = String::new();
    let mut i = 0usize;
    while i < data.len() {
        let b = data[i];
        let (need, min2, max2): (usize, u8, u8) = match b {
            0x00..=0x7F => (1, 0, 0),
            0xC2..=0xDF => (2, 0x80, 0xBF),
            0xE0 => (3, 0xA0, 0xBF),
            0xE1..=0xEC => (3, 0x80, 0xBF),
            0xED => (3, 0x80, 0x9F),
            0xEE..=0xEF => (3, 0x80, 0xBF),
            0xF0 => (4, 0x90, 0xBF),
            0xF1..=0xF3 => (4, 0x80, 0xBF),
            0xF4 => (4, 0x80, 0x8F),
            _ => {
                out.push('\u{FFFD}');
                i += 1;
                continue;
            }
        };
        if i + need > data.len() {
            pending.extend_from_slice(&data[i..]);
            break;
        }
        let mut ok = true;
        for j in 1..need {
            let c = data[i + j];
            let (lo, hi) = if j == 1 { (min2, max2) } else { (0x80, 0xBF) };
            if !(lo..=hi).contains(&c) {
                ok = false;
                break;
            }
        }
        if !ok {
            out.push('\u{FFFD}');
            i += 1;
            continue;
        }
        let cp = match need {
            1 => b as u32,
            2 => ((b as u32 & 0x1F) << 6) | (data[i + 1] as u32 & 0x3F),
            3 => {
                ((b as u32 & 0x0F) << 12)
                    | ((data[i + 1] as u32 & 0x3F) << 6)
                    | (data[i + 2] as u32 & 0x3F)
            }
            _ => {
                ((b as u32 & 0x07) << 18)
                    | ((data[i + 1] as u32 & 0x3F) << 12)
                    | ((data[i + 2] as u32 & 0x3F) << 6)
                    | (data[i + 3] as u32 & 0x3F)
            }
        };
        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
        i += need;
    }
    out
}

/// `textkit.py:113-124` fake-tokenizer path: `decode(ids)` whole-list, `sent` char offset,
/// a trailing U+FFFD hides the delta (a partial special token still forming).
pub struct FakeDetokenizer {
    tok: std::sync::Arc<crate::tokenizer::Tokenizer>,
    ids: Vec<i32>,
    sent: usize,
}

impl FakeDetokenizer {
    pub fn new(tok: std::sync::Arc<crate::tokenizer::Tokenizer>) -> Self {
        Self {
            tok,
            ids: Vec::new(),
            sent: 0,
        }
    }

    pub fn push(&mut self, t: i32) -> String {
        self.ids.push(t);
        let text = self.tok.decode(&self.ids).unwrap_or_default();
        if text.ends_with('\u{FFFD}') {
            return String::new();
        }
        let delta: String = text.chars().skip(self.sent).collect();
        self.sent = text.chars().count();
        delta
    }
}

/// `textkit.py:130` `_sessions` + `:131` `_next` (starts at 0, `+= 1` before insert -> ids 1+).
pub struct ParseSessions {
    tok: std::sync::Arc<crate::tokenizer::Tokenizer>,
    next: i64,
    sessions: std::collections::HashMap<i64, (Detokenizer, OutputParser)>,
}

impl ParseSessions {
    pub fn new(tok: crate::tokenizer::Tokenizer) -> Self {
        Self {
            tok: std::sync::Arc::new(tok),
            next: 0,
            sessions: std::collections::HashMap::new(),
        }
    }

    /// `textkit.py:214-223` `parse_open`: `bool(req.get("thinking", True))`, `tools or None`.
    pub fn parse_open(&mut self, request: &Value) -> Value {
        self.next += 1;
        let id = self.next;
        let tools = match request.get("tools") {
            Some(t) if !t.is_null() => Some(t.as_array().cloned().unwrap_or_default()),
            _ => None,
        };
        let thinking = match request.get("thinking") {
            Some(v) => !v.is_null() && v != &Value::Bool(false),
            None => true,
        };
        let flag = |key: &str| {
            request
                .get(key)
                .map(|v| !v.is_null() && v != &Value::Bool(false))
                .unwrap_or(false)
        };
        self.sessions.insert(
            id,
            (
                Detokenizer::new(std::sync::Arc::clone(&self.tok)),
                OutputParser::new(
                    thinking,
                    tools.as_deref(),
                    flag("stream_tools"),
                    flag("recover"),
                    flag("declared_only"),
                    flag("deferred"),
                ),
            ),
        );
        Value::Object(Map::from_iter([("id".to_string(), Value::from(id))]))
    }

    /// Text-feed op for the `serve/test_*.py` oracle wiring: `OutputParser.feed(delta)` on
    /// the session's parser directly (no detokenize step) — the same `feed` the token path
    /// calls after `Detokenizer::push`. `KeyError: <id>` for an unknown session; an empty
    /// delta feeds nothing, like `parse_tokens`.
    pub fn parse_feed(&mut self, request: &Value) -> Result<Value, String> {
        let id = session_id(request)?;
        let (_, parser) = self
            .sessions
            .get_mut(&id)
            .ok_or_else(|| format!("KeyError: {id}"))?;
        let text = request
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let events = if text.is_empty() {
            Vec::new()
        } else {
            parser.feed(text)
        };
        Ok(Value::Object(Map::from_iter([
            (
                "events".to_string(),
                Value::Array(events.iter().map(event_json).collect()),
            ),
            // `serve/test_tool_corpus.py:240-241` asserts the public `OutputParser.unread`
            // counter and `notes` list (`serve/frontend.py:2234,2246`) after feeding.
            ("unread".to_string(), Value::from(parser.unread as i64)),
            (
                "unread_names".to_string(),
                Value::Array(
                    parser
                        .unread_names
                        .iter()
                        .map(|n| Value::String(n.clone()))
                        .collect(),
                ),
            ),
            (
                "notes".to_string(),
                Value::Array(
                    parser
                        .notes
                        .iter()
                        .map(|n| Value::String(n.clone()))
                        .collect(),
                ),
            ),
        ])))
    }

    /// `textkit.py:225-229` `parse_tokens`: `_sessions[int(req["id"])]` raises `KeyError: <id>`
    /// for an unknown session (textkit: `{"error": "KeyError: 999"}` -> 500); empty delta -> no feed.
    pub fn parse_tokens(&mut self, request: &Value) -> Result<Value, String> {
        let id = session_id(request)?;
        let (det, parser) = self
            .sessions
            .get_mut(&id)
            .ok_or_else(|| format!("KeyError: {id}"))?;
        let ids: Vec<i32> = request
            .get("ids")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_i64())
                    .map(|x| x as i32)
                    .collect()
            })
            .unwrap_or_default();
        let mut delta = String::new();
        for t in ids {
            delta += &det.push(t);
        }
        let events = if delta.is_empty() {
            Vec::new()
        } else {
            parser.feed(&delta)
        };
        Ok(Value::Object(Map::from_iter([(
            "events".to_string(),
            Value::Array(events.iter().map(event_json).collect()),
        )])))
    }

    /// `textkit.py:230-231` `parse_finish`: pop the session, `reason or "stop"`.
    pub fn parse_finish(&mut self, request: &Value) -> Result<Value, String> {
        let id = session_id(request)?;
        let (_, mut parser) = self
            .sessions
            .remove(&id)
            .ok_or_else(|| format!("KeyError: {id}"))?;
        let reason = match request.get("reason") {
            Some(v) if !v.is_null() => v.as_str().unwrap_or("").to_string(),
            _ => "stop".to_string(),
        };
        let reason = if reason.is_empty() {
            "stop".to_string()
        } else {
            reason
        };
        let events = parser.finish(Some(reason.as_str()));
        Ok(Value::Object(Map::from_iter([
            (
                "events".to_string(),
                Value::Array(events.iter().map(event_json).collect()),
            ),
            // `serve/test_tool_call_envelope.py:102` asserts the public counters after finish.
            ("unread".to_string(), Value::from(parser.unread as i64)),
            (
                "unread_names".to_string(),
                Value::Array(
                    parser
                        .unread_names
                        .iter()
                        .map(|n| Value::String(n.clone()))
                        .collect(),
                ),
            ),
            (
                "notes".to_string(),
                Value::Array(
                    parser
                        .notes
                        .iter()
                        .map(|n| Value::String(n.clone()))
                        .collect(),
                ),
            ),
        ])))
    }
}

fn session_id(request: &Value) -> Result<i64, String> {
    match request.get("id") {
        Some(v) if v.is_i64() => Ok(v.as_i64().unwrap()),
        Some(v) if v.is_f64() => Ok(v.as_f64().unwrap() as i64),
        Some(v) if v.as_str().is_some() => v
            .as_str()
            .unwrap()
            .parse::<i64>()
            .map_err(|_| format!("KeyError: {}", v)),
        Some(v) => Err(format!("KeyError: {}", v)),
        None => Err("KeyError: 'id'".to_string()),
    }
}
