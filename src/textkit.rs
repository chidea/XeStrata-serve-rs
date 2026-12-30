// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! textkit.rs — the in-process text kit: the JSONL protocol of `serve-rs/textkit.py`
//! answered without a Python child process.
//!
//! The sidecar's `_handle` (textkit.py:130-235, deleted with this port) is mirrored op-for-op
//! on the ported modules: `tokenizer.rs` (`tools/strata_tokenizer.py`), `template.rs`
//! (`serve/frontend.py` `ChatTemplate` on minijinja), `messages.rs` (`openai_to_messages`,
//! think-literal marks) and `parser.rs` (`OutputParser`, `Detokenizer`, the parse session
//! map). Startup mirrors textkit.py:60-98: `is_rad_file` -> `from_rad`, `vocab.json` ->
//! `from_dir`, `tokenizer.json` -> `from_hf`, else the "the model's tokenizer is missing"
//! failure; the template is `--template`, else the RAD-embedded one, else
//! `third_party/nonfree/qwen3.8-flash-next/chat_template.jinja`.
//!
//! Error mapping keeps `main()`'s ladder (textkit.py:247-253): a `ValueError`/`TypeError`
//! text answers `{"error": msg, "bad_request": true}` (the routes answer 400), anything else
//! answers `{"error": "Type: msg"}` (500) — the ported functions carry the exception class
//! in the string (`"KeyError: 999"`) where Python would have raised it.

use std::path::Path;

use serde_json::{json, Map, Value};

use std::collections::HashSet;

use crate::messages::{
    declared_parameters, mark_think_literals, openai_to_messages, tool_arguments,
    unmark_think_literals,
};
use crate::parser::{
    call_end, cut_arguments, param_end, parse_tool_call, ParseSessions, PREFIX_END,
};
use crate::template::{ChatTemplate, FakeTemplate, TEMPLATE_DEFAULTS};
use crate::tokenizer::{is_rad_file, rad_chat_template, FakeTokenizer, Tokenizer};

/// `template` (textkit.py:99-131): the model's `ChatTemplate`, or `FakeTemplate` under
/// `--fake` (its `thinking`/`source`/`caps` are the `getattr` defaults of `template_info`).
enum Template {
    Real(ChatTemplate),
    Fake(FakeTemplate),
}

/// The live text kit: the tokenizer, the template, the parse-session map. `--fake` has no
/// model tokenizer (`FakeTokenizer` answers encode/decode; `ParseSessions` keeps the byte
/// `FakeTokenizer` id alphabet for `parse_*`).
pub struct TextKit {
    tok: Tokenizer,
    sessions: ParseSessions,
    template: Template,
}

impl TextKit {
    /// `--fake` (textkit.py:29, 66): the byte tokenizer and the join-render template.
    pub fn fake() -> Self {
        let tok = Tokenizer::Fake(FakeTokenizer);
        let sessions = ParseSessions::new(tok.clone());
        Self {
            tok,
            sessions,
            template: Template::Fake(FakeTemplate),
        }
    }

    /// A kit over an in-memory tokenizer (tests only): `new` needs a model directory and
    /// `fake()` the byte alphabet, neither of which names a chosen vocabulary.
    #[cfg(test)]
    pub(crate) fn from_tokenizer(tok: Tokenizer) -> Self {
        let sessions = ParseSessions::new(tok.clone());
        Self {
            tok,
            sessions,
            template: Template::Fake(FakeTemplate),
        }
    }

    /// `svc.stop_ids` (server.py:6102, `stop_token_ids` :1127): the closer ids the engine
    /// emits as its last `T` line; `run_gen` keeps them out of the parse session.
    pub fn stop_ids(&self) -> Vec<u32> {
        self.tok.stop_ids()
    }

    /// `tok.token_bytes(id)` (`LogprobEntries.raw` server.py:11179-11180): the vocabulary
    /// entry's own bytes (the byte alphabet or the `<0xNN>` escape), for a logprob entry's
    /// `"bytes"`.
    pub fn token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        self.tok.token_bytes(id)
    }

    /// textkit.py:60-98: the tokenizer by path shape, then the template
    /// (`--template` > RAD-embedded > `third_party/nonfree` fallback).
    pub fn new(
        tokenizer: impl AsRef<Path>,
        template: Option<impl AsRef<Path>>,
    ) -> Result<Self, String> {
        let tpath = tokenizer.as_ref();
        let has_rad = is_rad_file(tpath);
        let tok = if has_rad {
            Tokenizer::from_rad(tpath)?
        } else if tpath.join("vocab.json").exists() {
            Tokenizer::from_dir(tpath)?
        } else if tpath.join("tokenizer.json").exists() {
            Tokenizer::from_hf(tpath.join("tokenizer.json"))?
        } else {
            return Err(format!(
                "the model's tokenizer is missing ({}); run setup again",
                tpath.join("vocab.json").display()
            ));
        };
        let template = match template {
            Some(t) => Template::Real(ChatTemplate::from_file(t).map_err(template_err)?),
            None => {
                let rad_tpl = has_rad.then(|| rad_chat_template(tpath)).transpose()?;
                match rad_tpl {
                    Some(src) => {
                        Template::Real(ChatTemplate::from_source(&src).map_err(template_err)?)
                    }
                    None => {
                        let mut t = tpath.join("chat_template.jinja");
                        if !t.exists() {
                            let nonfree = Path::new(
                                "third_party/nonfree/qwen3.8-flash-next/chat_template.jinja",
                            );
                            if nonfree.exists() {
                                t = nonfree.to_path_buf();
                            } else {
                                return Err(format!(
                                    "no chat template: {} is missing (prepare the model again with setup)",
                                    tpath.join("chat_template.jinja").display()
                                ));
                            }
                        }
                        Template::Real(ChatTemplate::from_file(t).map_err(template_err)?)
                    }
                }
            }
        };
        let sessions = ParseSessions::new(tok.clone());
        Ok(Self {
            tok,
            sessions,
            template,
        })
    }

    /// `_handle` (textkit.py:130-235): one request, one reply; `Err(text)` carries the
    /// Python exception class where the sidecar's generic handler would have prefixed one.
    pub fn handle(&mut self, req: &Value) -> Value {
        match self.dispatch(req) {
            Ok(v) => v,
            Err(e) => reply_error(&e),
        }
    }

    fn dispatch(&mut self, req: &Value) -> Result<Value, String> {
        match req.get("op").and_then(Value::as_str).unwrap_or("") {
            "ready" => Ok(json!({"ok": true, "fake": matches!(self.tok, Tokenizer::Fake(_))})),
            "encode" => Ok(json!({"ids": self.encode(req)?})),
            "decode" => Ok(json!({"text": self.decode(req)?})),
            "render" => Ok(self.render(req)?),
            // the shim's `ChatTemplate(path).render(messages, tools=..., **kwargs)`:
            // the already-split triple with an explicit template file
            // (`serve/test_chat_template.jinja`), not the pack's.
            "render_split" => {
                let path = req
                    .get("template")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "render_split needs a `template` path".to_string())?;
                let tpl = ChatTemplate::from_file(path).map_err(template_err)?;
                let messages = req
                    .get("messages")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let tools = req
                    .get("tools")
                    .filter(|v| !v.is_null())
                    .and_then(Value::as_array);
                let mut kw = defaults_map();
                if let Some(k) = req.get("kwargs").and_then(Value::as_object) {
                    for (key, val) in k {
                        kw.insert(key.clone(), val.clone());
                    }
                }
                let text = tpl.render(&messages, tools.as_deref().map(Vec::as_slice), &kw)?;
                Ok(json!({"prompt": text}))
            }
            // the pure request normalizers, for the shim's `openai_to_messages` /
            // `anthropic_to_messages` / `input_messages` imports.
            "openai_to_messages" => {
                let (messages, tools, kwargs) = openai_to_messages(req)?;
                Ok(json!({"messages": messages, "tools": tools, "kwargs": kwargs}))
            }
            "anthropic_to_messages" => {
                let (messages, tools, kwargs) =
                    crate::anthropic::anthropic_to_messages(req).map_err(|e| e.to_string())?;
                Ok(json!({"messages": messages, "tools": tools, "kwargs": kwargs}))
            }
            "input_messages" => Ok(json!({
                "messages": crate::responses::input_messages(req).map_err(|e| e.message().to_string())?,
            })),
            "head_ids" => Ok(json!({"ids": self.head_ids(req)?})),
            "phase_ids" => Ok(self.phase_ids()),
            "template_info" => Ok(self.template_info()),
            "parse_open" => Ok(self.sessions.parse_open(req)),
            "parse_feed" => Ok(self.sessions.parse_feed(req)?),
            "parse_tokens" => Ok(self.sessions.parse_tokens(req)?),
            "parse_finish" => Ok(self.sessions.parse_finish(req)?),
            // `serve-rs/pyoracle` wires the `serve/test_*.py` parser battery to these pure
            // `frontend.py` functions (`serve/frontend.py:1285,1385,1801,1843,2004,700`);
            // the values answer the Python return shape the shim re-raises/re-wraps.
            "param_end" => Ok(json!({"at": param_end(
                &text_arg(req),
                truthy(req.get("final"), false),
                req.get("name").and_then(Value::as_str),
                truthy(req.get("hold"), true),
                truthy(req.get("split_repeats"), false),
            )})),
            "call_end" => Ok(json!({"at": call_end(
                &text_arg(req),
                truthy(req.get("final"), false),
                truthy(req.get("hold"), true),
            )})),
            "cut_arguments" => Ok(json!({"value": cut_arguments(&text_arg(req))})),
            "declared_parameters" => Ok(json!({"names":
                declared_parameters(
                    req.get("tools").filter(|v| !v.is_null()),
                    req.get("name").and_then(Value::as_str),
                )
                .map(|set| {
                    let mut names: Vec<String> = set.into_iter().collect();
                    names.sort();
                    Value::Array(names.into_iter().map(Value::String).collect())
                })
                .unwrap_or(Value::Null)
            })),
            "tool_arguments" => Ok(json!({"arguments": tool_arguments(
                req.get("raw").filter(|v| !v.is_null()),
                req
                    .get("declared")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect::<HashSet<_>>())
                    .as_ref(),
            )})),
            "parse_tool_call" => {
                let mut notes = Vec::new();
                let call = parse_tool_call(
                    // the shim's key is `body` (`serve/frontend.py:2004`'s parameter name),
                    // not `text`.
                    &req.get("body")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    req.get("schema").filter(|v| !v.is_null()),
                    &mut notes,
                    truthy(req.get("recover"), false),
                )?;
                Ok(json!({"call": {
                    "name": call.name,
                    "arguments": call.arguments,
                    "id": call.id,
                }, "notes": notes}))
            }
            _ => {
                let shown = req
                    .get("op")
                    .map(py_repr)
                    .unwrap_or_else(|| "None".to_string());
                Err(format!("unknown op {shown}"))
            }
        }
    }

    /// `tok.encode(str(req.get("text", "")), bool(req.get("parse_special", True)))` (:134).
    fn encode(&self, req: &Value) -> Result<Vec<i32>, String> {
        let text = req.get("text").map(py_str).unwrap_or_default();
        let parse_special = truthy(req.get("parse_special"), true);
        self.tok.encode(&text, parse_special, &[])
    }

    /// `tok.decode([int(i) for i in req.get("ids", [])])` (:137): `int()` TypeErrors answer
    /// 500 with their class, an id outside the vocabulary answers the 400 decode message.
    fn decode(&self, req: &Value) -> Result<String, String> {
        let ids: Vec<i32> = match req.get("ids") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::Bool(b) => Ok(i64::from(*b) as i32),
                    Value::Number(n) => Ok(n.as_i64().unwrap_or(0) as i32),
                    Value::String(s) => s.trim().parse::<i32>().map_err(|_| {
                        format!("invalid literal for int() with base 10: '{}'", py_repr(v))
                    }),
                    other => Err(format!(
                        "int() argument must be a string or a real number, not '{}'",
                        py_type(other)
                    )),
                })
                .collect::<Result<Vec<i32>, String>>()?,
            Some(v) => return Err(format!("'{}' object is not iterable", py_type(v))),
        };
        self.tok
            .decode(&ids)
            .map_err(|_| "tokens: an id outside the model's vocabulary".to_string())
    }

    /// `_render` (textkit.py:123-128): `openai_to_messages`, then
    /// `template.render(messages, tools=tools, **{**TEMPLATE_DEFAULTS, **(kwargs or {})})`;
    /// the resolved triple rides along so the routes keep `Service.last_prompt`.
    fn render(&mut self, req: &Value) -> Result<Value, String> {
        let (messages, tools, kwargs) = openai_to_messages(req)?;
        let mut kw = defaults_map();
        if let Some(k) = kwargs.as_ref().filter(|v| !v.is_empty()) {
            for (key, val) in k {
                kw.insert(key.clone(), val.clone());
            }
        }
        let text = match &self.template {
            Template::Real(t) => t.render(&messages, tools.as_deref(), &kw)?,
            Template::Fake(t) => t.render(&messages, tools.as_deref(), &kw),
        };
        Ok(json!({"prompt": text, "messages": messages, "tools": tools, "kwargs": kwargs}))
    }

    /// `head_ids` (textkit.py:146-158, `_head_ids` server.py:7911): mark the literals,
    /// render without the generation prompt, cut at `Service.PREFIX_END`, encode with the
    /// unmarked plain spans.
    fn head_ids(&mut self, req: &Value) -> Result<Vec<i32>, String> {
        let msgs = req
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let (marked, marked_tools, changed) = mark_think_literals(&msgs, req.get("tools"));
        let mut kw = defaults_map();
        if let Some(k) = req.get("kwargs").and_then(Value::as_object) {
            for (key, val) in k {
                kw.insert(key.clone(), val.clone());
            }
        }
        kw.insert("add_generation_prompt".into(), json!(false));
        let marked_slice = marked_tools
            .as_ref()
            .and_then(Value::as_array)
            .map(Vec::as_slice);
        let text = match &self.template {
            Template::Real(t) => t.render(&marked, marked_slice, &kw)?,
            Template::Fake(t) => t.render(&marked, marked_slice, &kw),
        };
        let text = match text.find(PREFIX_END) {
            Some(cut) => text[..cut].to_string(),
            None => text,
        };
        if changed {
            let (text, plain) = unmark_think_literals(&text);
            return self.encode_text(&text, true, &plain);
        }
        self.encode_text(&text, true, &[])
    }

    fn encode_text(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[crate::tokenizer::Span],
    ) -> Result<Vec<i32>, String> {
        self.tok.encode(text, parse_special, plain)
    }

    /// `phase_ids` (textkit.py:159-197, `_phase_token_ids` server.py:8206-8241): the
    /// 3-phase sampler's marker ids; `{}` for a harmony template.
    fn phase_ids(&self) -> Value {
        let (op_t, cl, harmony) = match &self.template {
            Template::Real(t) => (t.think_open.clone(), t.think_close.clone(), t.harmony),
            Template::Fake(_) => (None, None, false),
        };
        if harmony {
            return json!({});
        }
        // the sidecar's source literal is the plain "<think>" (textkit.py:196: the zero-width
        // in the rendered docs is a display artifact); the pack registers the plain form as
        // special id 248068, so the marked spelling would resolve to None and drop the key.
        let think_lit = "<think>";
        let call_start = concat!("<tool", "_call>").to_string();
        let tool_end = concat!("</tool", "_call>").to_string();
        let think_m: Vec<String> = op_t
            .filter(|s| !s.is_empty())
            .map(|s| vec![s])
            .unwrap_or_else(|| vec![think_lit.into()]);
        let ans_m: Vec<String> = cl
            .filter(|s| !s.is_empty())
            .map(|s| vec![s])
            .unwrap_or_else(|| vec![crate::parser::THINK_END.into()]);
        let tool_m = vec![
            call_start.clone(),
            "<|tool_call|>".into(),
            "<|call|>".into(),
            call_start,
        ];
        let end_m = vec![
            tool_end.clone(),
            "<|/tool_call|>".into(),
            tool_end,
            concat!("<|im_", "end|>").into(),
            "<|endoftext|>".into(),
        ];
        let mut out = Map::new();
        for (key, markers) in [
            ("phase_think_ids", think_m),
            ("phase_ans_ids", ans_m),
            ("phase_tool_ids", tool_m),
            ("phase_end_ids", end_m),
        ] {
            let mut ids: Vec<i32> = Vec::new();
            for m in markers {
                if let Some(tid) = self.single_special(&m) {
                    if !ids.contains(&tid) {
                        ids.push(tid);
                    }
                }
            }
            if !ids.is_empty() {
                out.insert(key.into(), json!(ids));
            }
        }
        Value::Object(out)
    }

    /// `_single_special_token_id` (server.py:8177, textkit.py:164-183): the marker's id when
    /// `special_tokens` maps it to a non-negative in-vocabulary int (the `isinstance(tid,
    /// int) and not isinstance(tid, bool)` branch — the ported tokenizers always carry a
    /// `special_tokens` map, so the `encode` fallback path is unreachable).
    fn single_special(&self, marker: &str) -> Option<i32> {
        if marker.is_empty() {
            return None;
        }
        let n_vocab = self.tok.tokens().len() as i32;
        let tid = *self.tok.special_tokens().get(marker)?;
        Some(tid).filter(|tid| *tid >= 0 && *tid < n_vocab)
    }

    /// `_tool_call_opener_ids` (server.py:8979-8995): the tool-call openers the tokenizer
    /// encodes as ONE token (`tok.encode(marker, parse_special=True)`), deduplicated and
    /// in-vocabulary; `run_gen` masks them at -100.0 when `tool_choice` is `none`
    /// (server.py:9333). The `info["logit_bias"] == 1` capability gate lives at the call
    /// site, and the marker list keeps the oracle's order (its `CALL_START` first, the
    /// `concat!` spelling of the same literal last).
    pub fn tool_call_opener_ids(&self) -> Vec<i64> {
        let tokens = self.tok.tokens();
        // `len(tokens) if tokens else None`: an empty alphabet (the `--fake` tokenizer)
        // carries no upper bound to check.
        let n_vocab = (!tokens.is_empty()).then(|| tokens.len() as i64);
        let mut ids: Vec<i64> = Vec::new();
        for marker in [
            concat!("<tool", "_call>"), // CALL_START
            "<|tool_call|>",
            "<|call|>",
            concat!("<function", "_calls>"),
        ] {
            let tids = match self.tok.encode(marker, true, &[]) {
                Ok(v) => v,
                Err(_) => continue, // `except Exception: continue`
            };
            if tids.len() == 1 {
                let tid = tids[0] as i64;
                if tid >= 0 && n_vocab.map_or(true, |n| tid < n) && !ids.contains(&tid) {
                    ids.push(tid);
                }
            }
        }
        ids
    }

    /// `template_info` (textkit.py:211-215, GET /props server.py:13422): source + caps of
    /// the live template.
    fn template_info(&self) -> Value {
        match &self.template {
            Template::Real(t) => {
                json!({"source": t.source, "caps": t.caps, "thinking": t.thinking})
            }
            Template::Fake(_) => json!({"source": "", "caps": {}, "thinking": null}),
        }
    }
}

/// `{**TEMPLATE_DEFAULTS}` — the sidecar merges the request kwargs over this base.
fn defaults_map() -> Map<String, Value> {
    let mut kw = Map::new();
    kw.insert(TEMPLATE_DEFAULTS.0.into(), json!(TEMPLATE_DEFAULTS.1));
    kw
}

/// `ChatTemplate(...)` raises `TemplateRequestError` (`jinja2.exceptions.TemplateError`,
/// `ValueError`, serve/frontend.py:63): the `(ValueError, TypeError)` ladder arm wins, so
/// the message answers bare with `bad_request` (a 400).
fn template_err(e: crate::template::TemplateRequestError) -> String {
    e.message
}

/// `bool(value)` with the `req.get(key, default)` fallback.
fn truthy(v: Option<&Value>, default: bool) -> bool {
    match v {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `req.get("text", "")` for the pure-text ops: a missing or non-string value is `""`.
fn text_arg(req: &Value) -> String {
    req.get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Python `str(value)` for a non-string JSON scalar in `encode` (`str(req.get("text", ""))`).
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => {
            if *b {
                "True".into()
            } else {
                "False".into()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("'{}': {}", k, py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python `repr(value)` (the `unknown op %r` message, the `int()` invalid-literal quote).
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{}'", s),
        other => py_str(other),
    }
}

/// Python `type(value).__name__` for the `int()`/iteration TypeError texts.
fn py_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `main()`'s except ladder (textkit.py:247-253): a `ValueError`/`TypeError` text is the
/// bare message with `bad_request`; anything else carries its class name.
fn reply_error(e: &str) -> Value {
    for class in ["KeyError", "IndexError", "OSError", "RuntimeError"] {
        if e.starts_with(&format!("{class}: ")) {
            return json!({"error": e});
        }
    }
    json!({"error": e, "bad_request": true})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::BpeTokenizer;

    /// `_tool_call_opener_ids` (server.py:8985-8994): each marker `tok.encode(marker,
    /// parse_special=True)` spells as ONE token joins the list in the oracle's order,
    /// in-vocabulary and deduplicated (`<|call|>` is not in this vocabulary, so its
    /// multi-piece encoding is skipped and the repeated `CALL_START` id is not listed
    /// twice).
    #[test]
    fn tool_call_opener_ids_keeps_single_token_markers() {
        let bpe = BpeTokenizer::new(
            vec![
                "<|im_start|>".to_string(),
                "a".to_string(),
                "<tool_call>".to_string(),
                "<|tool_call|>".to_string(),
                "</s>".to_string(),
                // `<|call|>` and `<tool_call>` are not specials here, so their plain
                // pieces must exist in the vocabulary: `encode` returns several ids (the
                // oracle skips the marker) instead of failing on a token outside it.
                "<".to_string(),
                "|".to_string(),
                "c".to_string(),
                "l".to_string(),
                ">".to_string(),
                "f".to_string(),
                "u".to_string(),
                "n".to_string(),
                "t".to_string(),
                "i".to_string(),
                "o".to_string(),
                "_".to_string(),
                "s".to_string(),
            ],
            Vec::new(),
            // 3: the special tokens encode() reads whole; 1: the plain pieces.
            Some(vec![3, 1, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
            "gpt2",
            None,
            None,
        )
        .expect("in-memory BPE");
        let kit = TextKit::from_tokenizer(Tokenizer::Bpe(bpe));
        assert_eq!(kit.tool_call_opener_ids(), vec![2, 3]);
    }

    /// `len(tokens) if tokens else None` (server.py:8984): the `--fake` byte alphabet
    /// names no vocabulary to bound, and no marker encodes as one byte, so the list is
    /// empty (the oracle answers `[]` for a tokenizer with no single-token opener).
    #[test]
    fn tool_call_opener_ids_are_empty_for_the_fake_tokenizer() {
        assert_eq!(TextKit::fake().tool_call_opener_ids(), Vec::<i64>::new());
    }
}
