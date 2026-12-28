// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Golden-vector check for the Rust `template` port: the rad pack's embedded
//! chat template (`ST.rad_chat_template`, the same source `textkit.py` picks
//! first) renders byte-identical prompts through minijinja, and
//! `template_info` reports the same `source`/`caps`/`thinking` the Python
//! sidecar answered.

#[path = "common/mod.rs"]
mod common;

use serde_json::{json, Map, Value};
use xestrata_serve_rs::template::{ChatTemplate, FakeTemplate};
use xestrata_serve_rs::tokenizer;

const PACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../XeStrata-data/packs/iq3_s/tokenizer"
);

/// `textkit.py:75-97` order: the rad container's embedded template first, then
/// the `third_party/nonfree/qwen3.8-flash-next/chat_template.jinja` fallback,
/// then the pack's own `chat_template.jinja` (the unpacked pack has no `.rad`
/// container, so the fallback carries the same source the goldens captured).
fn rad_template() -> ChatTemplate {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate parent");
    let source = match tokenizer::rad_chat_template(PACK) {
        Ok(s) if !s.is_empty() => s,
        _ => std::fs::read_to_string(
            root.join("third_party/nonfree/qwen3.8-flash-next/chat_template.jinja"),
        )
        .or_else(|_| std::fs::read_to_string(format!("{PACK}/chat_template.jinja")))
        .expect("chat template source"),
    };
    ChatTemplate::from_source(&source).expect("template compiles")
}

fn messages(req: &Value) -> Vec<Value> {
    req.get("messages")
        .and_then(Value::as_array)
        .map(|a| a.clone())
        .unwrap_or_default()
}

/// `openai_to_messages` (frontend.py:801, the messages child) runs each tool
/// through `_chat_tool` (:785) before `ChatTemplate.render`, and the goldens
/// were captured through it: a Chat Completions `{"type": "function",
/// "function": {..}}` reaches the template unwrapped.
fn chat_tool(t: &Value) -> Value {
    if t.get("type").and_then(Value::as_str) == Some("function") {
        if let Some(f) = t.get("function") {
            return f.clone();
        }
    }
    t.clone()
}

fn tools(req: &Value) -> Option<Vec<Value>> {
    req.get("tools")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(chat_tool).collect())
}

/// `openai_to_messages` (:801, the messages child) builds the template kwargs
/// from `reasoning_effort` / `chat_template_kwargs` / `preserve_thinking` —
/// never from a raw `kwargs` object — and the goldens echo `kwargs: {}`, so
/// every captured row rendered with the defaults.
fn kwargs(_req: &Value) -> Map<String, Value> {
    Map::new()
}

#[test]
fn golden_render() {
    let tpl = rad_template();
    for (req, expect) in common::vectors("render") {
        let got = tpl.render(&messages(&req), tools(&req).as_deref(), &kwargs(&req));
        // The empty-messages row captured the template's own
        // `raise_exception('No messages provided.')` as a 400.
        if let Some(err) = expect.get("error").and_then(Value::as_str) {
            assert_eq!(got.expect_err("render must raise"), err, "render {}", req);
            continue;
        }
        // The captured reply echoes the request beside `prompt`; the prompt
        // text itself must be byte-identical.
        assert_eq!(
            got.unwrap_or_else(|e| panic!("render: {e}")),
            expect
                .get("prompt")
                .and_then(Value::as_str)
                .expect("prompt in expectation"),
            "render {}",
            req
        );
    }
}

#[test]
fn golden_template_info() {
    let tpl = rad_template();
    for (req, expect) in common::vectors("template_info") {
        assert_eq!(
            json!({
                "source": tpl.source,
                "caps": tpl.caps,
                "thinking": tpl.thinking,
            }),
            expect,
            "template_info {}",
            req
        );
    }
}

/// `FakeTemplate` (`textkit.py:58-66`): no thinking, and the prompt is the
/// messages joined by a newline plus the `assistant:` cue.
#[test]
fn fake_template_render() {
    let fake = FakeTemplate;
    assert_eq!(fake.thinking(), None);
    let messages = [
        json!({ "role": "system", "content": "be brief" }),
        json!({ "role": "user", "content": "hi" }),
        json!({ "role": "assistant", "content": "" }),
    ];
    assert_eq!(
        fake.render(&messages, None, &Map::new()),
        "system: be brief\nuser: hi\nassistant: \nassistant:"
    );
}
