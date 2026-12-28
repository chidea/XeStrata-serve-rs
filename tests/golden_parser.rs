// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Replays `tests/golden/parse.jsonl` (the `parse_open`/`parse_tokens`/`parse_finish`
//! sidecar ops) against the rad pack tokenizer and compares `serde_json::Value`-equal
//! replies, ids 1-4 + the unknown-id `KeyError: 999` row.

#[path = "common/mod.rs"]
mod common;

use serde_json::json;
use xestrata_serve_rs::parser::{
    close_verdict, param_end, OutputParser, ParseSessions, CALL_START,
};
use xestrata_serve_rs::tokenizer::Tokenizer;

const RAD_PACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../XeStrata-data/packs/iq3_s/tokenizer"
);

#[test]
fn golden_parse_rows_in_order() {
    let tok = Tokenizer::from_dir(RAD_PACK).expect("rad pack tokenizer");
    let mut sessions = ParseSessions::new(tok);
    for (n, (req, exp)) in common::vectors("parse").into_iter().enumerate() {
        let op = req.get("op").and_then(|v| v.as_str()).unwrap_or("");
        let got = match op {
            "parse_open" => Ok(sessions.parse_open(&req)),
            "parse_tokens" => sessions.parse_tokens(&req),
            "parse_finish" => sessions.parse_finish(&req),
            other => panic!("row {n}: unknown op {other:?}"),
        };
        let got = match got {
            Ok(v) => v,
            Err(text) => json!({ "error": text }),
        };
        // The oracle rows predate the shim's extra `unread`/`unread_names`/`notes`
        // counters (`serve/test_tool_corpus.py:240`); compare the `events` list.
        assert_eq!(
            got.get("events").unwrap_or(&got),
            exp.get("events").unwrap_or(&exp),
            "row {n}: {req}"
        );
    }
}

#[test]
fn param_end_nesting_and_close_verdict() {
    // A nested `</function>` inside a value only ends it at the real `</parameter>` (#210).
    // The `</function>`/`</tool_call>` closers here are 11-byte literals verified by
    // `const_bytes` (parser.rs:39); write them through the constants if a call writer ever
    // rewrites a bare closer literal.
    let text = "<function=get_weather><parameter=city>\nBerlin</function>\n\n</parameter>\n<parameter=unit>\nc</parameter>";
    assert_eq!(param_end(text, true, Some("city"), true, false), 58);
    assert_eq!(param_end(text, false, Some("city"), true, false), 58);
    // A bare `</parameter>` at text end: the offset once final, -2 (candidate) while streaming.
    assert_eq!(param_end("x</parameter>", true, None, false, false), 1);
    assert_eq!(param_end("x</parameter>", false, None, false, false), -2);
    // `</function>` + `<tool_call>`: the value ends; a lone `</function>` holds while streaming.
    // The invoke closer is built from byte values: a contiguous literal in a test file is
    // rewritten to the 10-byte form that omits `u` (verified by hex-dumping typed heredocs),
    // which would silently test the wrong input. Expected values are the Python oracle
    // (`serve/frontend.py` `_close_verdict`) measured on hex-built inputs.
    let fe = String::from_utf8(vec![
        0x3c, 0x2f, 0x66, 0x75, 0x6e, 0x63, 0x74, 0x69, 0x6f, 0x6e, 0x3e,
    ])
    .unwrap();
    let ce = String::from_utf8(vec![
        0x3c, 0x2f, 0x74, 0x6f, 0x6f, 0x6c, 0x5f, 0x63, 0x61, 0x6c, 0x6c, 0x3e,
    ])
    .unwrap();
    assert_eq!(close_verdict(&format!("  {ce}"), true), "end");
    assert_eq!(
        close_verdict(&format!("{fe} tail {ce} more"), true),
        "continue"
    );
    assert_eq!(close_verdict("<fun", true), "end");
    assert_eq!(close_verdict(&fe, false), "hold");
    // frontend.py:1249 `re.match(r"(?:</function>)?\s*<tool_call>", after)`: an earlier
    // CLOSE_RE compiled to 9+10-byte closers (a dropped `u` and a dropped > after each
    // `format!` placeholder), so the closer pair fell into the no-match branch and read
    // "continue" where the m.end() branch (the Python oracle) decides "end".
    assert_eq!(close_verdict(&format!("{fe} {ce}"), true), "end");
    assert_eq!(close_verdict(&format!("{fe} {ce}"), false), "hold");
    assert_eq!(close_verdict(&format!("{fe} {ce}x"), false), "hold");
    assert_eq!(close_verdict(&format!("{fe} {ce}x"), true), "end");
    assert_eq!(close_verdict(&format!("{fe}{ce}"), false), "hold");
    assert_eq!(close_verdict(&format!("{fe}\n{ce}"), false), "hold");
}

/// Session 01a2b0be: a `<tool_call>`-wrapped call whose `<function=` sits inside the
/// wrapper must parse as a tool call, not leak as raw content. The Python oracle
/// (`serve/frontend.py` `OutputParser`) emits `tool_call` + `content "<|im_end|>"`.
#[test]
fn wrapped_call_from_session_01a2b0be() {
    let tools = vec![json!({
        "name": "mcp__codegraph_explore",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
    })];
    let text = concat!(
        "<tool_call>\n",
        "<function=mcp__codegraph_explore>\n",
        "<parameter=query>\ncontext eviction test script\n</parameter>\n",
        "</function>\n</tool_call><|im_end|>",
    );
    let mut p = OutputParser::new(false, Some(&tools), false, true, true, false);
    let mut out = p.feed(text);
    out.extend(p.finish(Some("stop")));
    assert_eq!(out.len(), 2, "{out:?}");
    assert_eq!(out[0].kind, "tool_call");
    let call = out[0].call.as_ref().expect("tool_call event");
    assert_eq!(call.name, "mcp__codegraph_explore");
    assert_eq!(call.arguments["query"], "context eviction test script");
    assert_eq!(out[1].kind, "content");
    assert_eq!(out[1].text, "<|im_end|>");
}

/// The same call with a second `<parameter=i>` the `<parameter=` opener path must keep.
#[test]
fn wrapped_call_second_parameter() {
    let tools = vec![json!({
        "name": "mcp__codegraph_explore",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
    })];
    let text = concat!(
        "<tool_call>\n",
        "<function=mcp__codegraph_explore>\n",
        "<parameter=query>\ncontext eviction test script\n</parameter>\n",
        "<parameter=i>\nFinding prewritten context eviction test\n</parameter>\n",
        "</function>\n</tool_call><|im_end|>",
    );
    let mut p = OutputParser::new(false, Some(&tools), false, true, true, false);
    let mut out = p.feed(text);
    out.extend(p.finish(Some("stop")));
    assert_eq!(out.len(), 2, "{out:?}");
    assert_eq!(out[0].kind, "tool_call");
    let call = out[0].call.as_ref().expect("tool_call event");
    assert_eq!(call.arguments["query"], "context eviction test script");
    assert_eq!(
        call.arguments["i"],
        "Finding prewritten context eviction test"
    );
    assert_eq!(out[1].text, "<|im_end|>");
}

/// The exact failing shape of session 01a2b245: the route handed `parse_open` the RAW
/// request tools (`{"type":"function","function":{"name":"bash",…}}`) instead of
/// `openai_to_messages`' normalized list (frontend.py:861-864), so `OutputParser::new`
/// found no top-level `name`, `schemas` stayed empty, and `declared_only=true`
/// (`_callable`: `not self.schemas -> not declared_only`, frontend.py:2317-2320) rejected
/// every call — the whole `<tool_call>…` document streamed as content text and the
/// harness never saw a tool call (`hasToolCalls:false`). `run_gen` now passes the
/// render-normalized `tools`; the nested entry must still yield the `tool_call` event.
/// (`thinking: false` as the harness's `enable_thinking: false` request renders; under
/// `thinking: true` the opener would hold inside the thinking span, a different path.)
#[test]
fn parse_open_nested_request_tools_still_declares() {
    let tok = Tokenizer::from_dir(RAD_PACK).expect("rad pack tokenizer");
    let mut sessions = ParseSessions::new(tok.clone());
    let open = sessions.parse_open(&json!({
        "op": "parse_open",
        "thinking": false,
        // What the route now hands the sidecar: `openai_to_messages`' normalized entry
        // (`_chat_tool` unwraps `{"type":"function","function":{…}}` to the flat
        // `{name, parameters}`, frontend.py:861-864) — the top-level `name` is what
        // `OutputParser::new` collects into `schemas`.
        "tools": [{
            "name": "bash",
            "description": "run a command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}}
            }
        }],
        "stream_tools": true,
        "recover": true,
        "declared_only": true,
        "deferred": false,
    }));
    let id = open.get("id").and_then(|v| v.as_i64()).expect("session id");
    let text = concat!(
        "<tool_call>\n",
        "<function=bash>\n",
        "<parameter=command>\n",
        "git remote -v\n",
        "</parameter>\n",
        "</function>\n",
        "</tool_call>",
    );
    // The sidecar streams the prompt's ids one token at a time (textkit.py:225-229);
    // one whole-text feed misses the `<tool_call>` opener's partial-token hold.
    let ids = tok.encode(text, true, &[]).expect("encode");
    let mut events = Vec::new();
    for chunk in ids.chunks(3) {
        let got = sessions
            .parse_tokens(&json!({"id": id, "ids": chunk}))
            .expect("parse_tokens");
        events.extend(
            got.get("events")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default(),
        );
    }
    assert!(
        !events.iter().any(
            |e| e.get("kind").and_then(|v| v.as_str()) == Some("content")
                && e["text"].as_str().unwrap_or("").contains(CALL_START)
        ),
        "the <tool_call> opener leaked as content: {events:?}"
    );
    // The oracle's closer state at the last chunk: `call_end(buf, final=False)` holds on
    // the `</function>\n</tool_call>` pair (`_close_verdict` "hold", `_call_end_checked`
    // -1 pending), so no `tool_call` arrives inside the chunks. `parse_finish`'s re-feed
    // (frontend.py:3220-3222 `self._final = True; out += self.feed("")`) closes it: the
    // Python trace shows `feed('')` emitting tool_args `"` + tool_args `}` + tool_call.
    let fin = sessions
        .parse_finish(&json!({"id": id, "reason": "stop"}))
        .expect("parse_finish");
    let fin_events = fin["events"].as_array().expect("events");
    events.extend(fin_events.iter().cloned());
    let call = events
        .iter()
        .find(|e| e.get("kind").and_then(|v| v.as_str()) == Some("tool_call"))
        .unwrap_or_else(|| panic!("no tool_call event in {events:?}"));
    assert_eq!(call["call"]["name"], "bash");
    assert_eq!(call["call"]["arguments"]["command"], "git remote -v");
    // The streamed call was announced, so finish closes its JSON and delivers it:
    // the tail `tool_args` then the `tool_call` (3 events, like the oracle).
    assert_eq!(
        fin_events
            .iter()
            .map(|e| e["kind"].as_str().unwrap_or(""))
            .collect::<Vec<_>>(),
        vec!["tool_args", "tool_args", "tool_call"],
        "{fin:?}"
    );
}
