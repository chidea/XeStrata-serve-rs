// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Golden-vector check for the Rust `messages` port: `openai_to_messages`
//! (frontend.py:801) answers the same `(messages, tools, kwargs)` tuple as the
//! Python sidecar for every `tests/golden/messages.jsonl` row, and the same
//! `ValueError`/`TypeError` texts (which `textkit.py` answers as a 400) for the
//! invalid ones.

#[path = "common/mod.rs"]
mod common;

use serde_json::{json, Map, Value};
use xestrata_serve_rs::messages::openai_to_messages;

#[test]
fn golden_messages() {
    for (n, (req, exp)) in common::vectors("messages").into_iter().enumerate() {
        let got = match openai_to_messages(&req) {
            Ok((messages, tools, kwargs)) => {
                let mut out = Map::new();
                out.insert("messages".into(), Value::Array(messages));
                out.insert(
                    "tools".into(),
                    tools.map(Value::Array).unwrap_or(Value::Null),
                );
                out.insert("kwargs".into(), Value::Object(kwargs.unwrap_or_default()));
                Value::Object(out)
            }
            Err(e) => json!({ "error": e, "bad_request": true }),
        };
        assert_eq!(got, exp, "messages.jsonl:{}", n + 1);
    }
}
