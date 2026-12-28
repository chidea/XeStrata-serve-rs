// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Golden-vector check for the Rust `tokenizer` port: the pack directory
//! resolves through the same `from_dir` path `textkit.py` picks (the pack is
//! an unpacked directory, not a `.rad` container), and every `encode`/`decode`
//! reply must be `serde_json::Value`-equal to the captured Python answer.

#[path = "common/mod.rs"]
mod common;

use serde_json::{json, Value};
use xestrata_serve_rs::tokenizer::Tokenizer;

const PACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../XeStrata-data/packs/iq3_s/tokenizer"
);

fn pack_tokenizer() -> Tokenizer {
    Tokenizer::from_dir(PACK).expect("pack tokenizer loads via from_dir")
}

fn as_i32s(v: Option<&Value>) -> Vec<i32> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|x| x.as_i64().expect("int id") as i32)
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn golden_encode() {
    let tok = pack_tokenizer();
    for (req, expect) in common::vectors("encode") {
        let text = req.get("text").and_then(Value::as_str).unwrap_or("");
        let parse_special = req
            .get("parse_special")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let ids = tok
            .encode(text, parse_special, &[])
            .expect("encode succeeds");
        let reply = json!({ "ids": ids });
        assert_eq!(reply, expect, "encode {}", req);
    }
}

#[test]
fn golden_decode() {
    let tok = pack_tokenizer();
    for (req, expect) in common::vectors("decode") {
        let ids = as_i32s(req.get("ids"));
        // textkit.py maps token-range errors to this exact 400 body.
        let reply = match tok.decode(&ids) {
            Ok(text) => json!({ "text": text }),
            Err(_) => json!({
                "error": "tokens: an id outside the model's vocabulary",
                "bad_request": true,
            }),
        };
        assert_eq!(reply, expect, "decode {}", req);
    }
}
