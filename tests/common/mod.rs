// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Golden-vector harness for the textkit Rust port.
//!
//! Each `serve-rs/tests/golden/<op>.jsonl` line is `request_json \t expected_reply_json`,
//! captured from the real Python sidecar (`serve-rs/textkit.py`) against the rad pack
//! tokenizer. Ported Rust ops must answer `serde_json::Value`-equal to the expectation.

use serde_json::Value;
use std::fs;
use std::path::Path;

pub fn vectors(op: &str) -> Vec<(Value, Value)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
        .join(format!("{op}.jsonl"));
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let (req, exp) = line.split_once('\t').unwrap_or_else(|| {
            panic!(
                "{}:{}: no tab between request and expectation",
                path.display(),
                n + 1
            )
        });
        out.push((
            serde_json::from_str(req)
                .unwrap_or_else(|e| panic!("{}:{}: {e}", path.display(), n + 1)),
            serde_json::from_str(exp)
                .unwrap_or_else(|e| panic!("{}:{}: {e}", path.display(), n + 1)),
        ));
    }
    out
}
