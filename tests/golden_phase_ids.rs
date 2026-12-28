// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Replays `tests/golden/phase_ids.jsonl` (the `phase_ids` sidecar op) through the
//! in-process kit on the rad pack: the 3-phase sampler FSM needs `phase_think_ids`
//! (the plain `<think>` special, id 248068) beside the ans/tool/end sets, or the
//! engine never enters the thinking phase and the turn leaks its markers as text.

#[path = "common/mod.rs"]
mod common;

use xestrata_serve_rs::textkit::TextKit;

const RAD_PACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../XeStrata-data/packs/iq3_s/tokenizer"
);

#[test]
fn golden_phase_ids_row() {
    let mut kit = TextKit::new(RAD_PACK, None::<&str>).expect("rad pack kit");
    for (n, (req, exp)) in common::vectors("phase_ids").into_iter().enumerate() {
        let got = kit.handle(&req);
        assert_eq!(got, exp, "row {n}: {req}");
    }
}
