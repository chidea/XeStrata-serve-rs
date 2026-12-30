// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Unit tests for the pure protocol/JSON helpers (no engine process needed).

use serde_json::{json, Map, Value};
use xestrata_serve_rs::engine::{parse_line, sampling_keys, Event};
use xestrata_serve_rs::gen::{clamp_max_new, fit_floor};
use xestrata_serve_rs::openai;
use xestrata_serve_rs::replies::{self, now, Replies};
use xestrata_serve_rs::routes::{lcp, row_offsets_body};
use xestrata_serve_rs::sampling::{
    auto_base_sampling, card_family, default_sampling_for, effective_sampling_mode,
    head_boundary_tokens, model_card_sampling, phase_gate, strip_lower_phase_and_edt,
};

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

#[test]
fn parse_line_events() {
    assert!(parse_line("READY").is_none());
    assert!(parse_line("INFO version=x").is_none());
    assert_eq!(parse_line("T 42"), Some(Event::Token(42)));
    assert_eq!(
        parse_line("PP 128 1024 12.5 102.4"),
        Some(Event::Progress {
            read: 128,
            total: 1024,
            ms: 12.5,
            tok_s: 102.4
        })
    );
    assert_eq!(parse_line("RESUME 64"), Some(Event::Reused(64)));
    match parse_line("DONE 5 10 100.0 50.0 stop 0 0 3 1 1 0 0.0 10 0").unwrap() {
        Event::Done(info) => {
            assert_eq!(info.generated, 5);
            assert_eq!(info.prompt_tokens, 10);
            assert_eq!(info.finish, "stop");
            assert_eq!(info.reused, Some(3));
        }
        other => panic!("expected Done, got {other:?}"),
    }
    assert_eq!(
        parse_line("ERR out of memory"),
        Some(Event::Error("out of memory".into()))
    );
    assert_eq!(parse_line("LP 1 2"), None);
}

#[test]
fn sampling_keys_subset() {
    let req: serde_json::Value = serde_json::from_str(
        r#"{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.1,"repetition_penalty":1.1,
            "frequency_penalty":0.2,"presence_penalty":0.3,"seed":123,"refusal_removal":false}"#,
    )
    .unwrap();
    assert_eq!(
        openai::sampling_keys(&req),
        " temperature=0.7 top_p=0.9 top_k=40 min_p=0.1 penalty_repeat=1.1 penalty_freq=0.2 \
         penalty_present=0.3 penalty_last_n=64 seed=123 cvec=0"
    );
    assert_eq!(openai::sampling_keys(&serde_json::json!({})), "");
    // top_k clamps like server.py:2185-2187 (any int >= 0 is emitted; 0 or >64 -> 64).
    assert_eq!(
        openai::sampling_keys(&serde_json::json!({"top_k": 0})),
        " top_k=64"
    );
    assert_eq!(
        openai::sampling_keys(&serde_json::json!({"top_k": 100})),
        " top_k=64"
    );
}

#[test]
fn max_new_and_stop() {
    assert_eq!(
        openai::max_new(&serde_json::json!({"max_tokens": 10})),
        Some(10)
    );
    assert_eq!(
        openai::max_new(&serde_json::json!({"max_completion_tokens": 20})),
        Some(20)
    );
    assert_eq!(
        openai::max_new(&serde_json::json!({"max_tokens": -1})),
        None
    );
    assert_eq!(
        openai::stop_strings(&serde_json::json!({"stop": "<|end|>"})).unwrap(),
        vec!["<|end|>"]
    );
    assert_eq!(
        openai::stop_strings(&serde_json::json!({"stop": ["a", "", "b"]})).unwrap(),
        vec!["a", "b"]
    );
    assert!(openai::stop_strings(&serde_json::json!({"stop": 5})).is_err());
    assert_eq!(
        openai::cut("hello <|end|> world", &["<|end|>".into()]),
        ("hello ".into(), true)
    );
    assert_eq!(openai::cut("plain", &["x".into()]), ("plain".into(), false));
    assert_eq!(openai::cut("aXbX", &["X".into()]), ("a".into(), true)); // earliest hit
}

#[test]
fn error_bodies_match_v1_shape() {
    let v = openai::error_body(401, "missing or wrong API key", None, None, None);
    assert_eq!(v["error"]["type"], "authentication_error");
    let v = openai::error_body(500, "boom", None, None, None);
    assert_eq!(v["error"]["type"], "server_error");
    let v = openai::error_body(400, "bad", None, Some("stop"), None);
    assert_eq!(v["error"]["type"], "invalid_request_error");
    assert_eq!(v["error"]["param"], "stop");
    assert_eq!(v["error"]["code"], serde_json::Value::Null);
}

#[test]
fn ids_and_fingerprint_stable_shape() {
    let id = openai::new_id("chatcmpl");
    assert!(id.starts_with("chatcmpl-") && id.len() == 33, "{id}");
    let fp = openai::system_fingerprint(Some("0.1.0"), "model-q4");
    assert!(fp.starts_with("fp_") && fp.len() == 15, "{fp}");
    assert_eq!(fp, openai::system_fingerprint(Some("0.1.0"), "model-q4"));
    // bit-equal to the oracle: `"fp_" + sha256(f"{version}|{model}").hexdigest()[:12]`
    // (server.py:10656-10658), and an unset version hashes the empty string.
    assert_eq!(fp, "fp_3e85ee5984a2");
    assert_eq!(
        openai::system_fingerprint(None, "xestrata"),
        "fp_868addef7540"
    );
    assert_eq!(openai::usage(10, 5)["total_tokens"], 15);
}

#[test]
fn with_history_tools_adds_called_names() {
    // with_history_tools / _history_call_names (server.py:9484-9525, #4663).
    let req: serde_json::Value = serde_json::from_str(
        r#"{"messages":[{"role":"user","content":"hi"},
                        {"role":"assistant","tool_calls":[{"id":"c1","function":{"name":"lookup"}}]},
                        {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"deliver"}]},
                        {"role":"tool","tool_call_id":"c1","content":"ok"}],
            "input":[{"type":"function_call","name":"fetch","namespace":"crm"},
                     {"type":"custom_tool_call","name":"run"},
                     {"type":"function_call","name":"fetch","namespace":"crm"},
                     {"type":"response.output_item.added","name":"ignored"}]}"#,
    )
    .unwrap();
    let tools = serde_json::json!([{"name": "get_weather", "type": "function"}]);
    // Each history name joins as the empty-schema stub, in first-seen order, never twice.
    assert_eq!(
        openai::with_history_tools(&tools, &req),
        serde_json::json!([
            {"name": "get_weather", "type": "function"},
            {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
            {"name": "deliver", "parameters": {"type": "object", "properties": {}}},
            {"name": "crm.fetch", "parameters": {"type": "object", "properties": {}}},
            {"name": "run", "parameters": {"type": "object", "properties": {}}},
        ])
    );
    // An empty namespace (or none) leaves the bare name; a non-empty name is required.
    let req: serde_json::Value = serde_json::from_str(
        r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"a"}},
                                                        {"function":{"name":""}}]},
                        {"role":"assistant","tool_calls":"not-a-list"}],
            "input":[{"type":"function_call","name":"b","namespace":""}]}"#,
    )
    .unwrap();
    assert_eq!(
        openai::with_history_tools(&tools, &req),
        serde_json::json!([
            {"name": "get_weather", "type": "function"},
            {"name": "a", "parameters": {"type": "object", "properties": {}}},
            {"name": "b", "parameters": {"type": "object", "properties": {}}},
        ])
    );
}

#[test]
fn with_history_tools_leaves_tools_as_they_were() {
    let req: serde_json::Value = serde_json::from_str(
        r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"lookup"}}]}]}"#,
    )
    .unwrap();
    // No tools declared at all: nothing is added (server.py:9512 `not tools`).
    assert_eq!(
        openai::with_history_tools(&serde_json::json!([]), &req),
        serde_json::json!([])
    );
    assert_eq!(
        openai::with_history_tools(&serde_json::json!(null), &req),
        serde_json::json!(null)
    );
    // A name the request already declared is not duplicated.
    let tools = serde_json::json!([{"name": "lookup", "parameters": {"type": "object"}}]);
    assert_eq!(openai::with_history_tools(&tools, &req), tools);
    // A non-object request (the `isinstance(req, dict)` bail) leaves the tools as they were.
    assert_eq!(
        openai::with_history_tools(&tools, &serde_json::json!("x")),
        tools
    );
}

#[test]
fn routes_use_the_full_sampling_keys() {
    // chat.rs / completions.rs / responses.rs call engine::sampling_keys (the
    // StrataEngine.sampling_keys mirror, server.py:2176-2347): the phase FSM's ids and
    // the conversation-cache keys must reach GEN.  openai::sampling_keys is the same port.
    let req: serde_json::Value = serde_json::from_str(
        r#"{"temperature":0.7,"phase_think_ids":[100,101],"phase_ans_ids":[102],"edt":true,
            "edt_min":0.3,"xestrata_head_tokens":42,"strata_prefix":{"tokens":7},
            "xestrata_draft":"dflash2","loop_passes":2,"logprobs":true,"top_logprobs":2,
            "allowed_token_ids":[5,6],"strata_checkpoint":false,"no_repeat_ngram_size":3,
            "refusal_removal":false}"#,
    )
    .unwrap();
    let keys = sampling_keys(&req);
    for want in [
        " phase_think_ids=100,101",
        " phase_ans_ids=102",
        " edt=1 edt_min=0.3",
        " head=42",
        " pin=7",
        " draft=dflash2",
        " loop_passes=2",
        " logprobs=2",
        " allowed=5,6",
        " ckpt=0",
        " no_repeat_ngram_size=3",
        " cvec=0",
    ] {
        assert!(keys.contains(want), "{want} missing from {keys:?}");
    }
}

#[test]
fn fit_floor_matches_python() {
    // fit_floor (server.py:243-245): min(1024, (ctx - 8) // 4), at least 1.
    assert_eq!(fit_floor(8192), 1024);
    assert_eq!(fit_floor(1024), 254);
    assert_eq!(fit_floor(4096), 1022);
    assert_eq!(fit_floor(100), 23);
    assert_eq!(fit_floor(8), 1);
    assert_eq!(fit_floor(4), 1);
}

#[test]
fn clamp_room_below_one_is_a_400() {
    // server.py:7787-7794: the prompt alone exceeds the context (no max_tokens named).
    let err = clamp_max_new(100, 95, None, true).unwrap_err();
    assert_eq!(err.prompt, 95);
    assert_eq!(err.context, 100);
    assert_eq!(err.max_new, None);
    assert_eq!(err.min_room, None);
    assert_eq!(
        err.message,
        "request exceeds the context window: prompt (95 tokens) leaves no room to answer in the \
         context (100); requests are never truncated"
    );
    // max_new <= 0 reads as unspecified (server.py:7786) and hits the same refusal.
    assert_eq!(
        clamp_max_new(100, 95, Some(0), true).unwrap_err().message,
        err.message
    );
}

#[test]
fn clamp_fit_below_floor_is_a_400_with_min_room() {
    // server.py:7797-7804 (台帳 0828): 684 of the 8192 left < the 1024 an answer needs.
    let err = clamp_max_new(8192, 7500, Some(2000), true).unwrap_err();
    assert_eq!(err.prompt, 7500);
    assert_eq!(err.context, 8192);
    assert_eq!(err.max_new, Some(2000));
    assert_eq!(err.min_room, Some(1024));
    assert_eq!(
        err.message,
        "request exceeds the context window: the prompt (7500 tokens) leaves 684 of the 8192-token \
         context, fewer than the 1024 an answer needs; XeStrata never truncates requests. \
         Shorten the conversation, or send max_tokens 684 or less"
    );
    // ContextOverflow.anthropic_text (server.py:343-346): the compacting client's wording.
    assert_eq!(
        err.anthropic_text(),
        format!(
            "prompt is too long: 7500 tokens > 7160 maximum; {}",
            err.message
        )
    );
}

#[test]
fn clamp_fit_shortens_to_the_room_left() {
    // server.py:7812-7813: room 1184 >= the 1024 floor, so max_tokens 2000 becomes 1184.
    assert_eq!(clamp_max_new(8192, 7000, Some(2000), true), Ok(1184));
    // An unnamed max_new takes the room left (server.py:7794).
    assert_eq!(clamp_max_new(8192, 7000, None, true), Ok(1184));
    // max_new already inside the room is left alone.
    assert_eq!(clamp_max_new(8192, 100, Some(500), true), Ok(500));
    assert_eq!(clamp_max_new(8192, 100, Some(500), false), Ok(500));
}

#[test]
fn clamp_no_fit_over_room_is_a_400() {
    // server.py:7805-7811: "fit_max_tokens": false answers 400 instead of shortening.
    let err = clamp_max_new(8192, 7000, Some(2000), false).unwrap_err();
    assert_eq!(err.prompt, 7000);
    assert_eq!(err.context, 8192);
    assert_eq!(err.max_new, Some(2000));
    assert_eq!(err.min_room, None);
    assert_eq!(
        err.message,
        "request exceeds the context window: prompt (7000 tokens) + max tokens (2000) exceeds the \
         context (8192); requests are never truncated. Send a smaller max_tokens (at most 1184 \
         here), or add \"fit_max_tokens\": true to the model's xestrata-<model>.json to shorten \
         it to the room left (#545)"
    );
    // ContextOverflow.anthropic_text (server.py:349-350): Anthropic's own wording.
    assert_eq!(
        err.anthropic_text(),
        format!(
            "input length and `max_tokens` exceed context limit: 7000 + 2000 > 8184; {}",
            err.message
        )
    );
}

#[test]
fn card_family_mapping_table() {
    // card_family (server.py:15783) by the config's model_name
    assert_eq!(card_family(&json!({})), Some("qwen4exp")); // the "qwen3.8-flash-next" default
    assert_eq!(card_family(&json!({"model_name": ""})), Some("qwen4exp")); // "" falls back too
    assert_eq!(
        card_family(&json!({"model_name": "Qwen4-Exp-9B"})),
        Some("qwen4exp")
    );
    assert_eq!(
        card_family(&json!({"model_name": "swift-1.0"})),
        Some("qwen4exp")
    );
    assert_eq!(
        card_family(&json!({"model_name": "Gyro-2"})),
        Some("qwen4exp")
    ); // contains "gyro"
    assert_eq!(
        card_family(&json!({"model_name": "ernie-5.5"})),
        Some("ernie5_5_moe")
    );
    assert_eq!(
        card_family(&json!({"model_name": "inkling-2-mini"})),
        Some("inkling2_loop")
    );
    assert_eq!(
        card_family(&json!({"model_name": "qwen3.5-9b-uncensored"})),
        Some("hauhaucs")
    );
    assert_eq!(
        card_family(&json!({"model_name": "qwen3.5-9b-hauhaucs-aggressive"})),
        Some("hauhaucs")
    );
    assert_eq!(
        card_family(&json!({"model_name": "qwen3.5-9b"})),
        Some("qwen35moe")
    );
    assert_eq!(
        card_family(&json!({"model_name": "qwen3.6-35b-a3b"})),
        Some("qwen35moe")
    );
    assert_eq!(
        card_family(&json!({"model_name": "ornith-1.5-uncensored"})),
        Some("dealignai")
    );
    assert_eq!(
        card_family(&json!({"model_name": "ornith-1.5-dealignai-crack"})),
        Some("dealignai")
    );
    assert_eq!(
        card_family(&json!({"model_name": "ornith-1.5"})),
        Some("ornith")
    );
    assert_eq!(
        card_family(&json!({"model_name": "glm-5.3-flash"})),
        Some("glm5")
    );
    assert_eq!(
        card_family(&json!({"model_name": "gigachat-4-37b"})),
        Some("gigachat4")
    );
    assert_eq!(
        card_family(&json!({"model_name": "suzume-bv0"})),
        Some("suzume")
    );
    assert_eq!(card_family(&json!({"model_name": "llm-jp-v4"})), None); // llm-jp names no sampling
    assert_eq!(
        card_family(&json!({"arch": "ernie55"})),
        Some("ernie5_5_moe")
    ); // is_ernie5_5
    assert_eq!(
        card_family(&json!({"arch": "inkling2_loop"})),
        Some("inkling2_loop")
    ); // is_inkling
    assert_eq!(
        card_family(&json!({"args": ["--native", "m.strata"]})),
        Some("inkling2_loop")
    );
}

#[test]
fn model_card_sampling_numbers() {
    // MODEL_CARD_SAMPLING (server.py:15743), copied verbatim
    let t = model_card_sampling(Some("qwen4exp"), true, false);
    assert_eq!(t["temperature"], json!(1.0));
    assert_eq!(t["top_p"], json!(0.95));
    assert_eq!(t["top_k"], json!(20));
    let i = model_card_sampling(Some("qwen4exp"), false, false);
    assert_eq!(i["temperature"], json!(0.7));
    assert_eq!(i["top_p"], json!(0.8));
    assert_eq!(i["presence_penalty"], json!(1.5));
    assert_eq!(
        model_card_sampling(Some("qwen35moe"), true, false)["presence_penalty"],
        json!(1.5)
    );
    assert_eq!(
        model_card_sampling(Some("hauhaucs"), true, false)["temperature"],
        json!(0.6)
    );
    assert_eq!(
        model_card_sampling(Some("ornith"), false, false)["temperature"],
        json!(0.6)
    );
    assert_eq!(
        model_card_sampling(Some("dealignai"), true, false)["temperature"],
        json!(1.0)
    );
    let glm = model_card_sampling(Some("glm5"), false, false);
    assert_eq!(glm["temperature"], json!(1.0));
    assert_eq!(glm["top_p"], json!(0.95));
    assert!(!glm.contains_key("top_k")); // the card names no top_k
    assert_eq!(
        model_card_sampling(Some("inkling2_loop"), true, false)["temperature"],
        json!(1.0)
    );
    let suzume = model_card_sampling(Some("suzume"), false, false);
    assert_eq!(suzume["temperature"], json!(0.55));
    assert_eq!(suzume["repetition_penalty"], json!(1.18));
    assert_eq!(suzume["no_repeat_ngram_size"], json!(3));
    assert!(model_card_sampling(None, true, false).is_empty()); // {} for an unknown or unset family
                                                                // greedy drops the card's penalties (server.py:15822)
    assert!(!model_card_sampling(Some("qwen4exp"), false, true).contains_key("presence_penalty"));
}

#[test]
fn auto_base_sampling_rounding() {
    // auto_base_sampling (server.py:15838) at the qwen4exp thinking temperature 1.0
    let out = auto_base_sampling(Some("qwen4exp"), true, false, None);
    assert_eq!(out["temperature"], json!(0.6));
    assert_eq!(out["top_p"], json!(1.0));
    assert_eq!(out["top_k"], json!(64));
    assert_eq!(out["min_p"], json!(0.05));
    assert_eq!(out["thinking_temperature"], json!(0.9));
    assert_eq!(out["tool_temperature"], json!(0.25));
    assert_eq!(out["edt"], json!(true));
    assert_eq!(out["edt_min"], json!(0.3));
    assert_eq!(out["edt_max"], json!(0.8));
    assert_eq!(out["edt_kref"], json!(8.0));
    assert!(!out.contains_key("think_penalty_present")); // qwen4exp's thinking card has none
                                                         // qwen35moe's thinking card carries presence_penalty 1.5 -> think_penalty_present
    assert_eq!(
        auto_base_sampling(Some("qwen35moe"), true, false, None)["think_penalty_present"],
        json!(1.5)
    );
    // an unknown family with a custom GGUF temperature scales the same table
    let out = auto_base_sampling(None, true, false, Some(0.7));
    assert_eq!(out["temperature"], json!(0.42));
    assert_eq!(out["thinking_temperature"], json!(0.63));
    assert_eq!(out["tool_temperature"], json!(0.175));
    assert_eq!(out["edt_min"], json!(0.21));
    assert_eq!(out["edt_max"], json!(0.56));
    // suzume copies its instruct card's penalties
    let out = auto_base_sampling(Some("suzume"), false, false, None);
    assert_eq!(out["repetition_penalty"], json!(1.18));
    assert_eq!(out["no_repeat_ngram_size"], json!(3));
    assert!(auto_base_sampling(Some("qwen4exp"), true, true, None).is_empty()); // greedy
    assert!(auto_base_sampling(None, true, false, None).is_empty()); // no family, no custom base
}

#[test]
fn strip_lower_phase_and_edt_rules() {
    let mut acc = obj(
        json!({"edt_min": 0.3, "edt_max": 0.8, "thinking_temperature": 0.9, "tool_temperature": 0.25}),
    );
    // an upper temperature without edt: true drops the lower edt_* and the lower phase keys
    strip_lower_phase_and_edt(&mut acc, &obj(json!({"temperature": 0.5})));
    assert!(!acc.contains_key("edt_min"));
    assert!(!acc.contains_key("edt_max"));
    assert!(!acc.contains_key("thinking_temperature"));
    assert!(!acc.contains_key("tool_temperature"));
    // edt: true keeps edt_*, and an upper phase key keeps that lower key
    let mut acc = obj(json!({"edt_min": 0.3, "thinking_temperature": 0.9}));
    strip_lower_phase_and_edt(
        &mut acc,
        &obj(json!({"temperature": 0.5, "edt": true, "thinking_temperature": 0.9})),
    );
    assert_eq!(acc["edt_min"], json!(0.3));
    assert_eq!(acc["thinking_temperature"], json!(0.9));
    // an upper layer without a temperature strips nothing
    strip_lower_phase_and_edt(&mut acc, &obj(json!({"top_p": 0.9})));
    assert_eq!(acc["edt_min"], json!(0.3));
}

#[test]
fn default_sampling_for_merges_layers() {
    let e1 = json!({});
    let e2 = json!({});
    let empty: [&Value; 2] = [&e1, &e2];
    // auto: the base is auto_base_sampling, so the card's thinking 1.0 gives temperature 0.6
    let acc = default_sampling_for("auto", Some("qwen4exp"), None, false, true, &empty, None);
    assert_eq!(acc["temperature"], json!(0.6));
    assert_eq!(acc["thinking_temperature"], json!(0.9));
    // card: the card's own thinking set
    let acc = default_sampling_for("card", Some("qwen4exp"), None, false, true, &empty, None);
    assert_eq!(acc["temperature"], json!(1.0));
    assert_eq!(acc["top_p"], json!(0.95));
    // greedy: one key
    let acc = default_sampling_for("greedy", Some("qwen4exp"), None, false, true, &empty, None);
    assert_eq!(acc["temperature"], json!(0.0));
    assert_eq!(acc.len(), 1);
    // the config `sampling` layer sits under the shared settings, and the request layer only strips
    let shared = json!({"top_p": 0.5, "thinking_temperature": 0.9});
    let config = json!({"top_k": 8});
    let layers: [&Value; 2] = [&shared, &config];
    let acc = default_sampling_for(
        "card",
        Some("qwen4exp"),
        None,
        false,
        true,
        &layers,
        Some(&json!({"temperature": 0.5})),
    );
    assert_eq!(acc["top_p"], json!(0.5)); // shared wins over config
    assert_eq!(acc["top_k"], json!(8));
    // the request's temperature drops the lower phase key (_strip_lower_phase_and_edt)
    assert!(!acc.contains_key("thinking_temperature"));
    // mtp_greedy with no layer naming sampling: no defaults at all
    let acc = default_sampling_for("auto", Some("qwen4exp"), None, true, true, &empty, None);
    assert!(acc.is_empty());
}

#[test]
fn head_boundary_token_branches() {
    let turn = 248045i64;
    let sys_user = json!([{"role": "system"}, {"role": "user"}]);
    let mut ids: Vec<i64> = vec![turn];
    ids.extend(1..18i64); // 17 filler ids
    ids.push(turn); // the boundary at index 18
    ids.push(99); // len 20: 16 <= 18 < 19 -> the head is 18
    assert_eq!(
        head_boundary_tokens(&ids, &sys_user, &json!(null), turn, 16, None),
        18
    );
    // no leading system/developer message and no tools: 0
    assert_eq!(
        head_boundary_tokens(
            &ids,
            &json!([{"role": "user"}, {"role": "system"}]),
            &json!(null),
            turn,
            16,
            None
        ),
        0
    );
    // every message is a system message (sys_count >= len(messages)): 0
    assert_eq!(
        head_boundary_tokens(
            &ids,
            &json!([{"role": "system"}, {"role": "developer"}]),
            &json!(null),
            turn,
            16,
            None
        ),
        0
    );
    // the boundary arrives before min_tokens (16): 0
    assert_eq!(
        head_boundary_tokens(
            &[turn, 1, 2, 3, turn, 9],
            &sys_user,
            &json!(null),
            turn,
            16,
            None
        ),
        0
    );
    // the boundary is the final token (n >= len - 1): 0
    let mut last: Vec<i64> = vec![turn];
    last.extend(1..18i64);
    last.push(turn); // len 19: n 18 >= 18
    assert_eq!(
        head_boundary_tokens(&last, &sys_user, &json!(null), turn, 16, None),
        0
    );
    // the resolve branch (ids[0] is not the turn id): the sidecar's head_ids length
    let mut other: Vec<i64> = vec![999];
    other.extend(1..18i64);
    other.push(turn); // len 19: the turn-id branch cannot run, so resolve decides
    assert_eq!(
        head_boundary_tokens(&other, &sys_user, &json!(null), turn, 16, Some(17)),
        17
    );
    assert_eq!(
        head_boundary_tokens(&other, &sys_user, &json!(null), turn, 16, Some(5)),
        0
    );
    // tools without a system message: the head is still the first turn id
    assert_eq!(
        head_boundary_tokens(
            &ids,
            &json!([{"role": "user"}]),
            &json!([{"type": "function"}]),
            turn,
            16,
            None
        ),
        18
    );
    // a prompt shorter than two ids: 0
    assert_eq!(
        head_boundary_tokens(&[turn], &sys_user, &json!(null), turn, 16, None),
        0
    );
}

#[test]
fn phase_gate_truth_table() {
    // the assignment's gate: sampled, a thinking temperature set, tools not pinned to greedy
    assert!(phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": 0.9})
    )));
    assert!(phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": 0.9, "tool_temperature": 0.25})
    )));
    assert!(phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": 0.9, "tool_temperature": 0.1})
    )));
    assert!(!phase_gate(&obj(
        json!({"temperature": 0.0, "thinking_temperature": 0.9})
    ))); // greedy
    assert!(!phase_gate(&obj(json!({"temperature": 0.6})))); // no thinking phase key
    assert!(!phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": null})
    ))); // present but null
    assert!(!phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": 0.9, "tool_temperature": 0.0})
    )));
    assert!(!phase_gate(&obj(
        json!({"temperature": 0.6, "thinking_temperature": 0.9, "tool_temperature": -1.0})
    )));
    assert!(!phase_gate(&obj(json!({"thinking_temperature": 0.9})))); // no temperature at all
}

#[test]
fn sampling_mode_validation() {
    // effective_sampling_mode (server.py:15906): config > settings, ""/None -> "auto"
    assert_eq!(
        effective_sampling_mode(&json!({}), &json!({})).unwrap(),
        "auto"
    );
    assert_eq!(
        effective_sampling_mode(&json!({"sampling_mode": null}), &json!({})).unwrap(),
        "auto"
    );
    assert_eq!(
        effective_sampling_mode(
            &json!({"sampling_mode": ""}),
            &json!({"sampling_mode": "card"})
        )
        .unwrap(),
        "auto" // the config names it (empty), so the settings value never applies
    );
    assert_eq!(
        effective_sampling_mode(&json!({"sampling_mode": "card"}), &json!({})).unwrap(),
        "card"
    );
    assert_eq!(
        effective_sampling_mode(&json!({}), &json!({"sampling_mode": "greedy"})).unwrap(),
        "greedy"
    );
    assert_eq!(
        effective_sampling_mode(&json!({"sampling_mode": "smart"}), &json!({})).unwrap_err(),
        "[xestrata] config \"sampling_mode\" must be one of ['auto', 'card', 'greedy'], not 'smart'"
    );
}

#[test]
fn replies_open_replaces_finished_but_not_running() {
    // open (server.py:617): a finished same-id reply is replaced, a running one raises
    let mut store = Replies::default();
    let a = store.open("x").unwrap();
    a.finish();
    let b = store.open("x").unwrap();
    assert!(a.done());
    assert!(!b.done());
    assert!(std::sync::Arc::ptr_eq(&b, &store.get("x").unwrap()));
    let running = store.open("y").unwrap();
    assert_eq!(
        store.open("y").unwrap_err(),
        "xestrata_reply: a reply with this id is still running"
    );
    assert!(std::sync::Arc::ptr_eq(&running, &store.get("y").unwrap()));
}

#[tokio::test]
async fn reply_read_returns_tail_from_start() {
    // read (server.py:600): the lines from `start`, and whether the reply ended
    let mut store = Replies::default();
    let r = store.open("a").unwrap();
    r.append("data: one\n\n");
    r.append("data: two\n\n");
    let (got, done) = r.read(1, 0.0).await;
    assert_eq!(got, ["data: two\n\n"]);
    assert!(!done);
    let (got, done) = r.read(2, 0.0).await; // a start at the end: the empty slice
    assert!(got.is_empty());
    assert!(!done);
    r.finish();
    let (got, done) = r.read(1, 0.0).await;
    assert_eq!(got, ["data: two\n\n"]);
    assert!(done);
}

#[test]
fn replies_gc_drops_read_and_expired() {
    // open's GC (server.py:619): finished + read_by_client, or finished past KEEP_S
    let mut store = Replies::default();
    let a = store.open("a").unwrap();
    a.finish();
    a.inner.lock().unwrap().read_by_client = true;
    let b = store.open("b").unwrap();
    b.finish();
    b.inner.lock().unwrap().ended_at = Some(now() - replies::KEEP_S - 1.0);
    let c = store.open("c").unwrap();
    c.finish();
    c.inner.lock().unwrap().ended_at = Some(now() - 1.0); // finished, unread, fresh
    store.open("d").unwrap(); // the GC pass
    assert!(store.get("a").is_none());
    assert!(store.get("b").is_none());
    assert!(store.get("c").is_some());
}

#[test]
fn replies_get_drops_past_keep_s() {
    // get (server.py:634): one that ended more than KEEP_S ago goes and answers None
    let mut store = Replies::default();
    let a = store.open("a").unwrap();
    a.finish();
    a.inner.lock().unwrap().ended_at = Some(now() - replies::KEEP_S - 1.0);
    assert!(store.get("a").is_none());
    let b = store.open("b").unwrap(); // still running: never expired
    assert!(store.get("b").is_some());
    b.finish();
    assert!(store.get("b").is_some()); // just ended: within KEEP_S
}

#[test]
fn replies_max_evicts_oldest_finished_never_running() {
    // open (server.py:625): at MAX the oldest finished (by ended_at) go first
    let mut store = Replies::default();
    let mut running: Option<std::sync::Arc<_>> = None;
    for i in 0..replies::MAX {
        let it = store.open(&format!("r{i}")).unwrap();
        if i == 0 {
            running = Some(it); // stays running
        } else {
            it.finish();
            // r1 ended longest ago (now-255), r255 most recently (now-1)
            it.inner.lock().unwrap().ended_at = Some(now() - (replies::MAX - i) as f64);
        }
    }
    store.open("fresh").unwrap();
    assert!(!running.unwrap().done()); // the kept one is the running r0
    assert!(store.get("r0").is_some()); // a running one is never dropped
    assert!(store.get("r1").is_none()); // the oldest finished went first
    assert!(store.get("r2").is_some());
    assert!(store.get("r255").is_some());
    assert!(store.get("fresh").is_some());
}

#[test]
fn replies_ack_flags_running_deletes_finished() {
    // ack (server.py:643): False when none; a running one is flagged, a finished one goes
    let mut store = Replies::default();
    assert!(!store.ack("none"));
    let a = store.open("a").unwrap();
    assert!(store.ack("a"));
    assert!(a.inner.lock().unwrap().read_by_client);
    assert!(store.get("a").is_some()); // still running: kept until it finishes
    a.finish();
    assert!(store.ack("a"));
    assert!(store.get("a").is_none()); // finished: released now
}

#[test]
fn reply_cancel_sets_the_stop_flag() {
    // reply.cancel.set() (server.py:12239)
    let mut store = Replies::default();
    let a = store.open("a").unwrap();
    assert!(!a.cancelled());
    a.cancel();
    assert!(a.cancelled());
}

#[test]
fn lcp_leading_ids() {
    // _lcp (server.py:7903-7910): the leading equal ids, stopping at the first difference
    assert_eq!(lcp(&[1, 2, 3], &[1, 2, 4]), 2);
    assert_eq!(lcp(&[], &[1, 2]), 0);
    assert_eq!(lcp(&[1, 2, 3], &[1, 2, 3]), 3);
    assert_eq!(lcp(&[1, 2, 3], &[]), 0);
}

#[test]
fn row_offsets_shape() {
    // row_offsets() (server.py:7931-7960): offsets[k] = _lcp(ids, head_ids(messages[:k])),
    // k in range(len(messages) + 1) — heads[k] is the sidecar's `head_ids` reply for the prefix.
    let ids = vec![10u32, 11, 12, 13, 14, 15]; // the full prompt, generation-prompt tail included
    let heads = vec![
        vec![],                   // k = 0: the template refused the empty list (:7955 head = [])
        vec![10, 11, 12],         // k = 1: the system + first message's shared part
        vec![10, 11, 12, 13, 14], // k = 2: the last message's end (the tail belongs to no row)
    ];
    let body = row_offsets_body(&ids, &heads);
    assert_eq!(body["prompt_tokens"], 6);
    let offsets = body["offsets"].as_array().unwrap();
    assert_eq!(offsets.len(), heads.len()); // m + 1 for m = 2 messages
    assert_eq!(offsets, &[json!(0), json!(3), json!(5)]);
    let nums: Vec<u64> = offsets.iter().map(|v| v.as_u64().unwrap()).collect();
    assert!(nums.windows(2).all(|w| w[0] <= w[1])); // monotone: each prefix head extends the last
    assert!(nums.iter().all(|n| *n <= 6)); // never past the prompt's own length
}

#[test]
fn row_offsets_full_prefix_reaches_prompt_tokens() {
    // offsets[m] == prompt_tokens when the last prefix is the full prompt and the template
    // adds no generation-prompt tail after the last message (head == ids).
    let ids = vec![1u32, 2, 3];
    let heads = vec![vec![1u32], vec![1, 2, 3]];
    let body = row_offsets_body(&ids, &heads);
    assert_eq!(body["offsets"][1], body["prompt_tokens"]);
}

/// `stop_token_ids` (server.py:1127-1143): the pack's ggml `eos/eot/eom_token_id` metadata
/// plus the single-token `<|im_end|>` (248046) / `<|endoftext|>` (248044) - the ids whose
/// engine `T` line `run_gen` keeps out of the parse session, so a reply never ends with a
/// dangling `<|im_end|>` the harness has no opening `<|im_start|>` to pair with.
#[test]
fn stop_ids_cover_the_chatml_closers() {
    let tok = xestrata_serve_rs::tokenizer::Tokenizer::from_dir(std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../XeStrata-data/packs/iq3_s/tokenizer"
    )))
    .expect("pack tokenizer loads via from_dir");
    let ids = tok.stop_ids();
    assert!(ids.contains(&248046), "im_end missing from {ids:?}");
    assert!(ids.contains(&248044), "endoftext missing from {ids:?}");
}

/// The fallback arm (`ids or set(EOS_IDS)`, server.py:1143): a tokenizer that names no
/// ggml ids and encodes the closer texts as multiple bytes answers the engine's default
/// `--eos-ids` {248044, 248046}.
#[test]
fn stop_ids_fall_back_to_the_engine_eos_ids() {
    let tok =
        xestrata_serve_rs::tokenizer::Tokenizer::Fake(xestrata_serve_rs::tokenizer::FakeTokenizer);
    assert_eq!(tok.stop_ids(), vec![248044, 248046]);
}
