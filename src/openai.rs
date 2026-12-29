// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! OpenAI wire shapes: request extraction, engine sampling keys, error bodies, chunks.
//!
//! Mirrors serve/server.py: `sampling_keys` (server.py:2176-2347), `api_error_body`
//! (server.py:11045), `stop_strings` (server.py:5835), `max limit = max_completion_tokens ||
//! max_tokens` (negative = the rest), ids `cmpl-`/`chatcmpl-` + uuid hex[:24], and
//! `system_fingerprint` (server.py:10655).

use serde_json::{json, Value};
use sha2::Digest;
use uuid::Uuid;

pub fn new_id(prefix: &str) -> String {
    let h = Uuid::new_v4().simple().to_string();
    format!("{prefix}-{}", &h[..24])
}

pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// `system_fingerprint` (server.py:9874): names the engine build and the model, so it changes
/// when either does. (Python hashes sha256; a stable 12-hex digest is what the field promises.)
pub fn system_fingerprint(version: Option<&str>, model: &str) -> String {
    // `"fp_" + hashlib.sha256(f"{version}|{model}".encode()).hexdigest()[:12]` (:10656-10658):
    // bit-equal to the oracle, so a client that saw `serve/server.py` sees the same id here.
    let input = format!("{}|{}", version.unwrap_or(""), model);
    let digest = sha2::Sha256::digest(input);
    let hex = format!("{digest:x}");
    format!("fp_{}", &hex[..12])
}

/// `StrataEngine.sampling_keys` (server.py:2176-2347): the ` GEN` line's key string for a
/// request, in the oracle's exact order with the same guards - the sampling core, the
/// `sampled_on`-gated thinking keys and phase ids, the loop/tune/logprobs/ckpt/image/pin/head/
/// grammar/script/wss/flex keys, `cvec=0|1` and `logit_bias=` (the one emission in
/// `engine::sampling_keys_dict`; `engine::sampling_keys` adds `sampling::merged_sampling`).
pub fn sampling_keys(req: &Value) -> String {
    crate::engine::sampling_keys_dict(req)
}

/// `n` for `/v1/chat/completions` (server.py:14082-14085): 1 when absent; a bool, a non-int or
/// anything outside 1..128 raises `n must be a whole number from 1 to 128`.
pub fn n_value(req: &Value) -> Result<i64, String> {
    match req.get("n") {
        None => Ok(1),
        Some(v) if v.is_boolean() => Err("n must be a whole number from 1 to 128".into()),
        Some(v) => match v.as_i64() {
            Some(n) if (1..=128).contains(&n) => Ok(n),
            _ => Err("n must be a whole number from 1 to 128".into()),
        },
    }
}

/// `n_choices` for `POST /v1/completions` (server.py:9969-9971): only 1 is accepted.
pub fn n_only_one(req: &Value) -> Result<(), String> {
    match req.get("n") {
        None => Ok(()),
        Some(v) if v.is_boolean() || v.as_i64() != Some(1) => {
            Err("n: only 1 is supported on POST /v1/completions".into())
        }
        _ => Ok(()),
    }
}

/// `max_completion_tokens || max_tokens`; a negative value (llama.cpp's -1) means "the rest".
pub fn max_new(req: &Value) -> Option<i64> {
    let m = req.as_object()?;
    let v = m
        .get("max_completion_tokens")
        .and_then(|v| v.as_i64())
        .or_else(|| m.get("max_tokens").and_then(|v| v.as_i64()));
    match v {
        Some(v) if v >= 0 => Some(v),
        _ => None,
    }
}

/// `_history_call_names` + `with_history_tools` (server.py:9484-9525, #4663): a tool name the
/// request's own assistant turns already called - Chat Completions `tool_calls[].function.name`,
/// an Anthropic `content[].tool_use` block's `name`, or a Responses `input[]`
/// `function_call`/`custom_tool_call` item's `name` (`namespace.name` when a namespace is set) -
/// counts as declared, so a later call for it parses as a call instead of raw prose.  Nothing is
/// added when the request declared no tools at all (`null`/`[]`), for a non-object request, or
/// for a name that is already declared; a `function` that is neither absent nor an object is the
/// shape Python's `except` bails on, leaving the tools as they were.
pub fn with_history_tools(tools: &Value, req: &Value) -> Value {
    // `not tools or not isinstance(req, dict)` (server.py:9512).
    let Some(list) = tools.as_array() else {
        return tools.clone();
    };
    if list.is_empty() || !req.is_object() {
        return tools.clone();
    }
    let mut have: std::collections::HashSet<String> = list
        .iter()
        .filter_map(|t| {
            t.as_object()
                .and_then(|t| t.get("name"))
                .and_then(|v| v.as_str())
        })
        .map(str::to_string)
        .collect();
    let mut extra: Vec<Value> = Vec::new();
    for message in req
        .get("messages")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
    {
        let Some(m) = message.as_object() else {
            continue;
        };
        if m.get("role").and_then(|v| v.as_str()) != Some("assistant") {
            continue;
        }
        for call in m
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[])
        {
            // (call.get("function") or {}).get("name") for a dict call; None for anything else.
            let name = match call.as_object() {
                Some(c) => match c.get("function") {
                    None | Some(Value::Null) => None,
                    Some(f) => match f.as_object() {
                        Some(f) => f.get("name").and_then(|v| v.as_str()),
                        None => return tools.clone(), // str.get on a non-dict: Python's bail
                    },
                },
                None => None,
            };
            push_history_name(name, &mut have, &mut extra);
        }
        for block in m
            .get("content")
            .and_then(|v| v.as_array())
            .map(|a| a.as_slice())
            .unwrap_or(&[])
        {
            if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                push_history_name(
                    block.get("name").and_then(|v| v.as_str()),
                    &mut have,
                    &mut extra,
                );
            }
        }
    }
    for item in req
        .get("input")
        .and_then(|v| v.as_array())
        .map(|a| a.as_slice())
        .unwrap_or(&[])
    {
        let Some(it) = item.as_object() else {
            continue;
        };
        let ty = it.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ty != "function_call" && ty != "custom_tool_call" {
            continue;
        }
        let name = it.get("name").and_then(|v| v.as_str());
        let ns = it.get("namespace").and_then(|v| v.as_str());
        match name {
            // f"{item['namespace']}.{name}" only when both are non-empty strings.
            Some(n) if !n.is_empty() && ns.is_some_and(|s| !s.is_empty()) => {
                let full = format!("{}.{}", ns.unwrap(), n);
                push_history_name(Some(&full), &mut have, &mut extra);
            }
            _ => push_history_name(name, &mut have, &mut extra),
        }
    }
    if extra.is_empty() {
        return tools.clone();
    }
    let mut out = list.to_vec();
    out.extend(extra);
    Value::Array(out)
}

/// One `names.append` + dedup step of `_history_call_names` (server.py:9489-9503) feeding
/// `with_history_tools`' `have.add(name); extra.append(...)` (server.py:9517-9519): a non-str or
/// empty name is dropped, and a name already seen adds nothing.
fn push_history_name(
    name: Option<&str>,
    have: &mut std::collections::HashSet<String>,
    extra: &mut Vec<Value>,
) {
    if let Some(name) = name.filter(|s| !s.is_empty()) {
        if have.insert(name.to_string()) {
            extra.push(json!({"name": name, "parameters": {"type": "object", "properties": {}}}));
        }
    }
}

/// `stop_strings` (server.py:5835): a string or a list of up to 4 non-empty strings.
pub fn stop_strings(req: &Value) -> Result<Vec<String>, String> {
    let Some(v) = req.get("stop") else {
        return Ok(vec![]);
    };
    let list: Vec<&Value> = if v.is_string() {
        vec![v]
    } else if let Some(a) = v.as_array() {
        a.iter().collect()
    } else {
        return Err("stop must be a string or a list of strings".into());
    };
    if list.len() > 4 {
        return Err("stop takes at most 4 strings".into());
    }
    let mut out = Vec::new();
    for s in list {
        let Some(s) = s.as_str() else {
            return Err("stop must be a string or a list of strings".into());
        };
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    Ok(out)
}

/// `cut` (server.py:2200): the text up to the earliest stop hit, and whether one hit.
pub fn cut(text: &str, stop: &[String]) -> (String, bool) {
    let mut best: Option<usize> = None;
    for s in stop {
        if let Some(i) = text.find(s.as_str()) {
            best = Some(best.map_or(i, |b| b.min(i)));
        }
    }
    match best {
        Some(i) => (text[..i].to_string(), true),
        None => (text.to_string(), false),
    }
}

/// `api_error_body` (server.py:11045) in the OpenAI /v1/ shape: {"error": {message, type, param, code}}.
pub fn error_body(
    status: u16,
    message: &str,
    kind: Option<&str>,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    let t = kind.unwrap_or(match status {
        401 => "authentication_error",
        s if s >= 500 => "server_error",
        _ => "invalid_request_error",
    });
    json!({"error": {"message": message, "type": t, "param": param, "code": code}})
}

pub fn usage(prompt: i64, completion: i64) -> Value {
    json!({"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion})
}

pub struct ChunkIds {
    pub id: String,
    pub created: i64,
    pub model: String,
    pub fingerprint: String,
}

impl ChunkIds {
    pub fn new(model: &str, fingerprint: &str) -> Self {
        Self {
            id: new_id("chatcmpl"),
            created: now_unix(),
            model: model.to_string(),
            fingerprint: fingerprint.to_string(),
        }
    }

    /// The chunk body of `_openai_chunks` (serve/server.py:10467).
    pub fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        self.chunk_at(delta, finish, 0)
    }

    /// `openai_choices` (serve/server.py:10578): each choice's chunks carry the first choice's
    /// `id`/`created` (one `ChunkIds` for the whole request) under that choice's `index`.
    pub fn chunk_at(&self, delta: Value, finish: Option<&str>, index: i64) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "system_fingerprint": self.fingerprint,
               "choices": [{"index": index, "delta": delta, "finish_reason": finish}]})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every key of `StrataEngine.sampling_keys` (server.py:2176-2347) in the oracle's order.
    #[test]
    fn sampling_keys_emits_every_oracle_key_in_order() {
        let req = json!({
            "temperature": 0.7, "top_p": 0.9, "top_k": 100, "min_p": 0.1,
            "repetition_penalty": 1.1, "frequency_penalty": 0.2, "presence_penalty": 0.3,
            "thinking_temperature": 0.8, "think_top_p": 0.5, "think_penalty_present": 1.5,
            "tool_temperature": 0.3,
            "phase_think_ids": [100, 101], "phase_ans_ids": [102],
            "phase_tool_ids": " 103,104 ", "phase_end_ids": [105, -1, "x", 106],
            "edt": true, "edt_min": 0.3, "edt_max": 0.6, "edt_kref": 2,
            "no_repeat_ngram_size": 3, "seed": 123, "strata_route_prior": false,
            "xestrata_draft": "dfly2",
            "xestrata_loop_passes": 2, "loop_cd_omega": 0.5, "loop_cd_thinking": true,
            "strata_tune": {"pcie_frac": 0.25, "spec_min_p": 1, "aux_cpus": true},
            "logprobs": true, "top_logprobs": 2, "allowed_token_ids": [5, 6],
            "strata_checkpoint": false,
            "strata_img_keys": ["ab12", "0f"],
            "strata_prefix": {"tokens": 7},
            "xestrata_head_tokens": 42,
            "strata_grammar": {"type": "object"},
            "strata_script": {"table": "/tmp/tbl", "allow": 1, "pending": "p", "code": true, "alt": 1},
            "wss_scale": "Auto", "wss_seed": 7,
            "flex_lambda": 0.5, "flex_alpha": 0.25, "flex_max_tokens": 10, "flex_neg_ids": [1, 2],
            "refusal_removal": false,
        });
        assert_eq!(
            sampling_keys(&req),
            " temperature=0.7 top_p=0.9 top_k=64 min_p=0.1 penalty_repeat=1.1 penalty_freq=0.2 \
             penalty_present=0.3 penalty_last_n=64 think_temperature=0.8 think_top_p=0.5 \
             think_penalty_present=1.5 tool_temperature=0.3 phase_think_ids=100,101 \
             phase_ans_ids=102 phase_tool_ids=103,104 phase_end_ids=105,106 \
             edt=1 edt_min=0.3 edt_max=0.6 edt_kref=2.0 no_repeat_ngram_size=3 seed=123 \
             route_prior=0 draft=dfly2 loop_passes=2 loop_cd_omega=0.5 loop_cd_thinking=1 \
             pcie_frac=0.25 spec_min_p=1.0 aux_cpus=1 logprobs=2 allowed=5,6 ckpt=0 \
             img_keys=ab12,0f pin=7 head=42 grammar=eyJ0eXBlIjoib2JqZWN0In0= \
             script_table=2f746d702f74626c script_allow=1 script_pending=p script_code=1 \
             script_alt=1 wss_scale=auto wss_seed=7 flex_lambda=0.5 flex_alpha=0.25 \
             flex_max_tokens=10 flex_neg_ids=1,2 cvec=0"
        );
    }

    /// The subset keys keep the old emission order (tests/unit.rs `sampling_keys_subset`).
    #[test]
    fn sampling_keys_subset_order() {
        let req: Value = serde_json::from_str(
            r#"{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.1,"repetition_penalty":1.1,
                "frequency_penalty":0.2,"presence_penalty":0.3,"seed":123,"refusal_removal":false}"#,
        )
        .unwrap();
        assert_eq!(
            sampling_keys(&req),
            " temperature=0.7 top_p=0.9 top_k=40 min_p=0.1 penalty_repeat=1.1 penalty_freq=0.2 \
             penalty_present=0.3 penalty_last_n=64 seed=123 cvec=0"
        );
        assert_eq!(sampling_keys(&json!({})), "");
    }

    /// `sampled_on` (temperature a number > 0.0) gates the whole think_*/phase_*/edt block.
    #[test]
    fn think_keys_gated_by_sampled_on() {
        let req = json!({
            "thinking_temperature": 0.5, "think_top_p": 0.9, "think_penalty_present": 1.0,
            "tool_temperature": 0.2, "phase_think_ids": [1], "edt": true, "edt_min": 0.5,
        });
        assert_eq!(sampling_keys(&req), "");
        // temperature=0 is not sampled either (float(t) > 0.0)
        let req = json!({"temperature": 0, "think_temperature": 0.5, "phase_ans_ids": [7]});
        assert_eq!(sampling_keys(&req), "");
        // a think_penalty_present alone does not pull in penalty_last_n without a sampled temperature
        let req = json!({"think_penalty_present": 1.5, "repetition_penalty": 1.2});
        assert_eq!(sampling_keys(&req), " penalty_repeat=1.2 penalty_last_n=64");
    }

    /// `no_repeat_ngram_size=` needs an int >= 2 (a bool is not an int).
    #[test]
    fn no_repeat_ngram_guard() {
        assert_eq!(sampling_keys(&json!({"no_repeat_ngram_size": 1})), "");
        assert_eq!(sampling_keys(&json!({"no_repeat_ngram_size": true})), "");
        assert_eq!(
            sampling_keys(&json!({"no_repeat_ngram_size": 2})),
            " no_repeat_ngram_size=2"
        );
    }

    /// `draft=` only accepts the engine's drafter names (server.py:2251).
    #[test]
    fn draft_whitelist() {
        for dr in ["mtp", "dflash2", "dfly2", "df2", "auto", "off"] {
            assert_eq!(
                sampling_keys(&json!({"xestrata_draft": dr})),
                format!(" draft={dr}")
            );
        }
        assert_eq!(sampling_keys(&json!({"xestrata_draft": "speculative"})), "");
        assert_eq!(sampling_keys(&json!({"xestrata_draft": 2})), "");
    }

    /// phase ids: a list keeps the non-negative ints (csv), a string is stripped.
    #[test]
    fn phase_ids_list_and_string_forms() {
        let req = json!({"temperature": 1, "phase_think_ids": [100, -1, "x", 101]});
        assert_eq!(
            sampling_keys(&req),
            " temperature=1.0 phase_think_ids=100,101"
        );
        let req = json!({"temperature": 1, "phase_ans_ids": " 42 "});
        assert_eq!(sampling_keys(&req), " temperature=1.0 phase_ans_ids=42");
        // an all-invalid list emits nothing (the empty csv), and neither does a blank string
        let req =
            json!({"temperature": 1, "phase_end_ids": [null, -1, true], "phase_tool_ids": "  "});
        assert_eq!(sampling_keys(&req), " temperature=1.0");
    }

    /// `edt=1` (and its edt_min/edt_max/edt_kref tail) needs exactly `true`.
    #[test]
    fn edt_requires_true() {
        let req = json!({"temperature": 1, "edt": false, "edt_min": 0.5});
        assert_eq!(sampling_keys(&req), " temperature=1.0");
        let req = json!({"temperature": 1, "edt": 1, "edt_min": 0.5});
        assert_eq!(sampling_keys(&req), " temperature=1.0");
        let req =
            json!({"temperature": 1, "edt": true, "edt_min": 0.5, "edt_max": 0, "edt_kref": 2});
        assert_eq!(
            sampling_keys(&req),
            " temperature=1.0 edt=1 edt_min=0.5 edt_kref=2.0"
        );
    }

    /// `ckpt=0` from `strata_checkpoint: false` or `_xestrata_keep_ckpt: true` (server.py:134).
    #[test]
    fn ckpt_zero_triggers() {
        assert_eq!(
            sampling_keys(&json!({"strata_checkpoint": false})),
            " ckpt=0"
        );
        assert_eq!(
            sampling_keys(&json!({"_xestrata_keep_ckpt": true})),
            " ckpt=0"
        );
        assert_eq!(sampling_keys(&json!({"strata_checkpoint": true})), "");
        assert_eq!(sampling_keys(&json!({"strata_checkpoint": 0})), "");
        assert_eq!(sampling_keys(&json!({"_xestrata_keep_ckpt": false})), "");
    }

    /// `img_keys=` needs a non-empty list of non-empty lowercase-hex strings (#2228).
    #[test]
    fn img_keys_rejects_non_hex() {
        assert_eq!(
            sampling_keys(&json!({"strata_img_keys": ["ab12", "0f"]})),
            " img_keys=ab12,0f"
        );
        assert_eq!(sampling_keys(&json!({"strata_img_keys": []})), "");
        assert_eq!(sampling_keys(&json!({"strata_img_keys": ["ab12", ""]})), "");
        assert_eq!(sampling_keys(&json!({"strata_img_keys": ["AB12"]})), "");
        assert_eq!(sampling_keys(&json!({"strata_img_keys": ["zz"]})), "");
        assert_eq!(sampling_keys(&json!({"strata_img_keys": "ab12"})), "");
    }

    /// `wss_scale=auto` for the string (case-insensitive, stripped), else a float >= 0.0.
    #[test]
    fn wss_scale_auto_or_number() {
        assert_eq!(
            sampling_keys(&json!({"wss_scale": "Auto "})),
            " wss_scale=auto"
        );
        assert_eq!(sampling_keys(&json!({"wss_scale": 1.5})), " wss_scale=1.5");
        assert_eq!(sampling_keys(&json!({"wss_scale": 0})), " wss_scale=0.0");
        assert_eq!(sampling_keys(&json!({"wss_scale": -1})), "");
        assert_eq!(sampling_keys(&json!({"wss_scale": true})), "");
        assert_eq!(sampling_keys(&json!({"wss_seed": 0})), " wss_seed=0");
        assert_eq!(sampling_keys(&json!({"wss_seed": -1})), "");
        assert_eq!(sampling_keys(&json!({"wss_seed": true})), "");
    }

    /// flex_alpha/flex_max_tokens/flex_neg_ids nest under a positive flex_lambda.
    #[test]
    fn flex_keys_nested() {
        let req = json!({"flex_lambda": 0.5, "flex_alpha": 0.25, "flex_max_tokens": 0,
                         "flex_neg_ids": [3, -1, "x", 4]});
        assert_eq!(
            sampling_keys(&req),
            " flex_lambda=0.5 flex_alpha=0.25 flex_max_tokens=0 flex_neg_ids=3,4"
        );
        // no flex_lambda (or 0) -> no nested key at all
        assert_eq!(
            sampling_keys(&json!({"flex_lambda": 0, "flex_alpha": 0.5})),
            ""
        );
        assert_eq!(sampling_keys(&json!({"flex_alpha": 0.5})), "");
        // out-of-range nested values drop their own key only
        let req = json!({"flex_lambda": 0.5, "flex_alpha": 1.5, "flex_max_tokens": -1});
        assert_eq!(sampling_keys(&req), " flex_lambda=0.5");
        let req = json!({"flex_lambda": 0.5, "flex_neg_ids": " 9 "});
        assert_eq!(sampling_keys(&req), " flex_lambda=0.5 flex_neg_ids=9");
        let req = json!({"flex_lambda": 0.5, "flex_neg_ids": [null, -2]});
        assert_eq!(sampling_keys(&req), " flex_lambda=0.5");
    }

    /// `aux_cpus=0|1` from a bool or a number that is exactly 0 or 1 (server.py:2246).
    #[test]
    fn aux_cpus_zero_or_one() {
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"aux_cpus": false}})),
            " aux_cpus=0"
        );
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"aux_cpus": true}})),
            " aux_cpus=1"
        );
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"aux_cpus": 0}})),
            " aux_cpus=0"
        );
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"aux_cpus": 1.0}})),
            " aux_cpus=1"
        );
        assert_eq!(sampling_keys(&json!({"strata_tune": {"aux_cpus": 2}})), "");
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"aux_cpus": "1"}})),
            ""
        );
        // pcie_frac/spec_min_p stay inside 0.0..1.0
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"pcie_frac": 1}})),
            " pcie_frac=1.0"
        );
        assert_eq!(
            sampling_keys(&json!({"strata_tune": {"pcie_frac": 1.5}})),
            ""
        );
        assert_eq!(sampling_keys(&json!({"strata_tune": 0})), "");
    }

    /// `cvec=0|1` only when `refusal_removal` (or the legacy alias) is a bool.
    #[test]
    fn cvec_absent_emits_nothing() {
        assert_eq!(sampling_keys(&json!({})), "");
        assert_eq!(sampling_keys(&json!({"refusal_removal": true})), " cvec=1");
        assert_eq!(sampling_keys(&json!({"refusal_removal": 0})), "");
        assert_eq!(
            sampling_keys(&json!({"experimental_speed_projection": false})),
            " cvec=0"
        );
        // the bool wins over the alias only when it is a bool
        assert_eq!(
            sampling_keys(&json!({"refusal_removal": null, "experimental_speed_projection": true})),
            " cvec=1"
        );
    }
}
