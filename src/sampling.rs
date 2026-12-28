// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The request's sampling defaults, the system/tools head boundary and the 3-phase sampler ids.
//!
//! `engine::sampling_keys` sends the ` GEN` line's keys from one dict, so the merge that
//! `StrataEngine.run` does in Python happens here first (server.py:8356, :8415-8427, :8495):
//! the model card / `auto` base under the request, `xestrata_head_tokens` from the last
//! rendered prompt, and the `phase_*_ids` sets when the phase gate holds.

use serde_json::{json, Map, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// `option_values.SAMPLING_MODES` (server.py:15906's guard).
pub const SAMPLING_MODES: [&str; 3] = ["auto", "card", "greedy"];
/// `DEFAULT_EDT_KREF` (server.py:15833).
pub const DEFAULT_EDT_KREF: f64 = 8.0;
/// `SAMPLING_KEYS` (server.py:15920): any of these in a layer means the request asked for sampling.
pub const SAMPLING_KEYS: [&str; 12] = [
    "temperature",
    "thinking_temperature",
    "think_temperature",
    "tool_temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "no_repeat_ngram_size",
    "edt",
];
/// `CARD_PENALTIES` (server.py:15819): a greedy request never carries the card's penalties.
pub const CARD_PENALTIES: [&str; 4] = [
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "no_repeat_ngram_size",
];
/// `_PHASE_OVERRIDE_KEYS` (server.py:8246).
const PHASE_OVERRIDE_KEYS: [&str; 5] = [
    "thinking_temperature",
    "think_temperature",
    "think_top_p",
    "think_penalty_present",
    "tool_temperature",
];
/// `_EDT_OVERRIDE_KEYS` (server.py:8248).
const EDT_OVERRIDE_KEYS: [&str; 4] = ["edt", "edt_min", "edt_max", "edt_kref"];
/// `ernie5_5_kind.ARCH` (serve/ernie5_5_kind.py:21).
const ARCH: &str = "ernie5_5_moe";
/// `head_boundary_tokens`' `turn_id` default (serve/conversation_cache.py:31).
pub const TURN_ID: i64 = 248045;
/// `DEFAULT_HEAD_PROTECT_MIN_TOKENS` (serve/conversation_cache.py:31).
pub const DEFAULT_HEAD_PROTECT_MIN_TOKENS: i64 = 16;

/// `MODEL_CARD_SAMPLING` (server.py:15743): each family's card sampling by thinking state.
/// `min_p` 0, `repetition_penalty` 1 and `presence_penalty` 0 are the engine's off values, so the
/// table leaves them out.
pub fn model_card_table() -> Value {
    json!({
        "qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                     "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
        "qwen35moe": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
                      "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
        "hauhaucs": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                     "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}},
        "ornith": {"thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                   "instruct": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
        "dealignai": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                      "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 20}},
        "glm5": {"thinking": {"temperature": 1.0, "top_p": 0.95}, "instruct": {"temperature": 1.0, "top_p": 0.95}},
        "gigachat4": {"thinking": {"temperature": 1.0, "top_p": 0.95}, "instruct": {"temperature": 1.0, "top_p": 0.95}},
        "inkling2_loop": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
        "inkling2": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
        "inkling2_loop_text": {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}},
        "ernie5_5_moe": {"thinking": {"temperature": 1.0, "top_p": 0.95},
                         "instruct": {"temperature": 1.0, "top_p": 0.95}},
        "suzume": {"thinking": {"temperature": 0.55, "top_p": 0.9, "repetition_penalty": 1.18, "no_repeat_ngram_size": 3},
                   "instruct": {"temperature": 0.55, "top_p": 0.9, "repetition_penalty": 1.18, "no_repeat_ngram_size": 3}},
    })
}

fn json_str(v: Option<&Value>) -> String {
    // str(x) for a config value: a string as-is, a number/bool through its text
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".into()
            } else {
                "False".into()
            }
        }
        _ => String::new(),
    }
}

fn num(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None, // a bool or a string is not a number (isinstance(x, (int, float)) and not bool)
    }
}

fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{s}'"),
        Value::Null => "None".into(),
        Value::Bool(b) => {
            if *b {
                "True".into()
            } else {
                "False".into()
            }
        }
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

/// `round(x, 6)` (server.py:15857): the products land far from a 6-decimal tie, so half-away-from-zero
/// at 1e6 matches Python's banker's rounding for every card temperature.
fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

/// `card_family` (server.py:15783): which `MODEL_CARD_SAMPLING` set a config's model takes.
pub fn card_family(cfg: &Value) -> Option<&'static str> {
    if is_ernie5_5(cfg) {
        return Some(ARCH);
    }
    if is_inkling(cfg) {
        return Some("inkling2_loop");
    }
    let raw = cfg.get("model_name");
    let name = if raw.is_none()
        || raw == Some(&Value::Null)
        || raw.map(|v| v.as_str() == Some("")).unwrap_or(false)
    {
        "qwen3.8-flash-next".to_string() // str(cfg.get("model_name") or "qwen3.8-flash-next")
    } else {
        json_str(raw).to_lowercase()
    };
    let name = name.as_str();
    if name.contains("ernie") {
        return Some(ARCH);
    }
    if name.contains("inkling") {
        return Some("inkling2_loop");
    }
    if name.starts_with("qwen3.8")
        || name.starts_with("qwen4")
        || name.starts_with("swift")
        || name.contains("gyro")
    {
        return Some("qwen4exp");
    }
    if name.starts_with("qwen3.5") && (name.contains("uncensored") || name.contains("-hauhaucs-")) {
        return Some("hauhaucs");
    }
    if name.starts_with("qwen3.6") || name.starts_with("qwen3.5") {
        return Some("qwen35moe");
    }
    if name.starts_with("ornith") && (name.contains("uncensored") || name.contains("-dealignai-")) {
        return Some("dealignai");
    }
    if name.starts_with("ornith") {
        return Some("ornith");
    }
    if name.starts_with("glm") {
        return Some("glm5");
    }
    if name.starts_with("gigachat") {
        return Some("gigachat4");
    }
    if name.starts_with("suzume") {
        return Some("suzume");
    }
    None
}

/// `ernie5_5_kind.is_ernie5_5` (serve/ernie5_5_kind.py:121) as far as serve-rs reaches: the config's
/// `arch`/`model_type`, or the tokenizer directory's `config.json` `model_type`. The Python probe
/// also reads a native directory or the GGUF file's metadata; serve-rs has neither here.
fn is_ernie5_5(cfg: &Value) -> bool {
    const KINDS: [&str; 3] = ["ernie5_5_moe", "ernie55", "ernie5_5"];
    for key in ["arch", "model_type"] {
        if let Some(s) = cfg.get(key).and_then(|v| v.as_str()) {
            if KINDS.contains(&s) {
                return true;
            }
        }
    }
    if let Some(tok) = cfg.get("tokenizer").and_then(|v| v.as_str()) {
        let path = Path::new(tok).join("config.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(data) = serde_json::from_str::<Value>(&text) {
                if data.get("model_type").and_then(|v| v.as_str()) == Some(ARCH) {
                    return true;
                }
            }
        }
    }
    false
}

/// `inkling_kind.is_inkling` (serve/inkling_kind.py:17,41): the arch, or a `--native <name>.strata`
/// in the engine args.
fn is_inkling(cfg: &Value) -> bool {
    if cfg.get("arch").and_then(|v| v.as_str()) == Some("inkling2_loop") {
        return true;
    }
    let args: Vec<String> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().map(json_str_of).collect())
        .unwrap_or_default();
    fn json_str_of(v: &Value) -> String {
        json_str(Some(v))
    }
    (0..args.len())
        .any(|i| args[i] == "--native" && i + 1 < args.len() && args[i + 1].ends_with(".strata"))
}

/// `model_card_sampling` (server.py:15822): the family's card set ({} for an unknown or unset
/// family); `greedy` drops `CARD_PENALTIES`, which would make the engine sample.
pub fn model_card_sampling(
    family: Option<&str>,
    thinking: bool,
    greedy: bool,
) -> Map<String, Value> {
    let table = model_card_table();
    let sets = family.and_then(|f| table.get(f));
    let mut card = match sets {
        Some(s) => s
            .get(if thinking { "thinking" } else { "instruct" })
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default(),
        None => Map::new(),
    };
    if greedy {
        for k in CARD_PENALTIES {
            card.remove(k);
        }
    }
    card
}

/// `auto_base_sampling` (server.py:15838): the phase-linked + fixed-reference EDT defaults for
/// `sampling_mode == "auto"`, scaled by the card's thinking temperature.
pub fn auto_base_sampling(
    family: Option<&str>,
    thinking: bool,
    greedy: bool,
    custom_base_temp: Option<f64>,
) -> Map<String, Value> {
    if greedy {
        return Map::new();
    }
    let table = model_card_table();
    let (card_t, card_cur, t_base) = match family.and_then(|f| table.get(f)) {
        Some(sets) => {
            let card_t = sets
                .get("thinking")
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            let card_cur = sets
                .get(if thinking { "thinking" } else { "instruct" })
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            let t = num(card_t.get("temperature"))
                .unwrap_or_else(|| num(card_cur.get("temperature")).unwrap_or(1.0));
            (card_t, card_cur, t)
        }
        None => match custom_base_temp {
            Some(t) if t > 0.0 => (Map::new(), Map::new(), t),
            _ => return Map::new(),
        },
    };
    if t_base <= 0.0 {
        return Map::new();
    }
    let mut out = json!({
        "temperature": round6(0.60 * t_base),
        "top_p": 1.0,
        "top_k": 64,
        "min_p": 0.05,
        "thinking_temperature": round6(0.90 * t_base),
        "tool_temperature": round6(0.25 * t_base),
        "edt": true,
        "edt_min": round6(0.30 * t_base),
        "edt_max": round6(0.80 * t_base),
        "edt_kref": DEFAULT_EDT_KREF,
    })
    .as_object()
    .unwrap()
    .clone();
    let think_pp = num(card_t.get("presence_penalty"));
    if think_pp.map(|v| v > 0.0).unwrap_or(false) {
        out.insert("think_penalty_present".into(), json!(think_pp.unwrap()));
    }
    if family == Some("suzume") {
        for k in ["repetition_penalty", "no_repeat_ngram_size"] {
            if let Some(v) = card_cur.get(k) {
                out.insert(k.into(), v.clone());
            }
        }
    }
    out
}

/// `custom_gguf_base_temp` (server.py:15877): a custom external `--gguf` config with no family
/// entry reads the sibling `generation_config.json` temperature, else 1.0.
pub fn custom_gguf_base_temp(cfg: &Value) -> Option<f64> {
    if card_family(cfg).is_some() {
        return None;
    }
    let name = json_str(cfg.get("model_name")).to_lowercase();
    if name.contains("llm-jp") || name.contains("llmjp") {
        return None;
    }
    let mut gguf = cfg
        .get("gguf")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if gguf.trim().is_empty() {
        let eargs: Vec<String> = cfg
            .get("args")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| json_str(Some(x))).collect())
            .unwrap_or_default();
        // eargs.index("--gguf") only when that first "--gguf" is not the last argument
        gguf = match eargs.iter().position(|x| x == "--gguf") {
            Some(i) if i + 1 < eargs.len() => eargs[i + 1].clone(),
            _ => String::new(),
        };
    }
    if gguf.trim().is_empty() {
        return None;
    }
    let cwd = json_str(cfg.get("cwd"));
    let base = abspath(if cwd.is_empty() { "." } else { &cwd }, &gguf);
    let gcfg = base.parent()?.join("generation_config.json");
    if let Ok(text) = std::fs::read_to_string(&gcfg) {
        if let Ok(data) = serde_json::from_str::<Value>(&text) {
            if let Some(obj) = data.as_object() {
                if obj.get("do_sample") == Some(&Value::Bool(false)) {
                    return None;
                }
                if let Some(t) = num(obj.get("temperature")) {
                    if t > 0.0 {
                        return Some(t);
                    }
                }
            }
        }
    }
    Some(1.0)
}

/// `os.path.abspath(os.path.join(cwd, p))` without touching the filesystem: a lexical normpath.
fn abspath(cwd: &str, p: &str) -> PathBuf {
    let path = Path::new(p);
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        Path::new(cwd).join(path)
    };
    let absolute = joined.is_absolute();
    let mut parts: Vec<String> = Vec::new();
    for comp in joined.components() {
        match comp {
            Component::Normal(s) => parts.push(s.to_string_lossy().into_owned()),
            Component::ParentDir => {
                if parts.last().map(|l| l != "..").unwrap_or(false) {
                    parts.pop();
                } else if !absolute {
                    parts.push("..".into());
                }
            }
            Component::CurDir | Component::RootDir | Component::Prefix(_) => {}
        }
    }
    if absolute {
        PathBuf::from(format!("/{}", parts.join("/")))
    } else if parts.is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(parts.join("/"))
    }
}

/// `effective_sampling_mode` (server.py:15906): the run config's `sampling_mode` (config >
/// settings), ""/None -> "auto"; anything else stops the start.
pub fn effective_sampling_mode(cfg: &Value, user_settings: &Value) -> Result<String, String> {
    let raw = if cfg.get("sampling_mode").is_some() {
        cfg.get("sampling_mode")
    } else {
        user_settings.get("sampling_mode")
    };
    if raw.is_none()
        || raw == Some(&Value::Null)
        || raw.map(|v| v.as_str() == Some("")).unwrap_or(false)
    {
        return Ok("auto".into()); // raw is None or raw == ""
    }
    match raw.and_then(|v| v.as_str()) {
        Some(s) if SAMPLING_MODES.contains(&s) => Ok(s.to_string()),
        _ => Err(format!(
            "[xestrata] config \"sampling_mode\" must be one of ['auto', 'card', 'greedy'], not {}",
            py_repr(raw.unwrap_or(&Value::Null))
        )),
    }
}

/// `request_asks_sampling` (server.py:15922): a layer names any sampling or penalty setting.
pub fn request_asks_sampling(layers: &[&Value]) -> bool {
    layers.iter().any(|layer| {
        layer.as_object().is_some_and(|o| {
            SAMPLING_KEYS
                .iter()
                .any(|k| o.get(*k).map(|v| !v.is_null()).unwrap_or(false))
        })
    })
}

/// `asks_greedy` (server.py:15927): the first layer that sets a temperature says 0.
pub fn asks_greedy(layers: &[&Value]) -> bool {
    for layer in layers {
        let t = layer.get("temperature");
        if t.is_some() && !t.unwrap().is_null() {
            return num(t).map(|v| v <= 0.0).unwrap_or(false);
        }
    }
    false
}

/// `_base_sampling_for_mode` (server.py:8250).
fn base_sampling_for_mode(
    mode: &str,
    thinking: bool,
    greedy: bool,
    family: Option<&str>,
    custom_base_temp: Option<f64>,
) -> Map<String, Value> {
    if mode == "greedy" {
        return json!({"temperature": 0.0}).as_object().unwrap().clone();
    }
    if mode == "auto" {
        return auto_base_sampling(family, thinking, greedy, custom_base_temp);
    }
    model_card_sampling(family, thinking, greedy)
}

/// `_strip_lower_phase_and_edt` (server.py:8258): an upper layer that sets `temperature` without
/// `edt: true` drops the lower `edt_*`; an upper layer missing a phase key drops that lower key.
pub fn strip_lower_phase_and_edt(acc: &mut Map<String, Value>, upper: &Map<String, Value>) {
    if upper
        .get("temperature")
        .map(|v| !v.is_null())
        .unwrap_or(false)
        == false
    {
        return; // upper.get("temperature") is None
    }
    if upper.get("edt") != Some(&Value::Bool(true)) {
        for k in EDT_OVERRIDE_KEYS {
            acc.remove(k);
        }
    }
    for k in PHASE_OVERRIDE_KEYS {
        if !upper.contains_key(k) {
            acc.remove(k);
        }
    }
}

/// `_default_sampling_for` (server.py:8263): the merged default layers under `top_layer`, by the
/// active `sampling_mode` (the request layer only strips; the caller merges it last).
pub fn default_sampling_for(
    mode: &str,
    family: Option<&str>,
    custom_base_temp: Option<f64>,
    mtp_greedy: bool,
    thinking: bool,
    layers: &[&Value],
    top_layer: Option<&Value>,
) -> Map<String, Value> {
    let mut all: Vec<&Value> = Vec::new();
    if let Some(t) = top_layer {
        all.push(t);
    }
    all.extend(layers.iter().copied());
    if mtp_greedy && !request_asks_sampling(&all) {
        return Map::new();
    }
    let valid = SAMPLING_MODES.contains(&mode);
    let base_mode = if valid { mode } else { "card" };
    let greedy = asks_greedy(&all);
    let mut acc = base_sampling_for_mode(base_mode, thinking, greedy, family, custom_base_temp);
    for raw_layer in layers.iter().rev() {
        let clean: Map<String, Value> = raw_layer
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if clean.is_empty() {
            continue;
        }
        if let Some(l_mode) = clean.get("sampling_mode").and_then(|v| v.as_str()) {
            if SAMPLING_MODES.contains(&l_mode) {
                acc = base_sampling_for_mode(l_mode, thinking, greedy, family, custom_base_temp);
            }
        }
        strip_lower_phase_and_edt(&mut acc, &clean);
        for (k, v) in clean {
            acc.insert(k, v);
        }
    }
    if let Some(top) = top_layer {
        let top_clean: Map<String, Value> = top
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(t_mode) = top_clean.get("sampling_mode").and_then(|v| v.as_str()) {
            if SAMPLING_MODES.contains(&t_mode) {
                acc = base_sampling_for_mode(t_mode, thinking, greedy, family, custom_base_temp);
            }
        }
        strip_lower_phase_and_edt(&mut acc, &top_clean);
    }
    acc
}

/// `head_boundary_tokens` (serve/conversation_cache.py:31): how many leading prompt tokens are the
/// system/tools head. `resolve` is the sidecar `head_ids` length the Python `resolve_messages`
/// callback would return, fetched at encode time (serve-rs has no lazy callback).
pub fn head_boundary_tokens(
    ids: &[i64],
    messages: &Value,
    tools: &Value,
    turn_id: i64,
    min_tokens: i64,
    resolve: Option<i64>,
) -> i64 {
    let msgs = match messages.as_array() {
        Some(m) if !m.is_empty() && !ids.is_empty() && ids.len() >= 2 => m,
        _ => return 0, // not ids or not messages or len(ids) < 2
    };
    let mut sys_count = 0usize;
    for msg in msgs {
        if msg.is_object()
            && matches!(
                msg.get("role").and_then(|r| r.as_str()),
                Some("system") | Some("developer")
            )
        {
            sys_count += 1;
        } else {
            break;
        }
    }
    let has_tools = tools.as_array().map(|t| !t.is_empty()).unwrap_or(false); // bool(tools)
    if sys_count == 0 && !has_tools {
        return 0;
    }
    if sys_count >= msgs.len() {
        return 0;
    }
    let mut n: i64 = 0;
    if turn_id >= 0 && ids[0] == turn_id && sys_count <= 1 {
        for i in 1..ids.len() - 1 {
            if ids[i] == turn_id {
                n = i as i64;
                break;
            }
        }
    } else if sys_count > 0 {
        n = resolve.unwrap_or(0); // int(resolve_messages(sys_count)); an error left n = 0
    } else if turn_id >= 0 && ids[0] == turn_id && sys_count > 1 {
        let mut seen = 0usize;
        for i in 1..ids.len() - 1 {
            if ids[i] == turn_id {
                seen += 1;
                if seen == sys_count {
                    n = i as i64;
                    break;
                }
            }
        }
    }
    let floor = 1.max(min_tokens);
    if n < floor || n >= ids.len() as i64 - 1 {
        return 0;
    }
    n
}

/// The startup-resolved defaults (`StrataEngine.__init__`'s `sampling_mode`, `model_arch`,
/// `custom_base_temp`), the run config's `sampling` block, and the sidecar's `phase_ids`.
/// Unset (unit tests, `--fake` without a tokenizer) leaves `sampling_keys` on the raw request.
pub struct Cfg {
    pub mode: String,
    pub family: Option<&'static str>,
    pub custom_base_temp: Option<f64>,
    pub config: Value, // the run config, for its "sampling" block
    pub shared: Value, // the Chat settings layer: serve-rs has no settings file, so {}
    pub mtp_greedy: bool,
    pub phase_ids: Value,
}

static CFG: OnceLock<Cfg> = OnceLock::new();

pub fn init(cfg: Cfg) {
    let _ = CFG.set(cfg);
}

/// The last rendered prompt and its encoded ids: serve-rs's stand-in for `self.embeddings`
/// (`head_boundary_tokens`' inputs arrive during prep, server.py:7869-7883).
struct Last {
    messages: Value,
    tools: Value,
    kwargs: Value,
    ids: Vec<i64>,
    head_ids: Option<i64>,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// A sidecar `render` reply: the prompt's messages/tools/kwargs (openai_to_messages).
pub fn note_render(reply: &Value) {
    let mut g = LAST.lock().unwrap();
    let last = g.get_or_insert_with(|| Last {
        messages: Value::Array(vec![]),
        tools: Value::Null,
        kwargs: Value::Null,
        ids: vec![],
        head_ids: None,
    });
    last.messages = reply
        .get("messages")
        .cloned()
        .unwrap_or_else(|| Value::Array(vec![]));
    last.tools = reply.get("tools").cloned().unwrap_or(Value::Null);
    last.kwargs = reply.get("kwargs").cloned().unwrap_or(Value::Null);
    last.ids = vec![];
    last.head_ids = None;
}

/// A sidecar `encode` reply: the prompt ids, plus the `head_ids` length the resolve branch needs
/// (fetched only when the turn-id branch cannot win, mirroring when Python calls the callback).
/// `head_ids` is Some(0) when the sidecar failed, as Python's `except` leaves n = 0.
pub fn note_encode(ids: Vec<i64>, head_ids: Option<i64>) {
    let mut g = LAST.lock().unwrap();
    let last = g.get_or_insert_with(|| Last {
        messages: Value::Array(vec![]),
        tools: Value::Null,
        kwargs: Value::Null,
        ids: vec![],
        head_ids: None,
    });
    last.ids = ids;
    last.head_ids = head_ids;
}

/// The stash's messages/tools/kwargs, when the resolve branch is the one that can run.
pub fn need_head_ids() -> Option<(Value, Value, Value)> {
    let g = LAST.lock().unwrap();
    let last = g.as_ref()?;
    let sys = leading_system_count(&last.messages);
    if sys > 0 && !(TURN_ID >= 0 && last.ids.first() == Some(&TURN_ID) && sys <= 1) {
        return Some((
            last.messages.clone(),
            last.tools.clone(),
            last.kwargs.clone(),
        ));
    }
    None
}

fn leading_system_count(messages: &Value) -> usize {
    let mut n = 0;
    for msg in messages
        .as_array()
        .map(|m| m.iter())
        .unwrap_or_else(|| [].iter())
    {
        if msg.is_object()
            && matches!(
                msg.get("role").and_then(|r| r.as_str()),
                Some("system") | Some("developer")
            )
        {
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// The last prompt's head boundary (0 with no prompt yet).
pub fn head_tokens() -> i64 {
    let g = LAST.lock().unwrap();
    match g.as_ref() {
        Some(l) => head_boundary_tokens(
            &l.ids,
            &l.messages,
            &l.tools,
            TURN_ID,
            DEFAULT_HEAD_PROTECT_MIN_TOKENS,
            l.head_ids,
        ),
        None => 0,
    }
}

/// The phase gate as the assignment states it: sampled (`temperature > 0`), a thinking phase
/// temperature is set, and tools are not pinned to greedy (`tool_temperature <= 0`).
/// server.py:8418 words this as "any phase key is set or `edt` is true"; the auto defaults set
/// both keys, so the two agree for every default-driven request.
pub fn phase_gate(sampling: &Map<String, Value>) -> bool {
    let sampled = num(sampling.get("temperature"))
        .map(|v| v > 0.0)
        .unwrap_or(false);
    let thinking = sampling
        .get("thinking_temperature")
        .map(|v| !v.is_null())
        .unwrap_or(false);
    let tool_greedy = num(sampling.get("tool_temperature"))
        .map(|v| v <= 0.0)
        .unwrap_or(false);
    sampled && thinking && !tool_greedy
}

/// The merged sampling dict `run` hands `sampling_keys`: the defaults under the request
/// (server.py:8356), `xestrata_head_tokens` (server.py:8495) and the `phase_*_ids` sets
/// (server.py:8415-8427).
pub fn merged_sampling(req: &Value) -> Value {
    let Some(c) = CFG.get() else {
        return req.clone(); // no startup config (unit tests): the request carries its own keys
    };
    let none = Value::Null;
    let layers = [&c.shared, c.config.get("sampling").unwrap_or(&none)];
    let defaults = default_sampling_for(
        &c.mode,
        c.family,
        c.custom_base_temp,
        c.mtp_greedy,
        true, // the serve-rs routes run every reply with thinking on (chat.rs's parse_open)
        &layers,
        Some(req),
    );
    let mut merged = req.as_object().cloned().unwrap_or_default();
    for (k, v) in defaults {
        // {**defaults, **{k: v for k, v in sampling.items() if v is not None}}: the request wins,
        // and a request key holding null does not mask a default
        match merged.get(&k) {
            Some(v) if !v.is_null() => {}
            _ => {
                merged.insert(k, v);
            }
        }
    }
    if !merged.contains_key("xestrata_head_tokens") {
        let n = head_tokens();
        if n > 0 {
            merged.insert("xestrata_head_tokens".into(), json!(n));
        }
    }
    if phase_gate(&merged) {
        // the sidecar's `phase_ids` reply holds only phase_* keys; an error reply adds none
        if let Some(ids) = c.phase_ids.as_object() {
            for (k, v) in ids {
                if !k.starts_with("phase_") {
                    continue;
                }
                merged.entry(k.clone()).or_insert_with(|| v.clone()); // {**phase_ids, **sampling}
            }
        }
    }
    Value::Object(merged)
}
