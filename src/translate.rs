// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! POST /v2/translate and GET /languages of serve/server.py (server.py:11893-11894
//! `TRANSLATE_POST`/`TRANSLATE_GET`, `_translate_post` :11955-12013, `_translate_get`
//! :12014-12025, `_translate_error` :11896) with serve/translate_api.py's DeepL and
//! LibreTranslate request layer and serve/translate.py's `TranslationModel` table.
//!
//! This port has no translation model — `svc.translation` is None, the same state
//! routes.rs `/health` answers with `"translation": null` — so both routes answer the
//! `svc.translation is None` 404 verbatim, which server.py checks first, before the Origin,
//! API-key, `DEEPL_MAX_BODY` and parameter checks. The request validation
//! (`form_or_json`, `deepl_request`), the language listings (`deepl_languages`,
//! `libre_languages`) and the reply shape (`deepl_answer`) are ported line for line below and
//! unit-tested, so the lane lands with the same 400 messages and JSON. What has no
//! counterpart here is the model run itself: `translate_all`/`Job.prompt` (PFML3, whose
//! `_check_text`/`_check_lang` 400s only fire while building the prompt) and `detect_jobs`
//! (py3langid), so a job's `detected` stays None and `deepl_answer` reports the "en" fallback
//! Python's `j.detected is None` branch takes.

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Map, Value};

use crate::routes::{json_resp, AppState};

/// `_translate_post`/`_translate_get`'s first branch: no translation model is set up.
const NO_MODEL: &str = "no translation model is set up (xestrata --setup --translate)";

/// `translate_api.ApiError` (:26): a request an API refuses, with the status and the message
/// `_translate_error` puts in that API's own error shape.
#[derive(Debug)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
}

impl ApiError {
    fn bad(message: impl Into<String>) -> Self {
        ApiError {
            status: 400,
            message: message.into(),
        }
    }
}

/// `_translate_error` (server.py:11896): `{"message": ...}` for a `/v2/` path, the OpenAI
/// `{"error": {"message", "type"}}` for a `/v1/` one, `{"error": "..."}` for the rest.
pub fn translate_error_body(path: &str, status: u16, message: &str) -> Value {
    if path.starts_with("/v2/") {
        json!({"message": message})
    } else if path.starts_with("/v1/") {
        json!({"error": {"message": message,
                         "type": if status < 500 { "invalid_request_error" } else { "server_error" }}})
    } else {
        json!({"error": message})
    }
}

/// `translate_error_body`'s status as an axum one (`from_u16` never fails for the codes used):
/// what the lane's handler will pass to `json_resp` for an `ApiError`'s status.
pub fn status_of(status: u16) -> StatusCode {
    StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST)
}

/// `TranslationModel` (translate.py:245) as far as the API layer reads it: its served `id`,
/// its `languages` ((code, English name) in the model card's order) and its `forms` (the
/// targets with a register).  The 53 PLaMo 3 Translate codes are `PLAMO3_LANGUAGES`
/// (translate.py:232), the same table for the 0.8b/2b/8b sizes.
pub struct TranslationModel {
    pub id: &'static str,
    pub languages: &'static [(&'static str, &'static str)],
    pub forms: &'static [(&'static str, &'static [&'static str])],
}

static PLAMO3_LANGUAGES: [(&str, &str); 53] = [
    ("ja", "Japanese"),
    ("en", "English"),
    ("zh-hans", "Chinese (Simplified)"),
    ("zh-hant", "Chinese (Traditional)"),
    ("ko", "Korean"),
    ("ar", "Arabic"),
    ("az", "Azerbaijani"),
    ("be", "Belarusian"),
    ("bg", "Bulgarian"),
    ("bn", "Bengali"),
    ("ca", "Catalan"),
    ("ceb", "Cebuano"),
    ("de", "German"),
    ("es", "Spanish"),
    ("et", "Estonian"),
    ("eu", "Basque"),
    ("fa", "Persian"),
    ("fr", "French"),
    ("gu", "Gujarati"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("hr", "Croatian"),
    ("hu", "Hungarian"),
    ("hy", "Armenian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("jv", "Javanese"),
    ("ka", "Georgian"),
    ("kk", "Kazakh"),
    ("km", "Khmer"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("ml", "Malayalam"),
    ("mr", "Marathi"),
    ("ms", "Malay"),
    ("my", "Burmese"),
    ("ne", "Nepali"),
    ("nl", "Dutch"),
    ("pa", "Punjabi"),
    ("pl", "Polish"),
    ("ru", "Russian"),
    ("si", "Sinhala"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sr", "Serbian"),
    ("sw", "Swahili"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("th", "Thai"),
    ("tl", "Tagalog"),
    ("ur", "Urdu"),
    ("uz", "Uzbek"),
    ("vi", "Vietnamese"),
];

pub static MODEL: TranslationModel = TranslationModel {
    id: "plamo-3-translate-2b",
    languages: &PLAMO3_LANGUAGES,
    forms: &[("ja", &["plain", "polite"])],
};

impl TranslationModel {
    /// `codes()` (:261): the codes its prompt takes.
    pub fn codes(&self) -> Vec<&'static str> {
        self.languages.iter().map(|(c, _)| *c).collect()
    }

    fn in_codes(&self, code: &str) -> bool {
        self.languages.iter().any(|(c, _)| *c == code)
    }

    /// `form_values(target)` (:267): the register a target language takes, () for the rest.
    pub fn form_values(&self, target: &str) -> &'static [&'static str] {
        self.forms
            .iter()
            .find(|(t, _)| *t == target)
            .map(|(_, v)| *v)
            .unwrap_or(&[])
    }
}

/// `Job` (:35): one text to translate with its source, target, register, context and glossary.
#[derive(Debug)]
pub struct Job {
    pub text: String,
    pub target: Option<String>,
    pub source: Option<String>,
    pub form: Option<String>,
    pub context: Option<String>,
    pub glossary: Option<Vec<Glossary>>,
    /// `(code, confidence 0..1)` when the source was detected; nothing detects here.
    pub detected: Option<(String, f64)>,
}

/// One `glossary_entries` pair (`glossary_of`'s `{"source", "target"}` dicts).
#[derive(Clone, Debug)]
pub struct Glossary {
    pub source: String,
    pub target: String,
}

/// `Request` (:336): an API request read as its jobs, in its order, and whether its texts are HTML.
#[derive(Debug)]
pub struct Request {
    pub jobs: Vec<Job>,
    pub html: bool,
}

/// `form_or_json` (:359)'s parameters: a JSON object as it is (`__json__` set), else an HTML
/// form's fields, each a list of its values.
#[derive(Debug, Clone)]
pub enum Params {
    Json(Map<String, Value>),
    Form(BTreeMap<String, Vec<String>>),
}

impl Params {
    fn get(&self, key: &str) -> Option<Value> {
        match self {
            Params::Json(m) => m.get(key).cloned(),
            Params::Form(m) => m
                .get(key)
                .map(|v| Value::Array(v.iter().map(|s| Value::String(s.clone())).collect())),
        }
    }

    fn is_json(&self) -> bool {
        matches!(self, Params::Json(_))
    }
}

/// `form_or_json` (:359): the body as a JSON object, else as `parse_qs`' form fields.
pub fn form_or_json(body: &[u8], content_type: &str) -> Result<Params, ApiError> {
    let kind = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if kind == "application/json" {
        let got: Value = serde_json::from_slice(if body.is_empty() { b"{}" } else { body })
            .map_err(|_| ApiError::bad("the body is not valid JSON"))?;
        let map = got
            .as_object()
            .ok_or_else(|| ApiError::bad("send a JSON object"))?
            .clone();
        return Ok(Params::Json(map));
    }
    let text = std::str::from_utf8(body).map_err(|_| ApiError::bad("the form is not UTF-8"))?;
    Ok(Params::Form(parse_qs(text)?))
}

/// `urllib.parse.parse_qs(..., keep_blank_values=True)`: `&`-separated `name=value` fields,
/// each `+` and `%XX` decoded, blank values kept and a field with no `=` taken as blank.
fn parse_qs(text: &str) -> Result<BTreeMap<String, Vec<String>>, ApiError> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for field in text.split('&') {
        if field.is_empty() {
            continue;
        }
        let (k, v) = match field.find('=') {
            Some(i) => (&field[..i], &field[i + 1..]),
            None => (field, ""),
        };
        out.entry(unquote_plus(k)?)
            .or_default()
            .push(unquote_plus(v)?);
    }
    Ok(out)
}

/// `unquote_plus`: `+` is a space and `%XX` a byte; the bytes must read as UTF-8, which is
/// `form_or_json`'s `UnicodeDecodeError` branch.
fn unquote_plus(s: &str) -> Result<String, ApiError> {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                match (hi, lo) {
                    (Some(h), Some(l)) => {
                        out.push((h * 16 + l) as u8);
                        i += 3;
                    }
                    _ => {
                        out.push(b'%');
                        i += 1;
                    }
                }
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|_| ApiError::bad("the form is not UTF-8"))
}

/// `one` (:378): a single parameter, a JSON value as it is or a form field's first value.
pub fn one(params: &Params, key: &str) -> Option<Value> {
    match params.get(key) {
        Some(Value::Array(a)) if !params.is_json() => a.first().cloned(),
        v => v,
    }
}

/// `texts` (:386): the texts of `key`, a JSON string or array of strings, or a form field's
/// values (all of them where the API takes several, `form_list`, else the first).
pub fn texts(params: &Params, key: &str, form_list: bool) -> Result<Vec<String>, ApiError> {
    let Some(v) = params.get(key) else {
        return Ok(Vec::new());
    };
    if let Some(s) = v.as_str() {
        return Ok(vec![s.to_string()]);
    }
    if let Some(a) = v.as_array() {
        if a.iter().all(|x| x.is_string()) {
            let got: Vec<String> = a.iter().map(|x| x.as_str().unwrap().to_string()).collect();
            return Ok(if form_list || params.is_json() {
                got
            } else {
                got.into_iter().take(1).collect()
            });
        }
    }
    Err(ApiError::bad(format!(
        "'{key}' must be a string or an array of strings"
    )))
}

/// Python's truthiness of a JSON value (`None`, `""`, `0`, `false`, `[]`, `{}` are falsy).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `str(value)` of a JSON scalar (`None`/`True`/`False` as Python spells them).
fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `str(one(params, key) or default)`.
fn str_or(params: &Params, key: &str, default: &str) -> String {
    match one(params, key) {
        Some(v) if truthy(&v) => py_str(&v),
        _ => default.to_string(),
    }
}

/// `glossary_of` (:399): `{"source term": "target term"}`, `[{"source", "target"}]`, or
/// DeepL's `"source<TAB>target"` lines; None for nothing given.
pub fn glossary_of(value: Option<Value>) -> Result<Option<Vec<Glossary>>, ApiError> {
    let Some(v) = value else { return Ok(None) };
    if v.is_null() || v == "" || v == json!([]) || v == json!({}) {
        return Ok(None);
    }
    if let Some(o) = v.as_object() {
        return Ok(Some(
            o.iter()
                .map(|(k, t)| Glossary {
                    source: k.clone(),
                    target: py_str(t),
                })
                .collect(),
        ));
    }
    if let Some(s) = v.as_str() {
        let mut out = Vec::new();
        for line in s.lines() {
            if !line.trim().is_empty() {
                let parts: Vec<&str> = line.split('\t').collect();
                if parts.len() != 2 {
                    return Err(ApiError::bad(
                        "each glossary entry line must be source<TAB>target",
                    ));
                }
                out.push(Glossary {
                    source: parts[0].to_string(),
                    target: parts[1].to_string(),
                });
            }
        }
        return Ok(Some(out));
    }
    if let Some(a) = v.as_array() {
        if a.iter().all(|e| {
            e.as_object()
                .map(|o| o.len() == 2 && o.contains_key("source") && o.contains_key("target"))
                .unwrap_or(false)
        }) {
            return Ok(Some(
                a.iter()
                    .map(|e| Glossary {
                        source: py_str(&e["source"]),
                        target: py_str(&e["target"]),
                    })
                    .collect(),
            ));
        }
    }
    Err(ApiError::bad("glossary_entries must be an object of source: target terms, a list of {source, target}, or tab-separated lines"))
}

/// `DEEPL_MAX_BODY` (:422): DeepL's request size limit.
pub const DEEPL_MAX_BODY: usize = 128 << 10;

/// `DEEPL_FORMALITY` (:423): a `formality` as the model's register; None: no register.
fn deepl_formality(name: &str) -> Option<Option<&'static str>> {
    match name {
        "default" => Some(None),
        "more" => Some(Some("polite")),
        "less" => Some(Some("plain")),
        "prefer_more" => Some(Some("polite")),
        "prefer_less" => Some(Some("plain")),
        _ => None,
    }
}

/// `deepl_code_in` (:427): a DeepL code (EN, EN-US, ZH, ZH-HANS, any case) as the model's; a
/// region is dropped, `zh` is Simplified as a target and the empty string (the model's own
/// switch, or detected) as a source.
pub fn deepl_code_in(
    code: Option<&Value>,
    model: &TranslationModel,
    target: bool,
) -> Result<String, ApiError> {
    let name = if target { "target_lang" } else { "source_lang" };
    let unsupported = || ApiError::bad(format!("Value for '{name}' not supported."));
    let c = match code {
        Some(v) if v.is_string() => v.as_str().unwrap().trim().to_lowercase(),
        _ => return Err(unsupported()),
    };
    let got = if c == "zh-hans" || c == "zh-hant" {
        c
    } else if c == "zh" {
        if target {
            "zh-hans".to_string()
        } else {
            String::new()
        }
    } else {
        c.split('-').next().unwrap_or("").to_string()
    };
    if got.is_empty() || model.in_codes(&got) {
        return Ok(got);
    }
    Err(unsupported())
}

/// `deepl_code_out` (:445): the model's code as DeepL spells it.
pub fn deepl_code_out(code: &str) -> String {
    if code.starts_with("zh") {
        "ZH".to_string()
    } else {
        code.to_uppercase()
    }
}

/// `deepl_languages` (:449): GET /v2/languages, the targets with their `supports_formality`
/// or the sources with `ZH` listed once as "Chinese".
pub fn deepl_languages(model: &TranslationModel, kind: &str) -> Vec<Value> {
    if kind == "target" {
        return model
            .languages
            .iter()
            .map(|(c, n)| {
                json!({
                    "language": c.to_uppercase(),
                    "name": n,
                    "supports_formality": !model.form_values(c).is_empty(),
                })
            })
            .collect();
    }
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for (c, n) in model.languages {
        let code = deepl_code_out(c);
        if !seen.contains(&code) {
            seen.push(code.clone());
            out.push(json!({"language": code, "name": if code == "ZH" { "Chinese" } else { n }}));
        }
    }
    out
}

/// `deepl_request` (:466): POST /v2/translate's parameters as jobs.
pub fn deepl_request(params: &Params, model: &TranslationModel) -> Result<Request, ApiError> {
    let items = texts(params, "text", true)?;
    if items.is_empty() {
        return Err(ApiError::bad("Parameter 'text' not specified."));
    }
    let declared = one(params, "target_lang");
    if declared.is_none() || declared == Some(json!("")) {
        return Err(ApiError::bad("Parameter 'target_lang' not specified."));
    }
    let target = deepl_code_in(declared.as_ref(), model, true)?;
    let given = one(params, "source_lang");
    let source = if given.is_none() || given == Some(json!("")) {
        None
    } else {
        let code = deepl_code_in(given.as_ref(), model, false)?;
        if code.is_empty() {
            None
        } else {
            Some(code)
        }
    };
    let formality = str_or(params, "formality", "default").to_lowercase();
    let form = deepl_formality(&formality)
        .ok_or_else(|| ApiError::bad("Value for 'formality' not supported."))?;
    let mut form = form.map(String::from);
    if let Some(f) = &form {
        if !model.form_values(&target).contains(&f.as_str()) {
            if !formality.starts_with("prefer_") {
                return Err(ApiError::bad(
                    "'formality' is not supported for the given 'target_lang'.",
                ));
            }
            form = None;
        }
    }
    if truthy(&one(params, "glossary_id").unwrap_or(Value::Null))
        || truthy(&params.get("glossary_ids").unwrap_or(Value::Null))
    {
        return Err(ApiError::bad(
            "Glossaries by id are not kept here; send the entries in 'glossary_entries'.",
        ));
    }
    let tags = one(params, "tag_handling");
    let known = match &tags {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s == "" || s == "html" || s == "xml",
        _ => false,
    };
    if !known {
        return Err(ApiError::bad("Value for 'tag_handling' not supported."));
    }
    let html = matches!(&tags, Some(Value::String(s)) if s == "html" || s == "xml");
    let context = match one(params, "context") {
        None | Some(Value::Null) => None,
        Some(v) if !truthy(&v) => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| ApiError::bad("context must be a string."))?
                .to_string(),
        ),
    };
    let glossary = glossary_of(one(params, "glossary_entries"))?;
    let jobs = items
        .into_iter()
        .map(|t| Job {
            text: t,
            target: Some(target.clone()),
            source: source.clone(),
            form: form.clone(),
            context: context.clone(),
            glossary: glossary.clone(),
            detected: None,
        })
        .collect();
    Ok(Request { jobs, html })
}

/// `deepl_answer` (:497): the translations in the request's order, each with the source
/// DeepL reports (its `source_lang`, the detected one, or "en").
pub fn deepl_answer(req: &Request, translations: &[String]) -> Value {
    let translations = req
        .jobs
        .iter()
        .zip(translations)
        .map(|(j, t)| {
            let code = j
                .source
                .clone()
                .filter(|s| !s.is_empty())
                .or_else(|| j.detected.as_ref().map(|d| d.0.clone()))
                .unwrap_or_else(|| "en".to_string());
            json!({"detected_source_language": deepl_code_out(&code), "text": t})
        })
        .collect::<Vec<_>>();
    json!({"translations": translations})
}

/// `libre_code_out` (:518): the model's code as LibreTranslate spells it.
pub fn libre_code_out(code: &str) -> String {
    match code {
        "zh-hans" => "zh-Hans".to_string(),
        "zh-hant" => "zh-Hant".to_string(),
        c => c.to_string(),
    }
}

/// `libre_languages` (:522): GET /languages, each language with the codes it translates to.
pub fn libre_languages(model: &TranslationModel) -> Vec<Value> {
    let codes: Vec<String> = model.codes().iter().map(|c| libre_code_out(c)).collect();
    model
        .languages
        .iter()
        .map(|(c, n)| {
            let code = libre_code_out(c);
            json!({"code": code, "name": n,
               "targets": codes.iter().filter(|t| **t != code).cloned().collect::<Vec<_>>()})
        })
        .collect()
}

/// POST /v2/translate (`_translate_post` :11955): `svc.translation is None` is the first
/// check, so the 404 answers before the Origin, key, `DEEPL_MAX_BODY` and body checks.
pub async fn translate_post(State(_st): State<Arc<AppState>>, _headers: HeaderMap) -> Response {
    json_resp(
        StatusCode::NOT_FOUND,
        translate_error_body("/v2/translate", 404, NO_MODEL),
    )
}

/// GET /v2/languages (`_translate_get` :12015): the same 404, in DeepL's error shape.
pub async fn deepl_languages_get(
    State(_st): State<Arc<AppState>>,
    _headers: HeaderMap,
) -> Response {
    json_resp(
        StatusCode::NOT_FOUND,
        translate_error_body("/v2/languages", 404, NO_MODEL),
    )
}

/// GET /languages (`_translate_get` :12019): the same 404, in LibreTranslate's shape.
pub async fn languages(State(_st): State<Arc<AppState>>, _headers: HeaderMap) -> Response {
    json_resp(
        StatusCode::NOT_FOUND,
        translate_error_body("/languages", 404, NO_MODEL),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json_params(body: &str) -> Params {
        form_or_json(body.as_bytes(), "application/json").unwrap()
    }

    fn form(body: &str) -> Params {
        form_or_json(body.as_bytes(), "application/x-www-form-urlencoded").unwrap()
    }

    /// The 404 every translate route answers without a translation model, in each API's shape.
    #[test]
    fn no_model_error_shapes() {
        assert_eq!(
            translate_error_body("/v2/translate", 404, NO_MODEL),
            json!({"message": "no translation model is set up (xestrata --setup --translate)"})
        );
        assert_eq!(
            translate_error_body("/languages", 404, NO_MODEL),
            json!({"error": NO_MODEL})
        );
        assert_eq!(
            translate_error_body("/v1/chat/completions", 400, "x"),
            json!({"error": {"message": "x", "type": "invalid_request_error"}})
        );
        assert_eq!(
            translate_error_body("/v1/chat/completions", 503, "x"),
            json!({"error": {"message": "x", "type": "server_error"}})
        );
        assert_eq!(status_of(413), StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// GET /languages: all 53 languages, `zh-*` spelled `zh-Hans`/`zh-Hant`, and every
    /// entry's `targets` the other 52 codes.
    #[test]
    fn libre_languages_listing() {
        let list = libre_languages(&MODEL);
        assert_eq!(list.len(), 53);
        assert_eq!(
            list[0],
            json!({"code": "ja", "name": "Japanese",
                                   "targets": list.iter().skip(1).map(|e| e["code"].as_str().unwrap()).collect::<Vec<_>>()})
        );
        assert_eq!(list[0]["targets"].as_array().unwrap().len(), 52);
        assert!(!list[0]["targets"]
            .as_array()
            .unwrap()
            .contains(&json!("ja")));
        assert!(list[0]["targets"]
            .as_array()
            .unwrap()
            .contains(&json!("zh-Hans")));
        assert_eq!(list[2]["code"], "zh-Hans");
        assert_eq!(list[2]["name"], "Chinese (Simplified)");
        assert_eq!(list[3]["code"], "zh-Hant");
        assert_eq!(list[3]["name"], "Chinese (Traditional)");
        assert_eq!(list[3]["targets"].as_array().unwrap().len(), 52);
    }

    /// GET /v2/languages: the targets upper-cased with `supports_formality` (only JA), the
    /// sources with the two `zh-*` codes listed once as "Chinese".
    #[test]
    fn deepl_languages_listing() {
        let targets = deepl_languages(&MODEL, "target");
        assert_eq!(targets.len(), 53);
        assert_eq!(
            targets[0],
            json!({"language": "JA", "name": "Japanese", "supports_formality": true})
        );
        assert_eq!(
            targets[1],
            json!({"language": "EN", "name": "English", "supports_formality": false})
        );
        assert_eq!(targets[2]["language"], "ZH-HANS");
        assert_eq!(targets[2]["supports_formality"], false);
        let sources = deepl_languages(&MODEL, "source");
        assert_eq!(sources.len(), 52);
        let zh: Vec<&Value> = sources.iter().filter(|e| e["language"] == "ZH").collect();
        assert_eq!(zh.len(), 1);
        assert_eq!(zh[0]["name"], "Chinese");
        assert_eq!(sources[0], json!({"language": "JA", "name": "Japanese"}));
    }

    /// POST /v2/translate's 400s, message for message, param names included.
    #[test]
    fn deepl_request_400s() {
        let e = deepl_request(&form(""), &MODEL).unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "Parameter 'text' not specified.")
        );
        let e = deepl_request(&json_params(r#"{"text": "hi"}"#), &MODEL).unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "Parameter 'target_lang' not specified.")
        );
        let e = deepl_request(&json_params(r#"{"text": "hi", "target_lang": ""}"#), &MODEL)
            .unwrap_err();
        assert_eq!(e.message, "Parameter 'target_lang' not specified.");
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "xx"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "Value for 'target_lang' not supported.")
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "source_lang": "xx"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(e.message, "Value for 'source_lang' not supported.");
        let e =
            deepl_request(&json_params(r#"{"text": 5, "target_lang": "ja"}"#), &MODEL).unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "'text' must be a string or an array of strings")
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "formality": "fancy"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "Value for 'formality' not supported.")
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "en", "formality": "more"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (
                400,
                "'formality' is not supported for the given 'target_lang'."
            )
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "glossary_id": "g1"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (
                400,
                "Glossaries by id are not kept here; send the entries in 'glossary_entries'."
            )
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "glossary_ids": ["g1"]}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            e.message,
            "Glossaries by id are not kept here; send the entries in 'glossary_entries'."
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "tag_handling": "text"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "Value for 'tag_handling' not supported.")
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "tag_handling": 5}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(e.message, "Value for 'tag_handling' not supported.");
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "glossary_entries": "a"}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "each glossary entry line must be source<TAB>target")
        );
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "glossary_entries": 5}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!((e.status, e.message.as_str()), (400, "glossary_entries must be an object of source: target terms, a list of {source, target}, or tab-separated lines"));
        let e = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "context": 5}"#),
            &MODEL,
        )
        .unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "context must be a string.")
        );
    }

    /// `form_or_json`'s own 400s and a form's fields (`text` several times, `+`/`%XX` decoded).
    #[test]
    fn form_or_json_shapes() {
        let e = form_or_json(b"{oops", "application/json").unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "the body is not valid JSON")
        );
        let e = form_or_json(b"", "application/json; charset=utf-8").unwrap();
        assert!(matches!(e, Params::Json(m) if m.is_empty()));
        let e = form_or_json(b"[1]", "application/json").unwrap_err();
        assert_eq!((e.status, e.message.as_str()), (400, "send a JSON object"));
        let p = form("text=a&text=b&target_lang=ja");
        assert_eq!(
            texts(&p, "text", true).unwrap(),
            vec!["a".to_string(), "b".to_string()]
        );
        assert_eq!(one(&p, "target_lang").unwrap(), "ja");
        assert_eq!(
            texts(&form("q=x+y"), "q", false).unwrap(),
            vec!["x y".to_string()]
        );
        assert_eq!(
            texts(&form("text=%C3%A9&text="), "text", true).unwrap(),
            vec!["é".to_string(), String::new()]
        );
        let e = form_or_json(b"\xff\xfe", "application/x-www-form-urlencoded").unwrap_err();
        assert_eq!(
            (e.status, e.message.as_str()),
            (400, "the form is not UTF-8")
        );
    }

    /// A read request: the codes as the model's (`EN-US` -> `en`, `ZH` as a source -> the
    /// model's own switch), the register, `prefer_*` dropped where the target has none, and
    /// `tag_handling`/`context`/`glossary_entries` kept.
    #[test]
    fn deepl_request_jobs() {
        let req = deepl_request(
            &json_params(r#"{"text": ["Hello", "Bye"], "target_lang": "JA"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(req.jobs.len(), 2);
        assert_eq!(req.jobs[0].text, "Hello");
        assert_eq!(req.jobs[1].text, "Bye");
        assert_eq!(req.jobs[0].target.as_deref(), Some("ja"));
        assert_eq!(req.jobs[0].source, None);
        assert_eq!(req.jobs[0].form, None);
        assert!(!req.html);

        let req = deepl_request(&json_params(r#"{"text": "hi", "target_lang": "JA", "source_lang": "EN-US", "formality": "more", "tag_handling": "html", "context": "a name", "glossary_entries": {"cat": "猫"}}"#), &MODEL).unwrap();
        assert_eq!(req.jobs[0].target.as_deref(), Some("ja"));
        assert_eq!(req.jobs[0].source.as_deref(), Some("en"));
        assert_eq!(req.jobs[0].form.as_deref(), Some("polite"));
        assert!(req.html);
        assert_eq!(req.jobs[0].context.as_deref(), Some("a name"));
        assert_eq!(req.jobs[0].glossary.as_ref().unwrap()[0].source, "cat");
        assert_eq!(req.jobs[0].glossary.as_ref().unwrap()[0].target, "猫");

        // `zh` as a target is Simplified Chinese, DeepL's own spelling.
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "zh"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(req.jobs[0].target.as_deref(), Some("zh-hans"));
        // `zh` as a source is the empty code: the model's own switch, so no source is set.
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "en", "source_lang": "zh"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(req.jobs[0].source, None);
        // A `prefer_*` register the target lacks falls away instead of refusing.
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "en", "formality": "prefer_more"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(req.jobs[0].form, None);
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "ja", "formality": "LESS"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(req.jobs[0].form.as_deref(), Some("plain"));
        // A form field's first value is the text where DeepL takes one.
        let req = deepl_request(&form("text=hi&target_lang=zh-HANT"), &MODEL).unwrap();
        assert_eq!(req.jobs[0].target.as_deref(), Some("zh-hant"));
    }

    /// The reply: one entry per text, in order, with the source DeepL reports.
    #[test]
    fn deepl_answer_shape() {
        let req = deepl_request(
            &json_params(r#"{"text": ["Hello", "Bye"], "target_lang": "JA"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(
            deepl_answer(&req, &["こんにちは".to_string(), "さようなら".to_string()]),
            json!({
                "translations": [
                    {"detected_source_language": "EN", "text": "こんにちは"},
                    {"detected_source_language": "EN", "text": "さようなら"},
                ]
            })
        );
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "EN", "source_lang": "de"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(
            deepl_answer(&req, &["hi".to_string()]),
            json!({"translations": [{"detected_source_language": "DE", "text": "hi"}]})
        );
        let req = deepl_request(
            &json_params(r#"{"text": "hi", "target_lang": "JA", "source_lang": "ZH-HANS"}"#),
            &MODEL,
        )
        .unwrap();
        assert_eq!(
            deepl_answer(&req, &["你好".to_string()]),
            json!({"translations": [{"detected_source_language": "ZH", "text": "你好"}]})
        );
    }
}
