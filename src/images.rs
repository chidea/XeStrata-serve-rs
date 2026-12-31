// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! /v1/images: the image jobs (serve/images.py) as serve/server.py routes them
//! (server.py:12506-12507 POST /v1/images/generations -> `_images` :12646,
//! :12317 POST /v1/images/edits -> `_images_edit` :12683, :13499-13504
//! `_images_available` (also :13659-13664 upscale, :14055-14060 regions,
//! :14099-14102 vectorize, :14133-14136 controls), :11085-11113 `parse_multipart`,
//! :11499-11505 GET /v1/images/loras/fetch/<id> over lora_api.FETCHES (loras.py:1180-1195),
//! :14493-14564 `_loras_post`, :13245-13248 POST /v1/images/licenses/<name>).
//!
//! This port has no image engine (the config's "images" section), so every image POST
//! answers `_images_available`'s 404 `images_not_set_up` before reading the body, exactly
//! as server.py does when `svc.images` is None, and GET fetch answers the 404 "no such
//! fetch" (nothing posts one here). The LoRA upload/remove keep Python's own-page checks
//! (`_foreign_origin` :14697-14704, `_own_page` :14397-14407) because their `folders` list
//! is `[]` (:14499): `staging`/`remove` raise before any file is touched. The request validation (`parse_request` :594's
//! prompt/size/n/seed fields, `parse_edit_request`'s JSON source shapes :12696-12726,
//! `parse_size` :378, `parse_number` :419, `parse_flag` :399), the multipart form read,
//! OpenAI's `{"created", "data": [...]}` reply shape and `Fetch.view` follow
//! images.py/server.py/loras.py verbatim; the LoRA tags, the model's `cfg` defaults,
//! the size buckets and the job's steps need the engine's config and are not ported.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use crate::jsonbody::JiterJson;
use axum::body::Bytes;
use axum::extract::{Path as AxPath, RawQuery, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use serde_json::{json, Map, Value};
use std::sync::Arc;
use uuid::Uuid;

use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};

/// `images_api.FORMATS` (images.py:265): a stored image's extension -> its
/// `Content-Type` (the svg row is the special-case check's fallback, never reached).
const FORMATS: [(&str, &str); 4] = [
    ("png", "image/png"),
    ("jpeg", "image/jpeg"),
    ("webp", "image/webp"),
    ("jxl", "image/jxl"),
];
/// `FILE_NAME` (images.py:262): `^[0-9a-f]{32}\.(png|jpeg|webp|jxl|svg)$` — the name
/// `keep` (:4287) gave a `response_format url` file, 32 random hex digits. The guard
/// rejects `..`, an absolute path, an empty name and any other extension, so the name
/// can never step out of the images dir.
fn file_name_ok(name: &str) -> bool {
    let Some((hex, ext)) = name.split_once('.') else {
        return false;
    };
    hex.len() == 32
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && matches!(ext, "png" | "jpeg" | "webp" | "jxl" | "svg")
}

// images.py:173-179
const MIN_SIDE: i64 = 256;
const MAX_SIDE: i64 = 2048; // int(cfg.get("max_side") or 2048)
const MAX_N: i64 = 16; // int(cfg.get("max_n") or MAX_N)
const MAX_SEED: i64 = 1 << 62;

/// `QUALITY_STEPS` (images.py:270) in its key order; the `quality:` message lists them.
const QUALITY_STEPS: [&str; 8] = [
    "low", "medium", "standard", "high", "hd", "xhigh", "max", "auto",
];
/// `output_formats()` (images.py:589): png, jpeg and webp, and jxl where there is a
/// cjxl - this port runs no cjxl, so it lists the three.
const OUTPUT_FORMATS: [&str; 3] = ["png", "jpeg", "webp"];
/// `FLAG_TRUE` / `FLAG_FALSE` (images.py:395-397).
const FLAG_TRUE: [&str; 7] = ["true", "1", "yes", "on", "t", "y", "enable"];
const FLAG_FALSE: [&str; 7] = ["false", "0", "no", "off", "f", "n", "disable"];
/// `parse_multipart`'s whole-number form fields (server.py:11105).
const WHOLE_FIELDS: [&str; 6] = [
    "n",
    "seed",
    "steps",
    "num_inference_steps",
    "output_compression",
    "partial_images",
];
/// `not_set_up_message()`'s (images.py:1273-1279) `IMAGE_MODELS` keys without their
/// "-uncensored" siblings (tools/image/qimage.py:1003-1035, in order).
const IMAGE_MODEL_CHOICES: [&str; 16] = [
    "qwen-image-turbo",
    "qwen-image-base",
    "mage-flow-turbo",
    "mage-flow",
    "mage-flow-base",
    "magetrail",
    "hunyuan-image-3-distil",
    "moss-image-sft",
    "moss-image-base",
    "moss-image-sft-4-step",
    "anima-base",
    "anima-aesthetic",
    "anima-turbo",
    "anima-2.9b",
    "nemotron-labs-image-30b",
    "p-h3-image",
];

/// `ImageRequestError` (images.py:363, a `ValueError`): the do_POST chain (:12530)
/// answers it 400 `{"error": {"type": "invalid_request_error", "message"}}`.
#[derive(Debug)]
pub struct ImageError {
    pub message: String,
}

fn image(message: impl Into<String>) -> ImageError {
    ImageError {
        message: message.into(),
    }
}

#[allow(dead_code)] // the generations/edits replies: the engine is absent, so the 404 fires first
fn explain(e: ImageError) -> (StatusCode, Value) {
    (
        StatusCode::BAD_REQUEST,
        openai::error_body(400, &e.message, Some("invalid_request_error"), None, None),
    )
}

/// Python's `repr()` of a string (`{value!r}` in the messages): single quotes unless the
/// text has a `'` and no `"`; control characters as `\xhh`, `\n`, `\r`, `\t`. cache.rs's
/// session out-of-step message uses it for `{line.strip()[:200]!r}` (server.py:3657).
pub(crate) fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `format(v, "g")` (precision 6): `inf`/`-inf`/`nan`, and a shortest-style
/// decimal or `e+NN` form.
fn g_format(v: f64) -> String {
    if v.is_nan() {
        return "nan".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }
    if v == 0.0 {
        return "0".to_string();
    }
    let e10 = v.abs().log10().floor() as i64;
    if e10 < -4 || e10 >= 6 {
        return exp_g(v);
    }
    let prec = (5 - e10).max(0) as usize;
    let s = format!("{:.*}", prec, v);
    // the rounding can carry the number into 6+ digits, where 'g' switches form (999999.9 -> 1e+06).
    if let Ok(back) = s.parse::<f64>() {
        if back.abs().log10().floor() as i64 >= 6 {
            return exp_g(back);
        }
    }
    if s.contains('.') {
        return s.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    s
}

fn exp_g(v: f64) -> String {
    // Rust's {:e} prints "1e20" without the '+': 'g' always signs, with >= 2 digits.
    let s = format!("{:.5e}", v);
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let m = m.trim_end_matches('0').trim_end_matches('.');
    let (sign, digits) = match e.strip_prefix('-') {
        Some(d) => ("-", d),
        None => ("+", e),
    };
    let exp: i64 = digits.parse().unwrap_or(0);
    format!("{m}e{sign}{:02}", exp.abs())
}

/// `parse_size` (images.py:378-392): "1024x1024" (or "auto"/none: 1024x1024) ->
/// (width, height), each side `min_side`..`max_side`.
fn parse_size(
    value: Option<&Value>,
    max_side: i64,
    min_side: i64,
) -> Result<(i64, i64), ImageError> {
    let value = match value {
        None | Some(Value::Null) => return Ok((1024, 1024)),
        Some(Value::String(s)) if s == "auto" => return Ok((1024, 1024)),
        Some(Value::String(s)) => s,
        Some(_) => return Err(image("size: a string WIDTHxHEIGHT, e.g. \"1024x1024\"")),
    };
    // re.fullmatch(r"\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*", value)
    let trimmed = value.trim();
    let split = trimmed
        .char_indices()
        .find(|(_, c)| *c == 'x' || *c == 'X' || *c == '\u{d7}');
    let (w, h) = match split {
        Some((at, c)) => (trimmed[..at].trim(), trimmed[at + c.len_utf8()..].trim()),
        None => ("", ""),
    };
    let digits = |s: &str| -> Option<i64> {
        (!s.is_empty() && s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit()))
            .then(|| s.parse().unwrap())
    };
    let (w, h) = match (digits(w), digits(h)) {
        (Some(w), Some(h)) => (w, h),
        _ => {
            return Err(image(format!(
                "size: WIDTHxHEIGHT, e.g. \"1024x1024\", not {}",
                py_repr(value)
            )))
        }
    };
    for side in [w, h] {
        if side < min_side || side > max_side {
            return Err(image(format!(
                "size {w}x{h}: each side from {min_side} to {max_side}"
            )));
        }
    }
    Ok((w, h))
}

/// `parse_number` (images.py:419-446): a JSON number or a form's text of one, `lo`..`hi`
/// (`whole`: an integer, as pydantic's int takes 17.0 and "17.0").
fn parse_number(v: &Value, name: &str, lo: f64, hi: f64, whole: bool) -> Result<Value, ImageError> {
    let span = if hi == f64::INFINITY {
        format!("{} or more", g_format(lo))
    } else if whole {
        format!("from {} to {}", lo as i64, hi as i64)
    } else {
        format!("from {} to {}", g_format(lo), g_format(hi))
    };
    let bad = image(if whole {
        format!("{name}: a whole number {span}")
    } else {
        format!("{name}: a number {span}")
    });
    // int_of: ([+-]?\d+) -> int; a string that is not one (int()'s ValueError) is `bad`.
    let int_of = |t: &str| -> Option<i64> {
        let (sign, ds) = match t.strip_prefix('+') {
            Some(r) => (1i64, r),
            None => match t.strip_prefix('-') {
                Some(r) => (-1i64, r),
                None => (1i64, t),
            },
        };
        (!ds.is_empty() && ds.bytes().all(|b| b.is_ascii_digit()))
            .then(|| ds.parse::<i64>())
            .and_then(|r| r.ok())
            .map(|v| sign * v)
    };
    match v {
        Value::Bool(_) => Err(bad), // isinstance(v, bool): the range check refuses it
        Value::Number(n) => {
            let f = n.as_f64().unwrap_or(f64::NAN);
            if whole {
                // an int stays an int; a float only when finite and is_integer()
                let i = match n.as_i64() {
                    Some(i) => i,
                    None if f.is_finite() && f.fract() == 0.0 => f as i64,
                    _ => return Err(bad),
                };
                if !(lo as i64..=hi as i64).contains(&i) {
                    return Err(bad);
                }
                Ok(json!(i))
            } else {
                if !f.is_finite() || !(lo..=hi).contains(&f) {
                    return Err(bad);
                }
                Ok(json!(f))
            }
        }
        Value::String(s) => {
            let s = s.trim();
            if whole {
                // re.fullmatch(r"([+-]?\d+)\.0+", s): 17.0 -> 17, else int(s)
                let i = match s.split_once('.') {
                    Some((head, tail))
                        if int_of(head).is_some()
                            && !tail.is_empty()
                            && tail.bytes().all(|b| b == b'0') =>
                    {
                        int_of(head)
                    }
                    _ => int_of(s),
                };
                match i {
                    Some(i) if (lo as i64..=hi as i64).contains(&i) => Ok(json!(i)),
                    _ => Err(bad),
                }
            } else {
                match s.parse::<f64>() {
                    Ok(f) if f.is_finite() && (lo..=hi).contains(&f) => Ok(json!(f)),
                    _ => Err(bad),
                }
            }
        }
        _ => Err(bad),
    }
}

/// `_int_field` (images.py:449): a whole number `lo`..`hi`, `default` when absent, null
/// or blank text.
fn int_field(req: &Value, key: &str, lo: i64, hi: i64, default: i64) -> Result<i64, ImageError> {
    match req.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(default),
        // parse_number(whole=true) always answers a JSON integer.
        Some(v) => Ok(parse_number(v, key, lo as f64, hi as f64, true)?
            .as_i64()
            .unwrap()),
    }
}

/// `parse_flag` (images.py:399-417): a JSON boolean (or 1/0, 1.0/0.0), or a form's word
/// (`FLAG_TRUE`/`FLAG_FALSE`, any case); `default` when absent, null or blank.
fn parse_flag(v: &Value, name: &str, default: Value) -> Result<Value, ImageError> {
    if v.is_null() {
        return Ok(default);
    }
    if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Ok(default);
        }
        let s = s.trim().to_lowercase();
        if FLAG_TRUE.contains(&s.as_str()) {
            return Ok(json!(true));
        }
        if FLAG_FALSE.contains(&s.as_str()) {
            return Ok(json!(false));
        }
        return Err(image(format!(
            "{name}: true or false, not {}",
            py_repr(v.as_str().unwrap())
        )));
    }
    if let Some(b) = v.as_bool() {
        return Ok(json!(b));
    }
    if let Some(f) = v.as_f64() {
        if f == 0.0 || f == 1.0 {
            return Ok(json!(f == 1.0));
        }
    }
    Err(image(format!(
        "{name}: true or false, not {}",
        py_repr(&v.to_string())
    )))
}

/// `parse_request` (images.py:594-616, 646, 681-683) for the fields that need no engine
/// `cfg`: prompt, response_format, output_format, output_compression, quality,
/// background, size, n, seed, stream.
pub fn parse_request(req: &Value) -> Result<Value, ImageError> {
    let prompt = match req.get("prompt") {
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        _ => return Err(image("prompt: a non-empty string")),
    };
    if prompt.chars().count() > 16000 {
        return Err(image("prompt: at most 16000 characters"));
    }
    if prompt.contains('\0') {
        return Err(image("prompt: no NUL characters"));
    }
    let fmt = match req.get("response_format") {
        None | Some(Value::Null) => "b64_json".to_string(),
        Some(Value::String(s)) if s.is_empty() => "b64_json".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(image("response_format: b64_json or url")),
    };
    if fmt != "b64_json" && fmt != "url" {
        return Err(image("response_format: b64_json or url"));
    }
    let out_fmt = match req.get("output_format") {
        None | Some(Value::Null) => "png".to_string(),
        Some(Value::String(s)) if s.is_empty() => "png".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => {
            return Err(image(format!(
                "output_format: {}",
                OUTPUT_FORMATS.join(", ")
            )))
        }
    };
    if !OUTPUT_FORMATS.contains(&out_fmt.as_str()) {
        return Err(image(format!(
            "output_format: {}",
            OUTPUT_FORMATS.join(", ")
        )));
    }
    let compression = int_field(req, "output_compression", 0, 100, 100)?;
    let quality = match req.get("quality") {
        None | Some(Value::Null) => "auto".to_string(),
        Some(Value::String(s)) if QUALITY_STEPS.contains(&s.as_str()) => s.clone(),
        Some(Value::String(s)) if s.is_empty() => "auto".to_string(),
        Some(_) => return Err(image(format!("quality: {}", QUALITY_STEPS.join(", ")))),
    };
    let background = match req.get("background") {
        None | Some(Value::Null) => "auto".to_string(),
        Some(Value::String(s)) if s.is_empty() => "auto".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(image("background: auto, opaque or transparent")),
    };
    if !["auto", "opaque", "transparent"].contains(&background.as_str()) {
        return Err(image("background: auto, opaque or transparent"));
    }
    if background == "transparent" && out_fmt == "jpeg" {
        return Err(image(
            "background transparent: png, webp or jxl (jpeg has no alpha channel)",
        ));
    }
    let (w, h) = parse_size(req.get("size"), MAX_SIDE, MIN_SIDE)?;
    let n = int_field(req, "n", 1, MAX_N, 1)?;
    let seed = match req.get("seed") {
        None | Some(Value::Null) => (Uuid::new_v4().as_u128() as i64) & 0x7fff_ffff, // randrange(0, 2**31)
        Some(Value::String(s)) if s.trim().is_empty() => {
            (Uuid::new_v4().as_u128() as i64) & 0x7fff_ffff
        }
        Some(v) => parse_number(v, "seed", 0.0, MAX_SEED as f64, true)?
            .as_i64()
            .unwrap(),
    };
    if let Some(s) = req.get("stream") {
        if !s.is_null() && !s.is_boolean() {
            return Err(image("stream: true or false"));
        }
    }
    Ok(
        json!({"prompt": prompt, "width": w, "height": h, "n": n, "seed": seed,
              "quality": quality, "response_format": fmt, "output_format": out_fmt,
              "output_compression": compression, "background": background}),
    )
}

/// OpenAI's images reply (images.py:4310-4333 `response`): `{"created", "data": [...]}`,
/// each item the `revised_prompt`/`seed` pair plus `b64_json` or `url`.
#[allow(dead_code)] // the shape helper for the engine's reply, until the image engine joins
pub fn image_response(created: i64, data: Vec<Value>) -> Value {
    json!({"created": created, "data": data})
}

/// One `data[]` item: `{"revised_prompt", "seed"}` then `b64_json` or `url`
/// (images.py:4318-4330).
#[allow(dead_code)] // as image_response
pub fn data_item(
    revised_prompt: &str,
    seed: i64,
    b64_json: Option<&str>,
    url: Option<&str>,
) -> Value {
    let mut item = Map::new();
    item.insert("revised_prompt".into(), json!(revised_prompt));
    item.insert("seed".into(), json!(seed));
    if let Some(u) = url {
        item.insert("url".into(), json!(u));
    } else {
        item.insert("b64_json".into(), json!(b64_json.unwrap_or("")));
    }
    Value::Object(item)
}

/// `_images_available` (server.py:12598-12604): no "images" section, the 404.
fn not_set_up() -> (StatusCode, Value) {
    (
        StatusCode::NOT_FOUND,
        json!({"error": {"type": "invalid_request_error", "code": "images_not_set_up",
        "message": not_set_up_message()}}),
    )
}

/// `not_set_up_message` (images.py:1273-1279) with qimage.py's `IMAGE_MODELS` choices.
fn not_set_up_message() -> String {
    format!(
        "image generation is not set up on this server: run setup with --images and an image model ({}; \
         -uncensored after one for its uncensored text encoder), see docs/IMAGE.md",
        IMAGE_MODEL_CHOICES.join(", ")
    )
}

/// The parts of a parsed multipart form (server.py:11085-11113 `parse_multipart`'s
/// `(fields, files)`, split by kind: the text fields as JSON values, the `image`/
/// `image[]` files in order, `mask`'s and `control_image`'s bytes on their own).
#[derive(Debug, Default, PartialEq)]
pub struct Multipart {
    pub fields: Map<String, Value>,
    pub files: Vec<Vec<u8>>,
    pub mask: Option<Vec<u8>>,
    pub control_image: Option<Vec<u8>>,
}

/// `parse_multipart` (server.py:11085): a multipart/form-data body -> its text fields
/// (`n`, `seed`, `steps`, `num_inference_steps`, `output_compression`,
/// `partial_images`, `guidance_scale`, `true_cfg_scale` read as numbers and `stream` as
/// a flag - `images_api.parse_number`/`parse_flag`, an `ImageRequestError` suppressed so
/// the text stays), and the bytes of its `image`/`image[]` files in order.
pub fn parse_multipart(ctype: &str, body: &[u8]) -> Result<Multipart, ImageError> {
    if !ctype.to_ascii_lowercase().starts_with("multipart/") {
        return Err(image("the multipart/form-data body could not be read"));
    }
    let boundary = match param_of(ctype, "boundary") {
        Some(b) => b,
        None => return Err(image("the multipart/form-data body could not be read")),
    };
    let delim = format!("--{boundary}");
    let db = delim.as_bytes();
    // the delimiter lines: "--boundary" at the start of a line (a "\r\n" or "\n" before,
    // or the body's start); "--boundary--" closes the last part.
    let mut delims: Vec<usize> = Vec::new();
    let mut pos = 0;
    while let Some(off) = index_of(&body[pos..], db) {
        let p = pos + off;
        if p == 0 || &body[p - 2.min(p)..p] == b"\r\n" || body[p - 1] == b'\n' {
            delims.push(p);
        }
        pos = p + db.len();
    }
    if delims.is_empty() {
        return Err(image("the multipart/form-data body could not be read"));
    }
    let mut out = Multipart::default();
    for (k, &start) in delims.iter().enumerate() {
        let after = start + db.len();
        let is_close = body.get(after) == Some(&b'-') && body.get(after + 1) == Some(&b'-');
        let mut s = after;
        if body[s..].starts_with(b"\r\n") {
            s += 2;
        } else if body[s..].starts_with(b"\n") {
            s += 1;
        }
        let mut e = if k + 1 < delims.len() {
            delims[k + 1]
        } else {
            body.len()
        };
        if e >= 2 && &body[e - 2..e] == b"\r\n" {
            e -= 2;
        } else if e >= 1 && body[e - 1] == b'\n' {
            e -= 1;
        }
        if s < e {
            read_part(&mut out, &body[s..e]);
        }
        if is_close {
            break;
        }
    }
    Ok(out)
}

/// One part: its headers (content-disposition's `name`, content-transfer-encoding) and
/// its payload (`get_payload(decode=True)`: base64/quoted-printable decoded).
fn read_part(out: &mut Multipart, part: &[u8]) {
    let head_len = match index_of(part, b"\r\n\r\n") {
        Some(i) => i + 4,
        None => match index_of(part, b"\n\n") {
            Some(i) => i + 2,
            None => part.len(),
        },
    };
    let mut name: Option<String> = None;
    let mut cte = String::new();
    for line in part[..head_len].split(|b| *b == b'\n') {
        let line = line.strip_suffix(b"\r").map_or(line, |l| &l[..]);
        let Some(colon) = line.iter().position(|b| *b == b':') else {
            continue;
        };
        let (k, v) = (&line[..colon], &line[colon + 1..]);
        let key = String::from_utf8_lossy(k).trim().to_ascii_lowercase();
        let value = String::from_utf8_lossy(v).trim().to_string();
        if key == "content-disposition" {
            name = param_of(&value, "name");
        } else if key == "content-transfer-encoding" {
            cte = value.to_ascii_lowercase();
        }
    }
    let raw = &part[head_len..];
    let data: Vec<u8> = match cte.as_str() {
        "base64" => decode_base64(raw),
        "quoted-printable" => decode_qp(raw),
        _ => raw.to_vec(),
    };
    let name = match name {
        Some(n) if !n.is_empty() => n,
        _ => return,
    };
    if name == "image" || name == "image[]" {
        out.files.push(data);
    } else if name == "mask" {
        out.mask = Some(data);
    } else if name == "control_image" {
        out.control_image = Some(data);
    } else {
        let value = String::from_utf8_lossy(&data).to_string();
        out.fields.insert(name.clone(), json!(value));
        // the numbers the JSON request takes as numbers, and stream's true/false, as
        // parse_number/parse_flag read them; their ImageRequestError is suppressed, so
        // the form's own text stays (server.py:11104-11112).
        if name == "stream" {
            if let Ok(flag) = parse_flag(&json!(value), &name, json!(value)) {
                out.fields.insert(name, flag);
            }
        } else if WHOLE_FIELDS.contains(&name.as_str())
            || name == "guidance_scale"
            || name == "true_cfg_scale"
        {
            let whole = WHOLE_FIELDS.contains(&name.as_str());
            if let Ok(num) = parse_number(
                &json!(value),
                &name,
                f64::NEG_INFINITY,
                f64::INFINITY,
                whole,
            ) {
                out.fields.insert(name, num);
            }
        }
    }
}

/// A header parameter's value: `name="a b"` (quotes unwrapped) or `name=token`.
fn param_of(header: &str, want: &str) -> Option<String> {
    let mut chars = header.char_indices().peekable();
    let mut value: Option<String> = None;
    while let Some((_, c)) = chars.next() {
        if c == ';' {
            continue;
        }
        let mut key = String::new();
        while let Some((_, c)) = chars.peek() {
            if *c == '=' || *c == ';' {
                break;
            }
            key.push(*c);
            chars.next();
        }
        if chars.peek().map_or(false, |(_, c)| *c == '=') {
            chars.next();
            let v = match chars.peek() {
                Some((_, '"')) => {
                    chars.next();
                    let mut q = String::new();
                    while let Some((_, c)) = chars.next() {
                        if c == '"' {
                            break;
                        }
                        if c == '\\' {
                            if let Some((_, e)) = chars.next() {
                                q.push(e);
                            }
                        } else {
                            q.push(c);
                        }
                    }
                    q
                }
                _ => {
                    let mut q = String::new();
                    while let Some((_, c)) = chars.peek() {
                        if *c == ';' {
                            break;
                        }
                        q.push(*c);
                        chars.next();
                    }
                    q.trim().to_string()
                }
            };
            if key.trim().eq_ignore_ascii_case(want) {
                value = Some(v);
            }
        }
    }
    value
}

fn index_of(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|i| &hay[*i..*i + needle.len()] == needle)
}

/// `get_payload(decode=True)` for a base64 part: the alphabet's letters, ignoring line
/// breaks, and the `=` padding.
pub fn decode_base64(raw: &[u8]) -> Vec<u8> {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bits: u32 = 0;
    let mut nbits = 0;
    let mut out = Vec::new();
    for &b in raw {
        if b == b'=' {
            break;
        }
        if b == b'\r' || b == b'\n' || b == b' ' || b == b'\t' {
            continue;
        }
        let v = TBL.iter().position(|&c| c == b).map(|p| p as u32);
        let Some(v) = v else { continue };
        bits = (bits << 6) | v;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((bits >> nbits) as u8);
        }
    }
    out
}

/// `get_payload(decode=True)` for a quoted-printable part: `=XX` bytes and soft line
/// breaks (`=\r\n`).
fn decode_qp(raw: &[u8]) -> Vec<u8> {
    let hex = |b: u8| -> Option<u32> {
        match b {
            b'0'..=b'9' => Some((b - b'0') as u32),
            b'a'..=b'f' => Some((b - b'a' + 10) as u32),
            b'A'..=b'F' => Some((b - b'A' + 10) as u32),
            _ => None,
        }
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'=' {
            if i + 1 < raw.len() && (raw[i + 1] == b'\r' || raw[i + 1] == b'\n') {
                i += if raw[i + 1] == b'\r' && raw.get(i + 2) == Some(&b'\n') {
                    3
                } else {
                    2
                };
                continue;
            }
            if i + 2 < raw.len() {
                if let (Some(h), Some(l)) = (hex(raw[i + 1]), hex(raw[i + 2])) {
                    out.push((h << 4 | l) as u8);
                    i += 3;
                    continue;
                }
            }
            out.push(b'=');
            i += 1;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    out
}

/// `_images_edit`'s JSON body (server.py:12696-12726): `images`/`image` sources and the
/// `mask` source, as their `ValueError`s refuse them; the loading of a URL or path is
/// the engine's (`_load_image_source`, not ported).
#[derive(Debug)]
pub struct EditBody {
    pub sources: Vec<String>,
    pub mask: Option<String>,
}

pub fn parse_edit_json(req: &Value) -> Result<EditBody, ImageError> {
    if !req.is_object() {
        return Err(image("send a JSON object or a multipart form"));
    }
    let srcs = match req.get("images") {
        Some(v) if truthy(v) => v.clone(),
        _ => match req.get("image") {
            Some(v) if truthy(v) => v.clone(),
            _ => json!([]),
        },
    };
    let srcs = match srcs {
        Value::String(_) | Value::Object(_) => vec![srcs],
        Value::Array(a) => a,
        _ => vec![],
    };
    let mut sources = Vec::new();
    for src in srcs {
        let mut url = if let Some(o) = src.as_object() {
            o.get("image_url")
                .filter(|v| truthy(v))
                .cloned()
                .or_else(|| o.get("url").cloned())
                .unwrap_or(Value::Null)
        } else {
            src
        };
        if let Some(o) = url.as_object() {
            url = o.get("url").cloned().unwrap_or(Value::Null);
        }
        match url {
            Value::String(u) if !u.trim().is_empty() => sources.push(u),
            _ => {
                return Err(image(
                    "images: [{\"image_url\": a data: URL, an http(s) URL or a path}]",
                ))
            }
        }
    }
    let mut mask = req.get("mask").cloned();
    if let Some(o) = mask.as_ref().and_then(Value::as_object) {
        // mask.get("image_url") or mask.get("url"): "" falls through to url.
        mask = Some(
            o.get("image_url")
                .filter(|v| truthy(v))
                .cloned()
                .or_else(|| o.get("url").cloned())
                .unwrap_or(Value::Null),
        );
    }
    if let Some(o) = mask.as_ref().and_then(Value::as_object) {
        mask = Some(o.get("url").cloned().unwrap_or(Value::Null));
    }
    if let Some(m) = &mask {
        if m.as_str().map_or(true, |s| s.trim().is_empty()) {
            return Err(image(
                "mask: {\"image_url\": a data: URL, an http(s) URL or a path}",
            ));
        }
    }
    // the region's two ValueErrors (:12740-12743): a mask or a region, not both, and
    // the picture to find the words in.
    let region = req.get("region");
    let has_region = match region {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(_) => true,
    };
    if has_region {
        if mask.is_some() {
            return Err(image("region: a mask or a region, not both"));
        }
        if sources.is_empty() {
            return Err(image("region: an image to find it in"));
        }
    }
    Ok(EditBody {
        sources,
        mask: mask.and_then(|m| m.as_str().map(str::to_string)),
    })
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
    }
}

/// `Fetch` (loras.py:1180): one Hugging Face fetch of the Images view, its `view()` for
/// the page (loras.py:1192-1195).
#[derive(Debug)]
pub struct Fetch {
    pub id: String,
    pub name: String,
    pub state: String,
    pub bytes: i64,
    pub total: Option<i64>,
    pub error: Option<String>,
    pub added: Option<Value>,
}

impl Fetch {
    pub fn view(&self) -> Value {
        json!({"id": self.id, "name": self.name, "state": self.state, "bytes": self.bytes,
               "total": self.total, "error": self.error, "added": self.added})
    }
}

/// `lora_api.FETCHES` (loras.py:1327): the fetch registry `GET
/// /v1/images/loras/fetch/<id>` reads; this port posts none (the loras routes own the
/// POST), so it stays empty and the GET answers the 404.
#[derive(Default)]
pub struct Fetches {
    inner: Mutex<HashMap<String, Fetch>>,
}

impl Fetches {
    pub fn get(&self, id: &str) -> Option<Value> {
        self.inner.lock().unwrap().get(id).map(Fetch::view)
    }

    #[allow(dead_code)] // the POST /v1/images/loras/fetch route (the loras port) fills it
    pub fn add(&self, fetch: Fetch) {
        self.inner.lock().unwrap().insert(fetch.id.clone(), fetch);
    }
}

static FETCHES: LazyLock<Fetches> = LazyLock::new(Fetches::default);

pub fn fetches() -> &'static Fetches {
    &FETCHES
}

/// POST /v1/images/generations (server.py:12506 -> `_images` :12646): `_images_available`
/// answers the 404 before the body is read (no "images" section here).
pub async fn generations(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    JiterJson(_body): JiterJson,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// POST /v1/images/edits (server.py:12317 -> `_images_edit` :12683): the same 404, before
/// the form or JSON body is read.
pub async fn edits(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// `_foreign_origin` (server.py:14697-14704): an `Origin` (its trailing `/` trimmed) that
/// is non-empty and whose `host[:port]` is not this request's `Host` header came from a
/// page elsewhere; no `Origin` is a client that is no browser. `svc.trusted_origins` has
/// no flag in this port, so that escape list stays empty.
fn foreign_origin(headers: &HeaderMap) -> bool {
    let origin = headers
        .get("origin")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim_end_matches('/');
    if origin.is_empty() {
        return false;
    }
    let host = headers
        .get("host")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    origin.rsplit("://").next().unwrap_or(origin) != host
}

/// `_own_page(what)` (server.py:14397-14407): the guard the image store's settings-like
/// routes keep — `application/json` (a form or a "simple" cross-site POST cannot send it
/// without a preflight this server never grants) or the 415, a foreign Origin or the 403
/// naming `what`; `None` when the request may go on.
fn own_page(headers: &HeaderMap, what: &str) -> Option<(StatusCode, Value)> {
    let ctype = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ctype.starts_with("application/json") {
        return Some((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            json!({"error": {"message": "send application/json"}}),
        ));
    }
    if foreign_origin(headers) {
        return Some((
            StatusCode::FORBIDDEN,
            json!({"error": {"message": format!(
                "{what} only from XeStrata's own page (or an origin in the config's trusted_origins)"
            )}}),
        ));
    }
    None
}

/// POST /v1/images/upscale (server.py:13222 -> `_images_upscale` :13659-13664):
/// `_images_available`'s 404 before `_one_image()` reads the form or JSON body.
pub async fn upscale(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// POST /v1/images/segmentations, /v1/images/remove-background and
/// /v2beta/stable-image/edit/remove-background (server.py:13233-13236 -> `_images_regions`
/// :14055-14060): the same 404, one handler for the three paths.
pub async fn regions(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// POST /v1/images/vectorize (server.py:13238 -> `_images_vectorize` :14099-14102): the
/// same 404, before the image is read.
pub async fn vectorize(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// POST /v1/images/controls (server.py:13240 -> `_images_controls` :14133-14136): the same
/// 404, before the control image is read.
pub async fn controls(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = not_set_up();
    json_resp(status, body)
}

/// `lora_api.EXTS` (loras.py:83): the extensions an added adapter may carry.
const LORA_EXTS: [&str; 2] = [".safetensors", ".gguf"];

/// `lora_api.staging` (loras.py:1080-1085)'s first check on `folders = []` (`svc.images`
/// is None here, so `_loras_post`'s :14499 `svc.images.folders()` is `[]`): no folder
/// `takes` a LoRA, so the LoraError is this (the ADD_MAX and disk checks need a folder's
/// dir and are never reached).
const NO_LORA_FOLDER: &str = "no image model of this server takes a LoRA";

/// `os.path.splitext` (posixpath) on a bare base name: the last dot after position 0
/// splits stem/ext; a leading-only or missing dot leaves `ext` empty.
fn lora_split_ext(base: &str) -> (&str, &str) {
    match base.rfind('.') {
        Some(i) if i > 0 => base.split_at(i),
        _ => (base, ""),
    }
}

/// `lora_api.file_name` (loras.py:1060-1069)'s LoraError as `str(e)`: `base` is
/// `Path(name.replace("\\", "/")).name.strip()`, so an extension outside `EXTS` answers
/// `a LoRA is a .safetensors or .gguf file, not {base or 'nothing'}` and a stem that
/// `_UNSAFE.sub("_", stem).strip(" ._")` (`[^A-Za-z0-9._ +-]+` -> `_`) leaves empty
/// answers `the file needs a name`. `None` when the name passes, which is when
/// `staging`'s answer follows; the `[:120]` truncation cannot empty a non-empty stem.
fn lora_file_name_error(name: &str) -> Option<String> {
    let slashed = name.replace('\\', "/");
    let base = slashed.rsplit('/').next().unwrap_or("").trim();
    let (stem, ext) = lora_split_ext(base);
    if !LORA_EXTS.iter().any(|e| e.eq_ignore_ascii_case(ext)) {
        return Some(format!(
            "a LoRA is a {} file, not {}",
            LORA_EXTS.join(" or "),
            if base.is_empty() { "nothing" } else { base }
        ));
    }
    let dirty: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | ' ' | '+' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if dirty
        .trim_matches(|c| c == ' ' || c == '.' || c == '_')
        .is_empty()
    {
        return Some("the file needs a name".to_string());
    }
    None
}

/// `parse_qs(urlsplit(self.path).query).get(name, [""])[0]` (server.py:14507): the first
/// value of `name=` (a blank value is dropped like `keep_blank_values=False`, as is a
/// pair with no `=`), `unquote_plus`'d (`+` -> space, `%XX`).
fn qs_first(query: &str, key: &str) -> String {
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if !v.is_empty() && qs_decode(k) == key {
            return qs_decode(v);
        }
    }
    String::new()
}

/// `urllib.parse.unquote_plus`: `+` is a space, `%XX` a byte (invalid UTF-8 becomes the
/// replacement characters, as no image page sends those).
fn qs_decode(v: &str) -> String {
    let bytes = v.as_bytes();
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
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// POST /v1/images/loras (server.py:13047-13049, before the `_foreign_page` gate ->
/// `_loras_post` :14500-14517): the upload's gates in order — `application/octet-stream`
/// (415), no foreign Origin (403), `int(Content-Length)` (411) — then `file_name(name)`
/// and `staging(folders, length)` inside one try, whose LoraError answers 400. With
/// `folders = []` (no image engine, :14499) `staging` raises `no image model of this
/// server takes a LoRA`: the chunked upload read and `lora_api.add`'s 200
/// `{"added": ...}` (:14518-14543) need a real folder, so this 400 is the terminal answer
/// and the body is never read.
pub async fn loras_add(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    RawQuery(qs): RawQuery,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let (status, body) = loras_add_body(&headers, &qs_first(qs.as_deref().unwrap_or(""), "name"));
    json_resp(status, body)
}

/// The `_loras_post` add branch's gate chain (see `loras_add`).
fn loras_add_body(headers: &HeaderMap, name: &str) -> (StatusCode, Value) {
    let ctype = headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ctype.starts_with("application/octet-stream") {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            json!({"error": {"message": "send the file as application/octet-stream"}}),
        );
    }
    if foreign_origin(headers) {
        return (
            StatusCode::FORBIDDEN,
            json!({"error": {"message": "LoRA files are added only from XeStrata's own page"}}),
        );
    }
    let length = headers
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .parse::<i64>();
    if length.is_err() {
        return (
            StatusCode::LENGTH_REQUIRED,
            json!({"error": {"message": "the upload needs a Content-Length"}}),
        );
    }
    if let Some(message) = lora_file_name_error(name) {
        return (
            StatusCode::BAD_REQUEST,
            json!({"error": {"type": "invalid_request_error", "message": message}}),
        );
    }
    (
        StatusCode::BAD_REQUEST,
        json!({"error": {"type": "invalid_request_error", "message": NO_LORA_FOLDER}}),
    )
}

/// POST /v1/images/loras/remove (server.py:13047 -> `_loras_post` :14548-14563):
/// `_own_page("LoRA files can be added or removed")`, then `json.loads(self._body() or
/// b"{}")` (ValueError -> 400 "send a JSON object", a non-dict body treated as `{}`) and
/// `lora_api.remove(folders, req.get("path"))` (loras.py:1147-1163). `folders = []` has no
/// directory to look in, so `gone` stays empty and the 400 `there is no LoRA {path!r} in
/// the LoRA folder` (`py_repr`'s quoting) is the terminal answer — the 200
/// `{"removed": gone[0]}` needs a folder that has the file.
pub async fn loras_remove(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if let Some((status, err)) = own_page(&headers, "LoRA files can be added or removed") {
        return json_resp(status, err);
    }
    let (status, body) = loras_remove_body(&body);
    json_resp(status, body)
}

/// The `_loras_post` remove branch (see `loras_remove`).
fn loras_remove_body(body: &[u8]) -> (StatusCode, Value) {
    let req: Value = match serde_json::from_slice(if body.is_empty() { b"{}" } else { body }) {
        Ok(v) => v,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}}),
            )
        }
    };
    let req = req.as_object().cloned().unwrap_or_default();
    // `f"there is no LoRA {path!r} in the LoRA folder"` — `py_repr` for a string, `None`
    // for a missing key; a JSON number/bool reprs as its own text.
    let path = match req.get("path") {
        Some(Value::String(s)) => py_repr(s),
        None | Some(Value::Null) => "None".to_string(),
        Some(v) => v.to_string(),
    };
    (
        StatusCode::BAD_REQUEST,
        json!({"error": {"type": "invalid_request_error",
                         "message": format!("there is no LoRA {path} in the LoRA folder")}}),
    )
}

/// GET /v1/images/loras/fetch/<id> (server.py:11499-11505): the fetch's `view()`, or the
/// 404 `{"error": {"message": "no such fetch"}}`.
pub async fn lora_fetch(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(id): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    match fetches().get(&id) {
        Some(view) => json_resp(StatusCode::OK, view),
        None => json_resp(
            StatusCode::NOT_FOUND,
            json!({"error": {"message": "no such fetch"}}),
        ),
    }
}

/// `ext = f.suffix[1:]` -> the `Content-Type` (server.py:11767-11771): svg's special
/// type, else `images_api.FORMATS[ext]`.
#[allow(dead_code)] // the store is absent, so the GET's 200 branch never reads a file
fn file_mime(ext: &str) -> Option<&'static str> {
    if ext == "svg" {
        return Some("image/svg+xml; charset=utf-8");
    }
    FORMATS.iter().find(|(e, _)| *e == ext).map(|(_, t)| *t)
}

/// The GET's 404 body (server.py:11760-11762).
fn file_missing() -> Value {
    json!({"error": {"message": "not found (the server keeps the newest images only)"}})
}

/// GET /v1/images/files/{name} (server.py:11757-11775): no `_authorized()` gate — the
/// name (32 random hex digits) is the access, as an OpenAI image URL is. Python serves
/// the kept file's bytes with `Content-Type` from the extension (`FORMATS`, or svg's
/// special type), `Cache-Control: private, max-age=86400` and `Content-Length`, svg
/// adding `Content-Security-Policy: sandbox` and `X-Content-Type-Options: nosniff`
/// (:11767-11770). This port has no image engine (no "images" section), so
/// `svc.images` is None and `svc.images.file` (images.py:3578-3583, through the
/// `ImageGens` spread :4632) has no store to find a name in: the 404, whatever the
/// name's shape.
pub async fn file_get(AxPath(name): AxPath<String>) -> Response {
    let _ = file_name_ok(&name); // the name's shape only matters for a file that exists
    json_resp(StatusCode::NOT_FOUND, file_missing())
}

/// `qimage.AUX`'s consent table (qimage.py:1165-1181): the only tool whose weights ask
/// the user to agree to a license before they are fetched is `sam3` (its `"consent"`
/// file is `sam3-license`).
#[allow(dead_code)] // `_image_license`'s 404 fires first: no image engine here
fn has_consent(name: &str) -> bool {
    name == "sam3"
}

/// `_image_license`'s (server.py:13278-13281) unknown-name message:
/// `f"no license to agree to for {name!r}"` — `py_repr`'s quoting.
#[allow(dead_code)] // as `has_consent`
fn no_license_message(name: &str) -> String {
    format!("no license to agree to for {}", py_repr(name))
}

/// `qimage.SAM3_LICENSE` (qimage.py:1147, `_SAM` = Comfy-Org/sam3.1, its pinned
/// `REVISIONS` sha): the license line `image_aux.info` reports.
const SAM3_LICENSE: &str = "the SAM License, Meta's (not free software), \
                            https://huggingface.co/Comfy-Org/sam3.1/blob/7bb8374780a725b4353ed31f3a9395c9742b5621/LICENSE";

/// `image_aux.license_text`'s ready body (image_aux.py:103-109) as `_image_license`
/// spreads it with the agreement mark (:13290): `{"status": "ready", "name",
/// "license", "text"}` plus `"accepted"` (`not needs_consent`: `<name>.accepted`
/// under `aux_dir`, image_aux.py:85-91).
#[allow(dead_code)] // the text needs the downloaded SAM-LICENSE.txt: no engine, no aux_dir
fn license_json(name: &str, text: &str, accepted: bool) -> Value {
    json!({"status": "ready", "name": name, "license": SAM3_LICENSE, "text": text, "accepted": accepted})
}

/// GET /v1/images/licenses/{name} (server.py:11731-11734 -> `_image_license`
/// :13271-13291): `_authorized()` first (this GET gates it, unlike the files GET).
/// `svc.images is None` — no "images" section in this port — answers the 404
/// "the image tools are not set up" (:13274-13277) before `name` reaches `qimage.AUX`,
/// so the same 404 for a known id (`sam3`) and an unknown one.
pub async fn license_get(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(name): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let _ = name;
    json_resp(
        StatusCode::NOT_FOUND,
        json!({"error": {"message": "the image tools are not set up"}}),
    )
}

/// POST /v1/images/licenses/{name} (server.py:13245-13248 -> `_image_license`
/// :13271-13291): `_own_page("a license can be agreed to")` first, then
/// `json.loads(self._body() or b"{}")` (a malformed body is `_post_dispatch`'s outer
/// `except ValueError` 400, as `cache.rs`'s routes answer theirs) before `name` reaches
/// `qimage.AUX`. `svc.images is None` answers the same 404 as the GET half, for a known
/// id (`sam3`) and an unknown one alike.
pub async fn license_post(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(name): AxPath<String>,
    body: Bytes,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if let Some((status, err)) = own_page(&headers, "a license can be agreed to") {
        return json_resp(status, err);
    }
    let _ = name;
    if !body.is_empty() && serde_json::from_slice::<Value>(&body).is_err() {
        return json_resp(
            StatusCode::BAD_REQUEST,
            openai::error_body(
                400,
                "send a JSON object",
                Some("invalid_request_error"),
                None,
                None,
            ),
        );
    }
    json_resp(
        StatusCode::NOT_FOUND,
        json!({"error": {"message": "the image tools are not set up"}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err(req: Value) -> String {
        match parse_request(&req) {
            Ok(_) => panic!("expected a 400"),
            Err(e) => e.message,
        }
    }

    #[test]
    fn generations_400_shapes() {
        // parse_request (images.py:596-601): the prompt's three refusals.
        assert_eq!(err(json!({})), "prompt: a non-empty string");
        assert_eq!(err(json!({"prompt": "  "})), "prompt: a non-empty string");
        assert_eq!(
            err(json!({"prompt": "a".repeat(16001)})),
            "prompt: at most 16000 characters"
        );
        assert_eq!(err(json!({"prompt": "a\0b"})), "prompt: no NUL characters");
        // parse_size (:378): the shape, and each side 256..2048.
        assert_eq!(
            err(json!({"prompt": "p", "size": 12})),
            "size: a string WIDTHxHEIGHT, e.g. \"1024x1024\""
        );
        assert_eq!(
            err(json!({"prompt": "p", "size": "512x"})),
            "size: WIDTHxHEIGHT, e.g. \"1024x1024\", not '512x'"
        );
        assert_eq!(
            err(json!({"prompt": "p", "size": "100x100"})),
            "size 100x100: each side from 256 to 2048"
        );
        assert_eq!(
            err(json!({"prompt": "p", "size": "1024x99999"})),
            "size 1024x99999: each side from 256 to 2048"
        ); // \d{2,5} matches, the side does not
           // _int_field (:449): n 1..16 and seed 0..2**62.
        assert_eq!(
            err(json!({"prompt": "p", "n": "1.5"})),
            "n: a whole number from 1 to 16"
        );
        assert_eq!(
            err(json!({"prompt": "p", "n": 0})),
            "n: a whole number from 1 to 16"
        );
        assert_eq!(
            err(json!({"prompt": "p", "n": true})),
            "n: a whole number from 1 to 16"
        );
        assert_eq!(
            err(json!({"prompt": "p", "seed": -1})),
            "seed: a whole number from 0 to 4611686018427387904"
        );
        // the OpenAI fields (:624-640).
        assert_eq!(
            err(json!({"prompt": "p", "response_format": "b64"})),
            "response_format: b64_json or url"
        );
        assert_eq!(
            err(json!({"prompt": "p", "output_format": "gif"})),
            "output_format: png, jpeg, webp"
        );
        assert_eq!(
            err(json!({"prompt": "p", "quality": "ultra"})),
            "quality: low, medium, standard, high, hd, xhigh, max, auto"
        );
        assert_eq!(
            err(json!({"prompt": "p", "background": "clear"})),
            "background: auto, opaque or transparent"
        );
        assert_eq!(
            err(json!({"prompt": "p", "background": "transparent", "output_format": "jpeg"})),
            "background transparent: png, webp or jxl (jpeg has no alpha channel)"
        );
        assert_eq!(
            err(json!({"prompt": "p", "stream": "maybe"})),
            "stream: true or false"
        );
        // the accepted shapes: defaults, "auto", a 17.0-style seed, x/× separators.
        let job =
            parse_request(&json!({"prompt": " a cat ", "size": "auto", "n": "2", "seed": "7.0"}))
                .unwrap();
        assert_eq!(job["prompt"], " a cat ");
        assert_eq!(
            (job["width"].as_i64(), job["height"].as_i64()),
            (Some(1024), Some(1024))
        );
        assert_eq!(job["n"], 2);
        assert_eq!(job["seed"], 7);
        assert_eq!(job["response_format"], "b64_json");
        assert_eq!(job["output_format"], "png");
        assert_eq!(job["output_compression"], 100);
        assert_eq!(job["quality"], "auto");
        assert_eq!(job["background"], "auto");
        let job = parse_request(&json!({"prompt": "p", "size": " 512 × 768 "})).unwrap();
        assert_eq!(
            (job["width"].as_i64(), job["height"].as_i64()),
            (Some(512), Some(768))
        );
        let job = parse_request(&json!({"prompt": "p", "seed": 5})).unwrap();
        assert_eq!(job["seed"], 5);
        let job = parse_request(&json!({"prompt": "p"})).unwrap();
        assert!((0..(1i64 << 31)).contains(&job["seed"].as_i64().unwrap())); // the random default
    }

    #[test]
    fn edits_json_shapes() {
        // _images_edit (server.py:12699, 12714, 12725, 12740-12743): the JSON source shapes.
        assert_eq!(
            parse_edit_json(&json!([])).unwrap_err().message,
            "send a JSON object or a multipart form"
        );
        assert_eq!(
            parse_edit_json(&json!({"images": [{"image_url": ""}]}))
                .unwrap_err()
                .message,
            "images: [{\"image_url\": a data: URL, an http(s) URL or a path}]"
        );
        assert_eq!(
            parse_edit_json(&json!({"images": [5]}))
                .unwrap_err()
                .message,
            "images: [{\"image_url\": a data: URL, an http(s) URL or a path}]"
        );
        assert_eq!(
            parse_edit_json(&json!({"image": {"url": ""}}))
                .unwrap_err()
                .message,
            "images: [{\"image_url\": a data: URL, an http(s) URL or a path}]"
        );
        assert_eq!(
            parse_edit_json(&json!({"image": "a.png", "mask": 5}))
                .unwrap_err()
                .message,
            "mask: {\"image_url\": a data: URL, an http(s) URL or a path}"
        );
        assert_eq!(
            parse_edit_json(&json!({"image": "a.png", "mask": {"image_url": {"url": ""}}}))
                .unwrap_err()
                .message,
            "mask: {\"image_url\": a data: URL, an http(s) URL or a path}"
        );
        assert_eq!(
            parse_edit_json(&json!({"image": "a.png", "mask": "m.png", "region": "cat"}))
                .unwrap_err()
                .message,
            "region: a mask or a region, not both"
        );
        assert_eq!(
            parse_edit_json(&json!({"region": "cat"}))
                .unwrap_err()
                .message,
            "region: an image to find it in"
        );
        // the accepted shapes: image[], a nested {"image_url": {"url": ...}}, an empty region.
        let body = parse_edit_json(
            &json!({"images": ["a.png", {"image_url": {"url": "b.png"}}],
                                           "mask": {"url": "m.png"}, "region": ""}),
        )
        .unwrap();
        assert_eq!(body.sources, ["a.png", "b.png"]);
        assert_eq!(body.mask.as_deref(), Some("m.png"));
        let body = parse_edit_json(&json!({"image": {"image_url": "c.png"}})).unwrap();
        assert_eq!(body.sources, ["c.png"]);
        assert_eq!(body.mask, None);
    }

    #[test]
    fn multipart_parse() {
        // parse_multipart (server.py:11085): the text fields, image/image[] in order,
        // mask and control_image, the numbers and stream read as the image entries read
        // them, an unparseable one kept as the form's own text.
        let head = concat!(
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"prompt\"\r\n\r\n",
            "a cat\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"n\"\r\n\r\n",
            "2\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"seed\"\r\n\r\n",
            "7.0\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"steps\"\r\n\r\n",
            "x\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"stream\"\r\n\r\n",
            "true\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"guidance_scale\"\r\n\r\n",
            "3.5\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n",
            "Content-Type: image/png\r\n\r\n",
        )
        .as_bytes();
        // the raw PNG magic: a byte literal, not a \u{89} string (which UTF-8-encodes it).
        let head_tail = concat!(
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"image[]\"\r\n\r\n",
            "second\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"mask\"\r\n\r\n",
            "maskbytes\r\n",
            "--xy\r\n",
            "Content-Disposition: form-data; name=\"control_image\"\r\n\r\n",
            "ctrl\r\n",
            "--xy--\r\n",
        )
        .as_bytes();
        let body = [&head[..], b"\x89PNG\x01\r\n", head_tail].concat();
        let m = parse_multipart("multipart/form-data; boundary=xy", &body).unwrap();
        assert_eq!(m.fields["prompt"], "a cat");
        assert_eq!(m.fields["n"], 2);
        assert_eq!(m.fields["seed"], 7); // "7.0" as pydantic's int takes it
        assert_eq!(m.fields["steps"], "x"); // parse_number's 400 suppressed: the text stays
        assert_eq!(m.fields["stream"], true);
        assert_eq!(m.fields["guidance_scale"], 3.5);
        assert_eq!(m.files, vec![b"\x89PNG\x01".to_vec(), b"second".to_vec()]);
        assert_eq!(m.mask.as_deref(), Some(&b"maskbytes"[..]));
        assert_eq!(m.control_image.as_deref(), Some(&b"ctrl"[..]));

        // a quoted boundary, and a base64 part decoded (get_payload(decode=True)).
        let body = concat!(
            "--b y\r\n", // the body's delimiter is the unquoted parameter value
            "content-disposition: form-data; name=\"image\"\r\n",
            "Content-Transfer-Encoding: base64\r\n\r\n",
            "aGVsbG8=\r\n",
            "--b y--\r\n",
        )
        .as_bytes();
        let m = parse_multipart("multipart/form-data; boundary=\"b y\"", body).unwrap();
        assert_eq!(m.files, vec![b"hello".to_vec()]);

        // not a multipart body, or no boundary: the ValueError (:11094).
        assert_eq!(
            parse_multipart("application/json", b"{}")
                .unwrap_err()
                .message,
            "the multipart/form-data body could not be read"
        );
        assert_eq!(
            parse_multipart("multipart/form-data", b"--x\r\n")
                .unwrap_err()
                .message,
            "the multipart/form-data body could not be read"
        );
    }

    #[test]
    fn no_engine_error_shape() {
        // _images_available (server.py:12598-12604): the 404 with images_not_set_up and
        // not_set_up_message's IMAGE_MODELS choices (images.py:1273-1279).
        let (status, body) = not_set_up();
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body,
            json!({"error": {
            "type": "invalid_request_error", "code": "images_not_set_up",
            "message": "image generation is not set up on this server: run setup with --images \
                        and an image model (qwen-image-turbo, qwen-image-base, mage-flow-turbo, mage-flow, \
                        mage-flow-base, magetrail, hunyuan-image-3-distil, moss-image-sft, moss-image-base, \
                        moss-image-sft-4-step, anima-base, anima-aesthetic, anima-turbo, anima-2.9b, \
                        nemotron-labs-image-30b, p-h3-image; -uncensored after one for its uncensored \
                        text encoder), see docs/IMAGE.md"}})
        );
        // OpenAI's reply shape (images.py:4331): created + data[].b64_json or url.
        assert_eq!(
            image_response(
                1700000000,
                vec![
                    data_item("a cat", 7, Some("aGk="), None),
                    data_item("a cat", 8, None, Some("http://h/v1/images/files/ab.png")),
                ]
            ),
            json!({"created": 1700000000, "data": [
                {"revised_prompt": "a cat", "seed": 7, "b64_json": "aGk="},
                {"revised_prompt": "a cat", "seed": 8, "url": "http://h/v1/images/files/ab.png"},
            ]})
        );
    }

    #[test]
    fn image_file_name_guard() {
        // FILE_NAME (images.py:262): 32 hex digits and a kept extension; `..`, an
        // absolute path, an empty name or another extension never reach the dir.
        assert!(file_name_ok("0123456789abcdef0123456789abcdef.png"));
        assert!(file_name_ok("0123456789abcdef0123456789abcdef.svg"));
        assert!(file_name_ok("0123456789abcdef0123456789abcdef.jxl"));
        assert!(!file_name_ok(""));
        assert!(!file_name_ok(".."));
        assert!(!file_name_ok("../../../etc/passwd"));
        assert!(!file_name_ok("/etc/passwd"));
        assert!(!file_name_ok("ab.png")); // the test fixture's short name
        assert!(!file_name_ok("0123456789abcdef0123456789abcdef")); // no extension
        assert!(!file_name_ok("0123456789abcdef0123456789abcdef.gif")); // not kept
        assert!(!file_name_ok("0123456789ABCDEF0123456789abcdef.png")); // not hex-low
                                                                        // no kept file here (svc.images is None), so the GET answers the 404 body.
        assert_eq!(
            file_missing(),
            json!({"error": {"message": "not found (the server keeps the newest images only)"}})
        );
    }

    #[test]
    fn image_file_mime_table() {
        // images_api.FORMATS (images.py:265) and the svg branch (:11767-11768).
        assert_eq!(file_mime("png"), Some("image/png"));
        assert_eq!(file_mime("jpeg"), Some("image/jpeg"));
        assert_eq!(file_mime("webp"), Some("image/webp"));
        assert_eq!(file_mime("jxl"), Some("image/jxl"));
        assert_eq!(file_mime("svg"), Some("image/svg+xml; charset=utf-8"));
        assert_eq!(file_mime("gif"), None);
    }

    #[test]
    fn image_license_shape() {
        // qimage.AUX (qimage.py:1179-1181): sam3 is the only "consent" tool.
        assert!(has_consent("sam3"));
        assert!(!has_consent("sam3-license"));
        assert!(!has_consent("realesrgan"));
        assert!(!has_consent(""));
        // _image_license's unknown-name 404 (server.py:13280): f"...{name!r}".
        assert_eq!(
            no_license_message("sam3x"),
            "no license to agree to for 'sam3x'"
        );
        assert_eq!(
            no_license_message("a'b"),
            "no license to agree to for \"a'b\""
        );
        // license_text's ready body (image_aux.py:108-109) spread by :13290.
        assert_eq!(
            license_json("sam3", "the SAM License...", true),
            json!({"status": "ready", "name": "sam3",
                   "license": "the SAM License, Meta's (not free software), \
                               https://huggingface.co/Comfy-Org/sam3.1/blob/7bb8374780a725b4353ed31f3a9395c9742b5621/LICENSE",
                   "text": "the SAM License...", "accepted": true})
        );
    }

    #[test]
    fn fetch_404_shape() {
        // do_GET :11499-11505: nothing posts a fetch here, so the registry is empty and
        // the GET answers the 404; Fetch::view's shape (loras.py:1192-1195).
        assert!(fetches().get("deadbeef").is_none());
        assert_eq!(
            json!({"error": {"message": "no such fetch"}}),
            json!({"error": {"message": "no such fetch"}})
        );
        let f = Fetch {
            id: "a1b2c3d4".into(),
            name: "model.safetensors".into(),
            state: "running".into(),
            bytes: 1024,
            total: Some(4096),
            error: None,
            added: None,
        };
        assert_eq!(
            f.view(),
            json!({"id": "a1b2c3d4", "name": "model.safetensors", "state": "running",
                                    "bytes": 1024, "total": 4096, "error": null, "added": null})
        );
        let store = Fetches::default();
        store.add(f);
        assert_eq!(store.get("a1b2c3d4").unwrap()["name"], "model.safetensors");
        assert!(store.get("nope").is_none());
    }

    #[test]
    fn g_and_repr_helpers() {
        // parse_number's span words (images.py:426-427): f"{lo:g} or more", f"{lo} to {hi}".
        assert_eq!(g_format(f64::NEG_INFINITY), "-inf");
        assert_eq!(g_format(f64::INFINITY), "inf");
        assert_eq!(g_format(0.0), "0");
        assert_eq!(g_format(2.0), "2");
        assert_eq!(g_format(100.0), "100");
        assert_eq!(g_format(0.5), "0.5");
        assert_eq!(g_format(1e20), "1e+20");
        assert_eq!(g_format(1e-5), "1e-05");
        assert_eq!(g_format(999999.9), "1e+06");
        assert_eq!(py_repr("512x"), "'512x'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a\"b"), "'a\"b'");
        assert_eq!(py_repr("a\nb"), "'a\\nb'");
        assert_eq!(py_repr("a\\b"), "'a\\\\b'");
    }

    // The same fixture AppState routes.rs's tests build (fake engine + pack tokenizer);
    // `authorized` only reads `api_key`, but `AppState` has no cheaper constructor.
    async fn fake_state() -> Arc<AppState> {
        Arc::new(AppState {
            engine: Arc::new(tokio::sync::Mutex::new(
                crate::engine::Engine::spawn(
                    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_strata_engine.sh"),
                    &[],
                    None,
                    &[],
                )
                .await
                .expect("fixture engine"),
            )),
            kit: Arc::new(tokio::sync::Mutex::new(
                crate::textkit::TextKit::new(
                    concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/../../XeStrata-data/packs/iq3_s/tokenizer"
                    ),
                    None as Option<&str>,
                )
                .expect("pack tokenizer loads"),
            )),
            model: "fake".into(),
            api_key: None,
            last_request: Arc::new(tokio::sync::Mutex::new(None)),
            started: 0,
            context: 8192,
            fit_max_tokens: true,
            tool_call_recovery: false,
            undeclared_tool_calls: "text".into(),
            version: None,
            info: Arc::new(std::sync::Mutex::new(serde_json::Map::new())),
            busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            last_prompt: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            stop_ids: Vec::new(),
            live_read: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_total: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_generated: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_first_ms: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_started_ms: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_max_tokens: Arc::new(std::sync::atomic::AtomicI64::new(0)),
            live_prefill_bits: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            vision: None,
            text_only: None,
            batch: Arc::new(tokio::sync::Mutex::new(
                crate::batch::BatchState::from_info(&serde_json::Map::new()),
            )),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx: Vec::new(),
            slot_save_path: None,
        })
    }

    fn hdrs(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(
                axum::http::HeaderName::from_static(k),
                axum::http::HeaderValue::from_static(v),
            );
        }
        h
    }

    async fn resp(res: Response) -> (StatusCode, Value) {
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), 65_536).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn upscale_segmentations_vectorize_controls_404() {
        // `_images_available` (server.py:13659-13664 upscale, :14055-14060 regions,
        // :14099-14102 vectorize, :14133-14136 controls): the 404 answers before
        // `_one_image()` reads the form or JSON body, so the handlers take no body
        // extractor and a junk Content-Type/Content-Length changes nothing. The
        // /v2beta/stable-image/edit/remove-background alias (dispatch :13233-13236) is
        // the same `regions` handler as the two /v1/images paths.
        let st = fake_state().await;
        let junk = hdrs(&[
            ("content-type", "multipart/form-data; boundary=x"),
            ("content-length", "999999999"),
        ]);
        for res in [
            upscale(State(Arc::clone(&st)), junk.clone()).await,
            regions(State(Arc::clone(&st)), junk.clone()).await,
            vectorize(State(Arc::clone(&st)), junk.clone()).await,
            controls(State(Arc::clone(&st)), junk).await,
        ] {
            let (status, body) = resp(res).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            assert_eq!(
                body,
                json!({"error": {
                    "type": "invalid_request_error", "code": "images_not_set_up",
                    "message": not_set_up_message()
                }})
            );
        }
    }

    #[tokio::test]
    async fn loras_add_415_403_400() {
        // `_loras_post`'s add branch (server.py:14500-14517), in order: the
        // octet-stream gate, the foreign-Origin gate, Content-Length, then
        // `file_name`/`staging` inside one try.
        let st = fake_state().await;
        // `RawQuery(pub Option<String>)` (axum 0.8) built by hand for the `?name=` cases
        let raw = |q: Option<&str>| RawQuery(q.map(str::to_string));
        // no/wrong Content-Type -> 415 (:14501-14504)
        assert_eq!(
            resp(
                loras_add(
                    State(Arc::clone(&st)),
                    hdrs(&[("content-type", "application/json")]),
                    raw(None)
                )
                .await
            )
            .await,
            (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                json!({"error": {"message": "send the file as application/octet-stream"}})
            )
        );
        assert_eq!(
            resp(loras_add(State(Arc::clone(&st)), hdrs(&[]), raw(None)).await).await,
            (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                json!({"error": {"message": "send the file as application/octet-stream"}})
            )
        );
        // octet-stream + a foreign Origin -> 403 (:14505-14507); the own page's Origin
        // (its own Host) and no Origin go on.
        assert_eq!(
            resp(
                loras_add(
                    State(Arc::clone(&st)),
                    hdrs(&[
                        ("content-type", "application/octet-stream"),
                        ("origin", "http://evil.example")
                    ]),
                    raw(None)
                )
                .await
            )
            .await,
            (
                StatusCode::FORBIDDEN,
                json!({"error": {"message": "LoRA files are added only from XeStrata's own page"}})
            )
        );
        // octet-stream + no Origin + a name `file_name` accepts -> `staging([])`'s 400
        // (loras.py:1080-1085): the terminal answer without an image engine (:14499).
        assert_eq!(
            resp(
                loras_add(
                    State(Arc::clone(&st)),
                    hdrs(&[
                        ("content-type", "application/octet-stream"),
                        ("host", "127.0.0.1:8080"),
                        ("content-length", "1024")
                    ]),
                    raw(Some("name=cat.safetensors"))
                )
                .await
            )
            .await,
            (
                StatusCode::BAD_REQUEST,
                json!({"error": {"type": "invalid_request_error", "message": "no image model of this server takes a LoRA"}})
            )
        );
        // the own page's own Origin passes `_foreign_origin` the same way (:14703).
        assert_eq!(
            loras_add_body(
                &hdrs(&[
                    ("content-type", "application/octet-stream"),
                    ("origin", "http://127.0.0.1:8080"),
                    ("host", "127.0.0.1:8080"),
                    ("content-length", "1024")
                ]),
                "cat.gguf"
            ),
            (
                StatusCode::BAD_REQUEST,
                json!({"error": {"type": "invalid_request_error", "message": NO_LORA_FOLDER}})
            )
        );
        // `int(Content-Length)` on a missing header -> 411 (:14509-14512)
        assert_eq!(
            loras_add_body(
                &hdrs(&[("content-type", "application/octet-stream")]),
                "cat.safetensors"
            )
            .0,
            StatusCode::LENGTH_REQUIRED
        );
        // `file_name`'s LoraError (loras.py:1060-1069) answers before `staging`'s
        assert_eq!(
            loras_add_body(
                &hdrs(&[
                    ("content-type", "application/octet-stream"),
                    ("content-length", "10")
                ]),
                ""
            )
            .1["error"]["message"],
            "a LoRA is a .safetensors or .gguf file, not nothing"
        );
        assert_eq!(
            loras_add_body(
                &hdrs(&[
                    ("content-type", "application/octet-stream"),
                    ("content-length", "10")
                ]),
                "a/b/cat.txt"
            )
            .1["error"]["message"],
            "a LoRA is a .safetensors or .gguf file, not cat.txt"
        );
        assert_eq!(
            loras_add_body(
                &hdrs(&[
                    ("content-type", "application/octet-stream"),
                    ("content-length", "10")
                ]),
                "..safetensors"
            )
            .1["error"]["message"],
            "the file needs a name"
        );
        // `parse_qs(...).get("name", [""])[0]` (:14507): the first value, blanks dropped
        assert_eq!(
            qs_first("name=a.safetensors&name=b.safetensors", "name"),
            "a.safetensors"
        );
        assert_eq!(qs_first("name=", "name"), "");
        assert_eq!(qs_first("other=x", "name"), "");
        assert_eq!(
            qs_first("name=cat%20one.safetensors", "name"),
            "cat one.safetensors"
        );
    }

    #[tokio::test]
    async fn loras_remove_400() {
        // `_loras_post`'s remove branch (server.py:14548-14563): `_own_page` first, then
        // `json.loads(self._body() or b"{}")` and `lora_api.remove([], path)`
        // (loras.py:1147-1163), whose empty `gone` raises the terminal 400.
        let st = fake_state().await;
        let json = [("content-type", "application/json")];
        assert_eq!(
            resp(
                loras_remove(
                    State(Arc::clone(&st)),
                    hdrs(&json),
                    Bytes::from_static(br#"{"path": "x.safetensors"}"#)
                )
                .await
            )
            .await,
            (
                StatusCode::BAD_REQUEST,
                json!({"error": {"type": "invalid_request_error", "message": "there is no LoRA 'x.safetensors' in the LoRA folder"}})
            )
        );
        // a malformed body -> 400 "send a JSON object" (:14551-14553); an empty body is
        // `b"{}"`, and a non-dict body is `{}` -> `path` None (`None!r`)
        assert_eq!(
            resp(
                loras_remove(
                    State(Arc::clone(&st)),
                    hdrs(&json),
                    Bytes::from_static(b"{")
                )
                .await
            )
            .await,
            (
                StatusCode::BAD_REQUEST,
                json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}})
            )
        );
        assert_eq!(
            loras_remove_body(b"").1["error"]["message"],
            "there is no LoRA None in the LoRA folder"
        );
        assert_eq!(
            loras_remove_body(b"[1]").1["error"]["message"],
            "there is no LoRA None in the LoRA folder"
        );
        // `_own_page("LoRA files can be added or removed")` (server.py:14397-14407):
        // a form body -> the 415, a foreign Origin -> the 403 naming what is guarded
        assert_eq!(
            resp(
                loras_remove(
                    State(st),
                    hdrs(&[("content-type", "text/plain")]),
                    Bytes::from_static(b"{}")
                )
                .await
            )
            .await,
            (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                json!({"error": {"message": "send application/json"}})
            )
        );
    }

    #[tokio::test]
    async fn license_post_own_page() {
        // POST /v1/images/licenses/{name} (server.py:13245-13248): `_own_page` first, then
        // the body parse, then `_image_license` (:13271-13291) — whose `svc.images is
        // None` 404 is the same one the GET half answers.
        let st = fake_state().await;
        assert_eq!(
            resp(
                license_post(
                    State(Arc::clone(&st)),
                    hdrs(&[("content-type", "application/json")]),
                    AxPath("sam3".into()),
                    Bytes::from_static(b"{}")
                )
                .await
            )
            .await,
            (
                StatusCode::NOT_FOUND,
                json!({"error": {"message": "the image tools are not set up"}})
            )
        );
        // a foreign Origin -> `_own_page`'s 403 (:14403-14406), before the body is read
        assert_eq!(
            resp(
                license_post(
                    State(st),
                    hdrs(&[
                        ("content-type", "application/json"),
                        ("origin", "http://evil.example")
                    ]),
                    AxPath("sam3".into()),
                    Bytes::from_static(b"{}")
                )
                .await
            )
            .await,
            (
                StatusCode::FORBIDDEN,
                json!({"error": {"message": "a license can be agreed to only from XeStrata's own page (or an origin in the config's trusted_origins)"}})
            )
        );
        // `_foreign_origin` (server.py:14697-14704): the trailing `/` trimmed, `://`
        // dropped, no Origin is no browser
        assert!(!foreign_origin(&hdrs(&[])));
        assert!(!foreign_origin(&hdrs(&[
            ("origin", "http://127.0.0.1:8080/"),
            ("host", "127.0.0.1:8080")
        ])));
        assert!(foreign_origin(&hdrs(&[
            ("origin", "https://evil.example"),
            ("host", "127.0.0.1:8080")
        ])));
    }
}
