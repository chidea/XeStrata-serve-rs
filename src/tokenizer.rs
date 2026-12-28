// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! serve-rs/tokenizer.rs - the tokenizer, ported from `tools/strata_tokenizer.py`
//! (and the Unigram path from `tools/strata_unigram.py`), the reference
//! implementations of record. Parity is byte-exact against the golden vectors in
//! `tests/golden/{encode,decode}.jsonl`, captured from the real Python against
//! the rad pack.
//!
//! The GPT-2 byte layer, the `qwen35`/`gpt2`/`ernie5` pre-tokenizer families,
//! the `.rad`/`MIX1` container reader, the `tokenizer.json` classifier, the
//! special-token split (`parse_special` gates type-3 CONTROL literals; type-4
//! USER_DEFINED ones match always) and the Viterbi Unigram search follow the
//! Python line for line; the error texts are the Python ones so Phase 2's
//! textkit.rs maps them to the same 400/500 replies.
//!
//! Regex note: the pre-tokenizer patterns use negative lookahead (`\s+(?!\S)`)
//! and the `ernie5` chain uses `\A`/`\z`/`\G` and an atomic group `(?>...)`,
//! none of which the plain `regex` crate compiles. `fancy-regex` is a
//! backtracking engine with the same leftmost-first alternation as Python's
//! `regex` module, so the patterns are carried verbatim (plus the same
//! `_ONIG_SPELLING` rewrite of Oniguruma's `\p{Nd}{3}+` to `(?:\p{Nd}{3})+`).

use fancy_regex::Regex;
use serde_json::{json, Value};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::LazyLock;
use std::sync::Mutex;
use unicode_normalization::UnicodeNormalization;

/// A `plain` span: (start, end) character offsets into `text`.
pub type Span = (usize, usize);

const RAD_MAGIC: u32 = 0x3144_4152; // "RAD1" little-endian
const MIX_MAGIC: u32 = 0x3158_494D; // "MIX1" little-endian
const PIECE_CACHE_MAX: usize = 200_000;
const HEAP_MIN: usize = 64;

// ---------------------------------------------------------- byte <-> unicode (GPT-2 byte-level BPE)

/// The GPT-2 byte encoder: 256 bytes -> 256 printable characters, reversibly.
pub fn byte_to_unicode() -> &'static [char; 256] {
    static MAP: LazyLock<[char; 256]> = LazyLock::new(|| {
        let mut bs: Vec<u32> = (0x21..0x7F).chain(0xA1..0xAD).chain(0xAE..0x100).collect();
        let mut cs: Vec<u32> = bs.clone();
        let mut n = 0u32;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut out = ['\0'; 256];
        for (b, c) in bs.iter().zip(cs.iter()) {
            out[*b as usize] = char::from_u32(*c).unwrap();
        }
        out
    });
    &MAP
}

/// The inverse of `byte_to_unicode`: the raw byte a byte-space character names.
pub fn unicode_to_byte() -> &'static HashMap<char, u8> {
    static MAP: LazyLock<HashMap<char, u8>> = LazyLock::new(|| {
        byte_to_unicode()
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect()
    });
    &MAP
}

/// Python's `repr` of a str, for the `%r` in the error texts.
fn py_repr(s: &str) -> String {
    static PRINTABLE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"[^\p{Cc}\p{Cs}\p{Co}\p{Cn}\p{Zl}\p{Zp}\p{Zs}]").unwrap());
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
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c == ' ' || PRINTABLE.is_match(&c.to_string()).expect("printable class") => {
                out.push(c)
            }
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) <= 0xFFFF => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a decoded JSON value (for `%r` on `pre_tokenizer` dicts).
fn json_repr(v: Option<&Value>) -> String {
    let Some(v) = v else { return "None".into() };
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => py_repr(s),
        Value::Array(items) => {
            format!(
                "[{}]",
                items
                    .iter()
                    .map(|v| json_repr(Some(v)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_repr(k), json_repr(Some(v))))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Escapes a literal for the regex alternation (Python's `regex.escape`).
fn re_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if "\\.*+?()|[]{}^$".contains(ch) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn findall(re: &Regex, text: &str) -> Vec<String> {
    re.find_iter(text)
        .map(|m| m.expect("pre-tokenizer match").as_str().to_owned())
        .collect()
}

// ---------------------------------------------------------- the .rad / MIX1 container

/// True if `path` is a readable .rad v2 or MIX1 v1 container file.
pub fn is_rad_file(path: impl AsRef<Path>) -> bool {
    let p = path.as_ref();
    if !p.is_file() {
        return false;
    }
    let mut head = [0u8; 8];
    match File::open(p).and_then(|mut f| f.read_exact(&mut head).map(|_| head)) {
        Ok(head) => {
            let magic = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
            let ver = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
            (magic == RAD_MAGIC && ver == 2) || (magic == MIX_MAGIC && ver == 1)
        }
        Err(_) => false,
    }
}

struct RadVocab {
    tokens: Vec<String>,
    merges: Vec<String>,
    types: Option<Vec<i32>>,
    pre: String,
    special: HashMap<String, i32>,
    chat_tmpl: String,
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn i32_at(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn u64_at(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

/// `<IIQ5Q16Q8Q` (248 B): magic, ver, hdr[2], hdr[3..8] @16..55,
/// hdr[8..24] @56..183, hdr[24..32] @184..247.
fn read_rad_vocab(path: &Path, want_merges: bool) -> Result<RadVocab, String> {
    let disp = path.display().to_string();
    let mut f = File::open(path).map_err(|e| format!("{disp}: {e}"))?;
    let mut hdr = vec![0u8; 248];
    if f.read_exact(&mut hdr).is_err() {
        return Err(format!("{disp}: truncated .rad/.mix header"));
    }
    let magic = u32_at(&hdr, 0);
    let ver = u32_at(&hdr, 4);
    if !((magic == RAD_MAGIC && ver == 2) || (magic == MIX_MAGIC && ver == 1)) {
        return Err(format!("{disp}: not a .rad v2 or MIX1 v1 container"));
    }
    let hdr_at = |k: usize| u64_at(&hdr, 56 + (k - 8) * 8); // hdr[8..24]
    let str_off = hdr_at(8);
    let str_bytes = hdr_at(9) as usize;
    let vocab_off = hdr_at(18);
    let vocab_bytes = hdr_at(19);
    if vocab_off == 0 || vocab_bytes < 128 {
        return Err(format!("{disp}: .rad container has no embedded vocabulary"));
    }
    f.seek(SeekFrom::Start(str_off))
        .map_err(|e| format!("{disp}: {e}"))?;
    let mut sblob = vec![0u8; str_bytes];
    f.read_exact(&mut sblob)
        .map_err(|e| format!("{disp}: {e}"))?;
    let get_s = |off: u64| -> String {
        if off == 0 || (off as usize) >= sblob.len() {
            return String::new();
        }
        let off = off as usize;
        let end = sblob[off..]
            .iter()
            .position(|b| *b == 0)
            .map_or(sblob.len(), |p| off + p);
        String::from_utf8_lossy(&sblob[off..end]).into_owned()
    };

    f.seek(SeekFrom::Start(vocab_off))
        .map_err(|e| format!("{disp}: {e}"))?;
    let mut vh = vec![0u8; 128];
    f.read_exact(&mut vh).map_err(|e| format!("{disp}: {e}"))?;
    let kind = u32_at(&vh, 0);
    let n_tok = u32_at(&vh, 4) as usize;
    let n_mrg = u32_at(&vh, 8) as usize;
    let n_stp = u32_at(&vh, 12) as usize;
    let tok_text_off = u64_at(&vh, 16);
    let tok_type_off = u64_at(&vh, 32);
    let merge_off = u64_at(&vh, 40);
    let step_off = u64_at(&vh, 48);
    let bos = i32_at(&vh, 56);
    let eos = i32_at(&vh, 60);
    let eot = i32_at(&vh, 64);
    let pad_id = i32_at(&vh, 68);
    let unk = i32_at(&vh, 72);
    let sep = i32_at(&vh, 76);
    let chat_tmpl = get_s(u64_at(&vh, 88)); // vh[17]
    let flags = u64_at(&vh, 96); // vh[18]
    if !want_merges {
        return Ok(RadVocab {
            tokens: Vec::new(),
            merges: Vec::new(),
            types: None,
            pre: "qwen35".into(),
            special: HashMap::new(),
            chat_tmpl,
        });
    }
    if kind != 1 {
        return Err(format!(
            "{disp}: unsupported .rad tokenizer kind {kind} (expected BPE=1)"
        ));
    }
    f.seek(SeekFrom::Start(tok_text_off))
        .map_err(|e| format!("{disp}: {e}"))?;
    let mut toffs = vec![0u8; n_tok * 8];
    f.read_exact(&mut toffs)
        .map_err(|e| format!("{disp}: {e}"))?;
    let tokens: Vec<String> = (0..n_tok).map(|i| get_s(u64_at(&toffs, i * 8))).collect();
    let types = if tok_type_off != 0 {
        f.seek(SeekFrom::Start(tok_type_off))
            .map_err(|e| format!("{disp}: {e}"))?;
        let mut raw = vec![0u8; n_tok];
        f.read_exact(&mut raw).map_err(|e| format!("{disp}: {e}"))?;
        Some(raw.iter().map(|b| *b as i8 as i32).collect::<Vec<i32>>())
    } else {
        None
    };
    let mut merges: Vec<String> = Vec::new();
    if n_mrg > 0 && merge_off != 0 {
        f.seek(SeekFrom::Start(merge_off))
            .map_err(|e| format!("{disp}: {e}"))?;
        let mut mb = vec![0u8; n_mrg * 8];
        f.read_exact(&mut mb).map_err(|e| format!("{disp}: {e}"))?;
        merges = (0..n_mrg)
            .map(|i| {
                let a = u32_at(&mb, i * 8) as usize;
                let b = u32_at(&mb, i * 8 + 4) as usize;
                format!("{} {}", tokens[a], tokens[b])
            })
            .collect();
    }
    let mut pre = "qwen35".to_string();
    let mut regex_str = String::new();
    if n_stp > 0 && step_off != 0 {
        f.seek(SeekFrom::Start(step_off))
            .map_err(|e| format!("{disp}: {e}"))?;
        for _ in 0..n_stp {
            let mut st = [0u8; 32]; // "<IIQQq"
            f.read_exact(&mut st).map_err(|e| format!("{disp}: {e}"))?;
            let sk = u32_at(&st, 0);
            let a0 = u64_at(&st, 8);
            if sk == 33 {
                // kRadPreSplit
                regex_str = get_s(a0);
            }
        }
    }
    if !regex_str.is_empty() {
        let ignore_merges = (flags & 1) != 0;
        pre = hf_pre(&regex_str, ignore_merges)?;
    }
    let mut special = HashMap::new();
    for (name, val) in [
        ("bos", bos),
        ("eos", eos),
        ("eot", eot),
        ("pad", pad_id),
        ("unk", unk),
        ("sep", sep),
    ] {
        if 0 <= val && (val as usize) < n_tok {
            special.insert(format!("tokenizer.ggml.{name}_token_id"), val);
        }
    }
    Ok(RadVocab {
        tokens,
        merges,
        types,
        pre,
        special,
        chat_tmpl,
    })
}

/// The container's embedded chat template (merges/vocab are not read).
pub fn rad_chat_template(path: impl AsRef<Path>) -> Result<String, String> {
    Ok(read_rad_vocab(path.as_ref(), false)?.chat_tmpl)
}

// ---------------------------------------------------------- pre-tokenizer families

static QWEN35_PATTERN: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|\
    [^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\
    \\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static QWEN2_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| \
    ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static CHATGLM4_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| \
    ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static GPT2_PATTERN: &str = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| \
    ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";
static INKLING2_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*\
    [\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\
    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*\
    (?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\
    \\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static TEKKEN_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*\
    [\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+\
    [\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\
    \\s+(?!\\S)|\\s+";

/// ernie5's Oniguruma spelling -> a plain-regex equivalent (`{3}+` is a
/// possessive digit run; a non-possessive group repeats the same run).
static ONIG_SPELLING: &[(&str, &str)] = &[(r"\p{Nd}{3}+", r"(?:\p{Nd}{3})+")];

static DIGIT_RUNS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\p{N}+|\P{N}+").unwrap());

#[derive(Clone)]
struct PreSequence {
    steps: Vec<(String, Option<Regex>)>,
}

impl PreSequence {
    fn findall(&self, text: &str) -> Vec<String> {
        let mut pieces: Vec<String> = if text.is_empty() {
            Vec::new()
        } else {
            vec![text.into()]
        };
        for (kind, pat) in &self.steps {
            let mut next: Vec<String> = Vec::new();
            for p in &pieces {
                if kind == "digits" {
                    next.extend(findall(&DIGIT_RUNS, p));
                } else {
                    let pat = pat.as_ref().expect("split step has a regex");
                    let mut pos = 0usize;
                    for m in pat.find_iter(p) {
                        let m = m.expect("split-step match");
                        if m.end() == m.start() {
                            continue;
                        }
                        if m.start() > pos {
                            next.push(p[pos..m.start()].to_owned());
                        }
                        next.push(m.as_str().to_owned());
                        pos = m.end();
                    }
                    if pos < p.len() {
                        next.push(p[pos..].to_owned());
                    }
                }
            }
            pieces = next;
        }
        pieces
    }
}

#[derive(Clone)]
enum PreRe {
    Re(Regex),
    Seq(PreSequence),
}

impl PreRe {
    fn findall(&self, text: &str) -> Vec<String> {
        match self {
            PreRe::Re(re) => findall(re, text),
            PreRe::Seq(seq) => seq.findall(text),
        }
    }
}

static ERNIE5_SEQUENCE: &[(&str, &str)] = &[
    ("digits", ""),
    (
        "split",
        r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}",
    ),
    ("split", r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)"),
    ("split", r"\A\p{Nd}{3}|\G\p{Nd}{3}"),
    (
        "split",
        "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    ),
    (
        "split",
        "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|\
         [^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\
         \\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    ),
];

/// The exact `pre_tokenizer` JSON a `Sequence`-of-Digits/Split/ByteLevel
/// ernie5 tokenizer.json carries (compared by value equality).
fn ernie5_hf_pre_tokenizer() -> Value {
    json!({
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Digits", "individual_digits": false},
            {"type": "Split", "pattern": {"Regex": ERNIE5_SEQUENCE[1].1}, "behavior": "Isolated", "invert": false},
            {"type": "Split", "pattern": {"Regex": ERNIE5_SEQUENCE[2].1}, "behavior": "Isolated", "invert": false},
            {"type": "Split", "pattern": {"Regex": ERNIE5_SEQUENCE[3].1}, "behavior": "Isolated", "invert": false},
            {"type": "Split", "pattern": {"Regex": ERNIE5_SEQUENCE[4].1}, "behavior": "Isolated", "invert": false},
            {"type": "Split", "pattern": {"Regex": ERNIE5_SEQUENCE[5].1}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]
    })
}

enum PrePattern {
    Str(&'static str),
    Seq(&'static [(&'static str, &'static str)]),
}

struct PreType {
    name: &'static str,
    pattern: PrePattern,
    ignore_merges: bool,
}

static PRE_TYPES: &[PreType] = &[
    PreType {
        name: "qwen35",
        pattern: PrePattern::Str(QWEN35_PATTERN),
        ignore_merges: false,
    },
    PreType {
        name: "qwen4",
        pattern: PrePattern::Str(QWEN35_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "qwen2",
        pattern: PrePattern::Str(QWEN2_PATTERN),
        ignore_merges: false,
    },
    PreType {
        name: "glm4",
        pattern: PrePattern::Str(CHATGLM4_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "glm5",
        pattern: PrePattern::Str(CHATGLM4_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "hunyuanimage3",
        pattern: PrePattern::Str(QWEN2_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "gpt2",
        pattern: PrePattern::Str(GPT2_PATTERN),
        ignore_merges: false,
    },
    PreType {
        name: "inkling2",
        pattern: PrePattern::Str(INKLING2_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "gigachat4",
        pattern: PrePattern::Str(INKLING2_PATTERN),
        ignore_merges: false,
    },
    PreType {
        name: "ernie5",
        pattern: PrePattern::Seq(ERNIE5_SEQUENCE),
        ignore_merges: false,
    },
    PreType {
        name: "tekken",
        pattern: PrePattern::Str(TEKKEN_PATTERN),
        ignore_merges: true,
    },
    PreType {
        name: "pixtral",
        pattern: PrePattern::Str(TEKKEN_PATTERN),
        ignore_merges: true,
    },
];

static PRE_PROBES: &[&str] = &[
    "A red fox in the snow",
    "日本語 abc123",
    "hello, world!",
    "x  y\n\nz",
    "don't stop",
    "2026-10-24 12:34:56",
    "(a+b)*c",
    "éclair naïve",
    "1 23 456 7890",
    "  leading",
    "trailing  ",
    "\u{1f642} emoji",
    "tab\there",
    "\r\n crlf",
    "User: hi\n\nAssistant: ok",
    "e.g. i.e. etc.",
    "MiXeD_CaSe and-dash",
    "かな漢字カナカンジ",
    "\u{1eb0}\u{1eb1} with macrons",
    "\u{0660}\u{0661} arabic-indic digits",
];

/// The `Split`/`Regex` string inside a HF `pre_tokenizer` (Sequence-unwrapped).
fn hf_regex(pt: &Value) -> Result<String, String> {
    let mut cur = pt;
    if cur.get("type").and_then(Value::as_str) == Some("Sequence") {
        cur = cur
            .get("pretokenizers")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .unwrap_or(&Value::Null);
    }
    if cur.get("type").and_then(Value::as_str) != Some("Split") {
        return Err(format!(
            "tokenizer.json has no Split pre-tokenizer (got {})",
            json_repr(Some(pt))
        ));
    }
    let pat = cur.get("pattern");
    let regex_str = pat.and_then(|p| {
        p.get("Regex")
            .and_then(Value::as_str)
            .or_else(|| p.as_str())
    });
    match regex_str {
        Some(re) => Ok(re.to_owned()),
        None => Err(format!(
            "tokenizer.json's Split pre-tokenizer has no Regex: {}",
            json_repr(pat)
        )),
    }
}

/// Classify an embedded `Split` regex against the known families by running
/// every probe through both and comparing the pieces.
fn hf_pre(regex_str: &str, ignore_merges: bool) -> Result<String, String> {
    let theirs = Regex::new(regex_str)
        .map_err(|e| format!("tokenizer.json's pre-tokenizer regex does not compile: {e}"))?;
    let mut hits: Vec<&str> = Vec::new();
    for pt in PRE_TYPES {
        if pt.ignore_merges != ignore_merges {
            continue;
        }
        let PrePattern::Str(pattern) = &pt.pattern else {
            continue;
        };
        let ours = Regex::new(pattern).expect("static pre pattern");
        if PRE_PROBES
            .iter()
            .all(|s| findall(&ours, s) == findall(&theirs, s))
        {
            hits.push(pt.name);
        }
    }
    if hits.is_empty() {
        let head: String = regex_str.chars().take(80).collect();
        return Err(format!(
            "tokenizer.json's pre-tokenizer is not a shape XeStrata knows ({head})"
        ));
    }
    hits.sort();
    Ok(hits[0].to_owned())
}

/// Build the compiled pre-tokenizer for a `pre` family name.
fn build_pre(name: &str) -> Result<PreRe, String> {
    for pt in PRE_TYPES {
        if pt.name == name {
            return Ok(match &pt.pattern {
                PrePattern::Str(p) => PreRe::Re(Regex::new(p).expect("static pre pattern")),
                PrePattern::Seq(steps) => PreRe::Seq(PreSequence {
                    steps: steps
                        .iter()
                        .map(|(kind, pat)| {
                            let re = if *kind == "digits" {
                                None
                            } else {
                                let pat = ONIG_SPELLING
                                    .iter()
                                    .fold(pat.to_string(), |acc, (from, to)| acc.replace(from, to));
                                Some(Regex::new(&pat).expect("static split pattern"))
                            };
                            (kind.to_string(), re)
                        })
                        .collect(),
                }),
            });
        }
    }
    Err(format!(
        "pre-tokenizer {} is not supported ({})",
        py_repr(name),
        PRE_TYPES
            .iter()
            .map(|p| p.name)
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

// ---------------------------------------------------------- the byte-level BPE tokenizer

#[derive(Clone)]
/// The GPT-2 byte-level BPE tokenizer (`Tokenizer` in the Python).
pub struct BpeTokenizer {
    pub tokens: Vec<String>,
    ids: HashMap<String, i32>,
    ranks: HashMap<(String, String), i32>,
    pub token_types: Option<Vec<i32>>,
    pre: PreRe,
    ignore_merges: bool,
    normalizer: Option<String>,
    pub special_tokens: HashMap<String, i32>,
    pub control_tokens: Vec<String>,
    special_ids: HashMap<String, i32>,
    always_re: Option<Regex>,
    special_re: Option<Regex>,
    vis_base: Option<i32>,
    vis_count: i32,
    max_special_len: usize,
    piece_ids: std::sync::Arc<std::sync::Mutex<HashMap<String, Vec<i32>>>>,
    bytes_cache: std::sync::Arc<std::sync::Mutex<HashMap<i32, Vec<u8>>>>,
}

/// `_alt`: escape the literals, longest-first (stable, so equal lengths keep
/// insertion order), then append the raw extras.
fn alt(literals: &[String], extra: &[&str]) -> Option<Regex> {
    if literals.is_empty() && extra.is_empty() {
        return None;
    }
    let mut sorted: Vec<&String> = literals.iter().collect();
    sorted.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));
    let mut parts: Vec<String> = sorted.into_iter().map(|s| re_escape(s)).collect();
    parts.extend(extra.iter().map(|s| s.to_string()));
    Some(Regex::new(&parts.join("|")).expect("special-token alternation"))
}

impl BpeTokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        pre: &str,
        special_ids: Option<HashMap<String, i32>>,
        normalizer: Option<String>,
    ) -> Result<BpeTokenizer, String> {
        let mut ids: HashMap<String, i32> = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.insert(t.clone(), i as i32);
        }
        if ids.len() != tokens.len() {
            return Err(format!(
                "vocabulary has duplicate tokens: {} entries, {} unique",
                tokens.len(),
                ids.len()
            ));
        }
        let mut ranks: HashMap<(String, String), i32> = HashMap::with_capacity(merges.len());
        for (mi, m) in merges.iter().enumerate() {
            let parts: Vec<&str> = m.split(' ').collect();
            if parts.len() != 2 {
                return Err(format!("merge {} is not a pair: {}", mi, py_repr(m)));
            }
            if !ids.contains_key(parts[0]) || !ids.contains_key(parts[1]) {
                return Err(format!(
                    "merge {} names a token outside the vocabulary: {}",
                    mi,
                    py_repr(m)
                ));
            }
            ranks.insert((parts[0].to_owned(), parts[1].to_owned()), mi as i32);
        }
        let ignore_merges = PRE_TYPES
            .iter()
            .find(|p| p.name == pre)
            .map_or(false, |p| p.ignore_merges);
        let pre = build_pre(pre)?;

        // The <|vis_N|> run: a contiguous block of identical-type vision tokens.
        let mut vis_base: Option<i32> = None;
        let mut vis_count = 0i32;
        if let (Some(ty), Some(vis0)) = (&token_types, ids.get("<|vis_0|>")) {
            if !ty.is_empty() && (ty[*vis0 as usize] == 3 || ty[*vis0 as usize] == 4) {
                let ty0 = ty[*vis0 as usize];
                let mut c = 0i32;
                while (*vis0 + c) < tokens.len() as i32
                    && tokens[(*vis0 + c) as usize] == format!("<|vis_{c}|>")
                    && ty[(*vis0 + c) as usize] == ty0
                {
                    c += 1;
                }
                if c > 0 {
                    vis_base = Some(*vis0);
                    vis_count = c;
                }
            }
        }
        let vis_always = vis_base.map_or(false, |b| token_types.as_ref().unwrap()[b as usize] == 4);

        let vis_lo = vis_base.unwrap_or(-1) as usize;
        let vis_hi = vis_lo + vis_count as usize;
        let mut special_tokens: HashMap<String, i32> = HashMap::new();
        let mut always: Vec<String> = Vec::new();
        let mut control_tokens: Vec<String> = Vec::new();
        if let Some(ty) = &token_types {
            for (i, t) in tokens.iter().enumerate() {
                let k = ty[i];
                if (k == 3 || k == 4) && !(vis_lo <= i && i < vis_hi) {
                    special_tokens.insert(t.clone(), i as i32);
                    if k == 4 {
                        always.push(t.clone());
                    } else if k == 3 {
                        control_tokens.push(t.clone());
                    }
                }
            }
        }
        let vis_extra: Vec<&str> = if vis_count > 0 {
            vec![r"<\|vis_\d+\|>"]
        } else {
            Vec::new()
        };
        let always_re = alt(&always, if vis_always { &vis_extra } else { &[] });
        let special_re = alt(
            &special_tokens.keys().cloned().collect::<Vec<String>>(),
            &vis_extra,
        );
        let mut max_special_len = special_tokens
            .keys()
            .map(|t| t.chars().count())
            .max()
            .unwrap_or(1);
        if vis_count > 0 {
            max_special_len =
                max_special_len.max(format!("<|vis_{}|>", vis_count - 1).chars().count());
        }
        Ok(BpeTokenizer {
            tokens,
            ids,
            ranks,
            token_types,
            pre,
            ignore_merges,
            normalizer,
            special_tokens,
            control_tokens,
            special_ids: special_ids.unwrap_or_default(),
            always_re,
            special_re,
            vis_base,
            vis_count,
            max_special_len,
            piece_ids: std::sync::Arc::new(Mutex::new(HashMap::new())),
            bytes_cache: std::sync::Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// The ggml special-token id metadata (`tokenizer.ggml.*_token_id`).
    pub fn special_ids(&self) -> &HashMap<String, i32> {
        &self.special_ids
    }

    /// The longest special literal, for the parser's leak-window sizing.
    pub fn max_special_len(&self) -> usize {
        self.max_special_len
    }

    /// The compiled always-on alternation (type-4 literals + the vis run).
    pub fn always_re(&self) -> Option<&Regex> {
        self.always_re.as_ref()
    }

    /// The compiled `parse_special` alternation (type-3 + type-4 + vis run).
    pub fn special_re(&self) -> Option<&Regex> {
        self.special_re.as_ref()
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > HEAP_MIN {
            return self.bpe_heap(&chars);
        }
        let mut symbols: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(i32, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(r) = self
                    .ranks
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    .copied()
                {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", symbols[i], symbols[i + 1]);
            symbols[i] = merged;
            symbols.remove(i + 1);
        }
        symbols
    }

    fn bpe_heap(&self, chars: &[char]) -> Vec<String> {
        let n = chars.len();
        if n == 0 {
            return Vec::new();
        }
        let mut parts: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let mut gone = vec![false; n];
        let mut prv: Vec<i64> = (0..n).map(|i| i as i64 - 1).collect();
        let mut nxt: Vec<i64> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as i64 } else { -1 })
            .collect();
        let mut heap: BinaryHeap<Reverse<(i32, usize, String, String)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            if let Some(r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                heap.push(Reverse((*r, i, parts[i].clone(), parts[i + 1].clone())));
            }
        }
        while let Some(Reverse((_, i, left, right))) = heap.pop() {
            if gone[i] || parts[i] != left {
                continue;
            }
            let j = nxt[i];
            if j < 0 || gone[j as usize] || parts[j as usize] != right {
                continue;
            }
            parts[i] = left + &right;
            gone[j as usize] = true;
            let k = nxt[j as usize];
            nxt[i] = k;
            if k >= 0 {
                prv[k as usize] = i as i64;
                if !gone[k as usize] {
                    if let Some(r2) = self
                        .ranks
                        .get(&(parts[i].clone(), parts[k as usize].clone()))
                    {
                        heap.push(Reverse((
                            *r2,
                            i,
                            parts[i].clone(),
                            parts[k as usize].clone(),
                        )));
                    }
                }
            }
            let p = prv[i];
            if p >= 0 && !gone[p as usize] {
                if let Some(r2) = self
                    .ranks
                    .get(&(parts[p as usize].clone(), parts[i].clone()))
                {
                    heap.push(Reverse((
                        *r2,
                        p as usize,
                        parts[p as usize].clone(),
                        parts[i].clone(),
                    )));
                }
            }
        }
        (0..n)
            .filter(|i| !gone[*i])
            .map(|i| parts[i].clone())
            .collect()
    }

    fn encode_plain(&self, text: &str) -> Result<Vec<i32>, String> {
        let owned;
        let text = if self.normalizer.as_deref() == Some("NFC") {
            owned = text.nfc().collect::<String>();
            owned.as_str()
        } else {
            text
        };
        let mut out: Vec<i32> = Vec::new();
        for piece in self.pre.findall(text) {
            if let Some(got) = self.piece_ids.lock().unwrap().get(&piece) {
                out.extend(got.iter().copied());
                continue;
            }
            let mapped: String = piece
                .bytes()
                .map(|b| byte_to_unicode()[b as usize])
                .collect();
            let got: Vec<i32> = if self.ignore_merges {
                match self.ids.get(&mapped) {
                    Some(id) => vec![*id],
                    None => self
                        .bpe(&mapped)
                        .iter()
                        .map(|tok| {
                            self.ids.get(tok).copied().ok_or_else(|| {
                                format!(
                                    "BPE produced a token outside the vocabulary: {}",
                                    py_repr(tok)
                                )
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                }
            } else {
                self.bpe(&mapped)
                    .iter()
                    .map(|tok| {
                        self.ids.get(tok).copied().ok_or_else(|| {
                            format!(
                                "BPE produced a token outside the vocabulary: {}",
                                py_repr(tok)
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            };
            if self.piece_ids.lock().unwrap().len() < PIECE_CACHE_MAX {
                self.piece_ids
                    .lock()
                    .unwrap()
                    .insert(piece.clone(), got.clone());
            }
            out.extend(got);
        }
        Ok(out)
    }

    fn encode_matching(
        &self,
        text: &str,
        pat: Option<&Regex>,
        plain: &[Span],
        mut marks: Option<&mut Vec<(usize, usize)>>,
    ) -> Result<Vec<i32>, String> {
        let pat = match pat {
            None => return self.encode_plain(text),
            Some(p) => p,
        };
        let mut out: Vec<i32> = Vec::new();
        let mut pos = 0usize;
        let mut sorted: Vec<Span> = plain.to_vec();
        sorted.sort();
        let mut spans = sorted.iter();
        let mut upcoming: Option<&Span> = spans.next();
        let mut plain_end = 0usize;
        for m in pat.find_iter(text) {
            let m = m.expect("special-token match");
            let start = m.start();
            while upcoming.map_or(false, |s| s.0 <= start) {
                plain_end = plain_end.max(upcoming.unwrap().1);
                upcoming = spans.next();
            }
            if start < plain_end {
                continue;
            }
            if !plain.is_empty() && plain.iter().any(|&(a, b)| a <= start && start < b) {
                continue;
            }
            if start > pos {
                out.extend(self.encode_plain(&text[pos..start])?);
            }
            let tok_text = m.as_str();
            let mut tid = self.special_tokens.get(tok_text).copied();
            if tid.is_none()
                && self.vis_base.is_some()
                && tok_text.starts_with("<|vis_")
                && tok_text.ends_with("|>")
            {
                let idx_s = &tok_text[6..tok_text.len() - 2];
                if idx_s == "0" || (!idx_s.is_empty() && !idx_s.starts_with('0')) {
                    if let Ok(idx) = idx_s.parse::<i64>() {
                        if 0 <= idx && idx < self.vis_count as i64 {
                            tid = Some(self.vis_base.unwrap() + idx as i32);
                        }
                    }
                }
            }
            if let Some(id) = tid {
                out.push(id);
            } else {
                out.extend(self.encode_plain(tok_text)?);
            }
            pos = m.end();
            if let Some(marks) = marks.as_mut() {
                marks.push((pos, out.len()));
            }
        }
        if pos < text.len() {
            out.extend(self.encode_plain(&text[pos..])?);
        }
        Ok(out)
    }

    /// `encode(text, parse_special, plain)`: special-token split + BPE.
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[Span],
    ) -> Result<Vec<i32>, String> {
        let pat = if parse_special {
            self.special_re.as_ref()
        } else {
            self.always_re.as_ref()
        };
        self.encode_matching(text, pat, plain, None)
    }

    /// `encode_marked`: the ids plus `(token_end_char, id_count)` marks after
    /// every special literal.
    pub fn encode_marked(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[Span],
    ) -> Result<(Vec<i32>, Vec<(usize, usize)>), String> {
        let pat = if parse_special {
            self.special_re.as_ref()
        } else {
            self.always_re.as_ref()
        };
        let mut marks: Vec<(usize, usize)> = Vec::new();
        let ids = self.encode_matching(text, pat, plain, Some(&mut marks))?;
        Ok((ids, marks))
    }

    /// `segments_prompt`: join the (text, trusted) segments and refuse when a
    /// special literal straddles a `plain` segment boundary.
    pub fn segments_prompt(
        &self,
        segments: &[(&str, bool)],
    ) -> Result<(String, Vec<Span>), String> {
        let mut joined = String::new();
        let mut plain: Vec<Span> = Vec::new();
        let mut bounds: Vec<usize> = Vec::new();
        let mut pos = 0usize;
        for (text, trusted) in segments {
            if text.is_empty() {
                continue;
            }
            if !trusted {
                plain.push((pos, pos + text.chars().count()));
            }
            joined.push_str(text);
            pos += text.chars().count();
            bounds.push(pos);
        }
        let cuts = &bounds[..bounds.len() - 1];
        if let Some(re) = &self.special_re {
            for m in re.find_iter(&joined) {
                let m = m.expect("special-token match");
                let k = cuts.partition_point(|&c| c <= m.start());
                if k < cuts.len() && cuts[k] < m.end() {
                    return Err(format!(
                        "the literal {} at {} crosses a segment boundary",
                        py_repr(m.as_str()),
                        m.start()
                    ));
                }
            }
        }
        Ok((joined, plain))
    }

    /// The raw bytes a vocabulary entry names (the byte alphabet, or the
    /// `<0xNN>` escape).
    pub fn token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        if let Some(b) = self.bytes_cache.lock().unwrap().get(&id) {
            return Ok(b.clone());
        }
        if id < 0 || id as usize >= self.tokens.len() {
            return Err(format!(
                "token id {} is outside the vocabulary ({})",
                id,
                self.tokens.len()
            ));
        }
        let mut raw: Vec<u8> = Vec::new();
        for ch in self.tokens[id as usize].chars() {
            match unicode_to_byte().get(&ch) {
                Some(b) => raw.push(*b),
                None => {
                    return Err(format!(
                        "token {} contains a character outside the byte alphabet: {}",
                        id,
                        py_repr(&ch.to_string())
                    ));
                }
            }
        }
        self.bytes_cache.lock().unwrap().insert(id, raw.clone());
        Ok(raw)
    }

    /// `decode(ids, errors="replace")`.
    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let mut raw: Vec<u8> = Vec::new();
        for id in ids {
            raw.extend(self.token_bytes(*id)?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }
}

// ---------------------------------------------------------- loaders

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Optional sidecar (`config.json` / `tokenizer_config.json`): missing or
/// malformed files are skipped, like the Python's OSError/ValueError guard.
fn read_json_optional(path: &Path) -> Option<Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .filter(|v| v.is_object())
}

fn json_i32(v: Option<&Value>) -> Option<i32> {
    v.and_then(Value::as_i64).map(|i| i as i32)
}

/// `from_hf`: a HF `tokenizer.json` (BPE model; ByteLevel/qwen35/ernie5
/// pre-tokenizers; `added_tokens` carry the specials).
pub fn bpe_from_hf(path: impl AsRef<Path>) -> Result<BpeTokenizer, String> {
    let p = path.as_ref();
    let cand = if p.is_dir() {
        p.join("tokenizer.json")
    } else {
        p.to_path_buf()
    };
    let disp = cand.display().to_string();
    let j = read_json(&cand)?;
    let empty = Value::Object(Default::default());
    let model = match j.get("model") {
        Some(Value::Null) | None => &empty,
        Some(m) => m,
    };
    let vocab = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{disp}: no model.vocab (a BPE tokenizer.json is expected)"))?;
    let mut n = 0usize;
    for v in vocab.values() {
        n = n.max(json_i32(Some(v)).unwrap_or(-1).max(0) as usize + 1);
    }
    let added = j
        .get("added_tokens")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for a in &added {
        n = n.max(json_i32(a.get("id")).unwrap_or(-1).max(0) as usize + 1);
    }
    let mut tokens = vec![String::new(); n];
    let mut types = vec![1i32; n];
    let mut special_ids: HashMap<String, i32> = HashMap::new();
    for (t, v) in vocab {
        let i = json_i32(Some(v)).unwrap_or(0) as usize;
        tokens[i] = t.clone();
    }
    for a in &added {
        let i = json_i32(a.get("id")).unwrap_or(0) as usize;
        let content = a
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        tokens[i] = content.clone();
        special_ids.insert(content, i as i32);
        types[i] = if a.get("special").and_then(Value::as_bool).unwrap_or(false) {
            3
        } else {
            1
        };
    }
    let merges: Vec<String> = model
        .get("merges")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|m| match m {
                    Value::String(s) => s.clone(),
                    Value::Array(parts) => parts
                        .iter()
                        .map(|x| x.as_str().unwrap_or(""))
                        .collect::<Vec<_>>()
                        .join(" "),
                    other => other.as_str().unwrap_or("").to_owned(),
                })
                .collect()
        })
        .unwrap_or_default();

    let pt = j.get("pre_tokenizer").cloned().unwrap_or(Value::Null);
    let pre: String;
    if pt == ernie5_hf_pre_tokenizer() {
        pre = "ernie5".into();
        let added_ids: std::collections::HashSet<usize> = added
            .iter()
            .map(|a| json_i32(a.get("id")).unwrap_or(-1).max(0) as usize)
            .collect();
        types = (0..n)
            .map(|i| if added_ids.contains(&i) { 3 } else { 1 })
            .collect();
    } else if pt.get("type").and_then(Value::as_str) == Some("ByteLevel") {
        let add_prefix_space = pt
            .get("add_prefix_space")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let use_regex_false = pt.get("use_regex").and_then(Value::as_bool) == Some(false);
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if add_prefix_space || use_regex_false || ignore_merges {
            return Err(format!(
                "{disp}: a ByteLevel pre-tokenizer with a prefix space or without its regex"
            ));
        }
        pre = "gpt2".into();
    } else {
        let regex_str = hf_regex(&pt)?;
        pre = hf_pre(
            &regex_str,
            model
                .get("ignore_merges")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        )?;
    }

    let dropout = model.get("dropout");
    let dropout_ok = match dropout {
        None | Some(Value::Null) => true,
        Some(Value::Number(nv)) => nv.as_i64() == Some(0) || nv.as_f64() == Some(0.0),
        _ => false,
    };
    if !dropout_ok {
        return Err(format!(
            "{disp}: a BPE dropout of {} is not supported",
            json_repr(dropout)
        ));
    }
    if model
        .get("continuing_subword_prefix")
        .and_then(Value::as_str)
        .map_or(false, |s| !s.is_empty())
        || model
            .get("end_of_word_suffix")
            .and_then(Value::as_str)
            .map_or(false, |s| !s.is_empty())
    {
        return Err(format!(
            "{disp}: word-suffix / subword-prefix BPE is not this shape"
        ));
    }
    let mut normalizer: Option<String> = None;
    match j.get("normalizer") {
        None | Some(Value::Null) => {}
        Some(Value::Object(o)) => {
            let ty = o.get("type").and_then(Value::as_str).unwrap_or("");
            if ty != "NFC" {
                return Err(format!("{disp}: a normalizer ({ty}) is not applied here"));
            }
            normalizer = Some("NFC".into());
        }
        _ => {}
    }

    // Sidecar eos/bos ids fill the ggml special_ids metadata (setdefault).
    for sidecar in ["config.json", "tokenizer_config.json"] {
        let Some(cfg) = read_json_optional(&p.join(sidecar)) else {
            continue;
        };
        for (key, token_key) in [("eos_token_id", "eos_token"), ("bos_token_id", "bos_token")] {
            let ggml = format!("tokenizer.ggml.{key}");
            if special_ids.contains_key(&ggml) {
                continue;
            }
            let v = cfg.get(key);
            if let Some(i) = v.and_then(Value::as_i64) {
                if v.and_then(Value::as_bool).is_none() && (0..n as i64).contains(&i) {
                    special_ids.insert(ggml, i as i32);
                    continue;
                }
            }
            if special_ids.contains_key(&ggml) {
                continue;
            }
            if let Some(tok) = cfg.get(token_key).and_then(Value::as_str) {
                if let Some(i) = special_ids.get(tok) {
                    special_ids.insert(ggml, *i);
                }
            }
        }
    }

    BpeTokenizer::new(
        tokens,
        merges,
        Some(types),
        &pre,
        Some(special_ids),
        normalizer,
    )
}

/// `from_rad`: the `.rad`/`MIX1` container.
pub fn bpe_from_rad(path: impl AsRef<Path>) -> Result<BpeTokenizer, String> {
    let v = read_rad_vocab(path.as_ref(), true)?;
    BpeTokenizer::new(v.tokens, v.merges, v.types, &v.pre, Some(v.special), None)
}

/// `from_dir`: the unpacked directory (`vocab.json` + `merges.txt` +
/// `token_type.json` + the pack's `tokenizer.json` config).
pub fn bpe_from_dir(path: impl AsRef<Path>) -> Result<BpeTokenizer, String> {
    let p = path.as_ref();
    let disp = p.display().to_string();
    let cfg =
        read_json_optional(&p.join("tokenizer.json")).unwrap_or(Value::Object(Default::default()));
    let vocab = read_json(&p.join("vocab.json"))?;
    let vocab = vocab
        .as_object()
        .ok_or_else(|| format!("{disp}: vocab.json is not an object"))?;
    let n = vocab.len();
    let mut tokens = vec![String::new(); n];
    for (t, v) in vocab {
        tokens[json_i32(Some(v)).unwrap_or(0) as usize] = t.clone();
    }
    let merges_text =
        std::fs::read_to_string(p.join("merges.txt")).map_err(|e| format!("{disp}: {e}"))?;
    let merges: Vec<String> = merges_text.split('\n').map(|s| s.to_owned()).collect();
    let types_v = read_json(&p.join("token_type.json"))?;
    let types: Vec<i32> = types_v
        .as_array()
        .ok_or_else(|| format!("{disp}: token_type.json is not a list"))?
        .iter()
        .map(|v| json_i32(Some(v)).unwrap_or(0))
        .collect();
    let pre = cfg
        .get("pre")
        .and_then(Value::as_str)
        .unwrap_or("qwen35")
        .to_owned();
    let special_ids = cfg.get("special_ids").and_then(Value::as_object).map(|o| {
        o.iter()
            .map(|(k, v)| (k.clone(), json_i32(Some(v)).unwrap_or(0)))
            .collect::<HashMap<String, i32>>()
    });
    BpeTokenizer::new(tokens, merges, Some(types), &pre, special_ids, None)
}

#[derive(Clone)]
/// The tokenizer the serve front end hands around: the byte-level BPE or the
/// Viterbi Unigram (`from_dir` picks by `tokenizer.json`'s `model`).
pub enum Tokenizer {
    Bpe(BpeTokenizer),
    Unigram(UnigramTokenizer),
    /// `--fake` (textkit.py:55): the byte tokenizer, no model vocabulary.
    Fake(FakeTokenizer),
}

impl Tokenizer {
    pub fn from_rad(path: impl AsRef<Path>) -> Result<Tokenizer, String> {
        Ok(Tokenizer::Bpe(bpe_from_rad(path)?))
    }

    pub fn from_hf(path: impl AsRef<Path>) -> Result<Tokenizer, String> {
        Ok(Tokenizer::Bpe(bpe_from_hf(path)?))
    }

    pub fn from_dir(path: impl AsRef<Path>) -> Result<Tokenizer, String> {
        let p = path.as_ref();
        let cfg_path = p.join("tokenizer.json");
        let cfg = read_json_optional(&cfg_path).unwrap_or(Value::Object(Default::default()));
        match cfg.get("model").and_then(Value::as_str) {
            Some("t5") => Ok(Tokenizer::Unigram(unigram_from_dir(p, &cfg)?)),
            Some("plamo2") | Some("plamo3") => Err(format!(
                "{}: the plamo tokenizer is not ported to Rust yet",
                p.display()
            )),
            _ => Ok(Tokenizer::Bpe(bpe_from_dir(p)?)),
        }
    }

    pub fn tokens(&self) -> &[String] {
        match self {
            Tokenizer::Bpe(t) => &t.tokens,
            Tokenizer::Unigram(t) => &t.tokens,
            Tokenizer::Fake(_) => &[],
        }
    }

    pub fn special_tokens(&self) -> &HashMap<String, i32> {
        static NONE: std::sync::OnceLock<HashMap<String, i32>> = std::sync::OnceLock::new();
        match self {
            Tokenizer::Bpe(t) => &t.special_tokens,
            Tokenizer::Unigram(t) => &t.special_tokens,
            Tokenizer::Fake(_) => NONE.get_or_init(HashMap::new),
        }
    }

    pub fn control_tokens(&self) -> &[String] {
        static NONE: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        match self {
            Tokenizer::Bpe(t) => &t.control_tokens,
            Tokenizer::Unigram(t) => &t.control_tokens,
            Tokenizer::Fake(_) => NONE.get_or_init(Vec::new),
        }
    }
    /// `stop_token_ids` (server.py:1127-1143): the tokens that end a reply - the ggml
    /// `eos/eot/eom_token_id` metadata, plus `<|im_end|>`, `<|endoftext|>`, `<|return|>`,
    /// `<|call|>` and ERNIE's MASK/END (`serve/ernie5_5_dialect.py:32`) where the vocabulary
    /// holds each as a single token; the engine's default `--eos-ids` (`EOS_IDS`,
    /// server.py:1124) when the tokenizer names none.
    pub fn stop_ids(&self) -> Vec<u32> {
        static NONE: std::sync::LazyLock<HashMap<String, i32>> =
            std::sync::LazyLock::new(HashMap::new);
        let special: &HashMap<String, i32> = match self {
            Tokenizer::Bpe(t) => t.special_ids(),
            // `getattr(tok, "special_ids", None) or {}`: Unigram/Fake name none.
            _ => &NONE,
        };
        let mut ids: Vec<u32> = [
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.eot_token_id",
            "tokenizer.ggml.eom_token_id",
        ]
        .into_iter()
        .filter_map(|k| special.get(k).copied().map(|v| v as u32))
        .collect();
        for text in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|return|>",
            "<|call|>",
            "<|ERNIE_MASK|>",
            "<|ernie:im_end|>",
        ] {
            if let Ok(one) = self.encode(text, true, &[]) {
                if one.len() == 1 {
                    let id = one[0] as u32;
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
        }
        if ids.is_empty() {
            vec![248044, 248046]
        } else {
            ids
        }
    }

    pub fn max_special_len(&self) -> usize {
        match self {
            Tokenizer::Bpe(t) => t.max_special_len(),
            Tokenizer::Unigram(t) => t.max_special_len(),
            Tokenizer::Fake(_) => 0,
        }
    }

    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[Span],
    ) -> Result<Vec<i32>, String> {
        match self {
            Tokenizer::Bpe(t) => t.encode(text, parse_special, plain),
            Tokenizer::Unigram(t) => t.encode(text, parse_special, plain),
            Tokenizer::Fake(t) => Ok(t.encode(text, parse_special, plain)),
        }
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        match self {
            Tokenizer::Bpe(t) => t.decode(ids),
            Tokenizer::Unigram(t) => t.decode(ids),
            Tokenizer::Fake(t) => Ok(t.decode(ids)),
        }
    }

    pub fn token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        match self {
            Tokenizer::Bpe(t) => t.token_bytes(id),
            Tokenizer::Unigram(t) => t.token_bytes(id),
            Tokenizer::Fake(t) => Ok(t.token_bytes(id)),
        }
    }
}

// ---------------------------------------------------------- the Unigram (Viterbi) tokenizer

const UNIGRAM_NORMAL: i32 = 1;
const UNIGRAM_UNKNOWN: i32 = 2;
const UNIGRAM_CONTROL: i32 = 3;
const UNIGRAM_USER_DEFINED: i32 = 4;
const UNIGRAM_UNUSED: i32 = 5;
const UNIGRAM_BYTE: i32 = 6;
const ESCAPED_SPACE: &str = "\u{2581}"; // "▁"
const UNKNOWN_PENALTY: f64 = 10.0;

#[derive(Clone)]
struct TrieNode {
    children: HashMap<u8, usize>,
    value: i32, // -1 = no token ends here
}

#[derive(Clone)]
struct Trie {
    nodes: Vec<TrieNode>,
}

impl Trie {
    fn new() -> Trie {
        Trie {
            nodes: vec![TrieNode {
                children: HashMap::new(),
                value: -1,
            }],
        }
    }

    /// Insert `key` -> `value`; the first insert of a key wins.
    fn insert(&mut self, key: &[u8], value: i32) {
        let mut node = 0usize;
        for &c in key {
            node = match self.nodes[node].children.get(&c) {
                Some(&nx) => nx,
                None => {
                    let nx = self.nodes.len();
                    self.nodes.push(TrieNode {
                        children: HashMap::new(),
                        value: -1,
                    });
                    self.nodes[node].children.insert(c, nx);
                    nx
                }
            };
        }
        if self.nodes[node].value < 0 {
            self.nodes[node].value = value;
        }
    }

    /// The length of the longest key that is a prefix of `data[start..]`.
    fn longest_prefix(&self, data: &[u8], start: usize) -> usize {
        let mut node = 0usize;
        let mut best = 0usize;
        let mut k = start;
        while k < data.len() {
            match self.nodes[node].children.get(&data[k]) {
                Some(&nx) => {
                    node = nx;
                    k += 1;
                    if self.nodes[node].value >= 0 {
                        best = k - start;
                    }
                }
                None => break,
            }
        }
        best
    }
}

fn utf8_len(lead: u8) -> usize {
    static TABLE: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    TABLE[(lead >> 4) as usize]
}

/// The `strata_unigram.py` tokenizer: normalized with the precompiled ICU
/// charsmap, then the best segmentation by Viterbi over the token scores.
#[derive(Clone)]
pub struct UnigramTokenizer {
    pub tokens: Vec<String>,
    scores: Vec<f64>,
    pub token_types: Vec<i32>,
    trie: Trie,
    user_trie: Trie,
    xcda: Vec<u32>,
    repl: Vec<u8>,
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
    unk_id: i32,
    unk_score: f64,
    pub special_tokens: HashMap<String, i32>,
    pub control_tokens: Vec<String>,
    specials: Vec<(String, i32)>, // sorted longest-first (byte length)
    max_special_len: usize,
}

impl UnigramTokenizer {
    fn new(
        tokens: Vec<String>,
        scores: Vec<f64>,
        token_types: Vec<i32>,
        charsmap: Vec<u8>,
        add_space_prefix: bool,
        remove_extra_whitespaces: bool,
        special_ids: &HashMap<String, i32>,
    ) -> Result<UnigramTokenizer, String> {
        let unk_id = special_ids
            .get("tokenizer.ggml.unknown_token_id")
            .copied()
            .unwrap_or(UNIGRAM_UNKNOWN);
        if charsmap.len() >= 4 {
            let size = u32_at(&charsmap, 0) as usize;
            if size * 4 + 4 > charsmap.len() {
                return Err("the precompiled charsmap's XCDA overruns it".into());
            }
            let xcda: Vec<u32> = (0..size).map(|i| u32_at(&charsmap, 4 + i * 4)).collect();
            let repl = charsmap[4 + size * 4..].to_vec();
            let mut trie = Trie::new();
            let mut user_trie = Trie::new();
            let mut unk_score = f64::INFINITY;
            for (i, ty) in token_types.iter().enumerate() {
                if *ty == UNIGRAM_NORMAL || *ty == UNIGRAM_USER_DEFINED || *ty == UNIGRAM_UNUSED {
                    trie.insert(tokens[i].as_bytes(), i as i32);
                }
                if *ty == UNIGRAM_USER_DEFINED {
                    user_trie.insert(tokens[i].as_bytes(), i as i32);
                }
                if *ty == UNIGRAM_NORMAL && scores[i] < unk_score {
                    unk_score = scores[i];
                }
            }
            let unk_score = unk_score - UNKNOWN_PENALTY;
            let mut special_tokens = HashMap::new();
            let mut control_tokens = Vec::new();
            let mut specials: Vec<(String, i32)> = Vec::new();
            for (i, ty) in token_types.iter().enumerate() {
                if *ty == UNIGRAM_CONTROL || *ty == UNIGRAM_USER_DEFINED || *ty == UNIGRAM_UNKNOWN {
                    special_tokens.insert(tokens[i].clone(), i as i32);
                    specials.push((tokens[i].clone(), i as i32));
                    if *ty == UNIGRAM_CONTROL {
                        control_tokens.push(tokens[i].clone());
                    }
                }
            }
            specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
            let max_special_len = special_tokens
                .keys()
                .map(|t| t.chars().count())
                .max()
                .unwrap_or(1);
            Ok(UnigramTokenizer {
                tokens,
                scores,
                token_types,
                trie,
                user_trie,
                xcda,
                repl,
                add_space_prefix,
                remove_extra_whitespaces,
                escape_whitespaces: true,
                treat_whitespace_as_suffix: false,
                unk_id,
                unk_score,
                special_tokens,
                control_tokens,
                specials,
                max_special_len,
            })
        } else {
            Err("the precompiled charsmap's XCDA overruns it".into())
        }
    }

    pub fn max_special_len(&self) -> usize {
        self.max_special_len
    }

    /// The charsmap's NUL-terminated replacement string for the longest
    /// normalized prefix at `offset` (the ICU `utf8Prefix` walk).
    fn normalize_prefix(&self, data: &[u8], offset: usize) -> Result<(Vec<u8>, usize), String> {
        let ul = self.user_trie.longest_prefix(data, offset);
        if ul > 0 {
            return Ok((data[offset..offset + ul].to_vec(), ul));
        }
        let base = |i: u32| -> Result<u32, String> {
            let p = *self
                .xcda
                .get(i as usize)
                .ok_or("index out of the precompiled charsmap's XCDA")?;
            Ok((p >> 10) << ((p & (1 << 9)) >> 6))
        };
        let mut node = if self.xcda.is_empty() { 0 } else { base(0)? };
        let mut longest_len = 0usize;
        let mut longest_off = 0u32;
        for (k, &c) in data[offset..].iter().enumerate() {
            if self.xcda.is_empty() {
                break;
            }
            if c == 0 {
                break;
            }
            node ^= c as u32;
            let idx = node as usize;
            if idx >= self.xcda.len() {
                return Err("index out of the precompiled charsmap's XCDA".into());
            }
            let p = self.xcda[idx];
            if (p & ((1 << 31) | 0xFF)) != c as u32 {
                break;
            }
            let leaf = (p >> 8) & 1;
            node ^= base(node)?;
            if leaf != 0 {
                longest_len = k + 1;
                longest_off = self.xcda[node as usize] & ((1 << 31) - 1);
            }
        }
        if longest_len > 0 {
            let off = longest_off as usize;
            if off >= self.repl.len() {
                return Err("index out of the precompiled charsmap's replacements".into());
            }
            let end = match self.repl[off..].iter().position(|b| *b == 0) {
                Some(p) => off + p,
                None => return Err("unterminated string in the precompiled charsmap".into()),
            };
            Ok((self.repl[off..end].to_vec(), longest_len))
        } else {
            let n = utf8_len(data[offset]);
            let end = (offset + n).min(data.len());
            if std::str::from_utf8(&data[offset..end]).is_ok() && end == offset + n {
                Ok((data[offset..end].to_vec(), n))
            } else {
                Ok(("\u{FFFD}".to_string().into_bytes(), 1))
            }
        }
    }

    fn normalize(&self, text: &str) -> Result<Vec<u8>, String> {
        let space: &[u8] = if self.escape_whitespaces {
            ESCAPED_SPACE.as_bytes()
        } else {
            b" "
        };
        let prepend = !self.treat_whitespace_as_suffix && self.add_space_prefix;
        let append = self.treat_whitespace_as_suffix && self.add_space_prefix;
        let merge = self.remove_extra_whitespaces;
        let data = text.as_bytes();
        let mut out: Vec<u8> = Vec::new();
        let mut prepended = false;
        let mut in_word = false;
        let mut off = 0usize;
        while off < data.len() {
            let (piece, used) = self.normalize_prefix(data, off)?;
            for c in piece {
                if c != 0x20 {
                    if !in_word {
                        in_word = true;
                        if prepend && !prepended || merge {
                            out.extend_from_slice(space);
                            prepended = true;
                        }
                    }
                    out.push(c);
                } else {
                    in_word = false;
                    if !merge {
                        out.extend_from_slice(space);
                    }
                }
            }
            off += used;
        }
        if append {
            out.extend_from_slice(space);
        }
        Ok(out)
    }

    /// The Viterbi over the trie: `best[k] = (token_id, prev_offset, score)`.
    fn encode_plain(&self, data: &[u8]) -> Vec<i32> {
        let n = data.len();
        let mut best: Vec<(i32, i64, f64)> = vec![(self.unk_id, -1, f64::NEG_INFINITY); n + 1];
        best[0] = (self.unk_id, 0, 0.0);
        let mut off = 0usize;
        while off < n {
            let units = utf8_len(data[off]).min(n - off);
            let score0 = best[off].2;
            let mut node = 0usize;
            let mut whole = false;
            let mut k = off;
            while k < off + units {
                match self.trie.nodes[node].children.get(&data[k]) {
                    Some(&nx) => {
                        node = nx;
                        k += 1;
                        let tid = self.trie.nodes[node].value;
                        if tid >= 0 {
                            if k - off == units {
                                whole = true;
                            }
                            let s = score0
                                + if self.token_types[tid as usize] == UNIGRAM_USER_DEFINED {
                                    0.0
                                } else {
                                    self.scores[tid as usize]
                                };
                            if s > best[k].2 {
                                best[k] = (tid, off as i64, s);
                            }
                        }
                    }
                    None => break,
                }
            }
            if !whole {
                let s = score0 + self.unk_score;
                let t = off + units;
                if s > best[t].2 {
                    best[t] = (self.unk_id, off as i64, s);
                }
            }
            off += units;
        }
        let mut ids: Vec<i32> = Vec::new();
        let mut i = n;
        while i > 0 {
            let (tid, prev, _) = best[i];
            if tid == self.unk_id && prev >= 0 {
                // Collapse consecutive unknown units: the run starts where the
                // unknown chain begins.
                let mut j = i;
                while j > 0 && best[j].0 == self.unk_id && best[j].1 >= 0 {
                    j = best[j].1 as usize;
                }
                let units = i - j;
                for _ in 0..units {
                    ids.push(self.unk_id);
                }
                i = j;
                continue;
            }
            ids.push(tid);
            i = if prev < 0 { 0 } else { prev as usize };
        }
        ids.reverse();
        ids
    }

    /// `encode(text, parse_special, plain)`: split the special literals first
    /// (CONTROL/UNKNOWN only when `parse_special`), then Viterbi each span.
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[Span],
    ) -> Result<Vec<i32>, String> {
        enum Frag {
            Span(usize, usize),
            Id(i32),
        }
        let mut frags = vec![Frag::Span(0, text.len())];
        for (lit, id) in &self.specials {
            let ty = self.token_types[*id as usize];
            if (ty == UNIGRAM_CONTROL || ty == UNIGRAM_UNKNOWN) && !parse_special {
                continue;
            }
            let mut next: Vec<Frag> = Vec::new();
            for f in frags {
                match f {
                    Frag::Span(s, e) => {
                        let mut pos = s;
                        while let Some(p) = text[pos..e].find(lit.as_str()) {
                            let k = pos + p;
                            if plain.iter().any(|&(a, b)| a <= k && k < b) {
                                pos = k + 1;
                                continue;
                            }
                            if k > pos {
                                next.push(Frag::Span(pos, k));
                            }
                            next.push(Frag::Id(*id));
                            pos = k + lit.len();
                        }
                        if pos < e {
                            next.push(Frag::Span(pos, e));
                        }
                    }
                    other => next.push(other),
                }
            }
            frags = next;
        }
        let mut out: Vec<i32> = Vec::new();
        for f in frags {
            match f {
                Frag::Span(s, e) => {
                    let data = self.normalize(&text[s..e])?;
                    out.extend(self.encode_plain(&data));
                }
                Frag::Id(id) => out.push(id),
            }
        }
        Ok(out)
    }

    pub fn token_bytes(&self, id: i32) -> Result<Vec<u8>, String> {
        if id < 0 || id as usize >= self.tokens.len() {
            return Err(format!(
                "token id {} is outside the vocabulary ({})",
                id,
                self.tokens.len()
            ));
        }
        let t = &self.tokens[id as usize];
        if self.token_types[id as usize] == UNIGRAM_BYTE
            && t.starts_with("<0x")
            && t.ends_with('>')
            && t.chars().count() == 6
        {
            let hex = &t[3..5];
            let v = u8::from_str_radix(hex, 16)
                .map_err(|_| format!("token {id} is not a <0xNN> byte escape"))?;
            return Ok(vec![v]);
        }
        if self.token_types[id as usize] == UNIGRAM_NORMAL {
            return Ok(t.replace(ESCAPED_SPACE, " ").into_bytes());
        }
        Ok(t.as_bytes().to_vec())
    }

    pub fn decode(&self, ids: &[i32]) -> Result<String, String> {
        let mut raw: Vec<u8> = Vec::new();
        for id in ids {
            raw.extend(self.token_bytes(*id)?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }
}

/// `UnigramTokenizer.from_dir`: `unigram.json` + `token_type.json` +
/// `charsmap.bin`.
fn unigram_from_dir(path: &Path, cfg: &Value) -> Result<UnigramTokenizer, String> {
    let disp = path.display().to_string();
    let unigram = read_json(&path.join("unigram.json"))?;
    let rows = unigram
        .as_array()
        .ok_or_else(|| format!("{disp}: unigram.json is not a list"))?;
    let mut tokens = Vec::with_capacity(rows.len());
    let mut scores = Vec::with_capacity(rows.len());
    for r in rows {
        let arr = r
            .as_array()
            .ok_or_else(|| format!("{disp}: unigram.json row is not a pair"))?;
        tokens.push(arr[0].as_str().unwrap_or("").to_owned());
        scores.push(arr[1].as_f64().unwrap_or(0.0));
    }
    let types_v = read_json(&path.join("token_type.json"))?;
    let token_types: Vec<i32> = types_v
        .as_array()
        .ok_or_else(|| format!("{disp}: token_type.json is not a list"))?
        .iter()
        .map(|v| json_i32(Some(v)).unwrap_or(0))
        .collect();
    let charsmap = std::fs::read(path.join("charsmap.bin")).map_err(|e| format!("{disp}: {e}"))?;
    let add_space_prefix = cfg
        .get("add_space_prefix")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let remove_extra_whitespaces = cfg
        .get("remove_extra_whitespaces")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let special_ids = cfg.get("special_ids").and_then(Value::as_object).map(|o| {
        o.iter()
            .map(|(k, v)| (k.clone(), json_i32(Some(v)).unwrap_or(0)))
            .collect::<HashMap<String, i32>>()
    });
    UnigramTokenizer::new(
        tokens,
        scores,
        token_types,
        charsmap,
        add_space_prefix,
        remove_extra_whitespaces,
        &special_ids.unwrap_or_default(),
    )
}

// ---------------------------------------------------------- CLIP BPE

/// The CLIP text encoder's BPE (`end_of_word_suffix` `</w>`, whole-word
/// replace-all merges, `[bos, ids[:max_len-2], eos]`).
pub struct ClipTokenizer {
    vocab: HashMap<String, i32>,
    ranks: HashMap<(String, String), i32>,
    unk: i32,
    bos: i32,
    eos: i32,
    cache: Mutex<HashMap<String, Vec<i32>>>,
}

static CLIP_PATTERN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new("'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+").unwrap()
});
static CLIP_WS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static CLIP_GPT2: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(GPT2_PATTERN).expect("gpt2 pattern"));
const CLIP_CACHE_MAX: usize = 4096;

impl ClipTokenizer {
    pub fn from_hf(path: impl AsRef<Path>) -> Result<ClipTokenizer, String> {
        let p = path.as_ref();
        let disp = p.display().to_string();
        let cand = if p.is_dir() {
            p.join("tokenizer.json")
        } else {
            p.to_path_buf()
        };
        let j = read_json(&cand)?;
        let model = j
            .get("model")
            .ok_or_else(|| format!("{disp}: no model field"))?;
        if model.get("type").and_then(Value::as_str) != Some("BPE")
            || model.get("end_of_word_suffix").and_then(Value::as_str) != Some("</w>")
        {
            return Err(format!("{disp}: not CLIP's BPE (end_of_word_suffix </w>)"));
        }
        let vocab_v = model
            .get("vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{disp}: no model.vocab (a BPE tokenizer.json is expected)"))?;
        let mut vocab = HashMap::new();
        for (t, v) in vocab_v {
            vocab.insert(t.clone(), json_i32(Some(v)).unwrap_or(0));
        }
        let mut added = HashMap::new();
        for a in j
            .get("added_tokens")
            .and_then(Value::as_array)
            .unwrap_or(&vec![])
        {
            if let (Some(c), Some(i)) = (
                a.get("content").and_then(Value::as_str),
                json_i32(a.get("id")),
            ) {
                added.insert(c.to_owned(), i);
            }
        }
        let mut ranks = HashMap::new();
        for m in model
            .get("merges")
            .and_then(Value::as_array)
            .unwrap_or(&vec![])
        {
            if let Some(s) = m.as_str() {
                for line in s.split('\n') {
                    let parts: Vec<&str> = line.split(' ').collect();
                    if parts.len() == 2 && !parts[0].is_empty() && parts[0] != "#version" {
                        ranks.insert(
                            (parts[0].to_owned(), parts[1].to_owned()),
                            ranks.len() as i32,
                        );
                    }
                }
            }
        }
        let unk_token = model
            .get("unk_token")
            .and_then(Value::as_str)
            .unwrap_or("<|endoftext|>");
        let unk = vocab
            .get(unk_token)
            .copied()
            .or_else(|| added.get("<|endoftext|>").copied())
            .unwrap_or(0);
        let bos = *added
            .get("<|startoftext|>")
            .ok_or_else(|| format!("{disp}: no <|startoftext|> in added_tokens"))?;
        let eos = *added
            .get("<|endoftext|>")
            .ok_or_else(|| format!("{disp}: no <|endoftext|> in added_tokens"))?;
        Ok(ClipTokenizer {
            vocab,
            ranks,
            unk,
            bos,
            eos,
            cache: Mutex::new(HashMap::new()),
        })
    }

    fn bpe(&self, piece: &str) -> Vec<i32> {
        let mut word: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        if let Some(last) = word.last_mut() {
            last.push_str("</w>");
        }
        loop {
            let mut best: Option<(i32, usize)> = None;
            for i in 0..word.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(word[i].clone(), word[i + 1].clone())) {
                    if best.map_or(true, |(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            match best {
                None => break,
                Some((_, i)) => {
                    let a = word[i].clone();
                    let b = word[i + 1].clone();
                    let merged = a.clone() + &b;
                    let mut next: Vec<String> = Vec::with_capacity(word.len());
                    let mut j = 0usize;
                    while j < word.len() {
                        if j + 1 < word.len() && word[j] == a && word[j + 1] == b {
                            next.push(merged.clone());
                            j += 2;
                        } else {
                            next.push(word[j].clone());
                            j += 1;
                        }
                    }
                    word = next;
                }
            }
        }
        word.iter()
            .map(|w| *self.vocab.get(w).unwrap_or(&self.unk))
            .collect()
    }

    /// `encode(text, max_len=32)`: `[bos] + ids[..max_len-2] + [eos]`.
    pub fn encode(&self, text: &str, max_len: usize) -> Vec<i32> {
        let nfc = text.nfc().collect::<String>();
        let lowered = CLIP_WS.replace_all(&nfc, " ").to_lowercase();
        let mut ids: Vec<i32> = Vec::new();
        for piece in CLIP_PATTERN.find_iter(&lowered) {
            let piece = piece.expect("clip pattern match").as_str();
            for sub in findall(&CLIP_GPT2, piece) {
                let mapped: String = sub.bytes().map(|b| byte_to_unicode()[b as usize]).collect();
                if let Some(got) = self.cache.lock().unwrap().get(&mapped) {
                    ids.extend(got.iter().copied());
                    continue;
                }
                let got: Vec<i32> = self.bpe(&mapped);
                if self.cache.lock().unwrap().len() < CLIP_CACHE_MAX {
                    self.cache
                        .lock()
                        .unwrap()
                        .insert(mapped.clone(), got.clone());
                }
                ids.extend(got);
            }
        }
        let keep = max_len.saturating_sub(2);
        let mut out = vec![self.bos];
        out.extend(ids.into_iter().take(keep));
        out.push(self.eos);
        out
    }
}

// ---------------------------------------------------------- the fake tokenizer

/// `FakeTokenizer` (textkit.py): every id is a raw byte; specials are no-ops.
#[derive(Clone, Default)]
pub struct FakeTokenizer;

impl FakeTokenizer {
    pub fn token_bytes(&self, id: i32) -> Vec<u8> {
        vec![(id & 0xFF) as u8]
    }

    pub fn encode(&self, text: &str, _parse_special: bool, _plain: &[Span]) -> Vec<i32> {
        text.as_bytes().iter().map(|b| *b as i32).collect()
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let raw: Vec<u8> = ids.iter().map(|i| (i & 0xFF) as u8).collect();
        String::from_utf8_lossy(&raw).into_owned()
    }
}
