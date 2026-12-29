// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! `class Vision` (`serve/server.py:3863`): the resident image encoder that turns the
//! `image_url` parts of a chat request into `.sve` embeddings.
//!
//! Only the `gpu` mode the setup wizard writes is ported: `data:` URLs, one resident
//! `xestrata-vision` process, and the hash cache. `mode: "dynamic"` (the elastic
//! splice store, `SVM1` manifests and `remember_splices`), `http(s)` hosts, `file_id`
//! and local `file:` paths are not ported.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

use crate::images::decode_base64;

/// `VISION_READY_S` / `VISION_ENCODE_S` (server.py:492-493): `XESTRATA_<KEY>` overrides
/// and `0` waits for ever.
fn timeout_env(key: &str, default: f64) -> f64 {
    std::env::var(format!("XESTRATA_{key}"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => !s.is_empty() && s != "0" && s.to_lowercase() != "false",
        Some(Value::Number(n)) => n.as_i64().map(|i| i != 0).unwrap_or(true),
        _ => false,
    }
}

/// `_await_ready`'s `STRAY_KEEP` (`:4231`): every stray line counts toward `said`, but
/// only the first 20 print.
const STRAY_KEEP: usize = 20;
/// `str(cfg["gpu_pci"])` / `str(cfg["threads"])` (`:4112`, `:4114`): the reader's
/// command line gets the value only when the config names a truthy one.
fn arg_str(v: Option<&Value>) -> Option<String> {
    match v {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Number(n)) if n.as_i64().map(|i| i != 0).unwrap_or(true) => Some(n.to_string()),
        Some(Value::Bool(b)) if *b => Some("true".to_string()),
        _ => None,
    }
}
fn str_of(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or("").to_string()
}
/// `vision_label` (`:3799-3803`): the config's reader in the person's words.
fn vision_label(v: &serde_json::Map<String, Value>) -> String {
    if v.get("mode").and_then(Value::as_str) == Some("dynamic") {
        "the dynamic GPU encoder".into()
    } else if truthy(v.get("gpu")) {
        "the GPU encoder".into()
    } else {
        "the CPU encoder".into()
    }
}

/// `Vision.token_limit` (`:4059`): the config's `max_tokens` when it is a positive
/// integer, else `0` (the reader's own default).
fn token_limit(v: &serde_json::Map<String, Value>) -> i64 {
    match v.get("max_tokens").and_then(Value::as_i64) {
        Some(n) if n > 0 => n,
        _ => 0,
    }
}

/// `Vision.token_floor` (`:4036-4042`): `DEFAULT_MIN_TOKENS["gpu"|"cpu"]` (`:3999`:
/// GPU `1024`, CPU `0`) or the config's `min_tokens`, then `min(floor, limit)` when a
/// limit is set.
fn token_floor(v: &serde_json::Map<String, Value>, gpu: bool, limit: i64) -> i64 {
    let mut floor = match v.get("min_tokens").and_then(Value::as_i64) {
        Some(n) => n.max(0),
        None => {
            if gpu {
                1024
            } else {
                0
            }
        }
    };
    if limit > 0 {
        floor = floor.min(limit);
    }
    floor
}

/// `os.path.abspath(p) if os.path.dirname(p) else p` (`:4107` `reader_args`).
fn absolute(p: &str) -> String {
    let path = Path::new(p);
    if path.as_os_str().is_empty() || !p.contains('/') {
        return p.to_string();
    }
    std::path::absolute(path)
        .map(|a| a.to_string_lossy().into_owned())
        .unwrap_or_else(|_| p.to_string())
}

/// `work_dir()` (`:3874`, #480): the first `mkdtemp` whose path has no space — the
/// system temp, then the cwd, then the drive root — and the system temp again as the
/// last resort.
fn work_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    work_dir_from(&std::env::temp_dir(), &cwd, &PathBuf::from("/"))
}

fn work_dir_from(tmp: &Path, cwd: &Path, root: &Path) -> PathBuf {
    for parent in [Some(tmp), Some(cwd), Some(root)] {
        if let Ok(d) = mkdtemp(parent) {
            if !d.to_string_lossy().contains(' ') {
                return d;
            }
            let _ = std::fs::remove_dir(&d);
        }
    }
    mkdtemp(Some(tmp)).unwrap_or_else(|_| PathBuf::from("."))
}

/// `tempfile.mkdtemp(prefix="xestrata-vision-", dir=parent)`.
fn mkdtemp(parent: Option<&Path>) -> std::io::Result<PathBuf> {
    for _ in 0..16 {
        let name = format!(
            "xestrata-vision-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        );
        let dir = match parent {
            Some(p) => p.join(name),
            None => PathBuf::from(name),
        };
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "mkdtemp: 16 names collided",
    ))
}

/// `combined_embeddings_path` (`:199`): `req-<uuid hex[:12]>.sve`, on `/dev/shm` when it
/// is writable and holds `2 * nbytes + 16 MiB` free, else under `vision_dir`.
pub fn combined_path(vision_dir: &Path, nbytes: i64) -> PathBuf {
    combined_path_with(
        vision_dir,
        nbytes,
        &request_name(),
        std::process::id() as i64,
    )
}

fn request_name() -> String {
    format!("req-{}.sve", &new_v4_hex12())
}

fn combined_path_with(vision_dir: &Path, nbytes: i64, name: &str, pid: i64) -> PathBuf {
    #[cfg(unix)]
    {
        let shm = Path::new("/dev/shm");
        if shm.is_dir() && writable(shm) {
            if let Some(free) = disk_free(shm) {
                if free > 2 * nbytes + (16 << 20) {
                    return shm.join(format!("xestrata-vision-{pid}-{name}"));
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (nbytes, name, pid);
    }
    vision_dir.join(name)
}

/// `uuid4().hex[:12]`.
fn new_v4_hex12() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..12].to_string()
}

#[cfg(unix)]
fn writable(path: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }
}

/// `shutil.disk_usage(path).free` (`f_bavail * f_frsize`).
#[cfg(unix)]
fn disk_free(path: &Path) -> Option<i64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
        return None;
    };
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c.as_ptr(), &mut st) != 0 {
            return None;
        }
        Some(st.f_bavail as i64 * st.f_frsize as i64)
    }
}

/// `hashlib.sha256(data).hexdigest()[:32]` — the `_cache_key` stem prefix (`:4402`);
/// `embeddings.keys = p.stem[:16]` (`:8495`) stays the first 16 hex chars of it.
fn hex_sha32(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(32);
    for b in digest.iter().take(16) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// `normalize`'s magic sniff (`:4473`): JPEG `FF D8 FF`, PNG `89 50 4E 47`, BMP `42 4D`
/// and GIF `47 49 46 38` go straight in untouched (`:21-22`).
fn sniff(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpg")
    } else if data.starts_with(&[0x89, b'P', b'N', b'G']) {
        Some("png")
    } else if data.starts_with(b"BM") {
        Some("bmp")
    } else if data.starts_with(b"GIF8") {
        Some("gif")
    } else {
        None
    }
}

/// `normalize` (`:4473-4503`): the passthrough magic, else decode and re-encode to PNG.
/// `image.save(format="PNG")` writes RGB; an alpha channel is composited on white first
/// (Pillow's RGBA/LA/P-transparency rule). `force` (`:4481`, the `ERR cannot read the
/// image` retry at `:4639-4645`) skips the magic passthrough and re-encodes to PNG.
fn normalize_bytes(data: &[u8], force: bool) -> Result<(Cow<'_, [u8]>, &'static str), String> {
    if !force {
        if let Some(ext) = sniff(data) {
            return Ok((Cow::Borrowed(data), ext));
        }
    }
    Ok((Cow::Owned(reencode_png(data)?), "png"))
}

fn reencode_png(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut cursor = std::io::Cursor::new(data);
    let img = image::ImageReader::new(&mut cursor)
        .with_guessed_format()
        .map_err(|e| format!("the image could not be read ({e})"))?
        .decode()
        .map_err(|e| format!("the image could not be read ({e})"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let rgb = image::RgbImage::from_fn(w, h, |x, y| {
        let p = rgba.get_pixel(x, y);
        let a = p[3] as u32;
        image::Rgb([
            ((p[0] as u32 * a + 255 * (255 - a)) / 255) as u8,
            ((p[1] as u32 * a + 255 * (255 - a)) / 255) as u8,
            ((p[2] as u32 * a + 255 * (255 - a)) / 255) as u8,
        ])
    });
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(rgb)
        .write_to(&mut out, image::ImageFormat::Png)
        .map_err(|e| format!("the image could not be written ({e})"))?;
    Ok(out.into_inner())
}

/// `load()`'s `data:` branch (`:4296-4301`): `decode_inline_image` (`images.py:1155-1158`)
/// does `split(",", 1)[1]` — no comma is `IndexError: list index out of range` — then a
/// lenient `b64decode(validate=False)`, which only refuses a character count that is `1`
/// more than a multiple of `4`. Both failures answer
/// `the image's data: URL could not be read ({e})` (`:4301`).
pub fn data_url_bytes(src: &str) -> Result<Vec<u8>, String> {
    if !src.starts_with("data:") {
        // `http(s)`/`file:`/`file_id` are not ported, but the oracle's fall-through
        // (`:4323`) is the answer for them.
        return Err(
            "an image must be a data: URL, an http(s) URL or a local file path".to_string(),
        );
    }
    let Some((_, payload)) = src.split_once(',') else {
        return Err(
            "the image's data: URL could not be read (list index out of range)".to_string(),
        );
    };
    let n = payload
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'+' || *b == b'/')
        .count();
    if n % 4 == 1 {
        return Err(format!(
            "the image's data: URL could not be read (Invalid base64-encoded string: number of \
             data characters ({n}) cannot be 1 more than a multiple of 4)"
        ));
    }
    Ok(decode_base64(payload.as_bytes()))
}

pub struct Vision {
    /// `self.proc is None` for `mode: "dynamic"` (no spawn) or an incomplete section.
    pub configured: bool,
    pub gpu: bool,
    pub exe: String,
    pub mmproj: String,
    pub model: String,
    pub dir: PathBuf,
    /// `reader_args`' `--gpu-pci` / `--threads` (`:4110-4115`): the config's values when
    /// it names them.
    gpu_pci: Option<String>,
    threads: Option<String>,
    /// `Vision.token_limit` / `Vision.token_floor` (`:4059`, `:4066`).
    limit: i64,
    floor: i64,
    ready_s: f64,
    encode_s: f64,
    /// `self.label` (`:3895`): `vision_label` (`:3799-3803`) — which reader the config
    /// names, in the person's words (the About's "on the GPU, up to N tokens").
    label: String,
    /// `self.timeouts` (`:3919`, `:4650`): how often an `ENC` wait timed out.
    timeouts: u64,
    /// `self.restarts` (`:3920`, `:4610`): how often `_needs_restart` respawned the reader.
    restarts: u64,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    lines: Option<mpsc::UnboundedReceiver<String>>,
    /// `_line`/`_stop` (`:4261`): why the encoder is gone; every later image request
    /// fails with it, text requests unaffected.
    dead: Option<String>,
    /// `_needs_restart` (`:4657-4658`): an ENC timeout killed the reader; the next
    /// `_encode_normalized` (`:4605-4612`) starts it again before the dead gate.
    needs_restart: bool,
    /// `normalize`'s result (`:4473`): the normalized bytes, keyed by the `_cache_key`
    /// stem (`:4402`).
    images: HashMap<String, Vec<u8>>,
    /// `self._cache` (`:4663`): `stem -> (out, image tokens)`.
    encoded: HashMap<String, (PathBuf, i64)>,
}

impl Vision {
    /// `class Vision` + the `engine_args` `--vision` notes (`:5528-5549`). Returns the
    /// instance and the engine args the config's `vision` section adds.
    pub fn from_config(cfg: &Value, engine_args: &[String]) -> (Option<Self>, Vec<String>) {
        let Some(v) = cfg.get("vision").and_then(Value::as_object) else {
            return (None, Vec::new());
        };
        let (extras, note) = Self::engine_vision_patch(cfg, engine_args, v);
        if let Some(n) = note {
            eprintln!("{n}");
        }
        let gpu = truthy(v.get("gpu"));
        let exe = str_of(v.get("exe"));
        let mmproj = str_of(v.get("mmproj"));
        let model = str_of(v.get("model"));
        let configured = v.get("mode").and_then(Value::as_str) != Some("dynamic")
            && !exe.is_empty()
            && !mmproj.is_empty()
            && !model.is_empty();
        let limit = token_limit(v);
        let v = Self {
            configured,
            gpu,
            exe,
            mmproj,
            model,
            dir: work_dir(),
            limit,
            floor: token_floor(v, gpu, limit),
            ready_s: timeout_env("VISION_READY_S", 600.0),
            encode_s: timeout_env("VISION_ENCODE_S", 300.0),
            label: vision_label(v),
            timeouts: 0,
            restarts: 0,
            child: None,
            stdin: None,
            lines: None,
            gpu_pci: arg_str(v.get("gpu_pci")),
            threads: arg_str(v.get("threads")),
            dead: None,
            needs_restart: false,
            images: HashMap::new(),
            encoded: HashMap::new(),
        };
        (Some(v), extras)
    }

    /// `engine_args` (`:5528-5550`): the `--vision` note for a config that has a
    /// `vision` section but never wrote the flag, and the silent `mode: "dynamic"`
    /// `--vision-mmproj`/`--vision-max-tokens`/`--vision-min-tokens` patch.
    fn engine_vision_patch(
        cfg: &Value,
        args: &[String],
        v: &serde_json::Map<String, Value>,
    ) -> (Vec<String>, Option<String>) {
        let has = |flag: &str| args.iter().any(|a| a == flag);
        let mut extras = Vec::new();
        let mut note = None;
        if !has("--vision") {
            extras.push("--vision".into());
            let mut n = "added --vision".to_string();
            if truthy(v.get("gpu"))
                && v.get("mode").and_then(Value::as_str) != Some("dynamic")
                && !has("--vram-reserve-mib")
            {
                extras.extend(["--vram-reserve-mib".into(), "700".into()]);
                n += " and --vram-reserve-mib 700";
            }
            note = Some(format!(
                "[xestrata] the config has a \"vision\" section but no --vision in its args: {n} (run setup again with --vision to write them)"
            ));
        }
        if v.get("mode").and_then(Value::as_str) == Some("dynamic")
            && truthy(v.get("mmproj"))
            && !has("--vision-mmproj")
        {
            // `os.path.isabs(mm)` (`:5543-5545`): only a relative mmproj is joined with
            // `cwd` and abspath'd.
            let mm = str_of(v.get("mmproj"));
            let mm = if Path::new(&mm).is_absolute() {
                mm
            } else {
                let cwd = cfg.get("cwd").and_then(Value::as_str).unwrap_or(".");
                absolute(&Path::new(cwd).join(&mm).to_string_lossy())
            };
            extras.extend(["--vision-mmproj".into(), mm]);
            if let Some(mt) = v.get("max_tokens").and_then(Value::as_i64) {
                if mt > 0 && !has("--vision-max-tokens") {
                    extras.extend(["--vision-max-tokens".into(), mt.to_string()]);
                }
            }
            if let Some(mn) = v.get("min_tokens").and_then(Value::as_i64) {
                if mn > 0 && !has("--vision-min-tokens") {
                    extras.extend(["--vision-min-tokens".into(), mn.to_string()]);
                }
            }
        }
        (extras, note)
    }

    /// `reader_kind()` (`:4367-4375`): the active picture reader kind — `"gpu"` when the
    /// section names a card, else `"cpu"` (the port has no GPU -> CPU fallback, so the
    /// configured kind is the active kind).
    pub fn reader_kind(&self) -> &'static str {
        if self.gpu {
            "gpu"
        } else {
            "cpu"
        }
    }

    /// `self.label` (`:3895`), `self.timeouts` (`:3919`), `self.restarts` (`:3920`) and
    /// `self.dead` (`:4614`): the About's and `/v1/status`'s encoder facts.
    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn timeouts(&self) -> u64 {
        self.timeouts
    }

    pub fn restarts(&self) -> u64 {
        self.restarts
    }

    pub fn dead(&self) -> Option<&str> {
        self.dead.as_deref()
    }

    /// `_cache_key` (`:4400-4404`): `{sha256[:32]}-{eff_max}-{eff_min}-{kind}`, `kind`
    /// being `reader_kind()` (`:4099-4102`) — `"gpu"` when the section names a card,
    /// else `"cpu"`. The normalized bytes stay in memory (`:4473`);
    /// `_encode_normalized` writes the `{stem}.img` next to the `.sve` and unlinks it
    /// again (`:4613`, `:4646`).
    pub fn normalize(&mut self, data: &[u8]) -> Result<String, String> {
        let (bytes, _ext) = normalize_bytes(data, false)?;
        let stem = format!(
            "{}-{}-{}-{}",
            hex_sha32(&bytes),
            self.limit,
            self.floor,
            if self.gpu { "gpu" } else { "cpu" }
        );
        self.images
            .entry(stem.clone())
            .or_insert_with(|| bytes.into_owned());
        Ok(stem)
    }

    /// `_encode_normalized` (`:4602-4672`): `_ensure_dir` (`:4603`, #3370), the
    /// `_needs_restart` respawn (`:4605-4612`), the dead gate (`:4614`), the on-disk
    /// `{stem}.img` (`:4613`), `ENC {img.name} {out.name}` (`:4616`), the
    /// `ERR cannot read the image` force re-normalize retry (`:4639-4645`), the
    /// `finally img.unlink` (`:4646`) and the `OK <tokens>` count +
    /// `warn_if_over_limit` (`:4663-4672`).
    pub async fn encode(&mut self, stem: &str) -> Result<(PathBuf, i64), String> {
        self.ensure_dir();
        if self.needs_restart {
            // `:4609-4613`: a failed restart answers `images are unavailable: {dead}`
            // (`start()` already wraps its own reason with that prefix); `:4610` counts
            // the respawn.
            self.restarts += 1;
            self.start().await?;
        }
        if let Some(why) = &self.dead {
            return Err(format!("images are unavailable: {why}"));
        }
        if !self.configured {
            return Err("the picture reader is not running".into());
        }
        if let Some((p, n)) = self.encoded.get(stem) {
            return Ok((p.clone(), *n));
        }
        let bytes = self.images.get(stem).cloned().ok_or_else(|| {
            "the image could not be read: the picture was not normalized".to_string()
        })?;
        self.start().await?;
        let img = self.dir.join(format!("{stem}.img"));
        let out = self.dir.join(format!("{stem}.sve"));
        fs::write(&img, &bytes).map_err(|e| format!("the image could not be written ({e})"))?;
        // `ENC {img.name} {out.name}` (`:4616`): bare names, the reader's cwd is `dir`.
        let cmd = format!(
            "ENC {} {}\n",
            img.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            out.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
        let outcome = {
            let stdin = self.stdin.as_mut().expect("started");
            stdin
                .write_all(cmd.as_bytes())
                .await
                .map_err(|e| format!("the image could not be read ({e})"))?;
            stdin
                .flush()
                .await
                .map_err(|e| format!("the image could not be read ({e})"))?;
            let rx = self.lines.as_mut().expect("started");
            recv(rx, self.encode_s).await
        };
        // `:4639-4645`: `ERR cannot read the image` re-normalizes `force=True` and
        // re-sends the ENC line once.
        let outcome = match &outcome {
            Some(Some(line)) if line.trim().starts_with("ERR cannot read the image") => {
                let (forced, _) = normalize_bytes(&bytes, true)?;
                let _ = fs::write(&img, forced.as_ref());
                let stdin = self.stdin.as_mut().expect("started");
                stdin
                    .write_all(cmd.as_bytes())
                    .await
                    .map_err(|e| format!("the image could not be read ({e})"))?;
                stdin
                    .flush()
                    .await
                    .map_err(|e| format!("the image could not be read ({e})"))?;
                let rx = self.lines.as_mut().expect("started");
                recv(rx, self.encode_s).await
            }
            _ => outcome,
        };
        // `finally: img.unlink(missing_ok=True)` (`:4646`): the `.img` is on-disk only
        // while the reader reads it.
        let _ = fs::remove_file(&img);
        match outcome {
            None => {
                let _ = std::fs::remove_file(&out);
                if let Some(child) = self.child.as_mut() {
                    let _ = child.start_kill();
                }
                self.stdin = None;
                self.lines = None;
                self.dead = Some(format!(
                    "the vision encoder did not answer within {} s",
                    self.encode_s as i64
                ));
                // `:4650`: the ENC wait counted; `:4657-4658`: the timeout is the one
                // dead reason the next request restarts the reader for instead of
                // failing forever.
                self.timeouts += 1;
                self.needs_restart = true;
                Err(format!(
                    "the image could not be read: {}",
                    self.dead.as_deref().unwrap_or("")
                ))
            }
            Some(None) => {
                self.stdin = None;
                self.lines = None;
                self.dead = Some("the vision encoder stopped".into());
                Err(format!(
                    "the image could not be read: {}",
                    self.dead.as_deref().unwrap_or("")
                ))
            }
            Some(Some(line)) => {
                let line = line.trim().to_string();
                if line.starts_with("OK") {
                    // `int(line.split()[1])` (`:4663`).
                    let n = line
                        .split_whitespace()
                        .nth(1)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(0);
                    self.encoded.insert(stem.to_string(), (out.clone(), n));
                    Self::warn_if_over_limit(n, self.limit);
                    Ok((out, n))
                } else {
                    // `:4663`: `line[4:]` for an `ERR` line (the leading space stays),
                    // the whole line otherwise.
                    let msg = line.strip_prefix("ERR").unwrap_or(&line);
                    Err(format!("the image could not be read: {msg}"))
                }
            }
        }
    }

    /// `warn_if_over_limit` (`:4670-4678`, I7): one picture that became more than 4
    /// times the limit is logged with the numbers, so the next report has them.
    fn warn_if_over_limit(tokens: i64, cap: i64) {
        if cap > 0 && tokens > 4 * cap {
            eprintln!(
                "[xestrata] images: one picture became {tokens} image tokens, more than 4 times the limit of \
                 {cap} (vision.max_tokens); the picture reader is not applying its limit. Update the engine, and \
                 send the line 'xestrata-vision: warmed up at N image tokens' from the reader's log with the report"
            );
        }
    }

    /// `_ensure_dir` (`:4043-4049`, #3370): a temp cleaner that deleted the work dir
    /// between requests is recreated, and the `.sve` cache it held is dropped.
    fn ensure_dir(&mut self) {
        if !self.dir.is_dir() {
            let _ = fs::create_dir_all(&self.dir);
            self.encoded.clear();
        }
    }

    /// `_start` (`:4147`): spawn `xestrata-vision` lazily on the first image and wait
    /// for `READY`.
    async fn start(&mut self) -> Result<(), String> {
        if self.stdin.is_some() {
            return Ok(());
        }
        // `_start_reader` (`:4127`): a fresh reader clears the dead reason.
        self.dead = None;
        self.needs_restart = false;
        // `reader_args` (`:4107`): `--mmproj`, `--model`, `--gpu`, `--max-tokens`,
        // `--min-tokens` (the spelling the encoder binary itself takes).
        let limit = self.max_tokens();
        let floor = self.min_tokens(limit);
        let mut cmd = Command::new(absolute(&self.exe));
        cmd.arg("--mmproj")
            .arg(absolute(&self.mmproj))
            .arg("--model")
            .arg(absolute(&self.model));
        if self.gpu {
            cmd.arg("--gpu");
            // `reader_args` (`:4110-4112`): `--gpu-pci` beside `--gpu` when the config
            // names a card.
            if let Some(pci) = &self.gpu_pci {
                cmd.arg("--gpu-pci").arg(pci);
            }
        }
        // `reader_args` (`:4113-4114`): `--threads` when the config names a count.
        if let Some(t) = &self.threads {
            cmd.arg("--threads").arg(t);
        }
        if limit > 0 {
            cmd.arg("--max-tokens").arg(limit.to_string());
        }
        if floor > 0 {
            cmd.arg("--min-tokens").arg(floor.to_string());
        }
        cmd.current_dir(&self.dir);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::inherit());
        let exe = absolute(&self.exe);
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                // `:4141-4145`: a missing binary names the setup fix; any other spawn
                // failure names the error.
                self.dead = Some(if e.kind() == std::io::ErrorKind::NotFound {
                    format!(
                        "the picture reader is not installed: {exe} is not there - run xestrata --setup to install it again"
                    )
                } else {
                    format!("the picture reader {exe} could not start ({e})")
                });
                return Err(format!(
                    "images are unavailable: {}",
                    self.dead.as_deref().unwrap_or("")
                ));
            }
        };
        let stdout = child.stdout.take().expect("piped stdout");
        let stdin = child.stdin.take().expect("piped stdin");
        let (tx, mut rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        // `_await_ready` (`:4200`): `READY` ends the wait, `ERR` names the reason, a
        // stray line is printed and the wait goes on.
        let mut said: usize = 0;
        loop {
            match recv(&mut rx, self.ready_s).await {
                None => {
                    let _ = child.start_kill();
                    self.dead = Some(format!("it said nothing for {} s", self.ready_s as i64));
                    return Err(format!(
                        "images are unavailable: {}",
                        self.dead.as_deref().unwrap_or("")
                    ));
                }
                Some(None) => {
                    // `:4163-4166`: an exit with no line is `it exited`
                    // (`engine_exit_words` is not ported, so there is no exit-word tail).
                    self.dead = Some("it exited".into());
                    return Err(format!(
                        "images are unavailable: {}",
                        self.dead.as_deref().unwrap_or("")
                    ));
                }
                Some(Some(line)) => {
                    if line.starts_with("READY") {
                        break;
                    }
                    if line.starts_with("ERR") {
                        // `:4181`: the whole first line (`said_text` == `line.strip()`;
                        // the `{stray_words}` tail is declared missing).
                        self.dead =
                            Some(format!("the vision encoder did not start: {}", line.trim()));
                        return Err(format!(
                            "images are unavailable: {}",
                            self.dead.as_deref().unwrap_or("")
                        ));
                    }
                    // `:4225-4231`: `said += 1` counts every stray, only the first
                    // `STRAY_KEEP` (20) print.
                    said += 1;
                    if said <= STRAY_KEEP {
                        eprintln!(
                            "[xestrata] the picture reader printed on its output, not an answer: {}",
                            line.trim().chars().take(200).collect::<String>()
                        );
                    }
                }
            }
        }
        self.child = Some(child);
        self.stdin = Some(stdin);
        self.lines = Some(rx);
        Ok(())
    }

    pub fn max_tokens(&self) -> i64 {
        // `token_limit` is read from the config at `from_config`; kept on the instance
        // only through the section it came from.
        self.limit
    }

    fn min_tokens(&self, limit: i64) -> i64 {
        self.floor.min(if limit > 0 { limit } else { i64::MAX })
    }

    /// `self._stop()` (`:4285`): `QUIT` ends the reader's line loop; `kill` covers a
    /// reader that never answered.
    pub fn quit(&mut self) {
        self.stdin = None;
        if let Some(child) = self.child.as_mut() {
            let _ = child.start_kill();
        }
        self.lines = None;
    }
}

impl Drop for Vision {
    fn drop(&mut self) {
        self.quit();
    }
}

/// `recv` with the oracle's bounded wait: `Some(Some(line))`, `Some(None)` when the
/// reader exited, `None` when the wait timed out (`0` waits for ever).
async fn recv(rx: &mut mpsc::UnboundedReceiver<String>, secs: f64) -> Option<Option<String>> {
    if secs > 0.0 {
        match tokio::time::timeout(Duration::from_secs_f64(secs), rx.recv()).await {
            Ok(v) => Some(v),
            Err(_) => None,
        }
    } else {
        Some(rx.recv().await)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn magic_bytes_pass_through_byte_identical() {
        for (bytes, ext) in [
            (vec![0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3], "jpg"),
            (
                vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 4],
                "png",
            ),
            (vec![b'B', b'M', 1, 2, 3], "bmp"),
            (vec![b'G', b'I', b'F', b'8', b'9', b'a', 1], "gif"),
        ] {
            let (owned, got_ext) = normalize_bytes(&bytes, false).expect("sniffed");
            assert_eq!(got_ext, ext);
            assert_eq!(
                owned.as_ref(),
                bytes.as_slice(),
                "{ext} must not be re-encoded"
            );
        }
    }

    #[test]
    fn webp_reencodes_to_png_with_a_stable_stem() {
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(3, 2, |x, y| {
            image::Rgb([x as u8 * 40, y as u8 * 90, 7])
        }));
        let mut cur = std::io::Cursor::new(Vec::new());
        img.write_to(&mut cur, image::ImageFormat::WebP)
            .expect("webp");
        let webp = cur.into_inner();
        let (owned, ext) = normalize_bytes(&webp, false).expect("decoded");
        assert_eq!(ext, "png");
        assert!(
            owned.starts_with(&[0x89, b'P', b'N', b'G']),
            "not a PNG: {owned:?}"
        );
        // `_cache_key` (`:4402`): `sha256[:32]`.
        let stem = hex_sha32(&owned);
        assert_eq!(stem.len(), 32);
        assert!(stem.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(
            stem,
            hex_sha32(&owned),
            "the stem is the normalized bytes' hash"
        );
    }

    #[test]
    fn combined_path_uses_vision_dir_when_shm_cannot_hold_it() {
        // 1 TiB: `/dev/shm`'s free space cannot beat `2 * nbytes + 16 MiB`.
        let p = combined_path_with(Path::new("/tmp/vision"), 1 << 40, "req-abc123.sve", 4242);
        assert_eq!(p, PathBuf::from("/tmp/vision/req-abc123.sve"));
        // The name itself is `req-<uuid hex[:12]>.sve`.
        let name = request_name();
        assert!(name.starts_with("req-") && name.ends_with(".sve"));
        let hex = &name[4..name.len() - 4];
        assert_eq!(hex.len(), 12, "{name}");
        assert!(hex.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[cfg(unix)]
    #[test]
    fn combined_path_prefers_shm_when_it_has_room() {
        let shm = Path::new("/dev/shm");
        let Some(free) = disk_free(shm) else { return };
        if !(shm.is_dir() && writable(shm)) {
            return;
        }
        let p = combined_path_with(Path::new("/tmp/vision"), 0, "req-abc123.sve", 4242);
        if free > 16 << 20 {
            assert_eq!(
                p,
                PathBuf::from("/dev/shm/xestrata-vision-4242-req-abc123.sve")
            );
        } else {
            assert_eq!(p, PathBuf::from("/tmp/vision/req-abc123.sve"));
        }
    }

    #[test]
    fn work_dir_skips_a_path_with_a_space() {
        let tag = &uuid::Uuid::new_v4().simple().to_string()[..8];
        let base = std::env::temp_dir();
        let spaced = base.join(format!("xestrata-vision spaced {tag}"));
        let plain = base.join(format!("xestrata-vision-plain-{tag}"));
        std::fs::create_dir_all(&spaced).unwrap();
        std::fs::create_dir_all(&plain).unwrap();
        let d = work_dir_from(&spaced, &plain, &base);
        assert!(!d.to_string_lossy().contains(' '), "{d:?}");
        assert!(d.starts_with(&plain), "{d:?} is not under the cwd fallback");
        assert!(d.is_dir());
    }

    #[test]
    fn from_config_notes_the_missing_vision_flag() {
        let cfg = json!({"vision": {"gpu": true, "mode": "gpu", "exe": "x", "mmproj": "m", "model": "d"}});
        let (v, extras) = Vision::from_config(&cfg, &["--port".into(), "8080".into()]);
        assert_eq!(extras, vec!["--vision", "--vram-reserve-mib", "700"]);
        assert!(v.expect("configured").configured);

        // `mode: "dynamic"`: `--vram-reserve-mib 700` is NOT added (`:5537`), but the
        // dynamic `mmproj` patch (`:5540-5549`) adds `--vision-mmproj` with the path
        // resolved against the config's `cwd`, and the section configures no resident
        // reader.
        let cfg = json!({"cwd": "/srv/app", "vision": {"gpu": true, "mode": "dynamic", "exe": "x", "mmproj": "m", "model": "d"}});
        let (v, extras) = Vision::from_config(&cfg, &[]);
        assert_eq!(extras, vec!["--vision", "--vision-mmproj", "/srv/app/m"]);
        assert!(!v.expect("section").configured);

        // No `gpu`: no `--vram-reserve-mib` either.
        let cfg = json!({"vision": {"exe": "x", "mmproj": "m", "model": "d"}});
        let (_, extras) = Vision::from_config(&cfg, &[]);
        assert_eq!(extras, vec!["--vision"]);

        // The flag is already there: nothing to add, no note.
        let cfg = json!({"vision": {"gpu": true, "exe": "x", "mmproj": "m", "model": "d"}});
        let (_, extras) = Vision::from_config(&cfg, &["--vision".into()]);
        assert!(extras.is_empty());
    }

    #[test]
    fn from_config_patches_dynamic_mmproj_args() {
        let cfg = json!({
            "cwd": "/srv/app",
            "vision": {"mode": "dynamic", "mmproj": "mm.gguf", "max_tokens": 512.0, "min_tokens": 64}
        });
        let (_, extras) = Vision::from_config(&cfg, &["--vision".into()]);
        assert_eq!(
            extras,
            vec![
                "--vision-mmproj",
                "/srv/app/mm.gguf",
                // `isinstance(mt, int)`: a JSON float `max_tokens` is skipped.
                "--vision-min-tokens",
                "64"
            ]
        );
    }

    #[tokio::test]
    async fn encode_marks_dead_on_timeout_and_reuses_the_reason() {
        let dir = std::env::temp_dir().join(format!(
            "xv-dead-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // The oracle's ENC-wait timeout (`_encode_normalized:4645-4657`): the reader
        // answers READY, then says nothing, so the bounded `ENC` wait fires (a stub
        // that exits before READY takes the pre-READY `_start_reader` path instead).
        let stub = dir.join("silent-reader.sh");
        std::fs::write(&stub, "#!/bin/sh\necho READY\nexec sleep 60\n").unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&stub, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap();
        let mut v = Vision {
            configured: true,
            gpu: false,
            exe: stub.to_string_lossy().into_owned(),
            mmproj: "".into(),
            model: "".into(),
            dir,
            label: "the CPU encoder".into(),
            timeouts: 0,
            restarts: 0,
            limit: 0,
            floor: 512,
            ready_s: 0.2,
            encode_s: 0.2,
            child: None,
            stdin: None,
            lines: None,
            gpu_pci: None,
            threads: None,
            dead: None,
            needs_restart: false,
            images: HashMap::new(),
            encoded: HashMap::new(),
        };
        v.images.insert("ab12".into(), b"x".to_vec());
        // `line == ""` after `VISION_ENCODE_S`: `_stop("the vision encoder did not
        // answer within %d s")` and `raise ValueError(f"the image could not be read:
        // {self.dead}")` (`:4648-4657`).
        let first = v.encode("ab12").await.expect_err("no ENC answer");
        assert_eq!(
            first,
            "the image could not be read: the vision encoder did not answer within 0 s"
        );
        // `_encode_normalized`'s `_needs_restart` respawn (`:4605-4612`): the timeout
        // dead reason starts a fresh reader for the next request instead of sticking
        // (`:4657-4658`) — the stub says nothing again, so the same reason fires.
        let second = v.encode("ab12").await.expect_err("reader restarted");
        assert_eq!(
            second,
            "the image could not be read: the vision encoder did not answer within 0 s"
        );
        let _ = std::fs::remove_dir_all(&v.dir);
    }

    #[tokio::test]
    async fn not_configured_answers_the_reader_is_not_running() {
        let mut v = Vision {
            configured: false,
            gpu: false,
            exe: "".into(),
            mmproj: "".into(),
            model: "".into(),
            dir: std::env::temp_dir(),
            label: "the CPU encoder".into(),
            timeouts: 0,
            restarts: 0,
            limit: 0,
            floor: 512,
            ready_s: 1.0,
            encode_s: 1.0,
            child: None,
            stdin: None,
            lines: None,
            gpu_pci: None,
            threads: None,
            dead: None,
            needs_restart: false,
            images: HashMap::new(),
            encoded: HashMap::new(),
        };
        assert_eq!(
            v.encode("ab12").await.expect_err("not running"),
            "the picture reader is not running"
        );
    }

    #[test]
    fn data_url_rejects_a_non_data_source() {
        // `:4323`: `http(s)`/`file:` are not ported, but the oracle's fall-through
        // sentence is the answer for them.
        assert_eq!(
            data_url_bytes("https://x/y.png").expect_err("not a data URL"),
            "an image must be a data: URL, an http(s) URL or a local file path"
        );
        assert_eq!(
            data_url_bytes("file:/x/y.png").expect_err("not a data URL"),
            "an image must be a data: URL, an http(s) URL or a local file path"
        );
        let bytes = data_url_bytes("data:image/png;base64,QUJD").expect("data url");
        assert_eq!(bytes, b"ABC");
    }
}
