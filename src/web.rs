// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! GET `/` (the web app page), GET `/web/*` (the app's own files, its locales and the
//! vendored KaTeX/mermaid) and GET `/fonts/*` (serve/server.py:11688, :11577, :11562,
//! :11546; the folder whitelist is serve/webfiles.py).
//!
//! The files live in the same on-disk layout as for `serve/server.py` (`ROOT` is its
//! :71, the repo root the server runs from): `serve/web/` for the page and its flat
//! files, `serve/web/locales/` for the translations, `third_party/main/outfit/` for
//! the font, `third_party/main/katex/` and `third_party/main/mermaid/` for the
//! vendored scripts. None of these GET routes checks the API key.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::{Path as AxPath, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use crate::routes::{authorized, deny, json_resp, AppState};

/// `PAGE_CSP` (server.py:769): the chat's svg/html preview is a sandboxed frame; this
/// keeps it from navigating away to a web page (a link or `<meta refresh>` inside a
/// model's html), which no sandbox flag does (serve/web/preview.js).
const PAGE_CSP: &str = "frame-src 'none'";

/// The flat `/web/` files' types (server.py:11580).
fn flat_type(ext: &str) -> Option<&'static str> {
    match ext {
        ".css" => Some("text/css; charset=utf-8"),
        ".js" => Some("text/javascript; charset=utf-8"),
        ".svg" => Some("image/svg+xml"),
        _ => None,
    }
}

/// `webfiles.VENDOR_TYPES` (serve/webfiles.py:31): the KaTeX script, style sheet and fonts only.
fn vendor_type(ext: &str) -> Option<&'static str> {
    match ext {
        ".js" => Some("text/javascript; charset=utf-8"),
        ".css" => Some("text/css; charset=utf-8"),
        ".woff2" => Some("font/woff2"),
        _ => None,
    }
}

/// `os.path.splitext(name)[1]`: `".css"`, or `""` for a leading-dot name like `.css`.
fn splitext_ext(name: &str) -> &str {
    match name.rfind('.') {
        Some(0) => "",
        Some(i) => &name[i..],
        None => "",
    }
}

/// `webfiles.LOCALE.match(name)` (`^/web/locales/(?P<name>[a-z]{2,3}(?:-[A-Z]{2})?\.json)$`):
/// the locale file name for a `/web/locales/` path, or None.
fn locale_name(path: &str) -> Option<&str> {
    let name = path.strip_prefix("/web/locales/")?;
    let stem = name.strip_suffix(".json")?;
    let mut chars = stem.chars();
    let mut letters = 0;
    while let Some(c) = chars.next() {
        if c.is_ascii_lowercase() {
            letters += 1;
            if letters > 3 {
                return None;
            }
        } else {
            if c != '-' || letters < 2 {
                return None;
            }
            let region = chars.as_str();
            if region.len() == 2 && region.chars().all(|c| c.is_ascii_uppercase()) {
                return Some(name);
            }
            return None;
        }
    }
    (letters >= 2).then_some(name)
}

/// The 404 every one of these routes answers for a name it does not serve
/// (`self._json(404, {"error": {"message": "not found"}})`).
fn not_found_body() -> Value {
    json!({"error": {"message": "not found"}})
}

fn not_found() -> Response {
    json_resp(StatusCode::NOT_FOUND, not_found_body())
}

fn bytes_resp(
    body: Vec<u8>,
    ctype: &'static str,
    extra: Option<(&'static str, &'static str)>,
) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    if let Some((name, value)) = extra {
        headers.insert(
            HeaderName::from_static(name),
            HeaderValue::from_static(value),
        );
    }
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len() as u64));
    (StatusCode::OK, headers, body).into_response()
}

/// `GET /fonts/<name>` (server.py:11546): the web app's font (Outfit, OFL 1.1,
/// third_party/main/outfit); only a plain `*.woff2` name, never a path out of that folder.
fn fonts_file(root: &Path, path: &str) -> Option<PathBuf> {
    let name = path.strip_prefix("/fonts/")?;
    if name.contains('/') || name.contains('\\') || !name.ends_with(".woff2") {
        return None;
    }
    let f = root.join("third_party/main/outfit").join(name);
    f.is_file().then_some(f)
}

/// `GET /web/<name>` (server.py:11577): the web app's own flat files (serve/web):
/// styles, script, icon sprite - same origin, no CDN.
fn web_flat_file(root: &Path, path: &str) -> Option<(PathBuf, &'static str)> {
    let name = path.strip_prefix("/web/")?;
    let ext = splitext_ext(name);
    if name.contains('/') || name.contains('\\') || flat_type(ext).is_none() {
        return None;
    }
    let f = root.join("serve/web").join(name);
    f.is_file().then_some((f, flat_type(ext)?))
}

/// `webfiles.subtree_file` (serve/webfiles.py:36): `(file, content type)` for a
/// `/web/locales/` or `/web/vendor/` path, or None when it is not served.
fn subtree_file(root: &Path, path: &str) -> Option<(PathBuf, &'static str)> {
    if path.contains(['\\', ':', '%', '\0']) || path.contains("..") {
        return None;
    }
    if let Some(name) = locale_name(path) {
        let f = root.join("serve/web/locales").join(name);
        return f.is_file().then(|| (f, "application/json; charset=utf-8"));
    }
    if path == "/web/vendor/mermaid/dist/mermaid.min.js" {
        let f = root.join("third_party/main/mermaid/dist/mermaid.min.js");
        return f.is_file().then(|| (f, "text/javascript; charset=utf-8"));
    }
    if let Some(rest) = path.strip_prefix("/web/vendor/katex/") {
        let vendor = root.join("third_party/main/katex");
        let f = vendor.join(rest);
        let ext = f
            .file_name()
            .and_then(|n| n.to_str())
            .map(splitext_ext)
            .unwrap_or("");
        let ctype = vendor_type(ext)?;
        // Python's `f.resolve()` + `f.is_relative_to(vendor)`: no `..`, `\`, `:` or `%`
        // reached here, so canonicalizing both and comparing prefixes mirrors it.
        let (vendor, f) = (vendor.canonicalize().ok()?, f.canonicalize().ok()?);
        if f.starts_with(&vendor) && f.is_file() {
            return Some((f, ctype));
        }
    }
    None
}

/// `do_GET`'s normalization (server.py:11498): `self.path.split("?")[0].rstrip("/")`
/// (`Uri::path()` already dropped the query).
fn request_path(uri: &Uri) -> &str {
    uri.path().trim_end_matches('/')
}

/// `GET /` (server.py:11688): the web app's page, `serve/web/index.html`.
pub async fn index(State(_st): State<Arc<AppState>>, _headers: HeaderMap, uri: Uri) -> Response {
    if request_path(&uri) != "" {
        return not_found();
    }
    match std::fs::read(Path::new("serve/web/index.html")) {
        Ok(body) => bytes_resp(
            body,
            "text/html; charset=utf-8",
            Some(("content-security-policy", PAGE_CSP)),
        ),
        Err(_) => not_found(),
    }
}

/// `GET /api-monitor` (server.py:11687): the API monitor's page, `serve/web/monitor.html` -
/// the same read as `index()`, but Python adds the `PAGE_CSP` header only for `index.html`
/// (`if not path:`), so this page serves without it, and `svc.api_monitor` (the config's
/// `"api_monitor": false` switch, `api_monitor_of` :15297) has no flag in `main.rs` and so
/// stays on, Python's default.
pub async fn api_monitor(
    State(_st): State<Arc<AppState>>,
    _headers: HeaderMap,
    uri: Uri,
) -> Response {
    if request_path(&uri) != "/api-monitor" {
        return not_found();
    }
    match std::fs::read(Path::new("serve/web/monitor.html")) {
        Ok(body) => bytes_resp(body, "text/html; charset=utf-8", None),
        Err(_) => not_found(),
    }
}

/// `[0-9a-f]{64}\.(png|jpg|webp)` (server.py:11526): the tool media's content-addressed name.
fn media_name_ok(name: &str) -> bool {
    let Some((stem, ext)) = name.split_once('.') else {
        return false;
    };
    matches!(ext, "png" | "jpg" | "webp")
        && stem.len() == 64
        && stem
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The extension's media type (server.py:11537): the map the hub's file would be served with;
/// unreachable while no hub stores one, so `tool_media()` only ever reaches the 404.
pub fn media_mime(ext: &str) -> Option<&'static str> {
    match ext {
        ".png" => Some("image/png"),
        ".jpg" => Some("image/jpeg"),
        ".webp" => Some("image/webp"),
        _ => None,
    }
}

/// `GET /tool-media/<name>` (server.py:11523): the MCP hub's stored media file.  This port has
/// no hub and no `hub.media_dir` (`main.rs` has no MCP flags), so like `videos.rs`' `file()`
/// ("This port keeps no `files/` folder"): the name guard is unit-tested and every name -
/// well-formed or not - answers the same 404, as Python's `not hub or not hub.media_dir`
/// branch does.
pub async fn tool_media(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxPath(name): AxPath<String>,
) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    if !media_name_ok(&name) {
        return not_found();
    }
    not_found()
}

/// `GET /web/*` (server.py:11562 and :11577): the locales and the vendored KaTeX or
/// mermaid first, then the app's own flat files; `Cache-Control: no-cache` for all.
pub async fn web(State(_st): State<Arc<AppState>>, _headers: HeaderMap, uri: Uri) -> Response {
    let path = request_path(&uri);
    let found = if path.starts_with("/web/locales/") || path.starts_with("/web/vendor/") {
        subtree_file(Path::new("."), path)
    } else {
        web_flat_file(Path::new("."), path)
    };
    match found {
        Some((f, ctype)) => match std::fs::read(&f) {
            Ok(body) => bytes_resp(body, ctype, Some(("cache-control", "no-cache"))),
            Err(_) => not_found(),
        },
        None => not_found(),
    }
}

/// `GET /fonts/*` (server.py:11546): the web app's font; `Cache-Control: max-age=86400`.
pub async fn fonts(State(_st): State<Arc<AppState>>, _headers: HeaderMap, uri: Uri) -> Response {
    match fonts_file(Path::new("."), request_path(&uri)) {
        Some(f) => match std::fs::read(&f) {
            Ok(body) => bytes_resp(body, "font/woff2", Some(("cache-control", "max-age=86400"))),
            Err(_) => not_found(),
        },
        None => not_found(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `[0-9a-f]{64}\.(png|jpg|webp)` (server.py:11526) and the `.png`/`.jpg`/`.webp` MIME map
    /// (:11537): the guard the absent hub's 404 stands behind.
    #[test]
    fn tool_media_name_guard_and_mime() {
        let hex64 = "a".repeat(64);
        assert!(media_name_ok(&format!("{hex64}.png")));
        assert!(media_name_ok(&format!("{}0.jpg", &hex64[..63])));
        assert!(media_name_ok(&format!("{hex64}.webp")));
        assert!(!media_name_ok("x.png")); // not 64 hex chars
        assert!(!media_name_ok(&format!("{hex64}"))); // no extension
        assert!(!media_name_ok(&format!("{hex64}.gif"))); // not a hub format
        assert!(!media_name_ok(&format!("{hex64}.PNG"))); // upper case is not [0-9a-f]
        assert!(!media_name_ok(&format!("0x{hex64}.png"))); // not fullmatch
        assert_eq!(media_mime(".png"), Some("image/png"));
        assert_eq!(media_mime(".jpg"), Some("image/jpeg"));
        assert_eq!(media_mime(".webp"), Some("image/webp"));
        assert_eq!(media_mime(".gif"), None);
    }

    /// A fixture tree in the repo's on-disk layout, unique per test.
    fn fixture(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("xestrata_web_test_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for sub in [
            "serve/web/locales",
            "third_party/main/outfit",
            "third_party/main/katex/dist/fonts",
            "third_party/main/mermaid/dist",
        ] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        for (name, bytes) in [
            ("serve/web/index.html", b"<html>app</html>".as_slice()),
            ("serve/web/app.css", b"a{}".as_slice()),
            ("serve/web/app.js", b"//app".as_slice()),
            ("serve/web/icon.svg", b"<svg/>".as_slice()),
            ("serve/web/locales/de.json", b"{}".as_slice()),
            ("serve/web/locales/pt-BR.json", b"{}".as_slice()),
            ("third_party/main/outfit/Outfit.woff2", b"wOF2".as_slice()),
            (
                "third_party/main/katex/dist/katex.js",
                b"//katex".as_slice(),
            ),
            (
                "third_party/main/katex/dist/katex.min.css",
                b".k{}".as_slice(),
            ),
            (
                "third_party/main/katex/dist/fonts/KaTeX_Main.woff2",
                b"wOF2".as_slice(),
            ),
            (
                "third_party/main/mermaid/dist/mermaid.min.js",
                b"//m".as_slice(),
            ),
        ] {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        dir
    }

    #[test]
    fn fonts_path_safety() {
        let root = fixture("fonts");
        assert!(fonts_file(&root, "/fonts/Outfit.woff2").is_some());
        assert!(fonts_file(&root, "/fonts/a/b.woff2").is_none()); // never a path out of the folder
        assert!(fonts_file(&root, "/fonts/a\\b.woff2").is_none());
        assert!(fonts_file(&root, "/fonts/app.js").is_none()); // only *.woff2
        assert!(fonts_file(&root, "/web/app.js").is_none()); // not our prefix
        assert!(fonts_file(&root, "/fonts/missing.woff2").is_none());
    }

    #[test]
    fn flat_path_safety() {
        let root = fixture("flat");
        assert!(web_flat_file(&root, "/web/app.css").is_some());
        assert!(web_flat_file(&root, "/web/a/b.css").is_none());
        assert!(web_flat_file(&root, "/web/a\\b.css").is_none());
        assert!(web_flat_file(&root, "/web/..").is_none()); // ext "" is not whitelisted
        assert!(web_flat_file(&root, "/web/.css").is_none()); // splitext: a leading-dot name has no ext
        assert!(web_flat_file(&root, "/web/app.html").is_none()); // only .css/.js/.svg
    }

    #[test]
    fn subtree_rejects_escapes() {
        let root = fixture("subtree");
        assert!(subtree_file(&root, "/web/vendor/katex/../../etc/passwd").is_none()); // ".." anywhere
        assert!(subtree_file(&root, "/web/locales/a..json").is_none());
        assert!(subtree_file(&root, "/web/vendor/katex/dist:katex.js").is_none()); // a colon
        assert!(subtree_file(&root, "/web/vendor/katex/%2e.js").is_none()); // a percent sign
        assert!(subtree_file(&root, "/web/vendor/katex/dist\\katex.js").is_none());
        // a backslash
    }

    #[test]
    fn locale_name_pattern() {
        assert_eq!(locale_name("/web/locales/de.json"), Some("de.json"));
        assert_eq!(locale_name("/web/locales/pt-BR.json"), Some("pt-BR.json"));
        assert_eq!(locale_name("/web/locales/nah.json"), Some("nah.json"));
        assert_eq!(locale_name("/web/locales/d.json"), None); // [a-z]{2,3}
        assert_eq!(locale_name("/web/locales/de-DEP.json"), None); // the region is 2 capitals
        assert_eq!(locale_name("/web/locales/DE.json"), None);
        assert_eq!(locale_name("/web/locales/de.JSON"), None);
    }

    #[test]
    fn content_type_mapping() {
        let root = fixture("types");
        assert_eq!(
            web_flat_file(&root, "/web/app.css").unwrap().1,
            "text/css; charset=utf-8"
        );
        assert_eq!(
            web_flat_file(&root, "/web/app.js").unwrap().1,
            "text/javascript; charset=utf-8"
        );
        assert_eq!(
            web_flat_file(&root, "/web/icon.svg").unwrap().1,
            "image/svg+xml"
        );
        assert_eq!(
            subtree_file(&root, "/web/locales/de.json").unwrap().1,
            "application/json; charset=utf-8"
        );
        assert_eq!(
            subtree_file(&root, "/web/vendor/katex/dist/katex.js")
                .unwrap()
                .1,
            "text/javascript; charset=utf-8"
        );
        assert_eq!(
            subtree_file(&root, "/web/vendor/katex/dist/katex.min.css")
                .unwrap()
                .1,
            "text/css; charset=utf-8"
        );
        assert_eq!(
            subtree_file(&root, "/web/vendor/katex/dist/fonts/KaTeX_Main.woff2")
                .unwrap()
                .1,
            "font/woff2"
        );
        assert_eq!(
            subtree_file(&root, "/web/vendor/mermaid/dist/mermaid.min.js")
                .unwrap()
                .1,
            "text/javascript; charset=utf-8"
        );
        assert_eq!(
            subtree_file(&root, "/web/vendor/katex/dist/katex.png").map(|_| ()),
            None::<()>
        ); // only .js/.css/.woff2
    }

    #[test]
    fn missing_file_404_shape() {
        let root = fixture("missing");
        assert!(subtree_file(&root, "/web/locales/xx.json").is_none()); // not on disk
        assert!(subtree_file(&root, "/web/vendor/mermaid/dist/other.js").is_none()); // only that one script
        assert_eq!(not_found_body(), json!({"error": {"message": "not found"}}));
    }
}
