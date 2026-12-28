// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! The web page's own JSON routes of serve/server.py's `do_GET` (:11497): /settings
//! (:11630), /config (:11666), /switcher (:11674), /skills[/name] (:11678 -> _skills_get
//! :13537), /mcp (:11682) and /update (:11739 -> release_check.py) — what the
//! Monitor/Settings/Skills/About panes poll. The static page files are web.rs; /health,
//! /status, /models, /slots, /props and /metrics are routes.rs and metrics.rs; POST
//! /settings, /switcher, /config and /skills stay on the Python side (POST /update is here,
//! :12249).
//!
//! Fields that need engine-side state this `AppState` does not carry, and the verbatim body
//! the absence mirrors (the same Python branch a flagless `xestrata-serve-rs` start takes):
//! - `svc.shared` (server.py:5952, the POST /settings dict): absent -> `false` and `{}`.
//! - `svc.switcher` (server.py:5983, config `model_switcher` at :16853): absent ->
//!   `{"enabled": false}` (model_switcher :5804-5806); the RPC and its `choices` filter are
//!   not ported.
//! - `svc.config_path` (the run config `xestrata-<model>.json`): absent -> the 404 "this
//!   server was started without a run config" (:13666-13668); `runconfig.view`'s key table
//!   (runconfig.py:128) is the POST /config port's work.
//! - `svc.skills.user_dir` (skills.py:151): absent -> `dir: null`, the built-ins only,
//!   `broken: []`, and every skill `on: true` (`off()` :225-231 reads `<user_dir>/.state.json`).
//! - `svc.mcp` (the started `McpHub`): absent -> `{"servers": [], "tools": 0}` (:11684).
//!   `McpHub::status` (mcp.py:683-697) also names each server's `transport`, which comes from
//!   the config's `url` (`McpServer.kind`, mcp.py:426) — `McpServer.cfg` is private to
//!   sidecar.rs, so the started-hub body lives there, not here.
//! - `Checker.watch` (release_check.py:143-154, the stdout "is out" line every six hours):
//!   not ported; only the page's `/update` answer is.

use std::sync::{Arc, LazyLock, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::Response;
use regex::Regex;
use serde_json::{json, Value};

use crate::openai;
use crate::routes::{authorized, deny, json_resp, AppState};
use crate::sidecar::{py_repr, read_external, Skills};

/// The auth gate every one of these `do_GET` branches runs (`if self._authorized(): ...`) and
/// the 200/404 body, split out so the reply shapes are testable without an `AppState`.
fn gated(allowed: bool, status: StatusCode, body: Value) -> Response {
    if !allowed {
        return deny();
    }
    json_resp(status, body)
}

/// GET /settings (server.py:11630): `{"shared": bool(svc.shared), "defaults": svc.shared}`.
pub fn settings_body(shared: bool, defaults: &Value) -> Value {
    json!({"shared": shared, "defaults": defaults})
}

pub async fn settings(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    // svc.shared is the POST /settings dict (server.py:5952); this AppState has none, so the
    // page sees the never-shared state: falsy, and an empty defaults dict.
    gated(
        authorized(&st, &headers),
        StatusCode::OK,
        settings_body(false, &json!({})),
    )
}

/// GET /switcher (server.py:11674): `model_switcher(svc)` (server.py:5800-5821). Without the
/// config's `model_switcher` URL (`svc.switcher`, :5983/:16853) Python returns exactly this;
/// the RPC to the host's swapper and its `choices`/`port` filter need state AppState lacks.
pub fn switcher_body() -> Value {
    json!({"enabled": false})
}

pub async fn switcher(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    gated(authorized(&st, &headers), StatusCode::OK, switcher_body())
}

/// GET /config (server.py:11666 -> _config_get :13665): without `svc.config_path` the Settings
/// view's key table (`runconfig.view`, runconfig.py:128-148) is never read; this AppState
/// carries no run config, so the 404 names the absence verbatim (:13666-13668).
pub fn config_missing_body() -> Value {
    openai::error_body(
        404,
        "this server was started without a run config",
        None,
        None,
        None,
    )
}

pub async fn config(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    gated(
        authorized(&st, &headers),
        StatusCode::NOT_FOUND,
        config_missing_body(),
    )
}

/// `Skills.listing` (skills.py:237-243): GET /skills's body. `user_dir` is None here (the
/// config names no `skills_dir` for this port), so `dir` is null, `off()` is empty (every
/// skill `on`), `all()` is the built-ins only, and `broken()` (skills.py:204-208, the user's
/// SKILL.md files that do not read) is empty.
pub fn skills_listing(skills: &Skills) -> Value {
    let list: Vec<Value> = skills
        .external_all()
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "description": s.description,
                "builtin": s.builtin,
                "on": true,
                "kind": s.kind(),
                "chars": s.body.chars().count(),
            })
        })
        .collect();
    json!({"dir": null, "skills": list, "broken": []})
}

pub async fn skills(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    gated(
        authorized(&st, &headers),
        StatusCode::OK,
        skills_listing(&Skills::default()),
    )
}

/// GET /skills/<name> (_skills_get :13544-13552): `{"name", "builtin", "on", "text"}`; the
/// 404's `{name!r}` is Python's quoting (`py_repr`). `text` is the built-in's own SKILL.md
/// (skills.py:77's body, front matter and license comment stripped) — a user's skill, whose
/// raw on-disk file `Skills.text` (:245-250) returns, needs the absent `user_dir`.
pub fn skill_body(name: &str, builtin: bool, on: bool, text: &str) -> Value {
    json!({"name": name, "builtin": builtin, "on": on, "text": text})
}

pub fn skill_missing_body(name: &str) -> Value {
    openai::error_body(
        404,
        &format!("no skill named {}", py_repr(name)),
        None,
        None,
        None,
    )
}

pub async fn skills_one(State(st): State<Arc<AppState>>, headers: HeaderMap, uri: Uri) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    // `own_path` (server.py:663) strips the query and trailing "/"s; the name is the rest.
    let path = uri.path().trim_end_matches('/');
    let name = &path["/skills/".len()..];
    let skills = Skills::default();
    let Some(skill) = read_external(&skills.builtin_dir.join(name).join("SKILL.md")).ok() else {
        return gated(true, StatusCode::NOT_FOUND, skill_missing_body(name));
    };
    gated(
        true,
        StatusCode::OK,
        skill_body(&skill.name, skill.builtin, true, &skill.body),
    )
}

/// GET /mcp (server.py:11682-11684): `svc.mcp.status()` (mcp.py:683-697) when the hub
/// started, else this empty body. AppState holds no `McpHub`, so the absence branch — exactly
/// these two keys — is what this port answers.
pub fn mcp_body() -> Value {
    json!({"servers": [], "tools": 0})
}

pub async fn mcp(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    gated(authorized(&st, &headers), StatusCode::OK, mcp_body())
}

// ---------------------------------------------------------------- release_check.py
// GET /update (server.py:11739) and POST /update (:12249): whether a newer XeStrata release
// is out (About > Updates, app.js:1237 loadUpdate). serve/release_check.py's Checker: asked
// at most every six hours (or 60 s forced), the answer kept between checks.

const RELEASES: &str = "https://github.com/MistVVK/XeStrata/releases";
const API: &str = "https://api.github.com/repos/MistVVK/XeStrata/releases/latest"; // drafts and pre-releases are not "latest"
const EVERY_S: u64 = 6 * 3600;
// GitHub allows 60 unauthenticated API requests an hour per address: a button pressed again soon gets the last answer
const FORCE_GAP_S: u64 = 60;

/// The repo root of a run from the XeStrata folder (`WorkingDirectory`): PACKAGED, else
/// CMakeLists.txt (:31-44).
fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(".")
}

/// `current_version` (:31-44): a package's PACKAGED `version`, else CMakeLists.txt's
/// `<STRATA_UPSTREAM_VERSION>-<XESTRATA_REVISION>` as `0.1.43.1-1`; "0" when neither reads.
pub fn current_version() -> String {
    let root = root();
    match std::fs::read_to_string(root.join("PACKAGED")) {
        Ok(text) => serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.get("version")
                    .and_then(|x| x.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "0".to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = match std::fs::read_to_string(root.join("CMakeLists.txt")) {
                Ok(t) => t,
                Err(_) => return "0".to_string(),
            };
            let Some(m) = Regex::new(r#"set\(STRATA_UPSTREAM_VERSION "(\d[\w.-]*)"\)"#)
                .unwrap()
                .captures(&text)
            else {
                return "0".to_string();
            };
            let rev = Regex::new(r"set\(XESTRATA_REVISION (\d+)\)")
                .unwrap()
                .captures(&text)
                .map(|r| r[1].parse::<u64>().unwrap_or(1))
                .unwrap_or(1);
            format!("{}-{}", &m[1], rev)
        }
        Err(_) => "0".to_string(),
    }
}

/// `packaged` (:47-48).
fn packaged() -> bool {
    root().join("PACKAGED").is_file()
}

/// `vtuple` (:55-70): (form, nums, pre, rev) — `1` for the new `<upstream>-<revision>` form
/// (since 2026-10-13), `0` for the earlier dotted form; `pre` `(0, name)` before `(1, "")`.
pub fn vtuple(v: &str) -> Option<(u8, Vec<u64>, (u8, String), u64)> {
    let m = Regex::new(r"^(?:xe|v)?(\d+(?:\.\d+)*)(?:[-~]([A-Za-z][A-Za-z0-9.]*))?(?:-(\d+))?$")
        .unwrap()
        .captures(v.trim())?;
    let nums = m[1]
        .split('.')
        .map(|x| x.parse::<u64>().unwrap_or(0))
        .collect();
    let pre = match m.get(2) {
        Some(g) => (0, g.as_str().to_string()),
        None => (1, String::new()),
    };
    Some(match m.get(3) {
        Some(g) => (1, nums, pre, g.as_str().parse().unwrap_or(0)),
        None => (0, nums, pre, 0),
    })
}

/// `is_newer` (:89-92).
pub fn is_newer(latest: Option<&str>, current: &str) -> bool {
    let (Some(new), Some(cur)) = (latest.and_then(vtuple), vtuple(current)) else {
        return false;
    };
    new > cur
}

/// `how_to_update` (:73-85).
pub fn how_to_update() -> String {
    if packaged() && cfg!(windows) {
        return format!(
            "download the new 7z from {RELEASES}, unpack it into a folder of its own and start xestrata.exe there; the models and settings stay"
        );
    }
    if packaged() {
        return format!(
            "download the new package from {RELEASES} and install it as before (sudo apt install ./<file>.deb or sudo dnf install ./<file>.rpm); the models and settings stay"
        );
    }
    "run ./update.sh in the XeStrata folder".to_string()
}

/// `enabled` (:99-100): `UPDATE_CHECK` unset/empty means "1"; only "0" turns checks off.
pub fn update_check_enabled() -> bool {
    match std::env::var("UPDATE_CHECK") {
        Ok(v) => v.trim() != "0",
        Err(_) => true,
    }
}

/// `fetch_latest`'s failure: an `OSError` (transport) or `ValueError` (a tag that is not a
/// version) — `error_text` (:101-104) wraps either in the page's sentence.
enum FetchError {
    Transport(ureq::Error),
    Body(std::io::Error),
    BadTag(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FetchError::Transport(e) => write!(f, "{e}"),
            FetchError::Body(e) => write!(f, "{e}"),
            FetchError::BadTag(tag) => write!(
                f,
                "the latest release's tag is not a version ({})",
                &tag[..tag.len().min(40)]
            ),
        }
    }
}

/// `fetch_latest` (:94-107): the latest release's `{tag, version, url, published}`.
fn fetch_latest(current: &str) -> Result<Value, FetchError> {
    let rel: Value = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(10))
        .timeout_read(std::time::Duration::from_secs(10))
        .build()
        .get(API)
        .set("Accept", "application/vnd.github+json")
        .set("User-Agent", &format!("xestrata/{current}"))
        .call()
        .map_err(FetchError::Transport)?
        .into_json()
        .map_err(FetchError::Body)?;
    let tag = rel
        .get("tag_name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if vtuple(&tag).is_none() {
        return Err(FetchError::BadTag(tag));
    }
    let mut url = rel
        .get("html_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !url.starts_with("https://github.com/") {
        // the web app links it
        url = format!("{RELEASES}/tag/{tag}");
    }
    let version = Regex::new(r"^(xe|v)")
        .unwrap()
        .replace(&tag, "")
        .to_string();
    Ok(json!({"tag": tag, "version": version, "url": url, "published": rel.get("published_at")}))
}

/// `error_text` (:101-104).
fn error_text(e: &FetchError) -> String {
    format!("GitHub could not be asked ({e})")
}

/// `Checker` (:108-141): the answer kept between checks; one request to GitHub at a time.
struct Checker {
    current: String,
    latest: Option<Value>,
    checked_at: Option<u64>,
    error: Option<String>,
}

static CHECKER: LazyLock<Mutex<Checker>> = LazyLock::new(|| {
    Mutex::new(Checker {
        current: current_version(),
        latest: None,
        checked_at: None,
        error: None,
    })
});

fn checker() -> &'static Mutex<Checker> {
    &CHECKER
}

/// `info` (:133-141) from the kept state.
fn info_body(
    current: &str,
    latest: Option<&Value>,
    checked_at: Option<u64>,
    error: Option<&str>,
) -> Value {
    let version = latest
        .and_then(|l| l.get("version"))
        .and_then(Value::as_str);
    let newer = is_newer(version, current);
    json!({
        "current": current,
        "latest": version,
        "tag": latest.and_then(|l| l.get("tag")),
        "url": latest.and_then(|l| l.get("url")),
        "published": latest.and_then(|l| l.get("published")),
        "newer": newer,
        "checked_at": checked_at.map(|t| t as i64),
        "error": error,
        "automatic": update_check_enabled(),
        "how": newer.then(how_to_update),
        "releases": RELEASES,
    })
}

/// `check` (:119-131): at most every six hours, or now when forced (60 s gap).
fn check(force: bool) -> Value {
    let mut c = checker().lock().unwrap();
    let gap = if force { FORCE_GAP_S } else { EVERY_S };
    let age = c.checked_at.map(|t| now_s().saturating_sub(t));
    if age.is_none_or(|a| a >= gap) {
        match fetch_latest(&c.current) {
            Ok(latest) => {
                c.latest = Some(latest);
                c.error = None;
            }
            Err(e) => c.error = Some(error_text(&e)),
        }
        c.checked_at = Some(now_s());
    }
    info_body(
        &c.current,
        c.latest.as_ref(),
        c.checked_at,
        c.error.as_deref(),
    )
}

fn now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// GET /update (server.py:11739): `check()` when automatic checks are on, else `info()`.
pub async fn update(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let body = if update_check_enabled() {
        tokio::task::spawn_blocking(|| check(false)).await.unwrap()
    } else {
        let c = checker().lock().unwrap();
        info_body(
            &c.current,
            c.latest.as_ref(),
            c.checked_at,
            c.error.as_deref(),
        )
    };
    gated(true, StatusCode::OK, body)
}

/// POST /update (server.py:12249-12253): About's "Check now" — ask GitHub again. The
/// `_control_body()` drain and `_own_page` guard are this port's usual API-key gate
/// (cache.rs:14-16: no web page to guard).
pub async fn update_post(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !authorized(&st, &headers) {
        return deny();
    }
    let body = tokio::task::spawn_blocking(|| check(true)).await.unwrap();
    gated(true, StatusCode::OK, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    async fn body_of(res: Response) -> Value {
        let bytes = axum::body::to_bytes(res.into_body(), 65_536).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }
    /// The repo's own built-in skills: `cargo test` runs with cwd `serve-rs`, where
    /// `Skills::default()`'s relative `serve/skills` (main.rs:77 runs the binary from the repo
    /// root) does not exist, so the fixture names it from the manifest's parent.
    fn repo_skills() -> Skills {
        Skills {
            builtin_dir: std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("serve/skills"),
        }
    }

    #[test]
    fn settings_body_shape() {
        // server.py:11632: a bool for whether anything is shared, the dict itself as defaults
        assert_eq!(
            settings_body(false, &json!({})),
            json!({"shared": false, "defaults": {}})
        );
        assert_eq!(
            settings_body(true, &json!({"temperature": 0.7})),
            json!({"shared": true, "defaults": {"temperature": 0.7}})
        );
    }

    #[test]
    fn switcher_body_is_the_disabled_shape() {
        // model_switcher :5805-5806 with no `svc.switcher` URL
        assert_eq!(switcher_body(), json!({"enabled": false}));
    }

    #[test]
    fn config_missing_message_verbatim() {
        // _config_get :13667's message, word for word
        assert_eq!(
            config_missing_body()["error"]["message"],
            "this server was started without a run config"
        );
    }

    #[test]
    fn skills_listing_shape() {
        // skills.py:239-243: dir null, every built-in on, kind and chars beside the names
        let body = skills_listing(&repo_skills());
        assert_eq!(body["dir"], Value::Null);
        assert_eq!(body["broken"], json!([]));
        let first = body["skills"]
            .get(0)
            .expect("serve/skills has a built-in skill");
        for key in ["name", "description", "builtin", "on", "kind", "chars"] {
            assert!(first.get(key).is_some(), "{key} missing");
        }
        assert_eq!(first["builtin"], json!(true));
        assert_eq!(first["on"], json!(true));
        assert!(first["chars"].is_number());
    }

    #[test]
    fn skill_body_and_404_message() {
        assert_eq!(
            skill_body("pr", true, true, "text"),
            json!({"name": "pr", "builtin": true, "on": true, "text": "text"})
        );
        // f"no skill named {name!r}" (:13548) — Python's repr quoting
        assert_eq!(
            skill_missing_body("nope")["error"]["message"],
            "no skill named 'nope'"
        );
    }

    #[test]
    fn vtuple_orders_the_forms() {
        // release_check.py:55-70: xe0.1.43.1-1 -> (1, (0,1,43,1), (1,""), 1); a pre-release
        // (0, "beta") sorts before (1, ""); the old dotted form takes form 0
        assert_eq!(
            vtuple("xe0.1.43.1-1"),
            Some((1, vec![0, 1, 43, 1], (1, String::new()), 1))
        );
        assert_eq!(
            vtuple("0.2.0~beta-1"),
            Some((1, vec![0, 2, 0], (0, "beta".into()), 1))
        );
        assert_eq!(
            vtuple("0.1.40.2.2"),
            Some((0, vec![0, 1, 40, 2, 2], (1, String::new()), 0))
        );
        assert_eq!(vtuple("not a version"), None);
        // is_newer (:89-92): the new form beats any old form; a pre-release is older
        assert!(is_newer(Some("0.2.0-1"), "0.1.43.1-1"));
        assert!(!is_newer(Some("0.2.0-beta-1"), "0.2.0-1"));
        assert!(!is_newer(Some("0.1.40.2.2"), "0.1.43.1-1"));
        assert!(!is_newer(None, "0.1.43.1-1"));
    }

    #[test]
    fn info_body_is_the_checker_shape() {
        // info() (:133-141): every key the page reads, with the newer-only `how`
        let body = info_body(
            "0.1.43.1-1",
            // the new <upstream>-<revision> form (vtuple form 1) is newer than the old form
            Some(
                &json!({"tag": "xe0.2.0-1", "version": "0.2.0-1", "url": "https://github.com/MistVVK/XeStrata/releases/tag/xe0.2.0-1", "published": "2026-01-01T00:00:00Z"}),
            ),
            Some(123),
            None,
        );
        for key in [
            "current",
            "latest",
            "tag",
            "url",
            "published",
            "newer",
            "checked_at",
            "error",
            "automatic",
            "how",
            "releases",
        ] {
            assert!(body.get(key).is_some(), "{key} missing");
        }
        assert_eq!(body["newer"], json!(true));
        assert_eq!(body["checked_at"], json!(123));
        assert_eq!(body["releases"], RELEASES);
        // an absent check: nulls, newer false, error null
        let body = info_body("0.1.43.1-1", None, None, None);
        assert_eq!(body["latest"], Value::Null);
        assert_eq!(body["newer"], json!(false));
        assert_eq!(body["checked_at"], Value::Null);
        assert_eq!(body["error"], Value::Null);
    }

    #[test]
    fn mcp_body_is_the_absent_hub_shape() {
        // server.py:11684: svc.mcp is None -> exactly these two keys
        assert_eq!(mcp_body(), json!({"servers": [], "tools": 0}));
    }

    #[test]
    fn every_route_answers_401_with_the_shared_shape() {
        let rt = rt();
        rt.block_on(async {
            let want = json!({"error": {"message": "missing or wrong API key", "type": "authentication_error",
                                        "param": null, "code": null}});
            for res in [
                gated(false, StatusCode::OK, settings_body(false, &json!({}))),
                gated(false, StatusCode::OK, switcher_body()),
                gated(false, StatusCode::NOT_FOUND, config_missing_body()),
                gated(false, StatusCode::OK, skills_listing(&Skills::default())),
                gated(false, StatusCode::NOT_FOUND, skill_missing_body("nope")),
                gated(false, StatusCode::OK, mcp_body()),
            ] {
                assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
                assert_eq!(body_of(res).await, want);
            }
        });
    }

    #[test]
    fn gated_routes_carry_their_bodies() {
        let rt = rt();
        rt.block_on(async {
            let res = gated(true, StatusCode::OK, settings_body(false, &json!({})));
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(body_of(res).await, json!({"shared": false, "defaults": {}}));

            let res = gated(true, StatusCode::OK, switcher_body());
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(body_of(res).await, json!({"enabled": false}));

            let res = gated(true, StatusCode::NOT_FOUND, config_missing_body());
            assert_eq!(res.status(), StatusCode::NOT_FOUND);
            assert_eq!(
                body_of(res).await["error"]["message"],
                "this server was started without a run config"
            );

            let res = gated(true, StatusCode::OK, skills_listing(&Skills::default()));
            assert_eq!(res.status(), StatusCode::OK);
            let body = body_of(res).await;
            assert_eq!(body["dir"], Value::Null);
            assert_eq!(body["broken"], json!([]));

            let res = gated(true, StatusCode::NOT_FOUND, skill_missing_body("nope"));
            assert_eq!(res.status(), StatusCode::NOT_FOUND);
            assert_eq!(
                body_of(res).await["error"]["message"],
                "no skill named 'nope'"
            );

            let res = gated(
                true,
                StatusCode::OK,
                skill_body("pr", true, true, "---\nname: pr\n---\nbody"),
            );
            assert_eq!(res.status(), StatusCode::OK);
            let body = body_of(res).await;
            assert_eq!(body["name"], "pr");
            assert_eq!(body["builtin"], json!(true));
            assert_eq!(body["on"], json!(true));
            assert!(body["text"].as_str().unwrap().starts_with("---"));

            let res = gated(true, StatusCode::OK, mcp_body());
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(body_of(res).await, json!({"servers": [], "tools": 0}));
        });
    }
}
