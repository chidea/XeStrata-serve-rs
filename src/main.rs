// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! xestrata-serve-rs: an axum front end for `xestrata-engine --serve`, a replaceable option
//! for serve/server.py (see README.md for the parity matrix).
//!
//! Usage: `xestrata-serve-rs [-h] [--config xestrata-<model>.json] [--engine <exe>] [options] -- [engine args...]`
//!
//! `--config` reads the setup.py-written JSON (server.py:16127: `exe`, `args`, `cwd`,
//! `tokenizer`, `model_name`, `host`, `port`, `lib_dirs`, `env`); every CLI flag wins over
//! the config, and the config's `args` list the engine command line, like `--engine xestrata
//! --config xestrata-<model>.json` on serve/server.py.

use std::sync::Arc;

use xestrata_serve_rs::engine::Engine;
use xestrata_serve_rs::openai::now_unix;
use xestrata_serve_rs::routes::AppState;
use xestrata_serve_rs::sampling;
use xestrata_serve_rs::textkit::TextKit;
use xestrata_serve_rs::vision;

const USAGE: &str = "\
xestrata-serve-rs: an axum front end for `xestrata-engine --serve`, a replaceable option for serve/server.py.

usage: xestrata-serve-rs [-h] [--config FILE] [options] -- [engine args...]

  -h, --help          this text
  --config FILE       the setup-written JSON (exe, args, cwd, tokenizer, model_name,
                      host, port, lib_dirs, env); every CLI flag wins over it
  --engine EXE        the engine program ('python3 script.py' carries its own leading args)
  --model NAME        the model id /v1/models reports (config: model_name)
  --host HOST         bind address (config: host; default 127.0.0.1)
  --port N            port (config: port; default 8095)
  --api-key KEYS      comma-separated keys, 'none' = open (env: XESTRATA_API_KEY, STRATA_API_KEY)
  --context N         stand-in context when the engine's READY line names none
  --template PATH     the chat template file (default: the tokenizer dir's chat_template.jinja)
  --tokenizer DIR     the tokenizer directory (config: tokenizer; default pack/full/tokenizer)
  --fake              the text kit's fake tokenizer (no vocabulary files read)
  --slot-save-path DIR  directory for POST /slots/0?action=save|restore (config:
                      slot_save_path; a relative path joins the config's \"cwd\")
  --textkit           answer textkit ops (ready/encode/decode/render/head_ids/phase_ids/
                      template_info/parse_open/parse_tokens/parse_finish) as line-delimited
                      JSON on stdin/stdout (for test harnesses); no engine, no HTTP

  -- [args...]        engine arguments appended after the config's 'args'";

/// `os.path.abspath` (the normpath part): drop `.` segments, apply `..` lexically.
fn abspath(p: &std::path::Path) -> std::path::PathBuf {
    let mut out: Vec<std::path::Component<'_>> = Vec::new();
    for c in p.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out.iter().collect()
}

fn take_flag(args: &mut Vec<String>, flag: &str) -> Option<String> {
    match args.iter().position(|a| a == flag) {
        Some(i) => {
            let v = args.get(i + 1).cloned();
            args.drain(i..i + 2);
            v
        }
        None => None,
    }
}

fn take_bool(args: &mut Vec<String>, flag: &str) -> bool {
    match args.iter().position(|a| a == flag) {
        Some(i) => {
            args.remove(i);
            true
        }
        None => false,
    }
}
/// Python's `{value!r}` in the two settings' SystemExit lines (server.py:15942, :15953):
/// a string prints quoted, null prints `None`, a number prints as-is.
fn py_repr(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "None".into(),
        serde_json::Value::String(s) => format!("'{s}'"),
        other => other.to_string(),
    }
}

/// `listen_problem` (server.py:172-196): why the server cannot listen.  Only an address that
/// is taken says "already in use"; anything else (no permission below 1024, an address this
/// PC does not have) says what the OS said.  Linux/macOS keep no reserved port ranges, so the
/// Windows branch's `netsh` hint does not apply to this binary.
fn listen_problem(host: &str, port: u16, e: &std::io::Error) -> String {
    // Linux errnos (the Windows winerror branch stays on the Python side): EADDRINUSE 98,
    // EACCES 13, EADDRNOTAVAIL 99.
    let code = e.raw_os_error().unwrap_or(0);
    if code == 98 {
        return format!(
            "port {port} is already in use - is XeStrata (or another server) already running? \
             Close it, or start this one with a different --port"
        );
    }
    // `Error::strerror` is unstable; `to_string` carries the same OS sentence with the code
    // appended ("Address already in use (os error 98)"), so the suffix is trimmed to mirror
    // Python's `e.strerror`.
    let what = {
        let s = e.to_string();
        match s.strip_suffix(&format!(" (os error {code})")) {
            Some(stripped) => stripped.to_string(),
            None => s,
        }
    };
    let hint = if code == 13 {
        format!(
            "this system does not let XeStrata use port {port}: on Linux and macOS, ports below \
             1024 need administrator rights. Start this one with a different --port, for example 8801"
        )
    } else if code == 99 {
        format!(
            r#"{host} is not an address of this PC: check "host" in the model's xestrata-<model>.json or --host"#
        )
    } else {
        "check --host and --port".to_string()
    };
    format!("cannot listen on {host}:{port}: {what} [{code}]. {hint}")
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print!("{USAGE}\n");
        return Ok(());
    }
    let cli_engine_args = match args.iter().position(|a| a == "--") {
        Some(i) => {
            let rest = args.split_off(i + 1);
            args.pop(); // drop the "--" separator
            rest
        }
        None => vec![],
    };
    let config = take_flag(&mut args, "--config");
    let cfg: serde_json::Value = match &config {
        Some(p) => serde_json::from_reader(std::fs::File::open(p)?).map_err(|e| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{p}: {e}"))
        })?,
        None => serde_json::json!({}),
    };
    let cfg_str = |key: &str| cfg.get(key).and_then(|v| v.as_str()).map(str::to_string);
    let host = take_flag(&mut args, "--host")
        .or_else(|| cfg_str("host"))
        .unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = take_flag(&mut args, "--port")
        .map(|v| v.parse().unwrap_or(8095))
        .or_else(|| cfg.get("port").and_then(|v| v.as_i64()).map(|v| v as u16))
        .unwrap_or(8095);
    let exe = take_flag(&mut args, "--engine")
        .or_else(|| cfg_str("exe"))
        .unwrap_or_else(|| "xestrata-engine".into());
    let model = take_flag(&mut args, "--model")
        .or_else(|| cfg_str("model_name"))
        .unwrap_or_else(|| "xestrata".into());
    // --api-key default=envvars.get("API_KEY") (server.py:16149): XESTRATA_API_KEY, else
    // STRATA_API_KEY; `parse_api_keys` splits commas, `none` means open (server.py:14982/14993).
    let api_key = take_flag(&mut args, "--api-key")
        .or_else(|| std::env::var("XESTRATA_API_KEY").ok())
        .or_else(|| std::env::var("STRATA_API_KEY").ok());
    let api_key = match api_key {
        Some(v) if v.trim().is_empty() => None,
        Some(v) if v.trim().eq_ignore_ascii_case("none") => None,
        Some(v) => {
            let keys: Vec<String> = v
                .split(',')
                .map(|k| k.trim().to_string())
                .filter(|k| !k.is_empty())
                .collect();
            if keys.is_empty() {
                None
            } else {
                Some(keys)
            }
        }
        None => None,
    };
    let context: i64 = take_flag(&mut args, "--context")
        .map(|v| v.parse().unwrap_or(0))
        .unwrap_or(0);
    // Service(fit_max_tokens=True) (server.py:5927, :5935): the config's "fit_max_tokens"
    // clamps max_tokens to the room the prompt leaves; false answers 400 instead.
    let fit_max_tokens = cfg
        .get("fit_max_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    // tool_call_recovery_setting (server.py:15949-15954): anything but true/false stops the start.
    let recovery = cfg
        .get("tool_call_recovery")
        .cloned()
        .unwrap_or(serde_json::Value::Bool(true));
    let tool_call_recovery = match recovery.as_bool() {
        Some(v) => v,
        None => {
            eprintln!(
                "[xestrata] config \"tool_call_recovery\" must be true or false, not {}",
                py_repr(&recovery)
            );
            std::process::exit(1);
        }
    };
    // undeclared_tool_calls_setting (server.py:15936-15945): the config wins over the
    // environment; anything but "text"/"call" stops the start.
    let undeclared = cfg
        .get("undeclared_tool_calls")
        .filter(|v| !v.is_null())
        .cloned()
        .or_else(|| {
            std::env::var("XESTRATA_UNDECLARED_TOOL_CALLS")
                .ok()
                .filter(|s| !s.is_empty())
                .map(serde_json::Value::String)
        })
        .unwrap_or_else(|| serde_json::Value::String("text".into()));
    let undeclared_tool_calls = match undeclared.as_str() {
        Some(v @ ("text" | "call")) => v.to_string(),
        _ => {
            eprintln!(
                "[xestrata] config \"undeclared_tool_calls\" must be \"text\" or \"call\", not {}",
                py_repr(&undeclared)
            );
            std::process::exit(1);
        }
    };
    let template = take_flag(&mut args, "--template");
    // --tokenizer default=pack/full/tokenizer (server.py:16134); the config's "tokenizer"
    // is the pack's tokenizer directory (setup-written).
    let tokenizer = take_flag(&mut args, "--tokenizer")
        .or_else(|| cfg_str("tokenizer"))
        .unwrap_or_else(|| "pack/full/tokenizer".into());
    let fake = take_bool(&mut args, "--fake");
    let textkit = take_bool(&mut args, "--textkit");
    // child_env (server.py:5548-5562): the config's "env" pairs, then "lib_dirs" prepended
    // to LD_LIBRARY_PATH (the intel/llvm libsycl lives there; without it the engine hangs).
    let mut env: Vec<(String, String)> = cfg
        .get("env")
        .and_then(|v| v.as_object())
        .map(|o| o.iter().map(|(k, v)| (k.clone(), v.to_string())).collect())
        .unwrap_or_default();
    let lib_dirs: Vec<String> = cfg
        .get("lib_dirs")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|d| d.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    if !lib_dirs.is_empty() {
        let old = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let mut dirs = lib_dirs;
        if !old.is_empty() {
            dirs.push(old);
        }
        env.push(("LD_LIBRARY_PATH".into(), dirs.join(":")));
    }
    // cfg["args"] is the engine command line (server.py:5240); extra `--` args append.
    let mut engine_args: Vec<String> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|d| d.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    engine_args.extend(cli_engine_args);

    // `engine_args`' `vision` patch (server.py:5528-5549): a config with a `"vision"`
    // section but no `--vision` in its args gets `--vision` (plus `--vram-reserve-mib
    // 700` for `gpu` mode) and the one stderr note; `mode: "dynamic"` adds the silent
    // `--vision-mmproj`/`--vision-max-tokens`/`--vision-min-tokens`. The instance itself
    // never spawns `xestrata-vision` until an image request arrives.
    let (vision, vision_extras) = vision::Vision::from_config(&cfg, &engine_args);
    engine_args.extend(vision_extras);

    // `svc.text_only` (`:17476-17478`): `--device` in `args[:-1]` followed by `cpu` is
    // setup's model without a GPU — it reads text only.
    let text_only = engine_args
        .iter()
        .position(|a| a == "--device")
        .filter(|i| *i < engine_args.len() - 1)
        .filter(|i| engine_args[i + 1] == "cpu")
        .map(|_| {
            "the model runs on the CPU, which reads text only (a GPU reads images)".to_string()
        });

    // The text kit (tokenizer + chat template + output parser) runs in-process: the
    // `serve-rs/textkit.py` sidecar's startup (textkit.py:60-98, deleted with this port)
    // answers its tokenizer-missing/no-template failures on stderr with exit 2.
    let mut kit = if fake {
        TextKit::fake()
    } else {
        match TextKit::new(&tokenizer, template.as_ref()) {
            Ok(k) => k,
            Err(msg) => {
                eprintln!("{}", serde_json::json!({"error": msg}));
                // the deleted sidecar's startup failure exit code (textkit.py:97).
                std::process::exit(2);
            }
        }
    };
    if textkit {
        // The deleted sidecar's main() loop (textkit.py:101-113): one JSON request and
        // one JSON reply per line; `quit` answers {"ok": true} then exits 0; a line that
        // is not JSON answers {"error": "not JSON"}; startup failures exit 2.
        use std::io::{BufRead, Write};
        let stdin = std::io::stdin();
        let mut out = std::io::stdout();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) => l,
                Err(_) => break,
            };
            if line.trim().is_empty() {
                continue;
            }
            let req: serde_json::Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(_) => {
                    writeln!(out, "{}", serde_json::json!({"error": "not JSON"}))?;
                    out.flush()?;
                    continue;
                }
            };
            let quit = req.get("op").and_then(|v| v.as_str()) == Some("quit");
            let reply = kit.handle(&req);
            writeln!(out, "{reply}")?;
            out.flush()?;
            if quit {
                return Ok(());
            }
        }
        return Ok(());
    }

    // "before the minutes of loading: is the port free?" (server.py:16287-16291): the engine
    // child loads the model for minutes and holds 27 GiB; discovering at the end of that that
    // 8095 was taken (a stale run still holding it) reads as "the web UI is unreachable".
    // The same probe binds the listener here and axum::serve reuses it below.
    let listener = match tokio::net::TcpListener::bind((host.as_str(), port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("xestrata-serve-rs: {}", listen_problem(&host, port, &e));
            std::process::exit(2); // ap.error's exit code (server.py:16291)
        }
    };
    let engine = Engine::spawn(&exe, &engine_args, cfg_str("cwd").as_deref(), &env).await?;
    // `slot_save_dir` (server.py:6283-6295): a non-empty string with no control character,
    // `abspath(join(cwd, value))` when relative, `os.makedirs(mode=0o700, exist_ok=True)`,
    // and the result must be a directory; anything else leaves the route at 501.
    let slot_save_path = cfg_str("slot_save_path").and_then(|v| {
        if v.is_empty() || v.chars().any(|c| (c as u32) < 32) {
            return None;
        }
        let joined = if std::path::Path::new(&v).is_absolute() {
            std::path::PathBuf::from(v)
        } else {
            match cfg_str("cwd") {
                Some(d) => std::path::Path::new(&d).join(v),
                None => std::path::PathBuf::from(v),
            }
        };
        let path = abspath(&joined);
        use std::os::unix::fs::DirBuilderExt;
        if std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&path)
            .is_ok()
            && path.is_dir()
        {
            Some(path.to_string_lossy().into_owned())
        } else {
            None
        }
    });
    let version = engine.version.clone();
    let info = engine.info.clone();
    // ctx = engine.max_context (server.py:7777): the READY line's number plans every request;
    // the --context flag only stands in when a stub engine says READY without one.
    let engine_context = if engine.max_context > 0 {
        engine.max_context
    } else {
        context
    };
    // the sampling defaults `StrataEngine.__init__` resolves at startup (server.py:15906
    // sampling_mode, :15783 card_family, :15877 custom_gguf_base_temp) and the sidecar's
    // `_phase_token_ids` (server.py:8206) for the 3-phase sampler FSM. No shared Chat settings
    // file and no MTP-greedy engine flag here, so those layers stay {} / false.
    let sampling_mode = sampling::effective_sampling_mode(&cfg, &serde_json::Value::Null)
        .unwrap_or_else(|msg| {
            eprintln!("{msg}");
            std::process::exit(1);
        });
    let phase_ids = kit.handle(&serde_json::json!({"op": "phase_ids"}));
    sampling::init(sampling::Cfg {
        mode: sampling_mode,
        family: sampling::card_family(&cfg),
        custom_base_temp: sampling::custom_gguf_base_temp(&cfg),
        config: cfg.clone(),
        shared: serde_json::json!({}),
        mtp_greedy: false,
        phase_ids,
    });

    let stop_ids = kit.stop_ids();
    // `_pump`'s `slot_q` mirror (server.py:1634) and the `INFO batch_slots` state: read
    // from `engine` before it moves into its lock.
    let batch = xestrata_serve_rs::batch::BatchState::from_info(&engine.info);
    let slot_rx = engine.slot_rx.clone();
    let state = Arc::new(AppState {
        engine: Arc::new(tokio::sync::Mutex::new(engine)),
        kit: Arc::new(tokio::sync::Mutex::new(kit)),
        model,
        api_key,
        started: now_unix(),
        context: engine_context,
        fit_max_tokens,
        tool_call_recovery,
        undeclared_tool_calls,
        version,
        info: Arc::new(std::sync::Mutex::new(info)),
        busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        last_prompt: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        last_request: Arc::new(tokio::sync::Mutex::new(None)),
        stop_ids,
        live_read: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_total: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_generated: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_first_ms: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_started_ms: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_max_tokens: Arc::new(std::sync::atomic::AtomicI64::new(0)),
        live_prefill_bits: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        vision: vision.map(|v| Arc::new(tokio::sync::Mutex::new(v))),
        text_only,
        batch: Arc::new(tokio::sync::Mutex::new(batch)),
        ctl: Arc::new(tokio::sync::Mutex::new(())),
        // The same Arc queues the pump task fills, so `read_slot_line` waits on a slot
        // without taking the engine lock.
        slot_rx,
        slot_save_path,
    });
    // `Telemetry()` at service start (server.py:5938) + the 5 s `telemetry_sampler`
    // daemon thread (:13583-13594): the `/api-monitor` hardware rings.
    xestrata_serve_rs::hardware::init();
    tokio::spawn(async {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            tick.tick().await;
            xestrata_serve_rs::hardware::loop_tick(&serde_json::Map::new());
        }
    });
    eprintln!(
        "xestrata-serve-rs: http://{host}:{port} (model {})",
        state.model
    );
    axum::serve(listener, xestrata_serve_rs::routes::router(state.clone()))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    // line_process.py shutdown order: QUIT/SIGTERM the engine; the text kit is in-process.
    state.engine.lock().await.shutdown().await;
    Ok(())
}
