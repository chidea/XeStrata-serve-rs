// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// The all-keys `sampling_keys` test builds one 22-entry `json!` literal: raise serde_json's
// `json_internal` macro-expansion recursion past the default 128.
#![recursion_limit = "256"]
//! xestrata-serve-rs: an axum front end for `xestrata-engine --serve`, designed as a
//! replaceable option for serve/server.py (see README.md for the parity matrix).
//!
//! The engine boundary is the documented line protocol (serve/line_process.py):
//! token ids in, token ids out. Text semantics (chat templates, tokenization,
//! output parsing) stay in serve/frontend.py via the textkit.py sidecar, so both
//! servers share one source of truth for text behavior.

pub mod anthropic;
pub mod api_monitor;
pub mod batch;
pub mod batch_e2e;
pub mod cache;
pub mod cache_telemetry;
pub mod chat;
pub mod completions;
pub mod debug_chat;
pub mod engine;
pub mod gen;
pub mod hardware;
pub mod images;
pub mod jsonbody;
pub mod lora;
pub mod messages;
pub mod metrics;
pub mod openai;
pub mod parser;
pub mod replies;
pub mod responses;
pub mod routes;
pub mod sampling;
pub mod sidecar;
pub mod template;
pub mod textkit;
pub mod tokenizer;
pub mod translate;
pub mod videos;
pub mod vision;
pub mod web;
pub mod webui;
