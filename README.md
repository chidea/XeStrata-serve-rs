# xestrata-serve-rs

Rust [axum](https://github.com/tokio-rs/axum) front end for `xestrata-engine --serve`:
a replaceable option for `serve/server.py` of [XeStrata](https://github.com/MistVVK/XeStrata).

The engine boundary is the documented line protocol (`serve/line_process.py`):
token ids in, token ids out. Text semantics (chat templates, tokenization,
incremental UTF-8 detokenization, output parsing for thinking/tool calls) run
in-process in `src/textkit.rs` (`tokenizer.rs`/`template.rs`/`messages.rs`/
`parser.rs` ported from `serve/frontend.py` and `tools/strata_tokenizer.py`, the
chat template evaluated by minijinja); `tests/golden/*.jsonl` pin the replies the
deleted `serve-rs/textkit.py` sidecar used to answer, so both servers keep one
source of truth for text behavior.

## Build

```sh
cargo build --release  # one cargo at a time (XeStrata AGENTS.md)
cargo test             # unit + golden tests for the pure helpers
```

The binary lands in the shared cargo target dir (`cargo config get
build.target-dir` when `~/.cargo/config.toml` pins one, else `target/`).

## Run

```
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
  --textkit           answer textkit ops (ready/encode/decode/render/head_ids/phase_ids/
                      template_info/parse_open/parse_tokens/parse_finish) as line-delimited
                      JSON on stdin/stdout (for test harnesses); no engine, no HTTP

  -- [args...]        engine arguments appended after the config's 'args'
```

- `--engine` may carry its own arguments (`--engine "python3 fake_engine.py"`);
  `--serve` is inserted automatically, like `StrataEngine.__init__`.
- `--fake` runs the text kit with a byte tokenizer and a fixed template so the
  server can be exercised without a model; the engine stub only needs to print
  `INFO version=...` + `READY` and answer `GEN` with `T`/`DONE` lines
  (`tests/fake_strata_engine.sh`).
- Ctrl-C: graceful HTTP shutdown, then `QUIT`/SIGTERM the engine (10 s grace,
  then kill) — the same order as `line_process.py`.

### Running under systemd

`examples/xestrata-serve-rs.service` is a user-unit template. Two lines matter:

- `Environment="LD_LIBRARY_PATH=..."` — the engine child must load
  `libsycl.so.9` from the project's intel/llvm build
  (`<XeStrata>/.tools/intel-llvm/install/lib`); oneAPI's
  `/opt/intel/oneapi/compiler/latest/lib` ships a different `libsycl.so.9`,
  and loading it hangs the engine at the first GPU operation with no error
  line. A `--config` file's `"lib_dirs"` key does the same prepending
  (`src/main.rs:226-247`); the explicit `Environment=` line is needed when
  running without a config.
- `WorkingDirectory=/home/USER/tools/XeStrata` — pins the engine's CWD (the
  config's `"cwd"`, `server.py:5415`) so the relative `--tokenizer` default
  `pack/full/tokenizer` and the tokenizer dir's `chat_template.jinja` resolve
  against the XeStrata engine path.

```sh
systemctl --user enable --now xestrata-serve-rs.service
```

## Endpoints (parity with serve/server.py)

Implemented routes, as registered in `src/routes.rs`:

| Group | Routes |
|---|---|
| Health / status | `GET /health`, `GET /api/health`, `GET /status`, `GET /v1/status`, `GET /v1/capabilities`, `GET /slots`, `POST /slots/{id}?action=save|restore`, `GET /props` |
| Models | `GET /v1/models`, `GET /v1/models/{id}` |
| Generation | `POST /v1/chat/completions` (template render + encode in-process, `GEN` loop, SSE chunks with `role` first / `reasoning_content` / `tool_calls` / `finish_reason` / `data: [DONE]` / 10 s keep-alive, non-stream body with `usage`, `n` fan-out), `POST /v1/completions` (`prompt` string/string[]/token-ids, `stop` cut, `text_completion` body) |
| Tokenizer | `POST /tokenize`, `POST /detokenize` |
| Anthropic | `POST /v1/messages` (SSE + non-stream), `POST /v1/messages/count_tokens` |
| Responses | `POST /v1/responses`, `POST /v1/responses/compact`, `GET /v1/responses/{id}`, `POST /v1/responses/{id}/cancel` |
| Metrics | `GET /metrics` (JSON), `GET /metrics/prometheus`, `POST /metrics/reset` |
| Web UI | `GET /`, `GET /web/{*rest}`, `GET /fonts/{*rest}`, `GET /api-monitor`, `GET /tool-media/{name}`, `GET /api/requests`, `GET /v1/xestrata/debug/chat` |
| Skills | `GET /v1/skills`, `GET /v1/skills/{name}` |
| Session | `GET /v1/xestrata/session/row_offsets`, `GET /v1/xestrata/replies/{id}`, `POST /v1/xestrata/replies/{id}/cancel`, `POST /v1/xestrata/replies/{id}/ack` |
| LoRA | `GET|POST /v1/lora/models`, `/v1/lora/jobs`, `/v1/lora/jobs/{id}`, `/v1/lora/jobs/{id}/images`, `/captions`, `/register`, `/{kind}/{name}` |
| Videos | `POST /v1/videos`, `/v1/videos/sync`, `/v1/videos/segmentations`, `GET /v1/videos/files`, `/v1/videos/files/{name}`, `/v1/videos/{id}`, `/v1/videos/{id}/content` |
| Translate | `POST /v2/translate`, `GET /v2/languages`, `GET /languages` |
| Images | `POST /v1/images/generations`, `/v1/images/edits`, `/v1/images/upscale`, `/v1/images/segmentations`, `/v1/images/remove-background`, `/v2beta/stable-image/edit/remove-background`, `/v1/images/vectorize`, `/v1/images/controls`, `/v1/images/loras`, `/v1/images/loras/remove`, `/v1/images/loras/fetch/{id}`, `GET /v1/images/files/{name}`, `/v1/images/licenses/{name}` |
| Cache / power | `POST /v1/xestrata/cache/evict`, `POST /v1/vram`, `POST /sleep`, `GET /v1/sleep`, `POST /wake`, `POST /load`, `POST /unload`, `GET|POST /v1/xestrata/conversation-cache/exchange` |
| Web UI data | `GET /settings`, `GET /switcher`, `GET /config`, `GET /skills`, `GET /skills/{name}`, `GET /mcp`, `GET|POST /update` |
| Unknown paths | `{"error":{"message":"Invalid URL (GET /path)"}}` 404, like server.py |
| Auth | `Authorization: Bearer` / `x-api-key`; 401 `{"error":{"type":"authentication_error",...}}`; `/health` stays open |
| Errors | `{"error":{"message","type","param","code"}}` (server.py:11045) |

## Not implemented (use serve/server.py for these)

- `/v1/embeddings` and `/v1/audio/*`: the oracle (`serve/server.py`) exposes
  no such HTTP route — its "embeddings" are the vision `GENI` `.sve` files —
  so there is nothing reference-backed to port; these endpoints are out of
  scope for an oracle-backed port.
- The engine `LP` lines and the `logprobs` response object are ported for
  both modes (`logprobs.content` with the incremental UTF-8 decode and
  `allowed_token_ids` renormalisation): non-stream returns the final object,
  streaming emits `GenMsg::LpDelta` per line so each SSE chunk carries
  `choices[0].logprobs` beside `delta` (`openai_chunks`, server.py:11271-11296).
- `ARENA DROP` and `HELPER` are ported senders with no call site —
  `arena_drop` (`src/cache.rs:207`) and `helper` (`src/cache.rs:230`) — because
  this standalone port carries no `KeptArena` image-unload trigger and no
  `card_lease` multi-card layer; they remain a documented limitation, not
  pending wiring. `SAVE`/`RESTORE` (`session_file`) now has its
  call site: `--slot-save-path DIR` (`main.rs:363` -> `AppState.slot_save_path`)
  gates `POST /slots/{id}?action=save|restore {"filename": NAME}`
  (`routes.rs:slot_action`, server.py:6674-6757) — 501 when the flag is unset or
  the engine runs parallel requests (#465), 400 for a bad slot/action/filename,
  404 when `restore` names no saved file.
- The `--batch` `BGEN` slot state model (`src/batch.rs`: `BGEN`/`BT`/`BDONE`/
  `BADM`/`BSTOP`, `SLOT_PARK_S=2.0`, `BGEN_REFUSALS_MAX=6`) and the async
  `run_batched` drive loop (`src/gen.rs:1277`: the solo leg, the `pick_slot`
  -> `BGEN` -> `BADM` admit, the `BYIELD`-honoured handoff straight into the slot
  phase (`server.py:2896-2900`, never a second `BGEN`), the per-slot `BT`/`BDONE`
  read through `AppState.slot_rx`, and `BSTOP`) are ported, and `Engine::spawn`
  builds one
  slot queue per `INFO batch_slots=N`. `run_gen` now fans out to `run_batched`
  when the engine advertises `batch_slots > 0` (`gen.rs:318`, mirroring
  `par = bool(engine.batch)` at server.py:9204), so a `--batch` engine drives
  every request through the batch loop. The solo-to-batch `STOP`-promotion gate
  (`_may_go_solo`) and per-slot accounting are unit-tested (`batch::tests`);
  and the end-to-end promotion over a fake engine is covered by
  `src/batch_e2e.rs` (`GEN < BGEN 0 < BGEN 1`, the promoted `BGEN 1 64` wire,
  per-slot `BT`/`BDONE` routing, and the `ERR BGEN:` park-and-retry). `stop`
  takes at most 4 strings (`OPENAI_MAX_STOP`). The drive also ports the
  oracle's `EngineNonFinite` (#879): a DONE/BDONE whose finish word is
  `nonfinite` raises at the solo leg (`server.py:2890-2891`), the admission
  continuation (`not cont and _done_finish()`, :3080-3081) or the BDONE
  state-drop (:3126-3130, which clears `slot_held`), and the routes map it to
  the oracle's 503 `server_error` (`except EngineNonFinite`: :13415-13418) —
  test `solo_done_nonfinite_ends_with_the_engine_nonfinite_message`. The
  `admission_pending`/`admission_before` bookkeeping (:2779/:3023/:3074/
  :3123/:3168-3171) is ported with a `last_seq` counter standing in for
  Python's `self.last is not admission_before` identity: while the
  admission's DONE is partial, the final figures zero `generated`/`decode_ms`
  ("a background drain owns the rest", :3185-3187) — untested, the committed
  `tests/fake_batch_engine.sh` cannot leave `phase = Admit` with a
  success-path exit. The yielded handoff also writes
  `slot_held[slot] = prompt[:_yielded[1]]` (:2983-2991). Not ported: the
  oracle's `_bdone_after_eos` path (no counterpart anywhere in `src/`), so
  its `admission_pending = False` clear (:3182) is absent.
- Admission carries a bounded wait (`ADMIT_WAIT_S = 120 s`, no oracle
  constant — this port's safety net): `run_gen` and `batch_take_control`
  return a 503 `overloaded_error` instead of blocking forever on the
  `st.engine`/`st.kit`/`st.ctl` lock a wedged request holds; the drive loop's
  rearm fix (`55c3fb5`) is unchanged.
- `sampling_keys` emits the full oracle list (temperature, top_p, top_k 0..64
  clamp, min_p, penalties + `penalty_last_n=64`, seed, `think_temperature`,
  `no_repeat_ngram_size`, `draft=`, loop/tune/grammar/script/wss/flex,
  `cvec=0|1`).

## Testing

```sh
cargo test                    # unit + golden_parser/messages/template/tokenizer/phase_ids
python3 test_multi_turn.py [tokenizer-dir]   # multi-turn chat-template consistency (real template
                                             # by default: ../XeStrata-data/packs/iq3_s/tokenizer; --fake for hermetic)
python3 test_pyoracle.py [tokenizer-dir]     # replays the parent repo's serve/test_*.py parser
                                             # battery through pyoracle/run_test.py against the Rust port
cargo run --example parse_bench              # parser throughput micro-benchmark
```

`tests/golden/*.jsonl` (`ready`/`encode`/`decode`/`head_ids`/`phase_ids`/
`render`/`template_info`/`messages`/`parse`) pin the sidecar's historical
replies; regenerate them from the Python oracle only when the oracle changes.

## Files

- `src/main.rs` — CLI, `--config` merge, process lifecycle, `axum::serve` + graceful shutdown.
- `src/engine.rs` — `--serve` line-protocol bridge (`READY`, `GEN`, `T`, `PP`,
  `RESUME`, `DONE`, `ERR`, `STOP`, `QUIT`/SIGTERM/kill) and the `LinePeer` client.
- `src/openai.rs` — wire shapes: ids, fingerprint, `sampling_keys`, `stop`/`cut`,
  error bodies, SSE chunk envelope.
- `src/gen.rs` — shared generation drive: `parse_open`/`parse_tokens`/
  `parse_finish` session, typed `GenMsg` stream, client-gone `STOP` handling.
- `src/chat.rs`, `src/completions.rs` — the two generation routes.
- `src/anthropic.rs`, `src/responses.rs` — `/v1/messages` and `/v1/responses` surfaces.
- `src/routes.rs` — router, auth, health/status/models/tokenize handlers.
- `src/textkit.rs` — the in-process text kit: `ready`, `encode`, `decode`,
  `render`, `head_ids`, `phase_ids`, `template_info`, `parse_open`,
  `parse_tokens`, `parse_finish`; `--fake` for hermetic runs.
- `src/tokenizer.rs`, `src/template.rs`, `src/messages.rs`, `src/parser.rs` —
  GGUF/tiktoken tokenizer, minijinja chat template, message normalization, and
  the thinking/tool-call output parser (port of `serve/frontend.py`).
- `src/cache.rs`, `src/metrics.rs`, `src/web.rs`, `src/webui.rs`,
  `src/sidecar.rs`, `src/lora.rs`, `src/videos.rs`, `src/images.rs`,
  `src/translate.rs`, `src/vision.rs` — the engine-control, dashboard,
  web-shell, skills, LoRA, video, image, translation and vision-encoder
  handlers.
- `pyoracle/` — the `serve.frontend` shim that lets the parent repo's
  `serve/test_*.py` unittest sources run against the Rust objects.

## License

LGPL-3.0-or-later (see the `SPDX-License-Identifier` headers). The golden
vectors and the pyoracle shim derive from XeStrata's `serve/` sources.
