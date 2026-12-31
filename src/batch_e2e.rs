// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! End-to-end `--batch` drive tests over `tests/fake_batch_engine.sh`: the solo request's
//! `GEN` leg handing its continuation to a `BGEN <slot>` head line (`generate()`' dispatch,
//! server.py:3408-3412, ported at `gen.rs:1137 run_batched`), the per-slot `BT`/`BDONE`
//! accounting (`_pump`'s `slot_q` routing, :1634-1638, and `_read_slot_line`, :2481-2490)
//! and the `ERR BGEN` refusal that parks a slot for a retry (`_park_slot`, :2542,
//! :3009-3024). `batch.rs`'s tests cover those predicates on hand-built `BatchState`s; this
//! file drives live `run_gen` calls through the shared `st.ctl` FIFO, which no unit test
//! can reach.

#[cfg(test)]
mod tests {
    use crate::batch::{self, BatchState};
    use crate::engine::Engine;
    use crate::gen::{self, GenMsg};
    use crate::routes::AppState;
    use crate::textkit::TextKit;
    use serde_json::{json, Value};
    use std::future::Future;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Mutex;

    /// The fixture: `INFO batch_slots=2` before `READY 8192`, then one full reply per line
    /// it reads from stdin. Its serialized stdin log is what pins the request order.
    const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_batch_engine.sh");

    /// An `AppState` over the batch fixture with the engine's own start-up facts:
    /// `BatchState::from_info(&engine.info)` (`self.batch = int(info["batch_slots"])`,
    /// server.py:1565) and `slot_rx: engine.slot_rx.clone()` (`_pump`'s `slot_q` mirror,
    /// :1634-1638) - the two things `chat.rs:749 fake_state` leaves at their non-batch
    /// defaults (`batch_slots = 0`, `slot_rx: Vec::new()`), which would keep `run_gen` on
    /// its single-in-flight path and `read_slot_line` on `SlotLine::Eof`.
    async fn fake_batch_state(env: &[(&str, &str)]) -> Arc<AppState> {
        let env: Vec<(String, String)> = env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let engine = Engine::spawn(FIXTURE, &[], None, &env)
            .await
            .expect("batch fixture engine");
        let info = engine.info.clone();
        let slot_rx = engine.slot_rx.clone();
        let batch = BatchState::from_info(&info);
        Arc::new(AppState {
            engine: Arc::new(Mutex::new(engine)),
            kit: Arc::new(Mutex::new(TextKit::fake())),
            model: "fake".into(),
            api_key: None,
            last_request: Arc::new(Mutex::new(None)),
            started: 0,
            context: 8192,
            fit_max_tokens: true,
            tool_call_recovery: false,
            undeclared_tool_calls: "text".into(),
            version: None,
            info: Arc::new(std::sync::Mutex::new(info)),
            busy: Arc::new(AtomicBool::new(false)),
            last_prompt: Arc::new(AtomicI64::new(0)),
            stop_ids: Vec::new(),
            live_read: Arc::new(AtomicI64::new(0)),
            live_total: Arc::new(AtomicI64::new(0)),
            live_generated: Arc::new(AtomicI64::new(0)),
            live_first_ms: Arc::new(AtomicI64::new(0)),
            live_started_ms: Arc::new(AtomicI64::new(0)),
            live_max_tokens: Arc::new(AtomicI64::new(0)),
            live_prefill_bits: Arc::new(AtomicU64::new(0)),
            vision: None,
            text_only: None,
            batch: Arc::new(tokio::sync::Mutex::new(batch)),
            ctl: Arc::new(tokio::sync::Mutex::new(())),
            slot_rx,
            slot_save_path: None,
        })
    }

    /// A fresh temp directory per test for the fixture's line log and its release marker,
    /// so a leftover file from another test (or another run) cannot satisfy a wait.
    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "xestrata-batch-e2e-{tag}-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// The lines the fixture read from stdin, in the order it read them.
    fn logged(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    /// Polls `cond` (an `async` closure, so it may take a `tokio` lock), bounded so a state
    /// that never arrives FAILS the test instead of hanging the suite (the
    /// `gen::tests::logprobs_drive_releases_held_once` rule).
    async fn wait_until<F, Fut>(what: &str, mut cond: F)
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = bool>,
    {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if cond().await {
                return;
            }
            if tokio::time::Instant::now() >= deadline {
                panic!("timed out waiting for {what}");
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// The index of the first logged line starting with `prefix`.
    fn logged_index(lines: &[String], prefix: &str) -> usize {
        lines
            .iter()
            .position(|l| l.starts_with(prefix))
            .unwrap_or_else(|| panic!("no `{prefix}` line in the engine log: {lines:?}"))
    }

    /// A chat request; `max_new == 1` is what sends it straight to the admit path
    /// (`solo = alone and left > 1`, server.py:2831, ported at `gen.rs:1279`).
    /// `enable_thinking: false` is load-bearing for `push_text`: `tmpl_thinking &&
    /// enable_thinking` (true by default) opens the parse session with
    /// `OutputParser::new(thinking = true)` (`parser.rs:1591-1595`), whose initial state
    /// is `"reasoning"` - the fixture's bare `T`/`BT` ids would then arrive as
    /// `kind:"reasoning"` events and never reach the `"content"` filter.
    fn request(max_new: i64) -> Value {
        json!({
            "model": "fake",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": max_new,
            "chat_template_kwargs": {"enable_thinking": false},
        })
    }

    /// Appends the sidecar reply events of one `Events`/`Finish payload - the parse
    /// session's answer kind is `"content"` (`parser.rs:181-186` `Event::text("content", t)`
    /// through :3064/:3136, the same kind `gen.rs:CallStream::delta` reads), never
    /// `"text"`. `FakeTokenizer`'s ids are bytes, so `[104, 97]` decodes to "ha";
    /// `"reasoning"` is left out so a thinking span cannot inflate the expected string.
    fn push_text(text: &mut String, events: &Value) {
        for e in events.as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
            if e.get("kind").and_then(|v| v.as_str()) == Some("content") {
                text.push_str(e.get("text").and_then(|v| v.as_str()).unwrap_or(""));
            }
        }
    }

    /// Drains one request's `mpsc` receiver to its `Finish`, bounded so a drive that never
    /// reaches `BDONE` FAILS the test instead of hanging the suite: the sidecar text (the
    /// ids the one parse session saw - `FakeTokenizer`'s ids are bytes), the `finish` word
    /// and the `generated` count.
    async fn finish_of(rx: tokio::sync::mpsc::Receiver<GenMsg>) -> (String, String, i64) {
        let got = tokio::time::timeout(Duration::from_secs(10), async move {
            let mut rx = rx;
            let mut finish = None;
            let mut generated = -1;
            let mut text = String::new();
            while let Some(msg) = rx.recv().await {
                match msg {
                    // Today's drive feeds the one parse session per id on EVERY leg:
                    // the control arms call `feed_sidecar` at their `Token` (`gen.rs:907`)
                    // and LP-release (`:916`) lines and the slot phase's `Bt` arm feeds it
                    // too (`gen.rs:1547`), so each `Events` message carries that id's
                    // sidecar text; the `Finish`'s own `events` are the `parse_finish`
                    // flush.
                    GenMsg::Events(events) => push_text(&mut text, &events),
                    GenMsg::Finish {
                        finish: f,
                        events,
                        generated: g,
                        ..
                    } => {
                        push_text(&mut text, &events);
                        finish = Some(f);
                        generated = g;
                    }
                    GenMsg::Error(msg) => panic!("the drive reported an error: {msg}"),
                    // The drive's per-token logprob pair; the finish probe ignores it like
                    // Progress.
                    GenMsg::LpDelta(_) => {}
                    GenMsg::Progress => {}
                }
            }
            (
                finish.unwrap_or_else(|| panic!("the drive closed its channel with no Finish")),
                text,
                generated,
            )
        })
        .await
        .unwrap_or_else(|_| panic!("the drive never sent its Finish line (wedged?)"));
        got
    }

    /// The `GEN` -> `BGEN <slot>` promotion (:2813-2815 + :2954-3027). `run_gen` fans out
    /// to `run_batched` itself (`par = bool(engine.batch or ...)`, :9204), so both calls
    /// share one `st.ctl` FIFO. Note the port's only `STOP` site is `finalize_batch`'s
    /// `cancel()` (:1073-1076): there is no in-leg `stop_when=others()` send, so the
    /// promotion here is the solo leg ending on the engine's own `DONE` and the drive's
    /// next `alone` check finding `slot_busy[0]` set by the second request (:1368-1372).
    #[tokio::test]
    async fn solo_request_continues_on_a_bgen_slot_when_the_next_arrives() {
        let dir = scratch("promote");
        let log = dir.join("engine-lines.log");
        let release = dir.join("release");
        let st = fake_batch_state(&[
            ("BATCH_FIXTURE_LOG", log.to_str().unwrap()),
            ("BATCH_FIXTURE_RELEASE", release.to_str().unwrap()),
        ])
        .await;

        // A: alone (`!any(slot_busy) && waiting == 0`), so its leg goes out as
        // `GEN <left><keys> <ids>` (:2827). The fixture holds that leg's closing `DONE`
        // until the release marker exists, which keeps A inside `batch_control`.
        let rx_a = gen::run_gen(&st, &request(64), None, &[1, 2, 3], "k", Some(64), None)
            .await
            .expect("A run_gen");
        wait_until("A's solo GEN line", || async {
            logged(&log).iter().any(|l| l.starts_with("GEN"))
        })
        .await;

        // B: alone too, but `left > 1` fails at `max_tokens = 1`, so it takes the control
        // lines (`waiting` 1 -> 0 on acquire, :2595-2642) and claims slot 0 - `slot_busy[s]
        // = true` before its `BGEN 0 ...` head reaches the fixture's serial stdin (:2981).
        let rx_b = gen::run_gen(&st, &request(1), None, &[4, 5, 6], "k", Some(1), None)
            .await
            .expect("B run_gen");
        // `slot_busy[s] = true` precedes the `BGEN` head on the fixture's serial stdin
        // (the port sets busy at :1398-1402 before its :1417 send), so the logged line is
        // the deterministic form of the same fact - polling the flag can miss it when a
        // drive ends inside one 10 ms poll, which is what a short admit phase does.
        wait_until("B's `BGEN 0` head line", || async {
            logged(&log).iter().any(|l| l.starts_with("BGEN 0"))
        })
        .await;

        // Let A's solo leg end: the fixture emits `T 104`/`T 97`/`PP`/`DONE ... stop`, and
        // A's next loop sees `alone == false` (`slot_busy[0]`) -> `batch_take_control`
        // blocks on the `st.ctl` B holds until `finalize_batch` releases it (:3176).
        std::fs::write(&release, b"").expect("release marker");

        // A's continuation is admitted on the other slot: `slot_held[0]` now carries B's
        // reply, so `pick_slot`' empty-held rule (server.py:3349-3358) hands it slot 1 and
        // `bgen_head(1, left, leg_keys(...))` (:2168-2174) goes out.
        wait_until("A's promoted BGEN 1 head line", || async {
            logged(&log).iter().any(|l| l.starts_with("BGEN 1"))
        })
        .await;
        let lines = logged(&log);
        assert!(
            logged_index(&lines, "GEN") < logged_index(&lines, "BGEN 0")
                && logged_index(&lines, "BGEN 0") < logged_index(&lines, "BGEN 1"),
            "the solo GEN must precede B's BGEN 0 and A's promoted BGEN 1: {lines:?}"
        );
        let bgen1 = lines[logged_index(&lines, "BGEN 1")].clone();
        assert!(
            bgen1.starts_with("BGEN 1 64"),
            "the BGEN head names its own slot and the request's left: {bgen1:?}"
        );

        // B read slot 0's `BT 0 ...` queue and ended on `BDONE 0 2 stop 5.0`.
        let (finish_b, text_b, generated_b) = finish_of(rx_b).await;
        assert_eq!(text_b, "ha"); // `BT 0 104`, `BT 0 97`
        assert_eq!(finish_b, "stop");
        assert_eq!(generated_b, 2); // `_apply_bdone`' `f[2]` (:2451-2458)

        // A's one parse session saw the solo leg's `T 104`/`T 97` AND slot 1's
        // `BT 1 116`/`BT 1 101`: "ha" + "te". Its `Finish` carries slot 1's `BDONE 1 4
        // length 6.0` word and count plus the solo leg's carry (`batch_carry_leg`'s `g`,
        // :10109-10118) - never slot 0's `BDONE 0`.
        let (finish_a, text_a, generated_a) = finish_of(rx_a).await;
        assert_eq!(text_a, "hate");
        assert_eq!(finish_a, "length");
        assert_eq!(generated_a, 6); // BDONE 1's 4 + the solo leg's 2

        // Both slots went back (`slot_busy[s] = False` + `slot_claims.remove`, :3235-3260).
        let b = st.batch.lock().await;
        assert_eq!(b.slot_busy, vec![false, false]);
        assert!(b.slot_claims.is_empty());
    }

    /// `_pump` routes `BT <slot>`/`BDONE <slot>` to that slot's own queue (:1634-1638) and
    /// the drive reads it with `read_slot_line(slot)` (:2481-2490): each request's `BT` ids
    /// reach only its own receiver, and each `BDONE` ends only its own request. The fixture
    /// names a different token pair, generated count and finish word per slot, so a crossed
    /// queue would show up as swapped text or a swapped finish word.
    #[tokio::test]
    async fn bt_and_bdone_lines_route_to_their_own_slot_request() {
        let dir = scratch("route");
        let log = dir.join("engine-lines.log");
        let st = fake_batch_state(&[("BATCH_FIXTURE_LOG", log.to_str().unwrap())]).await;

        // B claims slot 0 and holds the control lines through its slot phase; C queues on
        // `st.ctl`, then takes the empty slot 1 once B's `finalize_batch` releases both.
        let rx_b = gen::run_gen(&st, &request(1), None, &[1, 2, 3], "k", Some(1), None)
            .await
            .expect("B run_gen");
        // B's claim first (`slot_busy[s] = true` before its `BGEN` head, :1368-1372), so
        // C's drive sees `alone == false` and queues on `st.ctl` instead of taking a solo
        // `GEN` leg of its own - again read off the serialized stdin log, which no 10 ms
        // poll can miss.
        wait_until("B's `BGEN 0` head line", || async {
            logged(&log).iter().any(|l| l.starts_with("BGEN 0"))
        })
        .await;
        let rx_c = gen::run_gen(&st, &request(1), None, &[4, 5, 6], "k", Some(1), None)
            .await
            .expect("C run_gen");

        let (finish_b, text_b, generated_b) = finish_of(rx_b).await;
        assert_eq!(text_b, "ha"); // `BT 0 104`, `BT 0 97`
        assert_eq!(finish_b, "stop"); // `BDONE 0 2 stop 5.0`
        assert_eq!(generated_b, 2);

        let (finish_c, text_c, generated_c) = finish_of(rx_c).await;
        assert_eq!(text_c, "te"); // `BT 1 116`, `BT 1 101`
        assert_eq!(finish_c, "length"); // `BDONE 1 4 length 6.0`
        assert_eq!(generated_c, 4);

        let lines = logged(&log);
        assert!(
            logged_index(&lines, "BGEN 0") < logged_index(&lines, "BGEN 1"),
            "B's slot-0 BGEN must precede C's slot-1 BGEN: {lines:?}"
        );
    }

    /// The `ERR BGEN: ...` refusal (issue #1994): `_ctl_erred` frees the claim,
    /// `_park_slot(s, now + SLOT_PARK_S)` keeps it out of the picks (:2542, :3009-3024) and
    /// the same request's retry sends `BGEN` on another free slot - here slot 1, whose
    /// `BT`/`BDONE` end it.
    #[tokio::test]
    async fn an_err_bgen_refusal_parks_the_slot_and_a_retry_resends_bgen() {
        let dir = scratch("refuse");
        let log = dir.join("engine-lines.log");
        let st = fake_batch_state(&[
            ("BATCH_FIXTURE_LOG", log.to_str().unwrap()),
            ("BATCH_FIXTURE_REFUSE", "0"),
        ])
        .await;
        let t0 = crate::openai::now_unix() as f64;

        let rx = gen::run_gen(&st, &request(1), None, &[1, 2, 3], "k", Some(1), None)
            .await
            .expect("run_gen");
        let (finish, text, generated) = finish_of(rx).await;
        assert_eq!(text, "te"); // the retry's slot: `BT 1 116`, `BT 1 101`
        assert_eq!(finish, "length"); // `BDONE 1 4 length 6.0`
        assert_eq!(generated, 4);

        let lines = logged(&log);
        let first = logged_index(&lines, "BGEN 0");
        let retry = logged_index(&lines, "BGEN 1");
        assert!(
            first < retry,
            "the refused slot's BGEN must precede the retry's on another slot: {lines:?}"
        );

        // `_park_slot` (:2544-2559): the refused slot stays claimed until its deadline, and
        // `reap_parked` has no production caller, so it is still parked when the request
        // finishes. The retry's own slot went back after its `BDONE`.
        let b = st.batch.lock().await;
        assert!(
            b.slot_busy[0],
            "the refused slot must stay busy while parked"
        );
        let until = b.parked_until[0].expect("parked_until deadline");
        assert!(
            until >= t0 && until <= t0 + batch::SLOT_PARK_S + 5.0,
            "parked_until must be the refusal time plus SLOT_PARK_S ({}): {until}",
            batch::SLOT_PARK_S
        );
        assert!(
            !b.slot_busy[1],
            "the retry's slot went back after its BDONE"
        );
    }
}
