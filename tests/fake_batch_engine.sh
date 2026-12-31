#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# Batch fixture for src/batch_e2e.rs: `INFO batch_slots=2` before `READY` (the
# `_read_startup_info` fact, server.py:1565 -> `BatchState::from_info`) and one full
# reply per input line - the serialized stdin (`BATCH_FIXTURE_LOG`) is what pins the
# two-request interleaving.
#   GEN  <left> <ids>          solo leg (the first request, `alone`): T/PP, then its
#                              closing DONE - once BATCH_FIXTURE_RELEASE exists - BEFORE
#                              any later BGEN line is answered (the drive's
#                              `stop_when=others()` waits for the next request's BGEN,
#                              :2980-2985). The read loop logs the BGEN line first, so
#                              the test can see the claim on the log and write the
#                              marker; a real engine never lets a later request's
#                              admission `DONE` precede the live GEN leg's own `DONE`,
#                              which is what `flush_gen` preserves on stdout.
#   BGEN <slot> <left> <ids>   slot leg: the admission's partial `DONE` (:2779 "the
#                              admission's DONE is partial until BADM 0 or BDONE",
#                              :3012 `_last_done = None`) + the `BADM <slot> 1` line
#                              (:3005-3008), then `BT <slot>` ids + `BDONE <slot> ...`, a
#                              different token pair / count / finish word per slot so
#                              `_pump`'s per-slot routing (:1634-1638) cannot be satisfied
#                              by a crossed queue. `_apply_bdone` (:2451-2458) only
#                              rewrites an existing `last` dict, so the partial DONE is
#                              what seeds the request's figures.
#   ERR BGEN: ...              refusal (issue #1994): no output; the drive parks the
#                              slot (`_park_slot`, :2542, :3009-3024) and retries.
# Env: BATCH_FIXTURE_LOG (required) appends every line read from stdin, so a test can
# assert the GEN -> BGEN <slot> order; BATCH_FIXTURE_RELEASE gates the solo leg's
# DONE; BATCH_FIXTURE_REFUSE lists slots whose BGEN is refused once.
if [ -z "${BATCH_FIXTURE_LOG:-}" ]; then
    echo "ERR BATCH_FIXTURE_LOG must name the stdin log file" >&2
    exit 1
fi

echo "INFO batch_slots=2"
echo "READY 8192"

refused() {
    case ",${BATCH_FIXTURE_REFUSE:-}," in
        ",$1,") return 0 ;;
        *) return 1 ;;
    esac
}

# The GEN leg's closing DONE, gated on the release marker. A serial read loop must
# NOT block inside the GEN case (the old `while [ ! -e ... ]; do sleep; done`): the
# test writes the marker only after B's `BGEN 0` head is LOGGED, and a loop parked
# in the GEN case can never read - and log - that line. So the GEN case records the
# pending DONE and `flush_gen` emits it (waiting for the marker) right before the
# next BGEN line is answered - keeping the real engine's invariant that the live
# leg's DONE precedes a later request's admission DONE on stdout.
pending_gen=0
flush_gen() {
    if [ "$pending_gen" = 1 ]; then
        while [ ! -e "${BATCH_FIXTURE_RELEASE:-/nonexistent}" ]; do
            sleep 0.05
        done
        printf 'DONE 2 5 0.5 4.0 stop\n'
        pending_gen=0
    fi
}

while IFS= read -r line; do
    printf '%s\n' "$line" >>"$BATCH_FIXTURE_LOG"
    case "$line" in
        QUIT) break ;;
        GEN*)
            # The solo leg's tokens ("ha"); the closing DONE is pending until the
            # marker exists (`flush_gen` before the next answer).
            printf 'T 104\nT 97\nPP 2 5 0.5 4.0\n'
            pending_gen=1
            ;;
        BGEN\ 0\ *)
            flush_gen
            if refused 0; then
                printf 'ERR BGEN: slot 0 refused\n'
            else
                printf 'DONE 1 5 0.5 0.0 stop\nBADM 0 1\nBT 0 104\nBT 0 97\nPP 2 5 0.5 5.0\nBDONE 0 2 stop 5.0\n'
            fi
            ;;
        BGEN\ 1\ *)
            flush_gen
            if refused 1; then
                printf 'ERR BGEN: slot 1 refused\n'
            else
                printf 'DONE 1 5 0.5 0.0 stop\nBADM 1 1\nBT 1 116\nBT 1 101\nPP 4 5 0.5 6.0\nBDONE 1 4 length 6.0\n'
            fi
            ;;
    esac
done
flush_gen
sleep 5
