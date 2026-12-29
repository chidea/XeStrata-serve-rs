#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# `run_gen` fixture (`chat.rs rejected_tool_calls_*`): `READY 8192`, then per `GEN` the
# FakeTokenizer byte ids of `<tool_call>` + `<function=ghost>` + the `cmd`/`ls`
# parameters + `</parameter>`/`</function>` (73 lines). `CALL_START` sits directly before
# `<function=` (no newline), so the sidecar reads the name (`parser.rs:3284-3290`), and
# `declared_only` (run_gen) rejects the undeclared `ghost`: `unread` 1, `unread_names`
# ["ghost"], the document returned as content text. Then `PP` and a `DONE ... stop` row;
# the trailing `sleep` keeps the child alive while the test reads.
echo "READY 8192"
while IFS= read -r line; do
    case "$line" in
        QUIT) break ;;
        GEN*)
            echo "T 60"
            echo "T 116"
            echo "T 111"
            echo "T 111"
            echo "T 108"
            echo "T 95"
            echo "T 99"
            echo "T 97"
            echo "T 108"
            echo "T 108"
            echo "T 62"
            echo "T 60"
            echo "T 102"
            echo "T 117"
            echo "T 110"
            echo "T 99"
            echo "T 116"
            echo "T 105"
            echo "T 111"
            echo "T 110"
            echo "T 61"
            echo "T 103"
            echo "T 104"
            echo "T 111"
            echo "T 115"
            echo "T 116"
            echo "T 62"
            echo "T 10"
            echo "T 60"
            echo "T 112"
            echo "T 97"
            echo "T 114"
            echo "T 97"
            echo "T 109"
            echo "T 101"
            echo "T 116"
            echo "T 101"
            echo "T 114"
            echo "T 61"
            echo "T 99"
            echo "T 109"
            echo "T 100"
            echo "T 62"
            echo "T 10"
            echo "T 108"
            echo "T 115"
            echo "T 10"
            echo "T 60"
            echo "T 47"
            echo "T 112"
            echo "T 97"
            echo "T 114"
            echo "T 97"
            echo "T 109"
            echo "T 101"
            echo "T 116"
            echo "T 101"
            echo "T 114"
            echo "T 62"
            echo "T 10"
            echo "T 60"
            echo "T 47"
            echo "T 102"
            echo "T 117"
            echo "T 110"
            echo "T 99"
            echo "T 116"
            echo "T 105"
            echo "T 111"
            echo "T 110"
            echo "T 62"
            echo "T 10"
            echo "PP 73 73 10 100"
            echo "DONE 73 73 10.0 100.0 stop"
            ;;
    esac
done
sleep 5
