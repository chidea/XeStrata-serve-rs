#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# `run_gen` fixture (`gen.rs stop_closer_finish_flushes_streamed_call`): `READY
# 8192`, then per `GEN` the harmony call-document stream - `<|im_start|>user\n`
# (248045, 846, 198) opens the turn, `<tool_call>` (248058) + 198 + `<` `function`
# `=` `bash` `>` (27, 1628, 21402, 956, 29) + 198 + `<` `parameter` `=` `command`
# `>` (27, 15704, 28, 5454, 29) + 198 + `ls` (4577) + 198 + `</` `parameter` `>`
# (510, 15704, 29) + 198 + `</` `function` `>` (510, 1628, 29) + 198 stream the
# call document (`tool_start` + `tool_args` deltas), the `<|im_end|>` closer
# (248046) ends it, `PP`, and a `DONE ... stop` row. The closer's `stop_hit` must
# reach the `Done` branch so the `parse_finish` flush and the `Finish` message
# exist at all (the old `break` skipped both). The trailing `sleep` keeps the
# child alive while the test reads.
echo "READY 8192"
while IFS= read -r line; do
    case "$line" in
        QUIT) break ;;
        GEN*)
            echo "T 248045"
            echo "T 846"
            echo "T 198"
            echo "T 248058"
            echo "T 198"
            echo "T 27"
            echo "T 1628"
            echo "T 21402"
            echo "T 956"
            echo "T 29"
            echo "T 198"
            echo "T 27"
            echo "T 15704"
            echo "T 28"
            echo "T 5454"
            echo "T 29"
            echo "T 198"
            echo "T 4577"
            echo "T 198"
            echo "T 510"
            echo "T 15704"
            echo "T 29"
            echo "T 198"
            echo "T 510"
            echo "T 1628"
            echo "T 29"
            echo "T 198"
            echo "T 248046"
            echo "PP 28 31 10 200"
            echo "DONE 28 31 0.0 10.0 stop"
            ;;
    esac
done
sleep 5
