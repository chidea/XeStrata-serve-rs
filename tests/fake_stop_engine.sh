#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# `run_gen` fixture (`gen.rs stop_closer_drains_to_done_and_reports_stop`): `READY
# 8192`, then per `GEN` a token burst whose middle id is the pack's `<|im_end|>`
# closer (248046), a `PP`, and a `DONE ... length` row. `run_gen` must drain to that
# `DONE` (the closer's `stop_hit` overrides the word to "stop", server.py:8687)
# instead of `break`ing before it, which left the `DONE` for the NEXT request to
# read as its own. The trailing `sleep` keeps the child alive between the two
# requests the test sends.
echo "READY 8192"
while IFS= read -r line; do
    case "$line" in
        QUIT) break ;;
        GEN*)
            echo "T 104"
            echo "T 248046"
            echo "T 999"
            echo "PP 2 3 10 200"
            echo "DONE 3 5 0.0 10.0 length"
            ;;
    esac
done
sleep 5
