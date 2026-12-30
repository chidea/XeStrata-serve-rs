#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# `run_gen` fixture (`gen.rs logprobs_drive_releases_held_once`): `READY 8192`, then
# per `GEN` a `T 104`/`LP` pair (the `LP` arm's release, `_pump` :1658-1661), a
# `T 97` followed by a non-LP `PP` (the :1635-1637 release) and a `DONE ... length`
# row. The drive must release each held `T` exactly once: re-arming `held` on the
# re-injected `EngEvent::Token` ping-pongs `q` forever and wedges the request.
echo "READY 8192"
while IFS= read -r line; do
    case "$line" in
        QUIT) break ;;
        GEN*)
            echo "T 104"
            echo "LP -0.5 104:-0.5"
            echo "T 97"
            echo "PP 2 2 10 200"
            echo "DONE 2 5 0.0 10.0 length"
            ;;
    esac
done
sleep 5
