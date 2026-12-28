#!/bin/sh
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# `Engine::spawn` fixture (`engine.rs next_skips_unrecognized_lines`): `READY 0`, a
# stray `LP x`, a blank, then `T 5`; the trailing `sleep` keeps the child alive
# while the test reads `T 5`.
echo "READY 0"
echo "LP x"
echo
echo "T 5"
sleep 5
