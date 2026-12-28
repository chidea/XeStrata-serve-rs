#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Replay the `serve/test_*.py` parser battery against the serve-rs Rust port.

Each file below imports only the public oracle surface (`OutputParser`,
`param_end`, `parse_tool_call`, `cut_arguments`, `declared_parameters`,
`tool_arguments`) that `src/textkit.rs` answers as sidecar ops, so the same
unittest sources that pin `serve/frontend.py` run against `xestrata-serve-rs`
through `pyoracle/run_test.py`. Files that subclass `OutputParser` to override
Python internals (`test_parser_hold`, `test_parser_track`,
`test_parser_call_scan`), patch module constants (`test_reasoning_tools`'
`RCALL_MAX`), need unported classes (`HarmonyParser`, `ChatTemplate` +
`serve.server`) or anthropic helpers (`test_tool_addition`) stay on the Python
oracle - the exclusions are deliberate, not silent.

Run:  (cd serve-rs && cargo build) && python3 serve-rs/test_pyoracle.py [tokenizer-dir]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE / "pyoracle" / "run_test.py"
DEFAULT_TOKENIZER = HERE.parent.parent / "XeStrata-data" / "packs" / "iq3_s" / "tokenizer"

# The wireable battery: public-API parser tests only.
TESTS = [
    "test_parser_bare_reasoning_call.py",
    "test_parser_long_values.py",
    "test_parser_markdown_code.py",
    "test_parser_skipped_closer.py",
    "test_parser_stray_backtick.py",
    "test_tool_call_dialect_wrappers.py",
    "test_tool_call_envelope.py",
    "test_tool_call_unclosed.py",
    "test_tool_corpus.py",
    "test_tool_dedup.py",
    "test_tool_name_mcp_member.py",
    "test_tool_name_prefix.py",
    "test_tool_name_space.py",
    "test_tool_opener_misspelt.py",
    "test_value_closer_pair.py",
    "test_cut_arguments.py",
]


def main() -> int:
    tokenizer = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TOKENIZER
    failed = []
    for name in TESTS:
        proc = subprocess.run(
            [sys.executable, str(RUNNER), name, str(tokenizer)],
            capture_output=True,
            text=True,
        )
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        summary = tail[-1] if tail else ""
        ok = proc.returncode == 0
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {summary}")
        if not ok:
            failed.append(name)
            for line in tail[-15:]:
                print(f"        {line}")
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} files green")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
