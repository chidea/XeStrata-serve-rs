# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run one `serve/test_*.py` file against the Rust `serve.frontend` shim.

Pre-populates `sys.modules` with the pyoracle shim under `serve`,
`serve.frontend` and `frontend` so the test's own imports (and its
`sys.path.insert(0, repo_root)`) resolve to the Rust-backed objects, then
executes the test file as `__main__` (its `unittest.main()` exit code is the
result).

Run:  python3 serve-rs/pyoracle/run_test.py test_tool_corpus.py [tokenizer-dir]
"""
from __future__ import annotations

import importlib.util
import os
import runpy
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent          # serve-rs/pyoracle/
ROOT = HERE.parent.parent                       # repo root

_TEST = sys.argv[1]
if len(sys.argv) > 2:
    os.environ["XESTRATA_TOKENIZER"] = str(Path(sys.argv[2]).resolve())

pkg = types.ModuleType("serve")
pkg.__path__ = [str(HERE / "serve")]
sys.modules["serve"] = pkg

spec = importlib.util.spec_from_file_location("serve.frontend", HERE / "serve" / "frontend.py")
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
sys.modules["serve.frontend"] = mod
spec.loader.exec_module(mod)
sys.modules["frontend"] = mod

sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    sys.argv = [_TEST]  # the test's unittest.main() must not see the runner's args
    runpy.run_path(str(ROOT / "serve" / _TEST), run_name="__main__")
