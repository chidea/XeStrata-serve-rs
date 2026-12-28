# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""`serve/responses.py` `input_messages` on the `xestrata-serve-rs --textkit` sidecar."""
from __future__ import annotations

from .frontend import _kit_instance


def input_messages(req: dict) -> list[dict]:
    """`serve/responses.py:154` on the sidecar's `input_messages` op."""
    return _kit_instance().call({"op": "input_messages", **req})["messages"]
