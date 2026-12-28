# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""`serve.frontend` shim backed by the `xestrata-serve-rs --textkit` sidecar.

`serve-rs/test_pyoracle.py` loads this module under the names `serve.frontend`
and `frontend` before a `serve/test_*.py` file runs, so the same unittest
sources that pin `serve/frontend.py` drive the Rust port instead. Only the
public parser surface the wireable tests import is provided; internal seams
(`OutputParser._hold`, `_track`, `RCALL_MAX`, `HarmonyParser`, `ChatTemplate`,
`serve.server`) have no sidecar op and those files stay on the Python oracle.

The sidecar speaks one JSON request + one JSON reply per line (`src/textkit.rs`
`--textkit` mode); sessions opened by `parse_open` live in the one child
process for the lifetime of the test run. Errors answer `{"error": "..."}` and
are re-raised as the Python exception class the oracle raises (`KeyError: N`,
`IndexError: ...`, else `ValueError`).
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import envvars

_HERE = Path(__file__).resolve().parent.parent.parent  # serve-rs/
_ROOT = _HERE.parent
DEFAULT_TOKENIZER = _ROOT.parent / "XeStrata-data" / "packs" / "iq3_s" / "tokenizer"
# ~/.cargo/config.toml pins build.target-dir = ~/.cargo-target, so `cargo build`
# writes there rather than serve-rs/target; check both layouts.
BIN = next(
    (
        p
        for p in (
            Path.home() / ".cargo-target" / "debug" / "xestrata-serve-rs",
            _HERE / "target" / "debug" / "xestrata-serve-rs",
        )
        if p.exists()
    ),
    _HERE / "target" / "debug" / "xestrata-serve-rs",
)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + "0" * 24)


@dataclass
class Event:
    kind: str
    text: str = ""
    call: ToolCall | None = None


def _raise(error: str) -> None:
    """Re-raise the sidecar's `{"error": "Type: msg"}` text as the oracle's class."""
    for cls in (KeyError, IndexError, OSError, RuntimeError):
        prefix = f"{cls.__name__}: "
        if error.startswith(prefix):
            rest = error[len(prefix):]
            if cls is KeyError:
                raise KeyError(int(rest) if rest.lstrip("-").isdigit() else rest)
            raise cls(rest)
    raise ValueError(error)


class _Kit:
    """One JSONL round trip per call against one long-lived `--textkit` child."""

    def __init__(self) -> None:
        override = envvars.get("XESTRATA_TOKENIZER")
        tokenizer = Path(override) if override else DEFAULT_TOKENIZER
        self._proc = subprocess.Popen(
            [str(BIN), "--textkit", "--tokenizer", str(tokenizer)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self._reply(self._request({"op": "ready"}))  # fail fast if the binary is stale

    def _request(self, req: dict) -> dict:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"the textkit sidecar exited (rc {self._proc.wait()})")
        return json.loads(line)

    def call(self, req: dict) -> dict:
        reply = self._request(req)
        if "error" in reply:
            _raise(reply["error"])
        return reply

    @staticmethod
    def _reply(reply: dict) -> dict:
        if "error" in reply:
            _raise(reply["error"])
        return reply


_kit: _Kit | None = None


def _kit_instance() -> _Kit:
    global _kit
    if _kit is None:
        _kit = _Kit()
    return _kit


def _events(reply: dict) -> list[Event]:
    out = []
    for e in reply.get("events", []):
        call = e.get("call")
        out.append(
            Event(
                kind=e["kind"],
                text=e.get("text", ""),
                call=ToolCall(name=call["name"], arguments=call["arguments"], id=call["id"]) if call else None,
            )
        )
    return out


class OutputParser:
    """`serve/frontend.py:2185` `OutputParser` on the Rust `parse_feed`/`parse_finish` ops."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        reply = _kit_instance().call({
            "op": "parse_open",
            "thinking": thinking,
            "tools": tools,
            "stream_tools": stream_tools,
            "recover": recover,
            "declared_only": declared_only,
            "deferred": deferred,
        })
        self._id = reply["id"]
        self.unread = 0  # `serve/frontend.py:2234`: blocks returned as text, asserted by the corpus test
        self.unread_names = []  # `serve/frontend.py:2235`: the first few undeclared names
        self.notes = []  # `serve/frontend.py:2246`: what was repaired in call arguments

    def feed(self, delta: str) -> list[Event]:
        reply = _kit_instance().call({"op": "parse_feed", "id": self._id, "text": delta})
        self.unread = reply.get("unread", 0)
        self.unread_names = reply.get("unread_names", [])
        self.notes = reply.get("notes", [])
        return _events(reply)

    def finish(self, reason: str | None = None) -> list[Event]:
        reply = _kit_instance().call({"op": "parse_finish", "id": self._id, "reason": reason})
        self.unread = reply.get("unread", 0)
        self.unread_names = reply.get("unread_names", [])
        self.notes = reply.get("notes", [])
        return _events(reply)


class ChatTemplate:
    """`serve/frontend.py:68` `ChatTemplate` on the sidecar's `render_split` op: the
    test's own `serve/test_chat_template.jinja`, not the pack's template."""

    def __init__(self, path=None, *, source: str | None = None) -> None:
        if source is not None:
            raise NotImplementedError("the shim renders a template file, not a source string")
        self._path = str(path)

    def render(self, messages: list[dict], tools: list[dict] | None = None,
               add_generation_prompt: bool = True, **kwargs) -> str:
        kwargs["add_generation_prompt"] = add_generation_prompt
        return _kit_instance().call({
            "op": "render_split", "template": self._path, "messages": messages,
            "tools": tools, "kwargs": kwargs,
        })["prompt"]


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """`serve/frontend.py:801` on the sidecar's `openai_to_messages` op."""
    reply = _kit_instance().call({"op": "openai_to_messages", **req})
    return reply["messages"], reply["tools"], reply["kwargs"]


def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
    """`serve/frontend.py:1056` on the sidecar's `anthropic_to_messages` op."""
    reply = _kit_instance().call({"op": "anthropic_to_messages", **req})
    return reply["messages"], reply["tools"], reply["kwargs"]


def param_end(text: str, final: bool = False, name: str | None = None, hold: bool = True,
              split_repeats: bool = False) -> int:
    return _kit_instance().call({
        "op": "param_end", "text": text, "final": final, "name": name,
        "hold": hold, "split_repeats": split_repeats,
    })["at"]


def call_end(text: str, final: bool = False, hold: bool = True) -> int:
    return _kit_instance().call({"op": "call_end", "text": text, "final": final, "hold": hold})["at"]


def cut_arguments(text: str):
    return _kit_instance().call({"op": "cut_arguments", "text": text})["value"]


def declared_parameters(tools, name):
    names = _kit_instance().call({"op": "declared_parameters", "tools": tools, "name": name})["names"]
    return None if names is None else set(names)


def tool_arguments(raw, declared=None) -> dict:
    return _kit_instance().call({"op": "tool_arguments", "raw": raw, "declared": sorted(declared) if declared else None})["arguments"]


def parse_tool_call(body: str, schema: dict | None = None, notes: list | None = None,
                    recover: bool = False) -> ToolCall:
    reply = _kit_instance().call({"op": "parse_tool_call", "body": body, "schema": schema, "recover": recover})
    if notes is not None:
        notes.extend(reply.get("notes", []))
    call = reply["call"]
    return ToolCall(name=call["name"], arguments=call["arguments"], id=call["id"])

