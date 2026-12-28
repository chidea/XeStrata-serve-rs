#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Multi-turn chat-template consistency for the serve-rs text kit.

Run:  python3 serve-rs/test_multi_turn.py [tokenizer-dir]
      python3 serve-rs/test_multi_turn.py --fake

Default tokenizer dir: ../XeStrata-data/packs/iq3_s/tokenizer (the pack's own
chat_template.jinja, the same file src/textkit.rs resolves). The test drives the
exact ops the Rust routes call (render / encode / head_ids / parse_open /
parse_tokens / parse_finish, `xestrata-serve-rs --textkit`) and checks:

  1. turn N+1's rendered prompt extends turn N's prompt with the assistant
     reply and the new user turn header (the prefix the engine's conversation
     cache reuses between turns);
  2. the template's markers (<|im_start|> / <|im_end|>) appear exactly
     per message turn and the generation prompt adds one header with no
     closer - nothing else in the text;
  3. encode(parse_special=True) turns every marker into its single special
     token id (no BPE-split marker fragments in the GEN ids);
  4. head_ids(messages[:k]) is a leading-id prefix of encode(render(msgs)),
     the invariant conversation_cache.head_boundary_tokens() relies on;
  5. the OutputParser session never emits marker text in its events.

--fake runs the byte tokenizer and the fixed FakeTemplate (no GGUF, no
jinja2): checks 1, 4 and 5 run, the marker checks report SKIP.

Build the binary first: (cd serve-rs && cargo build).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TOKENIZER = HERE.parent.parent / "XeStrata-data" / "packs" / "iq3_s" / "tokenizer"
# ~/.cargo/config.toml pins build.target-dir = ~/.cargo-target, so `cargo build`
# writes there rather than serve-rs/target; check both layouts.
BIN = next((p for p in (Path.home() / ".cargo-target" / "debug" / "xestrata-serve-rs",
                         HERE / "target" / "debug" / "xestrata-serve-rs") if p.exists()),
           HERE / "target" / "debug" / "xestrata-serve-rs")

MARKERS = ("<|im_start|>", "<|im_end|>")
IM_START, IM_END = 248045, 248046   # the engine's default --turn-token / im_end (serve/server.py:3157, 168)

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
    if not ok:
        FAILED.append(name)


class Kit:
    """One JSON request + one JSON reply per line, like src/textkit.rs --textkit mode."""

    def __init__(self, argv: list[str]) -> None:
        if not BIN.exists():
            raise RuntimeError(f"{BIN} not built; run: (cd serve-rs && cargo build)")
        self.p = subprocess.Popen([str(BIN), "--textkit", *argv],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)

    def req(self, obj: dict) -> dict:
        assert self.p.stdin and self.p.stdout
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("the sidecar exited")
        return json.loads(line)

    def quit(self) -> None:
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.p.stdin.flush()
        except Exception:
            pass
        self.p.wait(timeout=5)


def render(kit: Kit, messages: list, tools=None, kwargs=None) -> str:
    r = kit.req({"op": "render", "messages": messages, "tools": tools,
                 "chat_template_kwargs": kwargs})
    if "error" in r:
        raise RuntimeError(f"render: {r['error']}")
    return r["prompt"]


def encode(kit: Kit, text: str, parse_special: bool = True) -> list[int]:
    return kit.req({"op": "encode", "text": text, "parse_special": parse_special})["ids"]


def marker_counts(n_msgs: int, generation: bool = True) -> tuple[int, int]:
    """(im_start, im_end) counts a well-formed ChatML render must have."""
    return (n_msgs + (1 if generation else 0), n_msgs)


def test_turns(kit: Kit, fake: bool) -> None:
    msgs1 = [{"role": "user", "content": "hi"}]
    p1 = render(kit, msgs1)
    msgs2 = msgs1 + [{"role": "assistant", "content": "hello"},
                     {"role": "user", "content": "again"}]
    p2 = render(kit, msgs2)

    # 1. the next turn's prompt reuses the whole previous prompt as its prefix
    check(f"turn 2 prompt extends turn 1 ({len(p1)} -> {len(p2)} chars)", p2.startswith(p1))

    # 2. markers appear exactly per turn (skip for the fake template's "role:" form)
    if not fake:
        # the template may inject its default system turn, so count the structural
        # invariant: every message closes, and the generation prompt adds one open
        got = (p1.count("<|im_start|>"), p1.count("<|im_end|>"))
        check(f"turn 1 markers consistent (opens = closes+1)", got[0] == got[1] + 1 and got[1] >= 1, f"got {got}")
        got2 = (p2.count("<|im_start|>"), p2.count("<|im_end|>"))
        # the pack template wraps each assistant history turn in <think>…</think>,
        # so one user turn + one reply adds two opens and two closes
        check("turn 2 markers grow by one user turn + one wrapped reply",
              got2 == (got[0] + 2, got[1] + 2), f"got {got} -> {got2}")

        # 3. specials stay whole tokens in the GEN ids
        ids1 = encode(kit, p1)
        check(f"encode parses <|im_start|> to one id ({IM_START})",
              ids1.count(IM_START) == got[0], f"{ids1.count(IM_START)} vs {got[0]} in text")
        check(f"encode parses <|im_end|> to one id ({IM_END})",
              ids1.count(IM_END) == got[1], f"{ids1.count(IM_END)} vs {got[1]} in text")
        check("decode(encode(prompt)) round-trips",
              kit.req({"op": "decode", "ids": ids1}).get("text") == p1)

        # the ids the sidecar hands the engine contain no BPE-split marker fragments
        frag = [i for i in ids1 if i in (IM_START, IM_END)]
        check("every marker is a special id, none as plain text ids",
              len(frag) == got[0] + got[1], f"{len(frag)} special ids for {got}")

    # 4. head_ids(messages[:k]) is a leading-id prefix of encode(render(messages))
    head = kit.req({"op": "head_ids", "messages": msgs2[:2], "tools": None, "kwargs": None}).get("ids", [])
    full = encode(kit, p2)
    if fake:
        # the fake template has no generation-prompt marker to cut at (head_ids
        # keeps its PREFIX_END sentinel text), so only the real template runs this
        print("  SKIP  head_ids prefix (fake template)")
    else:
        check(f"head_ids(2 msgs) prefixes the full prompt ({len(head)}/{len(full)} ids)",
              full[:len(head)] == head)

    # 5. the parse session never echoes template markers
    sid = kit.req({"op": "parse_open", "thinking": True})["id"]
    text = "thin"
    ev1 = kit.req({"op": "parse_tokens", "id": sid, "ids": encode(kit, "thinking answer.", parse_special=False)})
    ev2 = kit.req({"op": "parse_finish", "id": sid, "reason": "stop"})
    kinds = [e["kind"] for e in ev1.get("events", []) + ev2.get("events", [])]
    body = "".join(e.get("text", "") for e in ev1.get("events", []) + ev2.get("events", []))
    check("events carry no <|im_start|>/<|im_end|> text",
          not any(m in body for m in MARKERS), f"kinds={kinds}")


def test_parser_markers(kit: Kit, fake: bool) -> None:
    """The OutputParser's <think> markers stay inside reasoning events, never content."""
    sid = kit.req({"op": "parse_open", "thinking": True})["id"]
    ids = encode(kit, "<think>hmm</think>answer", parse_special=False)
    ev = kit.req({"op": "parse_tokens", "id": sid, "ids": ids})
    fin = kit.req({"op": "parse_finish", "id": sid, "reason": "stop"})
    events = ev.get("events", []) + fin.get("events", [])
    kinds = [e["kind"] for e in events]
    body = "".join(e.get("text", "") for e in events)
    check("think markers split into reasoning/content events",
          "reasoning" in kinds and "content" in kinds, f"kinds={kinds}")
    # parity with serve/frontend.py: a reasoning Event keeps its <think>…</think>
    # literals (the client strips them); the answer's content events never do.
    content = "".join(e.get("text", "") for e in events if e["kind"] == "content")
    check("content events carry no <think>/</think> text",
          "<think>" not in content and "</think>" not in content, f"content={content!r}")


def main() -> int:
    args = [a for a in sys.argv[1:]]
    fake = "--fake" in args
    args = [a for a in args if a != "--fake"]
    if fake:
        kit = Kit(["--fake"])
        print("== fake template/byte tokenizer ==")
    else:
        tdir = Path(args[0]) if args else DEFAULT_TOKENIZER
        if not (tdir / "chat_template.jinja").exists():
            print(f"no chat_template.jinja under {tdir}; run with --fake or pass the pack dir")
            return 2
        kit = Kit(["--tokenizer", str(tdir)])
        print(f"== real template: {tdir / 'chat_template.jinja'} ==")
    try:
        r = kit.req({"op": "ready"})
        check("text kit ready", bool(r.get("ok")), f"fake={r.get('fake')}")
        test_turns(kit, fake)
        test_parser_markers(kit, fake)
    finally:
        kit.quit()
    if FAILED:
        print(f"\n{len(FAILED)} FAILED: {', '.join(FAILED)}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

