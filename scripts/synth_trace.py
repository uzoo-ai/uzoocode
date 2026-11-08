#!/usr/bin/env python3
"""Synthetic bursty trace — offline stand-in for a real captured stream.

Replicates the measured endpoint pattern with a deterministic RNG: bursts of
3–12 chunks of 1–8 chars with intra-burst ``t`` gap 0.0, then a 150ms–3s pause;
~1200 total chars; last row ``finish_reason="stop"``.

Usage: uv run python scripts/synth_trace.py [seed]   (default seed 42)
Writes ``<seed>-burst.jsonl`` using the same row schema as capture.
"""

from __future__ import annotations

import json
import random
import sys

_GOAL_CHARS = 1200


def build(seed: int) -> tuple[str, int]:
    rng = random.Random(seed)
    t = 0.0
    rows: list[dict] = []
    total = 0
    alphabet = "abcdefghijklmnopqrstuvwxyz "
    while total < _GOAL_CHARS:
        burst = rng.randint(3, 12)
        for _ in range(burst):
            n = rng.randint(1, 8)
            text = "".join(rng.choice(alphabet) for _ in range(n))
            rows.append(
                {
                    "t": round(t, 6),
                    "text": text,
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": None,
                }
            )
            total += len(text)
        t += rng.uniform(0.15, 3.0)
    rows[-1]["finish_reason"] = "stop"
    return rows, total


def main(argv: list[str] | None = None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    seed = int(args[0]) if args else 42
    rows, total = build(seed)
    out = f"{seed}-burst.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} chunks ({total} chars, t={rows[-1]['t']:.2f}s) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
