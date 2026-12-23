"""Replay a captured stream trace with identical burst timing (headless).

Sibling to :class:`FauxProvider`: emits the same :class:`StreamChunk` shape the
live provider produces, but from a recorded JSONL trace while sleeping the exact
inter-chunk gaps, so bursty delivery is reproduced deterministically without a
network. The rendered-outcome (visible per-repaint growth) can then be measured
objectively.
"""

from __future__ import annotations

import json
import time
from typing import Iterator

from uzoocode.ai.types import Message, StreamChunk, ToolCall


def read_trace(path: str) -> list[dict]:
    """Read a JSONL trace produced by ``capture_stream``/``synth_trace.py``.

    Raises :class:`ValueError` on a malformed line; empty lines are skipped.
    """
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


class ReplayProvider:
    """Plays recorded chunk rows with the original inter-chunk gap timing."""

    name = "replay"

    def __init__(self, rows: list[dict]) -> None:
        self._rows = rows

    def stream(
        self,
        messages: list[Message],
        *,
        model: str = "",
        tools: list[dict] | None = None,
        timeout: float | None = None,
    ) -> Iterator[StreamChunk]:
        prev = 0.0
        for row in self._rows:
            t = float(row["t"])
            gap = t - prev
            prev = t
            if gap > 0:
                time.sleep(gap)
            yield StreamChunk(
                text=row.get("text", ""),
                reasoning=row.get("reasoning", ""),
                finish_reason=row.get("finish_reason"),
                tool_calls=[
                    ToolCall(
                        id=tc.get("id", ""),
                        name=tc.get("name", ""),
                        arguments=tc.get("arguments", ""),
                    )
                    for tc in row.get("tool_calls", [])
                ],
            )
