"""Capture a real provider stream to a JSONL trace for headless replay.

Each captured :class:`StreamChunk` becomes one JSON line sharing the same schema
that :func:`uzoocode.ai.replay.read_trace` consumes, so the recording can be
replayed with identical burst timing to reproduce/benchmark streaming render
behavior without touching the live endpoint.
"""

from __future__ import annotations

import json
import time

from uzoocode.ai.openai_compat import OpenAICompatProvider
from uzoocode.ai.types import Message


def capture_stream(
    base_url: str,
    api_key: str | None,
    model: str,
    out_path: str,
    prompt: str,
    max_seconds: int = 120,
) -> int:
    """Stream one request and append a JSON row per chunk to ``out_path``.

    Rows record seconds-since-start (``t``) so replay preserves burst timing.
    Returns the number of chunks captured. A request error (after the provider's
    own retries) raises :class:`RuntimeError` — a capture must never silently
    succeed empty.
    """
    provider = OpenAICompatProvider(
        base_url=base_url,
        api_key=api_key,
        default_model=model,
    )
    start = time.monotonic()
    count = 0
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            for c in provider.stream([Message.user(prompt)], tools=[]):
                row = {
                    "t": time.monotonic() - start,
                    "text": c.text,
                    "reasoning": c.reasoning,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in c.tool_calls
                    ],
                    "finish_reason": c.finish_reason,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                count += 1
                if time.monotonic() - start > max_seconds:
                    break
        return count
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError(f"capture failed: {exc}") from exc
