"""Provider seam — the single plug point for model backends.

Mirrors pi's design: the agent loop never talks to HTTP/providers. It only
invokes a ``stream_fn`` that produces :class:`StreamChunk` events. A concrete
provider (OpenAI-compatible, Anthropic, ...) implements :meth:`Provider.stream`
and is bound into the loop as a plain function in :mod:`uzoocode.ai.models`.
"""

from __future__ import annotations

import json
from typing import Iterator, Protocol

from uzoocode.ai.types import Message, StreamChunk, TextContent, ToolCall


class Provider(Protocol):
    """A model backend: owns auth + model list, normalizes its wire format."""

    name: str

    def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        tools: list[dict] | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream a normalized response for one model request. May raise on transport errors."""
        ...


def to_api_messages(messages: list[Message]) -> list[dict]:
    """Serialize internal :class:`Message` objects to the OpenAI wire shape."""
    out: list[dict] = []
    for m in messages:
        if m.role == "assistant":
            tool_calls = []
            text = ""
            for c in m.content:
                if isinstance(c, TextContent):
                    text += c.text
                elif isinstance(c, ToolCall):
                    tool_calls.append(
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                # dict -> re-encode; raw str is already JSON text.
                                "arguments": (
                                    json.dumps(c.arguments)
                                    if isinstance(c.arguments, dict)
                                    else c.arguments
                                ),
                            },
                        }
                    )
            item: dict = {"role": "assistant", "content": text or None}
            if tool_calls:
                item["tool_calls"] = tool_calls
            out.append(item)
        elif m.role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content}
            )
        elif m.role == "user":
            if isinstance(m.content, list):
                parts = [
                    {"type": "text", "text": c.text}
                    for c in m.content
                    if isinstance(c, TextContent)
                ]
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": "user", "content": m.content})
        else:  # system
            out.append({"role": "system", "content": m.content})
    return out
