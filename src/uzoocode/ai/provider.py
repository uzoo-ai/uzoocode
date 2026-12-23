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
        timeout: float | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream a normalized response for one model request. May raise on transport errors.

        ``timeout`` overrides the provider's default per-request timeout for
        this call only — use it for cheap auxiliary requests (e.g. the
        unexpected-stop judge) that must never stall a finished run.
        """
        ...


def to_api_messages(messages: list[Message]) -> list[dict]:
    """Serialize internal :class:`Message` objects to the OpenAI wire shape."""
    out: list[dict] = []
    # tool_call_ids whose assistant call we actually emitted (parseable args).
    # A tool result whose paired assistant call was dropped as broken is itself
    # dropped, so we never ship a dangling result that stricter endpoints reject.
    valid_tool_ids: set[str] = set()
    # Providers require the system message (if any) to be the very first message
    # ("System message must be the first message" / DeepSeek: must be at the
    # beginning). Only the first emitted message may carry role="system"; any
    # later system message (e.g. a checkpoint summary persisted by an older
    # /compact) is downgraded to "user" so a resumed session still sends cleanly.
    for m in messages:
        if m.role == "assistant":
            tool_calls = []
            text = ""
            for c in m.content:
                if isinstance(c, TextContent):
                    text += c.text
                elif isinstance(c, ToolCall):
                    if isinstance(c.arguments, dict):
                        args = json.dumps(c.arguments)
                    else:
                        # Raw text is only valid when it already parses as JSON.
                        # A truncated/broken argument (e.g. `{"new": "`) could
                        # never execute anyway and makes the endpoint reject the
                        # whole request (400) — drop the call instead of sending
                        # the poison verbatim.
                        try:
                            json.loads(c.arguments)
                        except (TypeError, ValueError):
                            continue
                        args = c.arguments
                    tool_calls.append(
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": args},
                        }
                    )
                    valid_tool_ids.add(c.id)
            item: dict = {"role": "assistant", "content": text or None}
            if tool_calls:
                item["tool_calls"] = tool_calls
            out.append(item)
        elif m.role == "tool":
            if m.tool_call_id not in valid_tool_ids:
                # The assistant call behind this result was broken/unparseable
                # and dropped above; its result only echoes that parse error, so
                # skip the orphan too.
                continue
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
            # Only the first emitted message may be system; later ones (stray
            # summaries) are sent as user so the payload stays provider-valid.
            role = "system" if not out else "user"
            out.append({"role": role, "content": m.content})
    return out
