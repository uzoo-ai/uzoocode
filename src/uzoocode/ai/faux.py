"""Deterministic fake provider for testing the agent loop without a network.

Emits the same :class:`StreamChunk` shape the vLLM adapter produces, but from a
scripted list of turn responses. Lets M1 verify the whole loop (stream ->
tool calls -> results -> final answer) headless and reproducible.
"""

from __future__ import annotations

from typing import Iterator, Sequence

from uzoocode.ai.types import Message, StreamChunk, ToolCall


class FauxProvider:
    """Plays a script of per-turn chunks regardless of the incoming messages."""

    name = "faux"

    def __init__(self, turns: Sequence[Sequence[StreamChunk]]) -> None:
        self._turns = list(turns)
        self.calls: list[list[Message]] = []

    def stream(
        self,
        messages: list[Message],
        *,
        model: str = "",
        tools: list[dict] | None = None,
        timeout: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.calls.append(messages)
        if self._turns:
            yield from self._turns.pop(0)
        else:
            yield StreamChunk(text="(script exhausted: no further turns)", finish_reason="stop")


def tool_call(id: str, name: str, **arguments) -> StreamChunk:
    """Convenience: a terminal chunk requesting one tool call."""
    return StreamChunk(
        tool_calls=[ToolCall(id=id, name=name, arguments=arguments)],
        finish_reason="tool_calls",
    )


def text(text: str) -> StreamChunk:
    """Convenience: a terminal chunk with a final answer."""
    return StreamChunk(text=text, finish_reason="stop")
