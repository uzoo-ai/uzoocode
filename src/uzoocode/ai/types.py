"""Core data types shared across the provider seam and the agent loop.

Everything here is plain data — no asyncio, no I/O. The provider seam
normalizes each wire format into :class:`StreamChunk`; the agent loop
assembles chunks into assistant messages and drives tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# --- content items -----------------------------------------------------------

@dataclass
class TextContent:
    text: str


@dataclass
class Thinking:
    """Chain-of-thought / reasoning block stored on an assistant message."""

    text: str


@dataclass
class ToolCall:
    """A single tool invocation requested by the model.

    ``arguments`` is a parsed dict when the streamed JSON was valid, else the
    raw argument string (lossless passthrough, matching the OpenAI SDK). The
    agent loop treats a ``str`` as an unparseable call and routes it to a tool
    error result instead of dropping it silently.
    """

    id: str
    name: str
    arguments: "dict[str, Any] | str"


ToolContent = TextContent | Thinking | ToolCall


# --- messages ----------------------------------------------------------------

@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: list[ToolContent] | str
    name: str | None = None          # tool/function name (role == "tool")
    tool_call_id: str | None = None  # ties a tool result back to its call
    metadata: dict = field(default_factory=dict)  # e.g. edit "diff" for the TUI

    @staticmethod
    def system(text: str) -> "Message":
        return Message(role="system", content=text)

    @staticmethod
    def user(text: str) -> "Message":
        return Message(role="user", content=text)

    @staticmethod
    def assistant_text(text: str) -> "Message":
        return Message(role="assistant", content=[TextContent(text)])

    @staticmethod
    def assistant(calls: list[ToolCall], text: str = "", thinking: str = "") -> "Message":
        content: list[ToolContent] = []
        if thinking:
            content.append(Thinking(thinking))
        if text:
            content.append(TextContent(text))
        content.extend(calls)
        return Message(role="assistant", content=content)

    @staticmethod
    def tool_result(
        tool_call_id: str, name: str, content: str, is_error: bool = False,
        metadata: dict | None = None,
    ) -> "Message":
        meta = dict(metadata or {})
        if is_error:
            meta["is_error"] = True
        return Message(
            role="tool", content=content, name=name, tool_call_id=tool_call_id, metadata=meta
        )


# --- usage / metadata --------------------------------------------------------

@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Cached prompt tokens (``prompt_tokens_details.cached_tokens``); None when
    # the endpoint did not report prompt token details. Used for cache-hit rate.
    cached_tokens: int | None = None
    # True once a provider actually reported usage for the stream (so callers
    # can distinguish "no usage in the response" from a zero-token request).
    seen: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class ModelInfo:
    id: str
    name: str = ""
    context_window: int = 128_000


# --- normalized stream chunk (provider -> loop) -----------------------------

@dataclass
class StreamChunk:
    """One normalized event from a provider stream.

    - ``text`` carries assistant text deltas.
    - ``tool_calls`` is emitted once a call's arguments are complete
      (assembled by the adapter; typically at ``finish_reason``).
    - ``finish_reason`` marks the end of one model response (one AssistantMessage).
    - ``usage`` arrives on the terminal chunk where the endpoint reports it.
    """

    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None


    usage: Usage | None = None
