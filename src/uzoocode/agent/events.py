"""Agent event lifecycle — the UI/lifecycle contract, mirroring pi's AgentEvent.

Events are plain objects the loop emits through a :class:`Sink`. This keeps the
agent loop decoupled from both transport (provider) and presentation (TUI): the
TUI renders events, it never reaches into loop state.
"""

from __future__ import annotations

import queue
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from uzoocode.ai.types import Message, Usage


@dataclass
class AgentStart:
    model: str = ""
    turn_limit: int = 0


@dataclass
class TurnStart:
    turn: int = 0


@dataclass
class MessageStart:
    pass


@dataclass
class MessageDelta:
    text: str = ""


@dataclass
class MessageReasoning:
    """Streamed chain-of-thought / thinking text (rendered dim italic in the TUI)."""

    text: str = ""


@dataclass
class MessageEnd:
    pass


@dataclass
class ToolExecutionStart:
    tool_call_id: str = ""
    name: str = ""
    arguments: Any = None


@dataclass
class ToolExecutionEnd:
    tool_call_id: str = ""
    name: str = ""
    result: str = ""
    is_error: bool = False
    duration_s: float = 0.0
    metadata: dict = field(default_factory=dict)


@dataclass
class UsageReport:
    usage: Usage = field(default_factory=Usage)
    # Exact prompt size of THIS request as reported by the endpoint
    # (``prompt_tokens`` of the last usage chunk), or None when the endpoint
    # didn't report it. The context indicator prefers it over the transcript
    # scan so live stats include in-flight growth (thinking, tool results).
    request_prompt_tokens: int | None = None


@dataclass
class TurnEnd:
    pass


@dataclass
class MessageCommitted:
    """One or more finalized transcript messages persisted to the session store.

    Emitted by the agent loop each time it appends messages to the transcript,
    so consumers can persist incrementally instead of only at ``AgentEnd``
    (which would lose in-flight turns when the UI quits mid-run).
    """

    messages: list[Message] = field(default_factory=list)


@dataclass
class AgentEnd:
    finish_reason: str = ""
    turns: int = 0
    total_usage: Usage = field(default_factory=Usage)
    error: str = ""  # human-readable message when finish_reason == "error"
    # Machine-readable error kind for finish_reason="error" ("" when none).
    # "context_overflow" means the provider rejected the request as exceeding
    # the context window — consumers compact the transcript and retry.
    error_kind: str = ""


@dataclass
class JudgeResult:
    """Outcome of an unexpected-stop judge call, surfaced for the UI/log.

    ``verdict`` is True (unexpected stop → nudged), False (genuine completion),
    or None (judge call failed — treated as completion). ``message_tail`` is
    the classified assistant text in full (the TUI renders its tail; the store
    persists it whole), ``answer`` the judge's raw reply, and ``question`` the
    exact classifier prompt that was sent (for post-hoc audit).
    """

    verdict: "bool | None" = None
    message_tail: str = ""
    answer: str = ""
    question: str = ""


@dataclass
class CompactionStart:
    pass


@dataclass
class CompactionEnd:
    kept: int = 0
    error: str = ""
    run_prompt: str | None = None
    # Exact prompt size of the request that failed with the context-overflow
    # error (None when not an overflow error). When set and above the compaction
    # limit, the consumer re-runs the queued prompt through compaction — the
    # last-resort recovery when a single turn overflows the window before the
    # between-turn check ever sees it.
    overflow_prompt_tokens: int | None = None


AgentEvent = (
    AgentStart
    | TurnStart
    | MessageStart
    | MessageDelta
    | MessageReasoning
    | MessageEnd
    | ToolExecutionStart
    | ToolExecutionEnd
    | UsageReport
    | TurnEnd
    | MessageCommitted
    | AgentEnd
    | JudgeResult
    | CompactionStart
    | CompactionEnd
)


class Sink(ABC):
    """Receives agent events. Implementations must be thread-safe (events are
    emitted from the loop thread and tool worker threads)."""

    @abstractmethod
    def emit(self, event: AgentEvent) -> None: ...


class QueueSink(Sink):
    """Drops events onto a thread-safe queue for a consumer thread (e.g. TUI)."""

    def __init__(self, maxsize: int = 0) -> None:
        self.queue: "queue.Queue[AgentEvent | None]" = queue.Queue(maxsize=maxsize)

    def emit(self, event: AgentEvent) -> None:
        self.queue.put(event)

    def close(self) -> None:
        self.queue.put(None)  # sentinel


class CollectingSink(Sink):
    """Accumulates events in a thread-safe list (used by print mode and tests)."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[AgentEvent] = []

    def emit(self, event: AgentEvent) -> None:
        with self.lock:
            self.events.append(event)
