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

from uzoocode.ai.types import Usage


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


@dataclass
class TurnEnd:
    pass


@dataclass
class AgentEnd:
    finish_reason: str = ""
    turns: int = 0
    total_usage: Usage = field(default_factory=Usage)
    error: str = ""  # human-readable message when finish_reason == "error"


@dataclass
class CompactionStart:
    pass


@dataclass
class CompactionEnd:
    kept: int = 0
    error: str = ""
    run_prompt: str | None = None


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
    | AgentEnd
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
