"""Print mode — run one prompt to completion, streaming events to the terminal.

Used for headless verification and scripting; the TUI shares the exact same
agent/sink machinery and swaps in a richer renderer.
"""

from __future__ import annotations

import sys
import time

from uzoocode.agent.agent import Agent
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    MessageDelta,
    MessageReasoning,
    Sink,
    ToolExecutionEnd,
    ToolExecutionStart,
)
from uzoocode.tools import format_tool_call


class PrintSink(Sink):
    def __init__(self, out=None) -> None:
        self.out = out or sys.stdout
        self._in_assistant = False
        self.finish_reason: str = ""

    def emit(self, event) -> None:
        if isinstance(event, AgentStart):
            print(f"\n── model: {event.model or '(default)'} ──", file=self.out, flush=True)
        elif isinstance(event, MessageReasoning):
            if not self._in_assistant:
                print("\n[", file=self.out, end="", flush=True)
                self._in_assistant = True
            print(f"\033[2;3m{event.text}\033[0m", file=self.out, end="", flush=True)
        elif isinstance(event, MessageDelta):
            if not self._in_assistant:
                print("\n", file=self.out, end="", flush=True)
                self._in_assistant = True
            print(event.text, file=self.out, end="", flush=True)
        elif isinstance(event, ToolExecutionStart):
            self._in_assistant = False
            desc = format_tool_call(event.name, event.arguments)
            print(f"\n\n⚙ {event.name} {desc}", file=self.out, flush=True)
        elif isinstance(event, ToolExecutionEnd):
            status = "ok" if not event.is_error else "error"
            print(f"\n  └─ [{status}] ({event.duration_s:.2f}s)", file=self.out, flush=True)
        elif isinstance(event, AgentEnd):
            self.finish_reason = event.finish_reason
            if event.finish_reason in ("turn_limit", "truncated", "unfinished"):
                print(
                    f"\n\n── stopped: {event.finish_reason} ({event.turns} turns), task "
                    f"unfinished — run again with --continue to keep going ──",
                    file=self.out,
                    flush=True,
                )
                return
            print(
                f"\n\n── done ({event.finish_reason}, {event.turns} turn(s)) ──",
                file=self.out,
                flush=True,
            )
            if event.total_usage.seen:
                usage = event.total_usage
                stats = (
                    f"{usage.prompt_tokens} prompt / "
                    f"{usage.completion_tokens} output"
                )
                # Cache-hit rate only when the endpoint reported token details.
                if (
                    usage.cached_tokens is not None
                    and usage.prompt_tokens > 0
                ):
                    rate = usage.cached_tokens / usage.prompt_tokens * 100
                    stats += f", cache hit {rate:.1f}%"
                print(f"  {stats}", file=self.out, flush=True)


def run_print(agent: Agent, user_input: str, **run_kwargs):
    """Run one prompt to completion, streaming events.

    Returns ``(transcript, usage, finish_reason)`` so callers can persist how
    the run ended alongside the messages.
    """
    started = time.perf_counter()
    sink = PrintSink()
    transcript, usage = agent.run(user_input, sink, **run_kwargs)
    print(f"elapsed {time.perf_counter() - started:.2f}s", file=sys.stderr)
    return transcript, usage, sink.finish_reason
