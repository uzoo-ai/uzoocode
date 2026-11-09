"""The agent loop — threads, no asyncio.

One turn: stream a model response -> execute any tool calls in parallel ->
append results -> repeat until the model answers without tool calls. Events are
pushed to a thread-safe :class:`Sink`; provider and transport stay out of here
(the loop only calls ``models.stream`` / a bound StreamFn).
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

from uzoocode.ai.models import Models
from uzoocode.ai.types import Message, StreamChunk, ToolCall, Usage
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    MessageDelta,
    MessageEnd,
    MessageReasoning,
    MessageStart,
    Sink,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
    UsageReport,
)
from uzoocode.tools.base import ToolRegistry, ToolResult

DEFAULT_TURN_LIMIT = 25
DEFAULT_MAX_CONCURRENCY = 8


def _exec_tool_call(
    call: ToolCall, registry: ToolRegistry, sink: Sink, policy=None
) -> Message:
    """Run one tool call in a worker thread and emit its lifecycle events.

    ``policy`` (optional :class:`uzoocode.policy.ToolPolicy`) is consulted before
    execution: a ``deny`` decision short-circuits, ``ask`` blocks the worker
    thread on the policy's :class:`~uzoocode.approval.ApprovalGate` until the TUI
    resolves approve/deny (fail-closed when no gate is attached).
    """
    sink.emit(ToolExecutionStart(call.id, call.name, call.arguments))
    started = time.perf_counter()

    if isinstance(call.arguments, str):
        result = ToolResult(f"unparseable JSON arguments: {call.arguments!r}", is_error=True)
    else:
        tool = registry.get(call.name)
        if tool is None:
            result = ToolResult(f"unknown tool: {call.name}", is_error=True)
        else:
            blocked = False
            if policy is not None:
                decision = policy.decide(tool, call.arguments if isinstance(call.arguments, dict) else {})
                if decision == "deny":
                    result = ToolResult("blocked by tool policy", is_error=True)
                    blocked = True
                elif decision == "ask":
                    gate = policy.gate
                    if gate is None:
                        result = ToolResult(
                            "requires approval (not available in non-interactive mode)",
                            is_error=True,
                        )
                        blocked = True
                    else:
                        # Dry-run diff (edit/write) surfaced to the user before
                        # they decide; benign on failure (falls back to args-only).
                        preview = None
                        preview_fn = getattr(tool, "preview", None)
                        if preview_fn is not None:
                            try:
                                preview = preview_fn(
                                    call.arguments if isinstance(call.arguments, dict) else {}
                                )
                            except Exception:
                                preview = None
                        outcome = gate.request(
                            call.name, call.arguments or {}, preview=preview
                        )
                        if not outcome.approved:
                            msg = "denied by user"
                            if outcome.comment:
                                msg += f": {outcome.comment}"
                            result = ToolResult(msg, is_error=True)
                            blocked = True
            if not blocked:
                try:
                    result = tool.execute(call.arguments)
                except Exception as exc:  # tool impl errors surface as results, not crashes
                    result = ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)

    sink.emit(
        ToolExecutionEnd(
            call.id, call.name, result.content, result.is_error,
            duration_s=time.perf_counter() - started,
            metadata=result.metadata,
        )
    )
    return Message.tool_result(
        call.id, call.name, result.content, result.is_error, metadata=result.metadata
    )


def run_agent_loop(
    models: Models,
    *,
    system_prompt: str,
    user_input: str,
    registry: ToolRegistry,
    sink: Sink,
    turn_limit: int = DEFAULT_TURN_LIMIT,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    initial_messages: list[Message] | None = None,
    initial_usage: Usage | None = None,
    policy=None,
) -> tuple[list[Message], Usage]:
    """Run the loop to completion. Returns the full transcript and total usage.

    Blocks the calling thread. For the TUI, run this in a worker thread feeding
    a :class:`QueueSink` consumed by the UI thread.

    When ``initial_messages`` is given (session resume), it is used as the base
    transcript (it already includes the system/user history) and the new
    ``user_input`` is appended. ``initial_usage`` carries the session's prior
    cumulative usage so totals survive resume.
    """

    if initial_messages is not None:
        transcript = list(initial_messages)
        transcript.append(Message.user(user_input))
    else:
        transcript = [Message.system(system_prompt), Message.user(user_input)]

    total_usage = Usage()
    if initial_usage:
        total_usage.prompt_tokens += initial_usage.prompt_tokens
        total_usage.completion_tokens += initial_usage.completion_tokens
    tool_defs = registry.definitions()

    sink.emit(AgentStart(model=models.default_model, turn_limit=turn_limit))
    turn = 0
    finish_reason = "stop"

    while turn < turn_limit:
        turn += 1
        sink.emit(TurnStart(turn))

        # --- one model response ---
        assistant_text = ""
        thinking = ""
        calls: list[ToolCall] = []
        turn_usage: Usage | None = None
        sink.emit(MessageStart())
        for chunk in models.stream(transcript, tools=tool_defs):
            if chunk.reasoning:
                sink.emit(MessageReasoning(chunk.reasoning))
                thinking += chunk.reasoning
            if chunk.text:
                sink.emit(MessageDelta(chunk.text))
                assistant_text += chunk.text
            calls.extend(chunk.tool_calls)
            if chunk.finish_reason:
                finish_reason = chunk.finish_reason
            if chunk.usage:
                # Cumulative per request: the last usage chunk is authoritative.
                # Overwrite (not add) so repeated per-chunk usage isn't over-counted.
                turn_usage = chunk.usage
        sink.emit(MessageEnd())

        if turn_usage:
            total_usage.prompt_tokens += turn_usage.prompt_tokens
            total_usage.completion_tokens += turn_usage.completion_tokens
            sink.emit(UsageReport(total_usage))

        # Persist thinking alongside text/tool-calls; the provider ignores Thinking
        # blocks (stored so session history still shows the chain-of-thought).
        transcript.append(Message.assistant(calls, text=assistant_text, thinking=thinking))

        if not calls:
            break

        # --- execute tool calls in parallel ---
        with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            results = list(
                executor.map(
                    lambda c: _exec_tool_call(c, registry, sink, policy), calls
                )
            )
        transcript.extend(results)
        sink.emit(TurnEnd())

    sink.emit(
        AgentEnd(finish_reason=finish_reason, turns=turn, total_usage=total_usage)
    )
    return transcript, total_usage
