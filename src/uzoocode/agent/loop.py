"""The agent loop — threads, no asyncio.

One turn: stream a model response -> execute any tool calls in parallel ->
append results -> repeat until the model answers without tool calls. Events are
pushed to a thread-safe :class:`Sink`; provider and transport stay out of here
(the loop only calls ``models.stream`` / a bound StreamFn).

A response cut short by the output limit (``finish_reason`` ``length`` /
``max_tokens``) with no tool calls is treated as truncated, not finished:
the partial narration is kept and the loop continues so the model can resume
from its cut point (bound by ``truncation_recovery``), so a long response
being cut off doesn't end the run mid-task.
"""

from __future__ import annotations

import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

from uzoocode.ai.models import Models
from uzoocode.ai.openai_compat import ContextOverflowError, is_context_overflow
from uzoocode.ai.types import Message, ToolCall, Usage
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    JudgeResult,
    MessageCommitted,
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

logger = logging.getLogger("uzoocode.loop")

DEFAULT_TURN_LIMIT = math.inf
DEFAULT_MAX_CONCURRENCY = 8

# Provider `finish_reason` values that mean "response cut short by the output
# limit", as opposed to a natural end ("stop") or tool dispatch ("tool_calls").
TRUNCATION_REASONS = frozenset({"length", "max_tokens"})


def _looks_truncated(text: str) -> bool:
    """Fallback for a response the endpoint *marked* ``stop`` but that is visibly
    cut off mid-sentence, before the model could emit the tool call it was
    leading into. Reliable signals, checked on the trailing text:
      - ends in a dangling ``:`` (the classic "Let me do X:<newline>…" lead-in),
      - ends inside an unterminated markdown code fence.
    Only consulted when tools are enabled and the turn produced no tool call, so
    it can't spuriously continue a legitimately terse, complete answer.
    """
    t = text.rstrip()
    if not t:
        return False
    if t.endswith(":"):
        return True
    return t.count("```") % 2 == 1


# "Let me <action>" / "I'll <action>" / "I'm going to <action>" sentence
# lead-ins. `(?!know\b|recap\b)` excludes polite wrap-ups ("let me know …",
# "let me recap …") that carry no tool action; a distant "done"/"finished"
# elsewhere in the text must NOT cancel a real promise (the observed failure:
# "…proven equal. Now let me fix the test." answered NO because "equal" read
# like completion — so the negation is narrow, inline only).
_ACTION_PROMISE_RE = re.compile(
    r"(?:^|[.!?:\n])\s*(?:now\s+)?let\s+me\s+(?!\bknow\b|\brecap\b)\w+",
    re.IGNORECASE,
)
_FUTURE_INTENT_RE = re.compile(
    r"(?:^|[.!?:\n])\s*(?:i'?ll|i\s+will|now\s+i(?:'?ll| will)|i\s+am\s+going\s+to)\b",
    re.IGNORECASE,
)


def _promises_action(text: str) -> bool:
    """High-recall deterministic "unexpected stop" signal: an explicit
    first-person action lead-in ("Now let me <verb>", "Let me <verb>", "I'll …",
    "I'm going to …"). In a text-only turn that never issued a tool call this is
    a promise the agent failed to honor, regardless of what a weak judge model
    says. Deliberately high-recall: a false YES only costs one nudge turn, while
    a false NO lets a dangling promise end the run.
    """
    return bool(_ACTION_PROMISE_RE.search(text)) or bool(_FUTURE_INTENT_RE.search(text))


def _has_repetition(text: str) -> bool:
    """Degenerate repetition collapse: the same substantive sentence emitted
    2+ times. This is a common model failure that reads as a 'completion'
    (``finish_reason="stop"``) while doing no work — e.g. re-stating the same
    intent sentence verbatim across the response instead of calling a tool.
    Normal final answers never repeat a sentence word-for-word, so the check is
    low-risk. Short trivial units are skipped so things like \u201cyes. yes.\u201d
    don't trip it.
    """
    seen: dict[str, int] = {}
    for part in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
        norm = re.sub(r"\s+", " ", part).strip().lower()
        if len(norm) < 15:
            continue
        seen[norm] = seen.get(norm, 0) + 1
    return any(c >= 2 for c in seen.values())


# Shown to the model as a user turn after an incomplete response, so the
# continuation re-performs the pending action instead of echoing prior text.
# One message per failure mode (cut-off / repetition / unexpected-stop), the
# same shape as omp's turn-recovery injections.
_NUDGE_CUT_OFF = (
    "Continue. Your previous reply was cut off or incomplete. Continue exactly "
    "from where you stopped, terse; do not repeat or restate what you already "
    "wrote. Perform your next action (such as calling a tool) now."
)
_NUDGE_REPETITIVE = (
    "Loop guard: your previous reply repeated the same sentences without "
    "progress. STOP narrating intended actions. Issue one concrete tool call "
    "(or a final answer if truly complete) now; do something different from the "
    "repeated content."
)
_NUDGE_UNEXPECTED_STOP = (
    "You said you would continue with a tool call or action but stopped. Task "
    "incomplete: MUST call the next concrete tool now; NEVER repeat prior "
    "analysis. No tool needed? Give the final answer now."
)

# Max times a single run resumes from a truncated, tool-call-less response
# before giving up (see the overflow-recovery branch). Deliberately separate
# from turn_limit so recovery stays bounded even when callers set the turn
# budget to infinity (a verbose model that can't fit its tool call in one
# pass must not spin forever, but it must get a few continuation shots).
DEFAULT_TRUNCATION_RECOVERY = 3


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


def _looks_overflow(exc: Exception) -> bool:
    """True when ``exc`` means "the request exceeded the model's context
    window" — the provider's marker class, or a duck-typed transport error
    (``ProviderHTTPError``) whose server body carries an overflow signature.
    The caller reacts by compacting the transcript and retrying."""
    if isinstance(exc, ContextOverflowError):
        return True
    return is_context_overflow(getattr(exc, "body", "") or "")


def run_agent_loop(
    models: Models,
    *,
    system_prompt: str,
    user_input: str,
    registry: ToolRegistry,
    sink: Sink,
    turn_limit: int = DEFAULT_TURN_LIMIT,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    truncation_recovery: int = DEFAULT_TRUNCATION_RECOVERY,
    initial_messages: list[Message] | None = None,
    initial_usage: Usage | None = None,
    policy=None,
    judge=None,
    compact=None,
) -> tuple[list[Message], Usage]:
    """Run the loop to completion. Returns the full transcript and total usage.

    Blocks the calling thread. For the TUI, run this in a worker thread feeding
    a :class:`QueueSink` consumed by the UI thread.

    When ``initial_messages`` is given (session resume), it is used as the base
    transcript (it already includes the system/user history) and the new
    ``user_input`` is appended. ``initial_usage`` carries the session's prior
    cumulative usage so totals survive resume.

    ``judge`` is an optional callable ``(message: str, request: str) -> bool | None``
    used to detect an *unexpected stop*: a text-only final turn that announced
    an action but ended without calling a tool. A truthy result routes the turn
    through the same bounded recovery as truncation/repetition; ``None`` (judge
    failure) means "treat as a genuine completion, don't retry". When ``judge``
    is ``None`` the unexpected-stop path is disabled (keeps the core loop
    transport-agnostic; ``Agent`` wires the real classifier).

    ``compact`` is an optional callable ``(transcript: list[Message]) ->
    list[Message]``. When the provider rejects a request as exceeding the
    context window mid-run, the loop shrinks the transcript via ``compact``
    and retries the same turn — the last-resort recovery for a single run
    that overflows before the between-turn check ever sees it. When ``None``
    (print mode), an overflow ends the run as ``AgentEnd(error_kind=
    "context_overflow")`` so the caller can react instead of dying.
    """

    if initial_messages is not None:
        transcript = list(initial_messages)
        user_msg = Message.user(user_input)
        transcript.append(user_msg)
        sink.emit(MessageCommitted([user_msg]))
    else:
        system_msg = Message.system(system_prompt)
        user_msg = Message.user(user_input)
        transcript = [system_msg, user_msg]
        sink.emit(MessageCommitted([system_msg, user_msg]))

    total_usage = Usage()
    if initial_usage:
        total_usage.prompt_tokens += initial_usage.prompt_tokens
        total_usage.completion_tokens += initial_usage.completion_tokens
        if initial_usage.cached_tokens is not None:
            total_usage.cached_tokens = (total_usage.cached_tokens or 0) + initial_usage.cached_tokens
    tool_defs = registry.definitions()

    sink.emit(AgentStart(model=models.default_model, turn_limit=turn_limit))
    turn = 0
    # One in-run overflow recovery per run: after ``compact`` shrinks the
    # transcript and the retry STILL overflows, something else is wrong —
    # ending the run is the honest outcome (no retry storms).
    overflow_retry_used = False
    finish_reason = "stop"
    # Per-run budget of truncated-response continuations (independent of
    # turn_limit): see the overflow-recovery branch below.
    truncation_recovery_left = truncation_recovery
    # Diagnostic state so the AgentEnd line can reconstruct how this run ended
    # (see the WARNING summary below): how the last stream finished, how many
    # turns were truncation-continuations, and the tail of the last response.
    recovered_turns = 0
    last_stream_reason = "stop"
    last_text_tail = ""

    while turn < turn_limit:
        turn += 1
        sink.emit(TurnStart(turn))

        # --- one model response ---
        assistant_text = ""
        thinking = ""
        calls: list[ToolCall] = []
        turn_usage: Usage | None = None
        sink.emit(MessageStart())
        try:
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
        except Exception as exc:
            if not (_looks_overflow(exc) and not overflow_retry_used and compact is not None):
                raise
            # Context window overflowed mid-run. Compact the transcript
            # (bounded, one retry per run) and redo THIS turn from the shrunk
            # state. The failed attempt streamed nothing committed (an overflow
            # error arrives before/instead of content), so the partial
            # assistant_text/thinking/calls/turn_usage are discarded.
            overflow_retry_used = True
            logger.warning(
                "loop turn %d: provider context overflow; compacting and retrying (%s)",
                turn, exc,
            )
            shrunk = compact(list(transcript))
            if shrunk is None or len(shrunk) >= len(transcript):
                # Compaction unavailable or made no progress: end the run as an
                # error so the consumer (TUI) can surface it.
                sink.emit(
                    AgentEnd(
                        finish_reason="error",
                        turns=turn,
                        total_usage=total_usage,
                        error=str(exc),
                        error_kind="context_overflow",
                    )
                )
                return transcript, total_usage
            transcript = shrunk
            assistant_text = ""
            thinking = ""
            calls = []
            turn_usage = None
            sink.emit(MessageStart())
            try:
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
                        turn_usage = chunk.usage
            except Exception as exc2:
                if not _looks_overflow(exc2):
                    raise
                sink.emit(
                    AgentEnd(
                        finish_reason="error",
                        turns=turn,
                        total_usage=total_usage,
                        error=str(exc2),
                        error_kind="context_overflow",
                    )
                )
                return transcript, total_usage
        sink.emit(MessageEnd())

        if turn_usage:
            total_usage.prompt_tokens += turn_usage.prompt_tokens
            total_usage.completion_tokens += turn_usage.completion_tokens
            if turn_usage.cached_tokens is not None:
                total_usage.cached_tokens = (total_usage.cached_tokens or 0) + turn_usage.cached_tokens
            total_usage.seen = True
            sink.emit(UsageReport(total_usage, request_prompt_tokens=turn_usage.prompt_tokens))

        # Persist thinking alongside text/tool-calls; the provider ignores Thinking
        # blocks (stored so session history still shows the chain-of-thought).
        assistant_msg = Message.assistant(calls, text=assistant_text, thinking=thinking)
        transcript.append(assistant_msg)

        # Incomplete-response recovery: the model hit the max-tokens ceiling
        # while narrating, before emitting the tool call it was leading up to (a
        # `length`/`max_tokens` finish, or — some endpoints mis-report it as
        # `stop` — a text-only response that is visibly cut off, or a degenerate
        # repetitive one that reads as a 'stop' while doing no work). Restarting
        # from the identical input deterministically re-truncates at the same
        # point, so don't discard — keep the partial narration in the transcript
        # AND append a terse continuation nudge so the model resumes with its
        # still-pending tool call instead of echoing prior text. Bounded by a
        # dedicated recovery budget (separate from turn_limit) so a model that
        # won't act can't spin.
        hit_output_limit = bool(
            finish_reason and finish_reason.lower() in TRUNCATION_REASONS
        )
        cut_off_but_stopped = bool(tool_defs and _looks_truncated(assistant_text))
        degenerate = bool(_has_repetition(assistant_text))
        # Unexpected-stop (omp-analogue): a text-only "stop" turn that the cheap
        # signals above didn't flag as cheaply-visible, but which a judge model
        # says announced an action and ended without performing it. Only asked
        # when tools can supply the missing action and the message has content.
        judge_verdict: "bool | None" = None
        judge_answer = ""
        unexpected_stop = False
        if (
            not calls
            and tool_defs
            and assistant_text.strip()
            and not (hit_output_limit or cut_off_but_stopped or degenerate)
            and not (finish_reason and finish_reason.lower() in TRUNCATION_REASONS)
            and judge is not None
        ):
            # A deterministic promise lead-in ("Now let me …", "I'll …", … with
            # no completion marker) is a guarantee of an unexpected stop; it
            # overrides a weak judge saying NO. The judge still runs for
            # telemetry, but the OR keeps the case caught no matter what it says.
            promise_signal = _promises_action(assistant_text)
            r = judge(assistant_text, user_input)  # bool | None | JudgeVerdict
            # Duck-type: a plain bool has no .verdict; a JudgeVerdict carries
            # the parsed verdict plus the model's raw answer for the UI/log.
            judge_verdict = getattr(r, "verdict", r)
            judge_answer = getattr(r, "answer", "")
            judge_question = getattr(r, "question", "")
            unexpected_stop = promise_signal or bool(r)
            sink.emit(
                JudgeResult(
                    verdict=unexpected_stop,
                    message_tail=assistant_text,  # full text; UI/log render the tail
                    answer=judge_answer,
                    question=judge_question,
                )
            )
            logger.debug(
                "loop turn %d: unexpected-stop promise_signal=%s judge_verdict=%s "
                "answer=%r -> %s",
                turn, promise_signal, judge_verdict, judge_answer[-200:] or "",
                "STOP (nudge)" if unexpected_stop else "continue",
            )

        if not calls and (
            hit_output_limit or cut_off_but_stopped or degenerate or unexpected_stop
        ):
            if truncation_recovery_left > 0:
                truncation_recovery_left -= 1
                recovered_turns += 1
                logger.warning(
                    "loop turn %d: incomplete response (finish_reason=%r "
                    "looks_truncated=%s repetitive=%s unexpected_stop=%s) -> "
                    "nudging to continue; recovery_left=%d",
                    turn, finish_reason, cut_off_but_stopped, degenerate,
                    unexpected_stop, truncation_recovery_left,
                )
                if unexpected_stop:
                    nudge_text = _NUDGE_UNEXPECTED_STOP
                elif degenerate:
                    nudge_text = _NUDGE_REPETITIVE
                else:
                    nudge_text = _NUDGE_CUT_OFF
                sink.emit(MessageCommitted([assistant_msg]))
                nudge = Message.user(nudge_text)
                transcript.append(nudge)
                sink.emit(MessageCommitted([nudge]))
                sink.emit(TurnEnd())
                continue
            # Recovery budget spent and still not delivering a tool call: an
            # honest stop (not a natural finish).
            finish_reason = "unfinished"

        # Record the stream-level facts of this turn for the end-of-run summary.
        last_stream_reason = finish_reason
        last_text_tail = assistant_text[-240:]
        logger.debug(
            "loop turn %d: stream_finish_reason=%r calls=%d hit_output_limit=%s "
            "looks_truncated=%s repetitive=%s unexpected_stop=%s recovery_left=%d "
            "text_len=%d text=%.240r",
            turn, finish_reason, len(calls), hit_output_limit, cut_off_but_stopped,
            degenerate, unexpected_stop, truncation_recovery_left, len(assistant_text),
            assistant_text,
        )

        # Persist the finalized assistant message (never for a recovered/dropped one).
        sink.emit(MessageCommitted([assistant_msg]))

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
        sink.emit(MessageCommitted(results))
        sink.emit(TurnEnd())
        # Genuine progress: a tool call actually executed. The recovery budget
        # guards against a model that SPINS (text-only incomplete turns with no
        # action), not against a verbose-but-productive one that narrates between
        # real tool calls. Reset on progress so a working run never exhausts the
        # budget on interim narration — only consecutive no-progress spins do.
        truncation_recovery_left = truncation_recovery
    else:
        # The loop can only leave via ``break`` (a natural stop: an assistant
        # answer with no tool calls) or by exhausting the turn budget. If the
        # latter, the task is unfinished — the last response still opened tool
        # calls whose results were never fed back. Report it as ``turn_limit``
        # instead of recycling the last stream's ``tool_calls`` reason, so
        # callers/consumers can tell the user the task is cut off, not done.
        finish_reason = "turn_limit"

    logger.warning(
        "AgentEnd finish_reason=%r turns=%d recovered_turns=%d "
        "last_stream_reason=%r last_text_tail=%r",
        finish_reason, turn, recovered_turns, last_stream_reason, last_text_tail,
    )
    sink.emit(
        AgentEnd(finish_reason=finish_reason, turns=turn, total_usage=total_usage)
    )
    return transcript, total_usage
