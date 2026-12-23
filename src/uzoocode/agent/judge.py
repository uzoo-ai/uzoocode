"""Lightweight yes/no judge for classifying assistant turns (pi-style).

omp classifies a text-only ``stop`` turn with a separate judge model before
deciding whether to retry an "unexpected stop" (the assistant promised to act
— "Let me …", "Now I will …", an explicit step like "compile and test …" — but
ended without calling a tool). This module is the uzoocode analogue: a strict
yes/no classification call against the session's model (or a dedicated judge
model when configured), returning ``True`` / ``False`` / ``None``.

A ``None`` verdict means the judge call failed and the caller should treat the
turn as a genuine completion rather than retry (fail-safe, mirroring omp).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from uzoocode.ai.models import Models
from uzoocode.ai.types import Message

logger = logging.getLogger("uzoocode.judge")

# Strict one-word-answer contract keeps parsing cheap and reliable on small
# local models; prose criteria measurably hurt recall there.
_JUDGE_SYSTEM = (
    "You are a strict binary classifier. Reply with exactly one word: YES or NO. "
    "No explanation, no punctuation."
)

_UNEXPECTED_STOP_QUESTION = (
    "A coding agent's FINAL reply contains NO tool call. Decide whether it is an "
    "UNEXPECTED STOP: the agent announced an action it would do next but never did it.\n\n"
    "Answer YES if the message assumes there's an unfinished action ahead, "
    "— e.g. \"Now let me …\", \"Let me …\", \"I'll …\", \"I will …\", \"Now I will …\", "
    "\"I'm going to …\" — and does NOT also say the work is finished.\n"
    "  Example (YES): \"The SQL is proven equal. Now let me compile and test it.\"\n"
    "Answer NO only if it clearly reports completion of a task, asks a "
    "question, or is a status note with no action promised.\n\n"
    "Message:\n{message}"
)

# Sent to the judge as-is for normal single-turn replies (which rarely exceed
# a few KB); pathological pastes are still bounded so a huge blob can't crowd a
# small judge's context. Effectively full for real coding turns.
_MAX_MESSAGE_CHARS = 24_000
_MAX_REQUEST_CHARS = 1500

# Hard cap for the judge call itself. The judge is only a retry heuristic —
# its verdict merely adds a continuation turn — so it must never be able to
# stall a finished run: the provider's default timeout (600s x retries) would
# leave the CLI hanging for up to ~30min on a slow endpoint. A timeout here
# degrades to verdict=None (the fail-safe: treat the turn as genuine
# completion), which the loop already handles.
_JUDGE_TIMEOUT_S = 60.0


@dataclass
class JudgeVerdict:
    """A judge decision plus the model's raw reply (for logging/UI)."""

    verdict: "bool | None" = None
    answer: str = ""
    question: str = ""  # the exact classifier prompt sent, for post-hoc audit

    def __bool__(self) -> bool:  # so the loop can `if bool(r):` on either type
        return self.verdict is True


def _parse_verdict(answer: str) -> "bool | None":
    """Parse a strict yes/no judge reply; ``None`` when it cannot be read."""
    text = answer.strip().lower()
    if not text:
        return None
    m = re.match(r"\s*\b(yes|no)\b", text)
    if m:
        return m.group(1) == "yes"
    tokens = set(re.findall(r"\b(yes|no)\b", text))
    if tokens == {"yes"}:
        return True
    if tokens == {"no"}:
        return False
    return None


def classify_unexpected_stop(
    message: str,
    request: str,
    models: Models,
    *,
    judge_model: str = "",
) -> JudgeVerdict:
    """Classify whether ``message`` promised to act but stopped.

    ``message``   – the assistant's terminal, text-only reply (no tool call).
    ``request``   – the user request this turn answers (context for the judge).
    ``models``    – the active model facade used to run the judge call.
    ``judge_model`` – optional model id dedicated to judging; defaults to the
                      session model.

    Returns a :class:`JudgeVerdict`: ``verdict`` True (unexpected stop → retry),
    False (genuine completion), or None (judge call failed → caller should NOT
    retry). Every call is DEBUG-logged (verdict + raw answer + message tail)
    so a misclassification can be reconstructed.
    """
    question = _UNEXPECTED_STOP_QUESTION.format(message=message[:_MAX_MESSAGE_CHARS])
    if request and request.strip():
        question = (
            f"User request for this turn:\n{request.strip()[:_MAX_REQUEST_CHARS]}\n\n"
            + question
        )
    payload = [Message.system(_JUDGE_SYSTEM), Message.user(question)]

    model = judge_model or models.default_model
    question_full = payload[1].content  # the user message is the full classifier prompt
    text = ""
    try:
        for chunk in models.stream(payload, model=model, timeout=_JUDGE_TIMEOUT_S):
            if chunk.text:
                text += chunk.text
    except Exception as exc:  # a failed judge must not crash the agent loop
        verdict: "bool | None" = None
        logger.warning(
            "judge.unexpected_stop FAILED (%s) verdict=None message_tail=%r",
            exc, message[-200:],
        )
        return JudgeVerdict(verdict=None, answer="", question=question_full)
    verdict = _parse_verdict(text)
    logger.debug(
        "judge.unexpected_stop verdict=%s message_tail=%r answer=%r",
        verdict, message[-200:], text[-200:],
    )
    return JudgeVerdict(verdict=verdict, answer=text, question=question_full)


def is_unexpected_stop(
    message: str,
    request: str,
    models: Models,
    *,
    judge_model: str = "",
) -> "bool | None":
    """Thin ``bool | None`` wrapper over :func:`classify_unexpected_stop`."""
    return classify_unexpected_stop(
        message, request, models, judge_model=judge_model
    ).verdict
