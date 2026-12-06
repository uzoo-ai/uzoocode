"""Pure, agent-independent transcript compaction (mirrors pi).

The interactive TUI summarizes an old prefix of a conversation into a short
system summary when the session nears the model's context window, and keeps a
recent verbatim tail. This module has no dependency on the agent loop or the
TUI — callers pass a :class:`~uzoocode.ai.models.Models` facade for the
one-shot summarization call and get back a replacement transcript plus the
usage the summary consumed.
"""

from __future__ import annotations

import json

from uzoocode.ai.models import Models
from uzoocode.ai.types import Message, TextContent, Thinking, ToolCall, Usage

# Verbatim from pi `compaction/utils.ts` (SUMMARIZATION_SYSTEM_PROMPT).
SUMMARIZATION_SYSTEM_PROMPT = (
    "You are a context summarization assistant. Your task is to read a "
    "conversation between a user and an AI assistant, then produce a structured "
    "summary following the exact format specified.\n\n"
    "Do NOT continue the conversation. Do NOT respond to any questions in the "
    "conversation. ONLY output the structured summary."
)

# Verbatim from pi `compaction.ts` (SUMMARIZATION_PROMPT).
SUMMARIZATION_PROMPT = """The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages."""

# Long tool results are truncated in the serialized conversation that gets
# summarized (mirrors pi keeping summaries readable and cheap).
TOOL_CONTENT_LIMIT = 2000


def _content_chars(content: "list[ToolContent] | str") -> int:
    """Approximate character count of a message's content (mirrors pi estimateTokens)."""
    if isinstance(content, str):
        return len(content)
    total = 0
    for c in content:
        if isinstance(c, TextContent):
            total += len(c.text)
        elif isinstance(c, Thinking):
            total += len(c.text)
        elif isinstance(c, ToolCall):
            args = c.arguments
            if isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args, ensure_ascii=False)
            total += len(c.name) + len(args_str)
    return total


def estimate_tokens(m: Message) -> int:
    """Rough token estimate for one message: ``max(1, chars // 4)``.

    ``chars`` is the summed content length for user/assistant messages; a
    ``tool`` message's content is a plain string.
    """
    if m.role == "tool":
        chars = len(m.content) if isinstance(m.content, str) else _content_chars(m.content)
    else:
        chars = _content_chars(m.content)
    return max(1, chars // 4)


def _render_content(content: "list[ToolContent] | str", tool_limit: bool = False) -> str:
    """Render a message's content to text for serialization."""
    if isinstance(content, str):
        text = content
        if tool_limit and len(text) > TOOL_CONTENT_LIMIT:
            return text[:TOOL_CONTENT_LIMIT] + "…"
        return text
    parts: list[str] = []
    for c in content:
        if isinstance(c, TextContent):
            parts.append(c.text)
        # Thinking (CoT) is deliberately NOT serialized into the summarization
        # input: it is transient chain-of-thought, it is stripped from the wire
        # payload anyway (the provider ignores it), and for a reasoner it is the
        # bulk of the transcript — feeding it to the summarizer roughly doubles
        # the prompt and makes /compact much slower for no summary-quality gain.
        elif isinstance(c, ToolCall):
            args = c.arguments
            if isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args, ensure_ascii=False)
            parts.append(f"[tool_call:{c.name}] {args_str}[/tool_call]")
    return "\n".join(parts)


def serialize_message(m: Message) -> str:
    """Serialize a message to a one-line-ish string: ``f"{role}: …"``.

    A ``tool`` message's content is truncated to ``TOOL_CONTENT_LIMIT`` chars
    with a ``…`` suffix.
    """
    if m.role == "tool":
        body = _render_content(m.content, tool_limit=True)
    else:
        body = _render_content(m.content, tool_limit=False)
    return f"{m.role}: {body}"


def serialize_conversation(messages: list[Message]) -> str:
    """Serialize all non-system messages, joined by blank lines."""
    parts = [serialize_message(m) for m in messages if m.role != "system"]
    return "\n\n".join(parts)


def summarize(models: Models, prefix: list[Message]) -> "tuple[str, Usage]":
    """One-shot summary of ``prefix`` into a structured text summary.

    Returns ``(text, usage)`` where ``text`` is stripped and ``usage`` is the
    provider-reported usage (or an empty :class:`Usage` when unreported).
    """
    user_text = (
        f"<conversation>\n{serialize_conversation(prefix)}\n</conversation>\n\n"
        f"Instructions:\n{SUMMARIZATION_PROMPT}"
    )
    stream = models.stream(
        [Message.system(SUMMARIZATION_SYSTEM_PROMPT), Message.user(user_text)], tools=None
    )
    text = ""
    usage = Usage()
    for c in stream:
        if c.text:
            text += c.text
        if c.usage is not None:
            usage = c.usage
    return text.strip(), usage


def compact_transcript(
    models: Models,
    messages: list[Message],
    *,
    keep_recent_tokens: int = 20000,
) -> "tuple[list[Message], Usage]":
    """Summarize the old prefix of ``messages``, keeping a recent tail.

    ``messages[0]`` is the agent system prompt — never summarized or dropped.
    Returns the input list unchanged (identical object) when there is nothing to
    compact or the summarization returned empty text.
    """
    if len(messages) < 2:
        return messages, Usage()
    candidates = messages[1:]  # index 0 is the agent system prompt

    # Walk backwards from the end, keeping a verbatim tail of
    # ~keep_recent_tokens estimated tokens (at least one message).
    tokens = 0
    k0 = 0
    for m in reversed(candidates):
        tokens += estimate_tokens(m)
        if tokens > keep_recent_tokens and k0 > 0:
            break
        k0 += 1
    k0 = max(1, k0)

    tail_candidate = candidates[-k0:] if k0 < len(candidates) else candidates
    # Drop leading non-user messages from the tail so it starts at a user turn
    # (what was trimmed gets summarized into the prefix).
    trim = 0
    while trim < len(tail_candidate) and tail_candidate[trim].role != "user":
        trim += 1
    tail = tail_candidate[trim:]
    prefix = candidates[: len(candidates) - k0 + trim]
    if not tail:
        # Every message in the tail is non-user; keep them all verbatim (the
        # prefix ends where the tail begins, with no overlap).
        tail = tail_candidate
        prefix = candidates[: len(candidates) - k0]

    if not prefix:
        return messages, Usage()  # nothing to compact

    summary, usage = summarize(models, prefix)
    if not summary:
        return messages, Usage()

    # The checkpoint summary is appended as a *user* message right after the
    # agent system prompt. It must not be a second `system` message: providers
    # (DeepSeek, OpenAI, …) reject any system message that isn't the very first
    # message ("System message must be at the beginning"), which would 400 the
    # resumed session. The system prompt (messages[0]) stays at position 0.
    return [messages[0], Message.user(summary)] + tail, usage
