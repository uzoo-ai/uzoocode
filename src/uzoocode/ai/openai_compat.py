"""OpenAI-compatible chat-completions adapter for vLLM.

Targets vLLM's OpenAI-compatible ``/v1/chat/completions`` endpoint: standard
SSE streaming (``data: {...}`` / ``data: [DONE]``) and standard tool-call
streaming. Per the project decisions:

- Bearer auth (``Authorization: Bearer <key>``); ``extra_headers`` for custom
  headers if a gateway needs them.
- No ``message``-style fallback — vLLM streams ``delta`` chunks only.
- Tool-call ``arguments`` are buffered per ``index`` and parsed once at
  ``finish_reason``; an unparseable payload is passed through as the raw
  string (lossless, matching the OpenAI SDK) rather than silently dropped.
- Token accounting comes solely from the endpoint's ``usage`` field; we request
  it with ``stream_options.include_usage`` so the final chunk carries it.
"""

from __future__ import annotations

import email.utils
import json
import socket
import time
from datetime import datetime, timezone
from typing import Any, Iterator

import httpx

from uzoocode.ai.provider import to_api_messages
from uzoocode.ai.types import Message, StreamChunk, ToolCall, Usage


class _RetryableConnect(Exception):
    """Transient transport failure (DNS/connect) that may succeed on retry."""


class _Retryable429(Exception):
    """HTTP 429 (rate limited) received before any chunk streamed.

    Carries the server's ``Retry-After`` delay (seconds) when provided so the
    caller can wait it out; ``None`` when absent (fall back to backoff).
    """

    def __init__(self, *, body: str, retry_after: float | None):
        self.body = body
        self.retry_after = retry_after
        detail = (
            f"retry after {retry_after:g}s"
            if retry_after is not None
            else "no Retry-After (backing off)"
        )

        super().__init__(f"HTTP 429 rate limited: {detail} {body[:500]}".strip())


# Marker exception for a request that exceeds the model's context window.
# The loop catches it around ``models.stream`` and ends the run with
# ``AgentEnd(error_kind="context_overflow")`` so consumers (the TUI) can
# react by compacting and retrying instead of surfacing a dead run.
class ContextOverflowError(Exception):
    pass

def is_context_overflow(body: str) -> bool:
    """True when a server error body means "the request exceeds the context
    window" rather than a generic client error.

    Matches the wording of the major OpenAI-compatible stacks (vLLM,
    llama.cpp server, Ollama, OpenAI, Anthropic-compatible gateways).
    Case-insensitive substring match; the HTTP status is deliberately NOT
    part of the check — some gateways answer 413/422/500 instead of 400.
    Exported so the agent loop can classify arbitrary transport errors
    duck-typed from any provider without importing this adapter.
    """
    if not body:
        return False
    low = body.lower()
    markers = (
        "maximum context length",
        "context length exceeded",
        "context_length_exceeded",
        "context window",
        "context size exceeded",
        "prompt is too long",
        "input is too long",
        "exceeds the maximum context",
        "reduce the length of the messages",
        "too many tokens",
    )
    return any(m in low for m in markers)


class ProviderHTTPError(Exception):
    """Non-retryable HTTP failure carrying the server's response body.

    Prevents the vLLM error message from being lost across httpx's streaming
    response lifecycle (the ``with client.stream(...)`` block closes the
    response before the agent layer could read it).
    """

    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:500]}")


# Cap per-attempt retry sleep so a long DNS-ride-out window doesn't back off too hard.
_MAX_BACKOFF_S = 2.0

# Upper bound on a server-supplied Retry-After delay; a pathological value
# (e.g. a day) shouldn't hang the run, and repeated 429s are covered by
# max_attempts anyway.
_MAX_RETRY_AFTER_S = 60.0


def _parse_retry_after(value: str | None) -> float | None:
    """Return the Retry-After delay in seconds, or None when unparseable.

    Handles both RFC 9110 forms: ``delay-seconds`` (integer) and an
    ``HTTP-date`` (delay until that instant; past dates clamp to zero).
    """
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    delay = (parsed - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delay)


class OpenAICompatProvider:
    """A provider for any OpenAI-compatible ``/chat/completions`` endpoint.

    ``base_url`` should include the API root, e.g. ``http://localhost:8000/v1``
    for a default vLLM server.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        default_model: str,
        context_window: int = 128_000,
        timeout: float = 600.0,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        max_attempts: int = 3,
        retry_backoff: float = 0.5,
        dns_retry_total: float = 60.0,
    ) -> None:
        self.name = base_url
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.default_model = default_model
        self.context_window = context_window
        self.timeout = timeout
        self.extra_headers = extra_headers or {}
        self.extra_body = extra_body or {}
        self.max_attempts = max_attempts
        self.retry_backoff = retry_backoff
        # DNS resolver proxy can stall for 10+ seconds and
        # return EAI_AGAIN before a hit; each failed attempt already pays that
        # cost. Ride the failures out over a real window (~60s ~ 5 attempts)
        # rather than the generic connect-failure attempt cap, so a flaky proxy
        # hiccup doesn't kill a run.
        self.dns_retry_total = dns_retry_total

    # ------------------------------------------------------------------ wire --

    def stream(
        self,
        messages: list[Message],
        *,
        model: str = "",
        tools: list[dict] | None = None,
        timeout: float | None = None,
    ) -> Iterator[StreamChunk]:
        # An explicit per-call timeout means the caller needs a prompt answer
        # (e.g. the unexpected-stop judge): bound it to a single attempt so the
        # retry ladder (backoff / Retry-After / DNS ride-out) can't multiply the
        # latency the caller asked to avoid.
        max_attempts = 1 if timeout is not None else self.max_attempts
        model = model or self.default_model
        payload = self._build_payload(model, messages, tools)

        # Transient connect/DNS failures (e.g. WSL2's flaky resolver) surface
        # before any chunk; retry only then to avoid duplicating streamed text.
        produced = False
        attempt = 0
        dns_since: float | None = None
        while True:
            attempt += 1
            try:
                for chunk in self._once(payload, timeout=timeout):
                    produced = True
                    yield chunk
                return
            except _Retryable429 as exc:
                # Rate limited (HTTP 429) before streaming began; retrying is
                # safe (nothing was streamed). Wait out the server's
                # Retry-After when given, else exponential backoff, and give up
                # only after the generic attempt cap.
                if produced:
                    raise RuntimeError(f"provider request failed: {exc}") from exc
                if attempt >= max_attempts:
                    raise RuntimeError(f"provider request failed: {exc}") from exc
                if exc.retry_after is not None:
                    time.sleep(min(exc.retry_after, _MAX_RETRY_AFTER_S))
                else:
                    time.sleep(min(self.retry_backoff * attempt, _MAX_BACKOFF_S))
            except _RetryableConnect as exc:
                if produced:
                    raise RuntimeError(f"provider request failed: {exc}") from exc
                if self._is_dns_again(exc) and max_attempts > 1:
                    # EAI_AGAIN = *temporary* DNS failure; retry over a real
                    # window instead of the generic attempt cap (which gives up
                    # after ~1.5s) so a brief resolver hiccup doesn't kill a run.
                    # Only when retries are allowed — a per-call timeout must
                    # answer promptly, so it fails on the first attempt.
                    if dns_since is None:
                        dns_since = time.monotonic()
                    if time.monotonic() - dns_since >= self.dns_retry_total:
                        raise RuntimeError(f"provider request failed: {exc}") from exc
                elif attempt >= max_attempts:
                    raise RuntimeError(f"provider request failed: {exc}") from exc
                # Cap the sleep so a long DNS window doesn't back off too hard.
                time.sleep(min(self.retry_backoff * attempt, _MAX_BACKOFF_S))

    @staticmethod
    def _is_dns_again(exc: Exception) -> bool:
        """True when the transport failure is a temporary DNS error (EAI_AGAIN).

        httpx wraps the underlying ``socket.gaierror`` deep in the cause chain.
        """
        cur: Exception | None = exc
        while cur is not None:
            if isinstance(cur, socket.gaierror) and cur.errno == socket.EAI_AGAIN:
                return True
            cur = cur.__cause__ or cur.__context__
        return False

    def _build_payload(self, model: str, messages: list[Message], tools: list[dict] | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": to_api_messages(messages),
            "stream": True,
            # Guarantees the endpoint reports usage on the terminal chunk.
            "stream_options": {"include_usage": True},
            **self.extra_body,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def _once(self, payload: dict[str, Any], *, timeout: float | None = None) -> Iterator[StreamChunk]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            with httpx.Client(
                timeout=timeout if timeout is not None else self.timeout,
                follow_redirects=True,
            ) as client:
                with client.stream(
                    "POST", f"{self.base_url}/chat/completions", headers=headers, json=payload
                ) as resp:
                    try:
                        resp.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        # Read the response body NOW, while the stream is open;
                        # the enclosing `with` blocks close it before the loop/
                        # agent layer could inspect it. Carry the server's
                        # reason (e.g. vLLM's 400 message) in a non-retryable,
                        # transport-agnostic error.
                        try:
                            body = exc.response.read().decode(errors="replace").strip()
                        except Exception:
                            body = ""
                        if exc.response.status_code == 429:
                            # Rate limited: 429 always arrives before streaming
                            # starts, so retrying cannot duplicate streamed
                            # text. Honor Retry-After when present; the caller
                            # backs off otherwise.
                            retry_after = _parse_retry_after(
                                exc.response.headers.get("Retry-After")
                            )
                            raise _Retryable429(body=body, retry_after=retry_after) from exc
                        if is_context_overflow(body):
                            raise ContextOverflowError(body) from exc
                        raise ProviderHTTPError(
                            exc.response.status_code, body
                        ) from exc
                    yield from self._read_sse(resp.iter_lines())
        except httpx.ConnectError as exc:
            # wraps socket.gaierror EAI_AGAIN (transient DNS) and ConnRefused
            raise _RetryableConnect(exc) from exc
        except httpx.HTTPStatusError:
            raise  # not a transport hiccup; do not retry
        except httpx.HTTPError as exc:
            raise _RetryableConnect(exc) from exc

    def _read_sse(self, lines: Iterator[str]) -> Iterator[StreamChunk]:
        """Parse standard SSE framing; buffer tool args per index."""

        args_by_index: dict[int, dict[str, Any]] = {}

        def flush_calls() -> list[ToolCall]:
            calls = [
                ToolCall(
                    id=entry.get("id", ""),
                    name=entry.get("name", ""),
                    arguments=_parse_args(entry.get("arguments", "")),
                )
                for entry in args_by_index.values()
            ]
            args_by_index.clear()
            return calls

        for line in lines:
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                # Non-standard SSE framing; tolerate a blank/spurious line.
                continue

            chunk = StreamChunk()

            usage = data.get("usage")
            if usage:
                details = usage.get("prompt_tokens_details") or {}
                chunk.usage = Usage(
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    # None when the endpoint lacks prompt_tokens_details.
                    cached_tokens=details.get("cached_tokens"),
                    seen=True,
                )

            for choice in data.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    chunk.text += delta["content"]
                # Streamed chain-of-thought: qwen/others use `reasoning`,
                # some OpenAI-compatible endpoints use `reasoning_content`.
                reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                if reasoning:
                    chunk.reasoning += reasoning
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    entry = args_by_index.setdefault(idx, {})
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] = fn["name"]
                    args_text = fn.get("arguments")
                    if args_text:
                        entry["arguments"] = entry.get("arguments", "") + args_text
                if choice.get("finish_reason"):
                    chunk.finish_reason = choice["finish_reason"]
                    chunk.tool_calls = flush_calls()

            yield chunk


def _parse_args(raw: str) -> "dict[str, Any] | str":
    """Parse a complete tool-call argument payload; pass raw through on failure.

    Uses a trailing-whitespace trim only — a truly malformed payload is kept
    verbatim so the caller can surface it rather than lose it (OpenAI-SDK style).
    """
    raw = raw.strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else raw
    except json.JSONDecodeError:
        return raw
