"""Agent facade: binds a model + toolset to the loop and runs turns.

Exposes a blocking ``run`` (print mode, tests) and a thread-backed ``run_in_background``
that drives the loop off the caller's thread and delivers events to a :class:`Sink`
(used by the TUI, whose event loop lives on the main thread). No asyncio here.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from uzoocode.ai.models import Models
from uzoocode.ai.types import Message, Usage
from uzoocode.agent import loop as _loop
from uzoocode.agent.events import Sink, AgentEnd
from uzoocode.agent.loop import _looks_overflow
from uzoocode.agent.judge import is_unexpected_stop
from uzoocode.tools.base import ToolRegistry

logger = logging.getLogger("uzoocode")


class Agent:
    def __init__(
        self,
        models: Models,
        registry: ToolRegistry,
        *,
        system_prompt: str = "",
        turn_limit: int = _loop.DEFAULT_TURN_LIMIT,
        max_concurrency: int = _loop.DEFAULT_MAX_CONCURRENCY,
        policy=None,
        unexpected_stop: bool = False,
        judge_model: str = "",
        mcp_servers: list | None = None,
    ) -> None:
        self.models = models
        self.registry = registry
        self.system_prompt = system_prompt
        self.turn_limit = turn_limit
        self.max_concurrency = max_concurrency
        self.policy = policy
        self._mcp_servers = mcp_servers or []
        if unexpected_stop:
            from uzoocode.agent.judge import classify_unexpected_stop

            self._judge = lambda msg, req: classify_unexpected_stop(
                msg, req, models, judge_model=judge_model
            )
        else:
            self._judge = None

    def close(self) -> None:
        """Release per-run MCP resources (called when the agent run ends)."""
        for s in self._mcp_servers:
            try:
                s.close()
            except Exception:
                logger.debug("close mcp %s failed", s.name, exc_info=True)

    def run(
        self,
        user_input: str,
        sink: Sink,
        *,
        initial_messages: list[Message] | None = None,
        initial_usage: Usage | None = None,
        compact=None,
    ) -> tuple[list[Message], Usage]:
        """Run to completion on the calling thread; returns (transcript, usage)."""
        return _loop.run_agent_loop(
            self.models,
            system_prompt=self.system_prompt,
            user_input=user_input,
            registry=self.registry,
            sink=sink,
            turn_limit=self.turn_limit,
            max_concurrency=self.max_concurrency,
            initial_messages=initial_messages,
            initial_usage=initial_usage,
            policy=self.policy,
            judge=self._judge,
            compact=compact,
        )

    def run_in_background(
        self,
        user_input: str,
        sink: Sink,
        on_done: Callable[[tuple[list[Message], Usage]], None],
        *,
        initial_messages: list[Message] | None = None,
        initial_usage: Usage | None = None,
        compact=None,
    ) -> threading.Thread:
        """Drive the loop on a daemon thread; ``on_done`` runs on that thread at exit."""
        thread = threading.Thread(
            target=self._bg_target,
            args=(user_input, sink, on_done, initial_messages, initial_usage, compact),
            daemon=True,
        )
        thread.start()
        return thread

    def _bg_target(self, user_input, sink, on_done, initial_messages, initial_usage, compact=None) -> None:
        try:
            result = self.run(
                user_input, sink,
                initial_messages=initial_messages,
                initial_usage=initial_usage,
                compact=compact,
            )
            on_done(result)
        except Exception as exc:
            # Log the full failure (traceback) so the real cause is recoverable,
            # then surface it as an AgentEnd(error) with a message the UI can show.
            logger.exception("agent run failed")

            # A 4xx/5xx from the model endpoint (e.g. vLLM rejecting the
            # payload) is diagnosed from its response body — httpx's default
            # repr hides it, so splice it in for the on-screen error line. The
            # provider raises a transport-agnostic error carrying ``status``
            # and ``body``; duck-typed so the agent stays provider-agnostic.
            status = getattr(exc, "status", None)
            body = getattr(exc, "body", None)
            if status is not None or body is not None:
                display_error = (
                    f"provider error HTTP {status}: {body or '(empty response body)'}"
                )
            else:
                display_error = f"{type(exc).__name__}: {exc}"

            sink.emit(
                AgentEnd(
                    finish_reason="error",
                    turns=0,
                    total_usage=Usage(),
                    error=display_error,
                    # Machine-readable kind so the UI can distinguish a context
                    # overflow (recoverable by compacting) from other failures.
                    error_kind="context_overflow" if _looks_overflow(exc) else "",
                )
            )
            on_done(([], Usage()))
