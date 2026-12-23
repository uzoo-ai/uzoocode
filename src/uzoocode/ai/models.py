"""Model facade — the single stream entry point the agent loop uses.

This is the ``stream_fn`` binding: the loop never holds a provider, it calls
``models.stream(...)`` and gets normalized :class:`StreamChunk` events back.
Webbing a provider in here is what keeps the loop transport-agnostic (pi's
design).
"""

from __future__ import annotations

from typing import Iterator

from uzoocode.ai.types import Message, ModelInfo, StreamChunk


class Models:
    """Binds a concrete provider to a default model and streams through it."""

    def __init__(
        self,
        provider,
        *,
        default_model: str = "",
        context_window: int = 128_000,
    ) -> None:
        self._provider = provider
        self.default_model = default_model or getattr(provider, "default_model", "")
        self.context_window = context_window

    @property
    def name(self) -> str:
        return getattr(self._provider, "name", type(self._provider).__name__)

    def model_info(self) -> ModelInfo:
        return ModelInfo(id=self.default_model, name=self.name, context_window=self.context_window)

    def stream(
        self,
        messages: list[Message],
        *,
        model: str = "",
        tools: list[dict] | None = None,
        timeout: float | None = None,
    ) -> Iterator[StreamChunk]:
        return self._provider.stream(
            messages,
            model=model or self.default_model,
            tools=tools,
            timeout=timeout,
        )
