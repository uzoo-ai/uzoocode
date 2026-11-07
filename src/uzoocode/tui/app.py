"""Textual TUI for uzoocode.

Layer isolation (per the project decision): the *agent runs in a background
thread* (no asyncio in business logic) and pushes events into a thread-safe
:class:`QueueSink`. The UI thread (Textual's asyncio loop) polls that queue and
renders events. The UI never reaches into agent state — it only renders the
event stream, and the agent never touches Textual.
"""

from __future__ import annotations

import queue
from collections.abc import Callable

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import Footer, Header, Input, RichLog, Static

from uzoocode.agent.agent import Agent
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    MessageDelta,
    QueueSink,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
    UsageReport,
)
from uzoocode.ai.types import Usage

_POLL_INTERVAL_S = 0.02
_MAX_TOOL_ARGS = 200


class UzoocodeTUI(App):
    """Terminal coding-agent UI fed by agent events from a background thread."""

    TITLE = "uzoocode"
    BINDINGS = [("ctrl+c", "quit", "Quit"), ("q", "quit", "Quit")]

    def __init__(self, agent_factory: Callable[[], Agent], store=None, cwd: str = "") -> None:
        super().__init__()
        self._agent_factory = agent_factory
        self._store = store
        self._cwd = cwd
        self._session_id: str | None = None
        self._base_messages: list | None = None
        self._cum_usage = Usage()
        self._agent: Agent | None = None
        self._sink: QueueSink | None = None
        self._busy = False
        self._assistant_buffer = ""

    # ------------------------------------------------------------ widgets ----

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield RichLog(id="transcript", highlight=True, markup=True, wrap=True)
            yield Static(id="streaming", markup=True)
            yield Input(id="prompt", placeholder="> введите запрос (Ctrl+C для выхода)")
            yield Static(id="status", markup=True)
        yield Footer()

    def on_mount(self) -> None:
        self._agent = self._agent_factory()
        self._new_sink()
        if self._store is not None:
            self._session_id = self._store.create_session(self._cwd)
        self.set_interval(_POLL_INTERVAL_S, self._poll)
        self.query_one("#prompt", Input).focus()

    # ------------------------------------------------------------ plumbing --

    def _new_sink(self) -> None:
        self._sink = QueueSink()

    def _emit(self, event) -> None:
        """Render one agent event to the transcript / status widgets."""
        log = self.query_one("#transcript", RichLog)
        stream = self.query_one("#streaming", Static)

        if isinstance(event, AgentStart):
            self._status(f"model: {event.model or '(default)'}")
            log.write(f"[bold cyan]── модель: {event.model or '(default)'} ──[/]")
        elif isinstance(event, TurnStart):
            log.write(f"[dim]── оборот {event.turn} ──[/]")
        elif isinstance(event, MessageDelta):
            self._assistant_buffer += event.text
            stream.update(f"[white]{self._assistant_buffer}[/]")
        elif isinstance(event, ToolExecutionStart):
            self._flush_stream(stream, log)
            desc = repr(event.arguments)
            if len(desc) > _MAX_TOOL_ARGS:
                desc = desc[:_MAX_TOOL_ARGS] + "..."
            log.write(f"[yellow]⚙ {event.name}[/] [dim]{desc}[/dim]")
        elif isinstance(event, ToolExecutionEnd):
            status = "[green]ok[/]" if not event.is_error else "[red]error[/]"
            log.write(f"  [dim]└─ [{status}] ({event.duration_s:.2f}s)[/]")
        elif isinstance(event, UsageReport):
            self._status(tokens=event.usage.total_tokens)
        elif isinstance(event, AgentEnd):
            self._flush_stream(stream, log)
            if event.finish_reason == "error":
                log.write("[red]── завершение с ошибкой ──[/]")
            else:
                log.write(
                    f"[bold]── готово[/] [dim]({event.finish_reason}, {event.turns} об., "
                    f"{event.total_usage.total_tokens} ток.)[/]"
                )
            self._busy = False

    def _flush_stream(self, stream: Static, log: RichLog) -> None:
        if self._assistant_buffer:
            log.write(f"[white]{self._assistant_buffer}[/]")
            self._assistant_buffer = ""
        stream.update("")

    def _status(self, model: str | None = None, tokens: int | None = None) -> None:
        status = self.query_one("#status", Static)
        bits = []
        if model:
            bits.append(f"[cyan]{model}[/]")
        if tokens is not None:
            bits.append(f"[dim]{tokens} ток.[/]")
        status.update("   ".join(bits))

    def _poll(self) -> None:
        if self._sink is None:
            return
        while True:
            try:
                event = self._sink.queue.get_nowait()
            except queue.Empty:
                break
            self._emit(event)

    # ------------------------------------------------------------- events ---

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self._busy or self._agent is None:
            return
        prompt = event.value.strip()
        event.input.value = ""
        if not prompt:
            return
        self._busy = True
        self._assistant_buffer = ""
        self.query_one("#streaming", Static).update("")
        self.query_one("#transcript", RichLog).write(f"[bold blue]> {prompt}[/]")
        self._agent.run_in_background(
            prompt,
            self._sink,
            self._on_run_done,
            initial_messages=self._base_messages,
            initial_usage=self._cum_usage,
        )

    def _on_run_done(self, result) -> None:
        """Runs on the agent thread after the loop finishes; persists to SQLite."""
        transcript, usage = result
        prior = self._base_messages if self._base_messages is not None else []
        if self._store is not None and self._session_id is not None:
            self._store.append_messages(self._session_id, transcript[len(prior):])
            self._store.update_usage(self._session_id, usage)
        self._base_messages = transcript
        self._cum_usage = usage

    def action_quit(self) -> None:
        self.exit()


def run_tui(agent_factory: Callable[[], Agent], store=None, cwd: str = "") -> None:
    UzoocodeTUI(agent_factory, store=store, cwd=cwd).run()
