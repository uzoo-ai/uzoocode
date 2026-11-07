"""Textual TUI for uzoocode.

Layer isolation (per the project decision): the *agent runs in a background
thread* (no asyncio in business logic) and pushes events into a thread-safe
:class:`QueueSink`. The UI thread (Textual's asyncio loop) polls that queue and
renders events. The UI never reaches into agent state — it only renders the
event stream, and the agent never touches Textual.
"""

from __future__ import annotations

import asyncio
import queue
from collections.abc import Callable

from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, Label, OptionList, RichLog, Static
from textual.widgets.option_list import Option
from textual import work

from uzoocode.agent.agent import Agent
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    MessageDelta,
    MessageReasoning,
    QueueSink,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
    UsageReport,
)
from uzoocode.ai.types import TextContent, Thinking, Usage

_EMPTY_WAIT_S = 0.002
_MAX_TOOL_ARGS = 200


class ResumeScreen(ModalScreen[str]):
    """Pick a session to resume from the store's list."""

    BINDINGS = [("escape", "pop_screen", "Назад")]

    def __init__(self, sessions) -> None:
        super().__init__()
        self._sessions = sessions

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Выберите сессию:", id="pick-title")
            yield OptionList(id="sessions")

    def on_mount(self) -> None:
        ol = self.query_one("#sessions", OptionList)
        for s in self._sessions:
            title = s.title or "Без названия"
            ol.add_option(Option(f"{title}  ·  {s.cwd}  ·  {s.message_count} смс", s.id))
        if self._sessions:
            ol.focus()

    def on_option_list_option_selected(self, event) -> None:
        self.dismiss(event.option.id)

    def action_pop_screen(self) -> None:
        self.app.pop_screen()


def _message_text(m) -> str:
    """Plain visible text of a Message (assistant/user), ignoring tool calls."""
    content = m.content
    if isinstance(content, str):
        return content
    return "".join(c.text for c in content if isinstance(c, TextContent))


class UzoocodeTUI(App):
    """Terminal coding-agent UI fed by agent events from a background thread."""

    TITLE = "uzoocode"
    BINDINGS = [("ctrl+c", "quit", "Quit"), ("q", "quit", "Quit")]

    def __init__(
        self,
        agent_factory: Callable[[], Agent],
        store=None,
        cwd: str = "",
        resume: bool = False,
    ) -> None:
        super().__init__()
        self._agent_factory = agent_factory
        self._store = store
        self._cwd = cwd
        self._resume = resume
        self._session_id: str | None = None
        self._base_messages: list | None = None
        self._cum_usage = Usage()
        self._agent: Agent | None = None
        self._sink: QueueSink | None = None
        self._busy = False
        self._assistant_buffer = ""
        self._thinking_buffer = ""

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
        log = self.query_one("#transcript", RichLog)
        if self._store is not None:
            resumed = None
            if self._resume:
                resumed = self._store.latest_session(self._cwd)
            if resumed is not None:
                self._session_id = resumed.id
                self._base_messages = self._store.load_branch(self._session_id)
                self._cum_usage = resumed.usage
                self._render_history(log)
            else:
                self._session_id = self._store.create_session(self._cwd)
        self._consume_events()
        self.query_one("#prompt", Input).focus()

    @work(thread=False, group="render")
    async def _consume_events(self) -> None:
        """Render events one at a time, yielding to the loop between each so the
        compositor repaints per chunk (smooth streaming, not 20ms batches)."""
        while True:
            if self._sink is None:
                await asyncio.sleep(_EMPTY_WAIT_S)
                continue
            try:
                event = self._sink.queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(_EMPTY_WAIT_S)
                continue
            self._emit(event)
            # Let Textual flush a repaint for this event before the next one.
            await asyncio.sleep(0)

    def _render_history(self, log: RichLog) -> None:
        """Render the resumed session's past messages as read-only history."""
        if not self._base_messages:
            return
        log.write("[dim]── история сессии ──[/]")
        for m in self._base_messages:
            if m.role == "system":
                continue
            if m.role == "assistant":
                for block in m.content:
                    if isinstance(block, Thinking):
                        if block.text.strip():
                            log.write(f"[dim italic]··· {block.text}[/]")
                    elif isinstance(block, TextContent) and block.text.strip():
                        log.write(f"[white]{block.text}[/]")
                continue
            text = _message_text(m).strip()
            if not text:
                continue
            if m.role == "user":
                log.write(f"[bold blue]> {text}[/]")
            elif m.role == "tool":
                log.write(f"[dim]⚙ {m.name} …[/]")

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
        elif isinstance(event, MessageReasoning):
            self._thinking_buffer += event.text
            self._render_stream(stream)
        elif isinstance(event, MessageDelta):
            self._assistant_buffer += event.text
            self._render_stream(stream)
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

    def _render_stream(self, stream: Static) -> None:
        parts = []
        if self._thinking_buffer:
            parts.append(f"[dim italic]{self._thinking_buffer}[/]")
        if self._assistant_buffer:
            parts.append(f"[white]{self._assistant_buffer}[/]")
        stream.update("\n\n".join(parts))

    def _flush_stream(self, stream: Static, log: RichLog) -> None:
        if self._thinking_buffer:
            log.write(f"[dim italic]··· {self._thinking_buffer}[/]")
            self._thinking_buffer = ""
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

    # ------------------------------------------------------------- events ---

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self._busy or self._agent is None:
            return
        prompt = event.value.strip()
        event.input.value = ""
        if not prompt:
            return

        # Slash command: /resume [<session-id>]
        if prompt.startswith("/resume"):
            rest = prompt[len("/resume"):].strip()
            if rest:
                self._do_resume(rest)
            else:
                self._open_resume_picker()
            return

        self._busy = True
        self._assistant_buffer = ""
        self._thinking_buffer = ""
        self.query_one("#streaming", Static).update("")
        self.query_one("#transcript", RichLog).write(f"[bold blue]> {prompt}[/]")
        self._agent.run_in_background(
            prompt,
            self._sink,
            self._on_run_done,
            initial_messages=self._base_messages,
            initial_usage=self._cum_usage,
        )

    def _open_resume_picker(self) -> None:
        """Show a modal list of sessions (own cwd) to pick from."""
        if self._store is None:
            self._note("нет хранилища сессий (запусти с --db)")
            return
        sessions = [s for s in self._store.list_sessions(self._cwd) if s.message_count > 0]
        if not sessions:
            self._note("нет сессий в базе для этого каталога")
            return
        self.push_screen(ResumeScreen(sessions), callback=self._on_session_picked)

    def _on_session_picked(self, session_id: str | None) -> None:
        if session_id is not None:
            self._do_resume(session_id)
        self.query_one("#prompt", Input).focus()

    def _do_resume(self, session_id: str) -> None:
        """Switch the active session to the one with ``session_id`` (pi's /resume)."""
        if self._store is None:
            self._note("нет хранилища сессий (запусти с --db)")
            return
        session = self._store.get_session(session_id)
        if session is None:
            self._note("нет сессии для resume")
            return
        self._session_id = session.id
        self._base_messages = self._store.load_branch(session.id)
        self._cum_usage = session.usage
        log = self.query_one("#transcript", RichLog)
        log.clear()
        self._render_history(log)
        title = session.title or "Без названия"
        self._note(
            f"продолжаем сессию {title!r} ({len(self._base_messages)} сообщений)"
        )

    def _note(self, text: str) -> None:
        self.query_one("#transcript", RichLog).write(f"[dim]· {text}[/]")
        self.query_one("#prompt", Input).focus()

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


def run_tui(
    agent_factory: Callable[[], Agent],
    store=None,
    cwd: str = "",
    resume: bool = False,
) -> None:
    UzoocodeTUI(agent_factory, store=store, cwd=cwd, resume=resume).run()
