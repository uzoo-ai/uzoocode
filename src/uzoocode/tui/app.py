"""Textual TUI for uzoocode.

Layer isolation (per the project decision): the agent runs in a background
thread (no asyncio in business logic) and pushes events into a thread-safe
:class:`QueueSink`. The UI (Textual's asyncio loop) consumes them.

Rendering model (omp/pi-like): ONE scrollable transcript (a Static) rendered by
a throttled timer (~30ms, coalescing). The input and status line are pinned at
the bottom and are not part of the scroll. Streaming text appears contiguously
under the prompt instead of in a detached bottom region, and the fixed cadence
bounds layout/paint cost regardless of token rate.
"""

from __future__ import annotations

import asyncio
import queue
from collections.abc import Callable

from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.containers import ScrollableContainer, Vertical
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, Label, OptionList, RichLog, Static
from textual.widgets.option_list import Option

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


class UzoocodeTUI(App):
    """Single-scroll, throttled-render coding-agent UI (agent on a thread)."""

    TITLE = "uzoocode"
    BINDINGS = [("ctrl+c", "quit", "Quit"), ("q", "quit", "Quit")]
    CSS = "#body { height: 1fr; }"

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
        # One merged transcript rendered as a single Static. Lines are rich Text
        # objects (no markup parsing), so arbitrary model/user content — even
        # strings like "[/ x [" — renders literally without MarkupError.
        self._lines: list[Text] = []
        self._thinking = ""
        self._answer = ""
        self._dirty = False

    # ------------------------------------------------------------ widgets ----

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            with ScrollableContainer(id="body"):
                yield Static(id="transcript", markup=True)
            yield Input(id="prompt", placeholder="> введите запрос (Ctrl+C для выхода)")
            yield Static(id="status", markup=True)
        yield Footer()

    def on_mount(self) -> None:
        self._agent = self._agent_factory()
        self._new_sink()
        if self._store is not None:
            resumed = None
            if self._resume:
                resumed = self._store.latest_session(self._cwd)
            if resumed is not None:
                self._session_id = resumed.id
                self._base_messages = self._store.load_branch(self._session_id)
                self._cum_usage = resumed.usage
                self._append_history()
        self._consume_events()
        self._dirty = False
        self.query_one("#prompt", Input).focus()

    # ------------------------------------------------------- event plumbing --

    def _new_sink(self) -> None:
        self._sink = QueueSink()

    @work(thread=False, group="render")
    async def _consume_events(self) -> None:
        """Drain the agent-thread queue; render per arrived event so each chunk
        is flushed immediately (Textual repaints only the changed screen region).
        This is the differential-fix: per-chunk output, not 16ms batches."""
        while True:
            if self._sink is None:
                await asyncio.sleep(_EMPTY_WAIT_S)
                continue
            try:
                event = self._sink.queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(_EMPTY_WAIT_S)
                continue
            self._on_event(event)
            self._render()
            # Let Textual flush the repaint for this chunk before the next.
            await asyncio.sleep(0)

    # -------------------------------------------------------------- render --

    def _append_line(self, text: str, style: str = "") -> None:
        self._lines.append(Text(text, style=style))
        self._dirty = True

    def _render(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        body = Text()
        for line in self._lines:
            body.append_text(line)
            body.append("\n")
        if self._thinking:
            body.append("··· " + self._thinking, style="dim italic")
        if self._answer:
            if self._thinking:
                body.append("\n\n")
            body.append(self._answer)
        self.query_one("#transcript", Static).update(body)
        self.query_one("#body", ScrollableContainer).scroll_end(animate=False)

    def _commit_live(self) -> None:
        """Flush the live thinking/answer into the transcript at boundaries."""
        if self._thinking.strip():
            self._lines.append(Text("··· " + self._thinking, style="dim italic"))
        if self._answer.strip():
            self._lines.append(Text(self._answer, style="white"))
        self._thinking = ""
        self._answer = ""
        self._dirty = True

    def _status(self, model: str | None = None, tokens: int | None = None) -> None:
        bits = Text()
        if model:
            bits.append(model, style="cyan")
        if tokens is not None:
            if bits:
                bits.append("   ")
            bits.append(f"{tokens} ток.", style="dim")
        self.query_one("#status", Static).update(bits)

    # ------------------------------------------------------------- events ---

    def _on_event(self, event) -> None:
        if isinstance(event, AgentStart):
            self._status(model=event.model or "(default)")
            self._append_line(f"── модель: {event.model or '(default)'} ──", "bold cyan")
        elif isinstance(event, TurnStart):
            self._append_line(f"── оборот {event.turn} ──", "dim")
        elif isinstance(event, MessageReasoning):
            self._thinking += event.text
            self._dirty = True
        elif isinstance(event, MessageDelta):
            self._answer += event.text
            self._dirty = True
        elif isinstance(event, ToolExecutionStart):
            self._commit_live()
            desc = repr(event.arguments)
            if len(desc) > _MAX_TOOL_ARGS:
                desc = desc[:_MAX_TOOL_ARGS] + "..."
            self._append_line(f"⚙ {event.name} {desc}", "yellow")
            self._dirty = True
        elif isinstance(event, ToolExecutionEnd):
            mark = "ok" if not event.is_error else "error"
            self._append_line(f"  └─ [{mark}] ({event.duration_s:.2f}s)", "dim")
        elif isinstance(event, UsageReport):
            self._status(tokens=event.usage.total_tokens)
        elif isinstance(event, AgentEnd):
            self._commit_live()
            if event.finish_reason == "error":
                self._append_line("── завершение с ошибкой ──", "red")
            else:
                self._append_line(
                    f"── готово ({event.finish_reason}, {event.turns} об., "
                    f"{event.total_usage.total_tokens} ток.)",
                    "bold",
                )
            self._busy = False
            self._dirty = True

    # --------------------------------------------------------- history ui ---

    def _append_history(self) -> None:
        if not self._base_messages:
            return
        self._append_line("── история сессии ──", "dim")
        for m in self._base_messages:
            if m.role == "system":
                continue
            if m.role == "assistant":
                for block in m.content:
                    if isinstance(block, Thinking):
                        if block.text.strip():
                            self._append_line("··· " + block.text, "dim italic")
                    elif isinstance(block, TextContent) and block.text.strip():
                        self._append_line(block.text, "white")
                continue
            if m.role == "user":
                self._append_line(f"> {_user_text(m)}", "bold blue")
            elif m.role == "tool":
                self._append_line(f"⚙ {m.name} …", "dim")
        self._dirty = True

    def _clear_transcript(self) -> None:
        self._lines = []
        self._thinking = ""
        self._answer = ""
        self.query_one("#transcript", Static).update("")
        self._dirty = False

    # ------------------------------------------------------------- events ---

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self._busy or self._agent is None:
            return
        prompt = event.value.strip()
        event.input.value = ""
        if not prompt:
            return

        if prompt.startswith("/resume"):
            rest = prompt[len("/resume"):].strip()
            if rest:
                self._do_resume(rest)
            else:
                self._open_resume_picker()
            return

        self._busy = True
        self._thinking = ""
        self._answer = ""
        self._append_line(f"> {prompt}", "bold blue")
        self._dirty = True
        self._agent.run_in_background(
            prompt,
            self._sink,
            self._on_run_done,
            initial_messages=self._base_messages,
            initial_usage=self._cum_usage,
        )

    def _open_resume_picker(self) -> None:
        if self._store is None:
            self._append_line("· нет хранилища сессий (запусти с --db)", "dim")
            return
        sessions = [s for s in self._store.list_sessions(self._cwd) if s.message_count > 0]
        if not sessions:
            self._append_line("· нет сессий в базе для этого каталога", "dim")
            return
        self.push_screen(ResumeScreen(sessions), callback=self._on_session_picked)

    def _on_session_picked(self, session_id: str | None) -> None:
        if session_id is not None:
            self._do_resume(session_id)
        self.query_one("#prompt", Input).focus()

    def _do_resume(self, session_id: str) -> None:
        if self._store is None:
            self._append_line("· нет хранилища сессий (запусти с --db)", "dim")
            return
        session = self._store.get_session(session_id)
        if session is None:
            self._append_line("· нет сессии для resume", "dim")
            return
        self._session_id = session.id
        self._base_messages = self._store.load_branch(session.id)
        self._cum_usage = session.usage
        self._clear_transcript()
        self._append_history()
        title = session.title or "Без названия"
        self._append_line(f"· продолжаем сессию {title!r} ({len(self._base_messages)} сообщений)", "dim")
        self.query_one("#prompt", Input).focus()

    def _on_run_done(self, result) -> None:
        transcript, usage = result
        prior = self._base_messages if self._base_messages is not None else []
        if self._store is not None and self._session_id is not None:
            self._store.append_messages(self._session_id, transcript[len(prior):])
            self._store.update_usage(self._session_id, usage)
        self._base_messages = transcript
        self._cum_usage = usage

    def action_quit(self) -> None:
        self.exit()


def _user_text(m) -> str:
    if isinstance(m.content, str):
        return m.content
    return "".join(c.text for c in m.content if isinstance(c, TextContent))


def run_tui(
    agent_factory: Callable[[], Agent],
    store=None,
    cwd: str = "",
    resume: bool = False,
) -> None:
    UzoocodeTUI(agent_factory, store=store, cwd=cwd, resume=resume).run()
