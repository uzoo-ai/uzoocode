"""Explicit-flush streaming TUI for uzoocode.

Layer isolation (per the project decision): the agent runs in a background
thread (no asyncio in business logic) and pushes events into a thread-safe
:class:`QueueSink`. :class:`StreamUI` owns the main-thread render loop.

Rendering model: exactly one full terminal frame is composed per tick and
written straight to the alt screen on our own ~60fps timer — every exposed
``reveal()`` step is flushed immediately, so *logged == visible* (no Textual
compositor batching or rich.Live diff-hook that could coalesce the reveals
into 3–4-line jumps). ``step_frame()`` provides a headless seam (same
reveal+flush logic, no terminal control sequences) for the streaming-smoothness
harness.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import queue
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.segment import Segments
from rich.text import Text
from rich.cells import cell_len

from uzoocode.agent.agent import Agent
from uzoocode.approval import ApprovalGate
from uzoocode.tools import format_tool_call
from uzoocode.agent.compact import compact_transcript, estimate_tokens
from uzoocode.agent.events import (
    AgentEnd,
    AgentStart,
    CompactionEnd,
    CompactionStart,
    JudgeResult,
    MessageCommitted,
    MessageDelta,
    MessageEnd,
    MessageReasoning,
    QueueSink,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
    UsageReport,
)
from uzoocode.ai.types import Message, TextContent, Thinking, ToolCall, Usage
from uzoocode.i18n import T
from uzoocode.db import serialize_message

logger = logging.getLogger(__name__)

_FRAME_S = 1 / 60
_MAX_TOOL_ARGS = 200
_MAX_TOOL_OUTPUT = 2000
# Read-pace streaming: reveal ~`_CHARS_PER_SECOND` chars/sec on wall-clock
# (independent of frame rate), so text appears smoothly enough to read as it
# streams — unlike a fixed per-frame budget, which at 60fps dumps ~40*60=2400
# chars/sec (effectively "all at once"). A very large backlog (a huge burst)
# speeds up a bit so it doesn't take forever. Only the live thinking/answer
# region is paced; whole committed lines (tool headers, model markers) land
# once, like omp.
_CHARS_PER_SECOND = 250
_MAX_BACKLOG = 1200

# Windows console (msvcrt) function-key scan codes -> the same `(key, ansi)`
# tokens the POSIX raw reader emits, so picker/autocomplete navigation works
# identically. These arrive as ``\xe0``/``\x00`` + a single scan-code char on
# legacy conhost (Windows Terminal / modern conhost prefer VT sequences, which
# ``_win_vt_or_escape`` handles separately).
_WIN_FNKEY = {
    "H": ("key", b"[A"),  # Up
    "P": ("key", b"[B"),  # Down
    "K": ("key", b"[D"),  # Left
    "M": ("key", b"[C"),  # Right
    "G": ("key", b"[H"),  # Home
    "O": ("key", b"[F"),  # End
    "I": ("key", b"[5~"),  # PageUp
    "Q": ("key", b"[6~"),  # PageDown
    "S": ("key", b"[3~"),  # Delete
}


# Internal marker on CompactionEnd.error meaning "transcript unchanged, nothing
# was compacted" (see _compact_worker / _on_event). NOT user-facing text.
NOTHING_TO_COMPACT = "__nothing_to_compact__"


def _effective_cps(pending: int) -> float:
    """Reading pace, gently escalated when the backlog grows very large."""
    if pending <= _MAX_BACKLOG:
        return float(_CHARS_PER_SECOND)
    extra = min(3, pending // 2000)  # +1x per ~2000 pending chars, capped
    return float(_CHARS_PER_SECOND) + _CHARS_PER_SECOND * extra


def _build_console() -> Console:
    """Console for the interactive TUI.

    Rich's default Console() honors a leaked NO_COLOR / TERM=dumb from the
    launching shell and can report a non-tty stdout, which suppresses ALL color
    — the green/red edit diff, the yellow tool headers, the status lines render
    plain white. The TUI is meant to be colorful, so always force real color
    here. Non-TUI paths opt out with their own explicit plain consoles (the
    measure harness overrides ``ui._console``; ``--capture`` builds its own).
    """
    return Console(force_terminal=True, no_color=False, color_system="truecolor")


_ANSI_BUF: io.StringIO | None = None
_ANSI_CONSOLE: Console | None = None


def _ansi_row(text: Text, console: Console) -> str:
    """Render one transcript row with its rich styles as a real ANSI string.

    ``Console.render`` yields ``Segment``s whose style lives on the segment, not
    in ``segment.text`` — the old flow renderer joined only ``segment.text``, so
    every color (yellow tool headers, the green/red edit diff, dim context) was
    stripped and the whole TUI rendered plain white. Re-render the styled
    segments through a small ANSI console to keep the colors. The trailing
    newline rich's renderer appends to each row is dropped (the flow renderer's
    own separators handle row breaks).
    """
    global _ANSI_BUF, _ANSI_CONSOLE
    if _ANSI_BUF is None:
        _ANSI_BUF = io.StringIO()
        _ANSI_CONSOLE = Console(
            file=_ANSI_BUF,
            force_terminal=True,
            no_color=False,
            color_system=console.color_system or "truecolor",
        )
    else:
        _ANSI_BUF.truncate(0)
        _ANSI_BUF.seek(0)
    _ANSI_CONSOLE.print(Segments(console.render(text)), end="", highlight=False)
    row = _ANSI_BUF.getvalue()
    return row[:-1] if row.endswith("\n") else row


class StreamUI:
    """Renders the agent transcript with an explicit-flush render loop.

    Headless seam: construct with an ``agent_factory`` (no store), then drive
    ``submit()`` / ``step_frame()`` manually; see ``scripts/measure_streaming.py``.
    """

    def __init__(
        self,
        agent_factory: Callable[[], Agent],
        store=None,
        cwd: str = "",
        resume: bool = False,
        console: Console | None = None,
        policy=None,
        context_window: int = 128_000,
        compact: dict | None = None,
        cfg=None,
        language: str = "",
    ) -> None:
        self._t = T(language or (getattr(cfg, "language", "") or ""))
        self._agent_factory = agent_factory
        self._store = store
        self._cwd = cwd
        self._resume = resume
        self._console = console or _build_console()
        self._policy = policy
        self._cfg = cfg
        self._context_window = int(context_window)
        self._compact_auto = bool((compact or {}).get("auto", True))
        self._compact_reserve = int((compact or {}).get("reserve_tokens", 16384))
        self._compact_keep_recent = int((compact or {}).get("keep_recent_tokens", 20000))
        if policy is not None and policy.gate is None:
            policy.gate = ApprovalGate()
        # Oldest pending approval request awaiting a user decision (approve/deny).
        self._awaiting = None
        # Dry-run diff text for the pending approval (edit/write); modal shows it.
        self._approval_preview: str | None = None
        # Follow-up comment typed while an approval is pending; Enter submits it
        # as a deny-with-reason (delivered to the model via the tool result).
        self._approval_comment = ""
        # Scroll offset (rows below the diff bottom) into the approval diff
        # modal when it overflows the viewport; ↑/↓/PgUp/PgDn/Home/End scroll
        # the diff window. A negative sentinel (unset) means "open anchored at
        # the diff's bottom" — see _window_approval_rows.
        self._approval_scroll = -1
        self._session_id: str | None = None
        self._base_messages: list | None = None
        self._cum_usage = Usage()
        self._agent: Agent | None = None
        self._sink: QueueSink | None = None
        self._busy = False
        # Prompt queued behind an auto-compaction (run after CompactionEnd).
        self._pending_prompt = ""
        # Committed transcript lines are rich Text objects (no markup parsing),
        # so arbitrary model/user content — even "[/ x [" — renders literally.
        self._lines: list[Text] = []
        # Incoming stream text lands here first and is revealed gradually by
        # reveal() (bounded per frame), so bursts don't jump on screen.
        self._pending_t = ""
        self._pending_a = ""
        self._thinking = ""
        self._answer = ""
        self._status: str = ""
        # Always-visible context indicator (tokens + fill % of _context_window).
        # Cached by _base_messages identity — the loop copies the transcript and
        # reassigns _base_messages only after each run / load / compaction.
        self._ctx_label: str = self._t.t("ctx.init")
        self._ctx_sig: tuple | None = None
        # Exact prompt size of the in-flight request as reported by the
        # endpoint (UsageReport.request_prompt_tokens). During a run this wins
        # over the chars//4 transcript scan; it is reset whenever the base
        # transcript is replaced (new run / resume / compaction), so the scan
        # takes over again between runs.
        self._live_prompt_tokens: int | None = None
        # Last-resort overflow retry state: ``_current_prompt`` is the prompt
        # of the run in flight (retried after the compact worker shrinks the
        # transcript); ``_overflow_retried`` bounds the retry to ONE per prompt.
        self._current_prompt = ""
        self._overflow_retried = False
        # Mid-run compacted transcript stashed by the loop's overflow callback
        # (agent thread). Applied — memory + store — at AgentEnd on the UI
        # thread, when every committed message of the run has been appended.
        self._pending_compact: list[Message] | None = None
        # Summarization usage from a successful mid-run compact (AgentEnd's
        # total_usage never sees it — it is added to _cum_usage at apply time).
        self._pending_compact_usage = Usage()
        self._prompt = ""
        # Text-edit caret (insertion index into `_prompt`) for Left/Right/Home/
        # End navigation like a normal terminal. `_cursor_visible` tracks the
        # hardware cursor (hidden while busy/streaming to avoid blinking).
        self._cursor = 0
        self._cursor_visible: bool | None = None
        # Waiting-indicator state: while the agent is busy but nothing is
        # streaming (initial API round-trip, a tool running in the background),
        # the status line animates a Rich spinner so the quiet period reads as
        # activity instead of a hang.
        self._active_tool: str | None = None
        self._active_tools = 0
        self._spinner: Any = None
        self._spinner_elapsed = 0.0
        self._spinner_active = False
        # Lines scrolled up from the bottom; 0 = latest (bottom-aligned).
        self._scroll = 0
        # True while the viewport is showing an in-app scrollback window (as
        # opposed to append-style at the bottom). Used to force a clean redraw
        # when returning to the bottom.
        self._scrolled_view = False
        # Streaming-smoothness instrumentation: (monotonic, visible chars) per
        # flushed frame. Read by scripts/measure_streaming.py for a verdict.
        self._measure: list[tuple[float, int]] = []
        self._dirty = False
        self._quit = False
        # Wall-clock reveal pacing state (see reveal()).
        self._last_reveal: float | None = None
        self._reveal_credit = 0.0
        self._title_done = False
        self._first_user_prompt = ""
        # Interactive session picker (/resume menu) and /allow preset picker.
        self._picker: list | None = None
        self._pick_kind: str = "sessions"  # "sessions" | "presets"
        self._pick_idx = 0
        self._force_full = False
        # Slash-command autocomplete popup (pi-style).
        self._ac_items: list[str] | None = None
        self._ac_idx = 0
        self._input_q: "queue.Queue[object]" = queue.Queue()
        self._input_mode = "none"
        self._termios_old = None
        self._mouse_on = False
        # Flow-renderer state: which body rows and footer were physically
        # written. `_emitted_modal` marks a frame drawn with the approval
        # modal open (transcript windowed, bottom-anchored): swapping back to
        # the transcript must not run the modal's rows through the incremental
        # common-prefix rewrite.
        self._emitted_rows: list[str] = []
        self._emitted_footer = ("", "")
        self._emitted_modal = False
        # One-shot guard: `_flow_modal_frame` (approval modal, in-app
        # scrollback, swap back to the bottom) arms this so the NEXT frame
        # that reaches the incremental append path is itself an in-place
        # viewport redraw. Appending at the screen-bottom cursor after a
        # full redraw would native-scroll the screen (the reported "scroll
        # on approve"); the redraw below consumes the flag, so later appends
        # behave exactly as before.
        self._post_modal_frame = False
        # Actual terminal row count of the last-written footer (prompt may wrap
        # across several lines); used to reposition before the next redraw.
        self._emitted_footer_h = 0
        self._flow_started = False
        # Last-flushed frame snapshot, to skip redundant refreshes. `_last_prompt`
        # starts as a sentinel so the very first tick always draws a frame.
        self._last_visible = ("", "")
        self._last_prompt: str | None = None
        self._last_status = ""
        self._last_approval_scroll = -1
        self._last_scroll = 0
        # Incremental fold cache: folded rows for the committed transcript
        # lines. `_lines` only ever grows by append (never mutates in place),
        # so each cached item stays valid forever; new lines are folded once at
        # their append point instead of re-folding the whole transcript every
        # frame. The live tail (thinking/answer/ac) is still folded fresh per
        # frame. Reset by `_clear_transcript`.
        self._committed_rows: list[str] = []
        self._lines_committed = 0

    # ------------------------------------------------------------ runtime --

    def _ensure_runtime(self) -> None:
        """Create the agent + sink on first use (works headless, pre-run())."""
        if self._agent is None:
            self._agent = self._agent_factory()
            self._new_sink()

    def _new_sink(self) -> None:
        self._sink = QueueSink()

    def drain_nowait(self) -> None:
        """Pull every available agent event into state (dirty/pending)."""
        if self._sink is None:
            return
        while True:
            try:
                event = self._sink.queue.get_nowait()
            except queue.Empty:
                break
            self._on_event(event)

    # ------------------------------------------------------------ reveal ---

    def reveal(self) -> None:
        """Pace streamed text into the visible `_thinking`/`_answer` at a steady
        read-pace (``_effective_cps`` chars/sec on wall-clock), thinking first,
        preserving stream order. Time-based, so the rate is the same whether we
        run at 60fps, 30fps, or from a headless harness."""
        pending = len(self._pending_t) + len(self._pending_a)
        if pending == 0:
            self._last_reveal = None
            self._reveal_credit = 0.0
            return
        now = time.monotonic()
        if self._last_reveal is None:
            # Jump-start so the first characters appear immediately.
            self._last_reveal = now
            self._reveal_credit += _effective_cps(pending) * 0.15
        else:
            self._reveal_credit += (now - self._last_reveal) * _effective_cps(pending)
            self._last_reveal = now
        budget = int(self._reveal_credit)
        self._reveal_credit -= budget
        if budget <= 0:
            return
        budget = min(budget, pending)
        if self._pending_t:
            take = min(budget, len(self._pending_t))
            self._thinking += self._pending_t[:take]
            self._pending_t = self._pending_t[take:]
            budget -= take
        if budget > 0 and self._pending_a:
            take = min(budget, len(self._pending_a))
            self._answer += self._pending_a[:take]
            self._pending_a = self._pending_a[take:]

    # ------------------------------------------------------------- frame ---

    def _compose_body(self) -> Text:
        if self._picker is not None:
            return self._compose_picker()
        if self._awaiting is not None and self._approval_preview is not None:
            return self._compose_approval()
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
        if self._ac_items:
            body.append("\n")
            for i, name in enumerate(self._ac_items):
                cmd = next((c for c in self._t.slashes if c["name"] == name), {})
                desc = cmd.get("description", "")
                text = f"/{name}  {desc}"
                if i == self._ac_idx:
                    body.append("> " + text, style="reverse")
                else:
                    body.append("  " + text)
                body.append("\n")
        return body

    def _compose_picker(self) -> Text:
        """Modal picker body (sessions or /allow presets) with the row highlighted."""
        if self._pick_kind == "tools":
            body = Text(
                self._t.t("picker.tools_title"),
                style="dim",
            )
            body.append("\n")
            for i, row in enumerate(self._picker or []):
                state = self._t.t("picker.toggle_on" if row["enabled"] else "picker.toggle_off")
                line = f"{row['name']}: {state}"
                if i == self._pick_idx:
                    body.append("> " + line, style="reverse")
                else:
                    body.append("  " + line)
                body.append("\n")
            return body
        if self._pick_kind == "presets":
            labels = {
                "all": self._t.t("preset.all"),
                "this_folder": self._t.t("preset.this_folder"),
                "require_approval": self._t.t("preset.require_approval"),
            }
            body = Text(
                self._t.t("picker.allow_title"),
                style="dim",
            )
            body.append("\n")
            for i, name in enumerate(self._picker or []):
                line = labels.get(name, name)
                if i == self._pick_idx:
                    body.append("> " + line, style="reverse")
                else:
                    body.append("  " + line)
                body.append("\n")
            return body
        body = Text(self._t.t("picker.sessions_title"), style="dim")
        body.append("\n")
        for i, s in enumerate(self._picker or []):
            title = s.title or self._t.t("session.untitled")
            line = self._t.t("session.line", i=i + 1, title=title, cwd=s.cwd, count=s.message_count)
            if i == self._pick_idx:
                body.append("> " + line, style="reverse")
            else:
                body.append("  " + line)
            body.append("\n")
        return body

    def _approval_parts(self) -> tuple[Text, Text, Text]:
        """(header, diff, comment) text for the approval modal.

        Split so the flow renderer can pin the header (top) and the in-progress
        deny-comment (bottom) while scrolling only the diff window in between —
        the comment stays visible as the user types it instead of landing below
        the overflow fold."""
        req = self._awaiting
        tool = req.name if req is not None else "tool"
        header = Text(
            self._t.t("approval.header", tool=tool),
            style="bold",
        )
        diff = self._diff_text(self._approval_preview) if self._approval_preview else Text()
        comment = (
            Text("> " + self._approval_comment, style="bold blue")
            if self._approval_comment
            else Text()
        )
        return header, diff, comment

    def _compose_approval(self) -> Text:
        """Modal body while an edit/write approval with a diff is pending."""
        header, diff, comment = self._approval_parts()
        body = Text()
        body.append_text(header)
        body.append("\n\n")
        body.append_text(diff)
        if comment.plain:
            body.append("\n")
            body.append_text(comment)
        return body

    @staticmethod
    def _diff_text(diff: str) -> Text:
        """A unified diff colored like the committed transcript (reuses _append_diff's map)."""
        t = Text()
        for line in diff.splitlines():
            if line.startswith("--- ") or line.startswith("+++ "):
                continue
            if line.startswith("@@"):
                style = "cyan"
            elif line.startswith("+"):
                style = "green"
            elif line.startswith("-"):
                style = "red"
            elif line.startswith(" "):
                style = "dim"
            else:
                style = ""
            t.append(line + "\n", style=style)
        return t

    def _footer(self) -> Text:
        f = Text()
        f.append(f"> {self._prompt}")
        f.append("\n" + self._context_label())
        if self._status:
            f.append("\n" + self._status)
        return f

    def _footer_rows(self) -> int:
        """Terminal rows the current footer occupies (blank + prompt + context +
        optional status).

        The prompt can wrap past the right edge; the flow renderer must know the
        real height to reposition before redrawing, else long input duplicates.

        Height is derived from terminal cell width (``ceil(cell_len/width)``) to
        match real terminal hardware wrap — rich's ``Text.wrap`` mis-splits long
        unbroken words and would overcount at wrap boundaries."""
        width = max(1, self._console.width)
        rows = 1  # blank separator row
        rows += self._line_rows(self._prompt, "> ")
        rows += self._line_rows(self._context_label(), "")
        if self._status:
            rows += self._line_rows(self._status, "")
        return rows

    def _line_rows(self, text: str, prefix: str = "") -> int:
        """Terminal rows ``text`` occupies when written (``prefix`` on line 0).

        Handles literal newlines (multiline paste/comment) in addition to
        cell-width wrapping, ``ceil(cell_len/width)`` per logical line."""
        width = max(1, self._console.width)
        lines = text.split("\n")
        n = 0
        for i, ln in enumerate(lines):
            full = (prefix + ln) if i == 0 else ln
            n += max(1, -(-cell_len(full) // width))
        return n

    def compose(self, height: int | None = None) -> Text:
        """The single frame: committed lines + live thinking/answer + blank +
        prompt + status. Pure function of state (no I/O). With ``height`` the
        body region is windowed to fit, honoring ``_scroll`` (prompt/status
        stay pinned at the bottom)."""
        body = self._compose_body()
        footer = self._footer()
        frame = Text()
        if height is None:
            frame.append_text(body)
            frame.append("\n")
            frame.append_text(footer)
            return frame
        # Window the body to `height` terminal rows, keeping prompt/status pinned.
        # Rows are counted AFTER folding long lines to the terminal width, so
        # the frame never overflows the viewport — an overflow would make the
        # terminal scroll each frame and pile the same text into scrollback
        # (duplicated text when scrolling up with the native scrollbar).
        footer_rows = 1 + (1 if self._status else 0) + 1  # prompt + status + context
        avail = max(0, height - footer_rows - 1)  # 1 blank separator row
        width = max(1, self._console.width)
        segs = list(body.split("\n"))
        if segs and not segs[-1].plain:
            segs.pop()
        # Fold each logical line to the terminal width -> exact terminal rows.
        grid: list[Text] = []
        for seg in segs:
            wrapped = list(seg.wrap(self._console, width))
            grid.extend(wrapped if wrapped else [Text("")])
        total = len(grid)
        # 'scroll' hides rows below the viewport; clamp so deep scroll reaches
        # the very top instead of running off it (Home shows line 0).
        end = min(total, max(avail, total - self._scroll))
        start = min(end, max(0, end - avail))
        for r in grid[start:end]:
            frame.append_text(r)
            frame.append("\n")
        frame.append("\n")
        frame.append_text(footer)
        return frame

    def render_frame_text(self) -> str:
        """Plain text of the full frame (headless seam for the measure harness)."""
        return self.compose().plain

    def _needs_flush(self) -> bool:
        vis = (self._thinking, self._answer)
        return (
            self._dirty
            or vis != self._last_visible
            or self._prompt != self._last_prompt
            or self._status != self._last_status
            or self._scroll != self._last_scroll
            or self._approval_scroll != self._last_approval_scroll
        )

    def _mark_flushed(self) -> None:
        self._last_visible = (self._thinking, self._answer)
        self._last_prompt = self._prompt
        self._last_status = self._status
        self._last_scroll = self._scroll
        self._last_approval_scroll = self._approval_scroll
        # Keep frames coming until the pending buffer is fully drained.
        self._dirty = bool(self._pending_t or self._pending_a)

    def _flush(self, live) -> None:
        """One render tick: drain events, reveal, flush exactly one frame.

        With a ``Live`` (terminal mode) the composed frame is pushed through
        ``live.update()`` + ``live.refresh()`` — rich.Live redraws IN PLACE
        (cursor movement + per-row diffs), never erasing the whole screen each
        frame, so the terminal's native scrollback stays clean (no duplicate or
        incremental frames piling up, exactly like omp). ``live=None`` is the
        headless seam: same reveal+flush with no control sequences."""
        self.drain_nowait()
        self.reveal()
        if not self._needs_flush():
            return
        composed = self.compose()  # full frame; Live overflow shows it in normal buffer
        if live is not None:
            live.update(composed)
            live.refresh()
        else:
            self._console.print(composed, end="")
        self._measure.append((time.monotonic(), len(self._thinking) + len(self._answer)))
        self._mark_flushed()

    def step_frame(self) -> int:
        """Headless tick: one reveal+flush with no Live. Returns visible chars."""
        self._flush(None)
        return len(self._thinking) + len(self._answer)

    # ------------------------------------------------ flow renderer (normal) -

    def _fold_text_segments(self, segs: list[Text], width: int, ansi: bool) -> None:
        for seg in segs:
            wrapped = list(seg.wrap(self._console, width)) or [Text("")]
            for wr in wrapped:
                self._committed_rows.append(
                    _ansi_row(wr, self._console) if ansi else wr.plain
                )

    def _commit_new_lines(self) -> None:
        """Incrementally fold terminal rows for committed lines appended since
        the last fold (only ``_new`` lines are wrapped — the whole transcript
        is never re-folded). Each line contributes its own ``split("\\n")``
        segments; the phantom trailing-empty from the boundary newline is a
        caller-side concern, exactly as in full-body folding."""
        if self._lines_committed == len(self._lines):
            return
        width = max(1, self._console.width)
        for line in self._lines[self._lines_committed:]:
            self._fold_text_segments(list(line.split("\n")), width, True)
            self._lines_committed += 1

    def _live_tail_rows(self, width: int) -> list[str]:
        """Folded rows for the live tail (thinking + answer + ac popup) that
        changes every streaming frame. Only this tail is re-folded per frame."""
        tail = Text()
        if self._thinking:
            tail.append("··· " + self._thinking, style="dim italic")
        if self._answer:
            if self._thinking:
                tail.append("\n\n")
            tail.append(self._answer)
        if self._ac_items:
            tail.append("\n")
            for i, name in enumerate(self._ac_items):
                cmd = next((c for c in self._t.slashes if c["name"] == name), {})
                desc = cmd.get("description", "")
                text = f"/{name}  {desc}"
                if i == self._ac_idx:
                    tail.append("> " + text, style="reverse")
                else:
                    tail.append("  " + text)
                tail.append("\n")
        segs = tail.split("\n")
        if segs and not segs[-1].plain:
            segs.pop()
        rows: list[str] = []
        for seg in segs:
            wrapped = list(seg.wrap(self._console, width)) or [Text("")]
            for wr in wrapped:
                rows.append(_ansi_row(wr, self._console))
        return rows

    def _body_terminal_rows(self, ansi: bool) -> list[str]:
        """The transcript body as terminal rows (each <= console width). With
        ``ansi=True`` they carry styling; plain otherwise. Used by the flow
        renderer so the native scrollback gets real session content.

        Incremental: committed transcript lines are immutable after append, so
        their folded rows are cached once and only newly-appended lines get
        folded (`_commit_new_lines`); the live tail (thinking/answer/ac) that
        changes each streaming frame is folded fresh. This keeps a streaming
        re-render O(active tail) instead of O(entire transcript)."""
        if self._picker is not None:
            return self._picker_rows()
        if self._awaiting is not None and self._approval_preview is not None:
            return self._approval_rows()
        self._commit_new_lines()
        width = max(1, self._console.width)
        rows = list(self._committed_rows)
        tail = self._live_tail_rows(width)
        # Match full-body folding: it pops one trailing empty segment. The tail
        # already pops its own; when no tail content follows, the committed
        # region's trailing empty must be collapsed too (it becomes internal —
        # and thus kept — once a later line is appended).
        if not tail and rows and rows[-1] == "":
            rows.pop()
        rows.extend(tail)
        return rows

    def _picker_rows(self) -> list[str]:
        """Full refresh rows for the modal session picker (open/close forces a
        full redraw, so no committed-line caching applies).

        A long session list is windowed to the terminal height so the modal fits
        on screen: overflowing the viewport would native-scroll and corrupt the
        flow renderer's cursor arithmetic, duplicating rows during arrow
        navigation."""
        picker = self._compose_picker()
        width = max(1, self._console.width)
        segs = picker.split("\n")
        if segs and not segs[-1].plain:
            segs.pop()
        rows: list[str] = []
        for seg in segs:
            wrapped = list(seg.wrap(self._console, width)) or [Text("")]
            for wr in wrapped:
                rows.append(_ansi_row(wr, self._console))
        height = self._console.height
        if height and len(rows) > height - 3:
            rows = self._window_picker_rows(rows, height - 3)
        return rows

    def _window_picker_rows(self, rows: list[str], capacity: int) -> list[str]:
        """Keep the picker header plus a scrollable window of items in ``capacity``.

        Up/down hint rows appear when items are scrolled; the selected row stays
        in the window, centered when possible."""
        header = rows[0]
        items = rows[1:]
        n_items = len(items)
        avail = capacity - 1  # header occupies one row
        if n_items <= avail or capacity < 2:
            return [header] + items
        avail = max(1, avail - 2)  # reserve rows for up/down hints
        start = min(n_items - avail, max(0, self._pick_idx - avail // 2))
        window = items[start:start + avail]
        out = [header]
        if start > 0:
            out.append(self._t.t("picker.more_up", n=start))
        out.extend(window)
        if start + len(window) < n_items:
            out.append(self._t.t("picker.more_down", n=n_items - start - len(window)))
        return out

    def _approval_rows(self) -> list[str]:
        """Fold the approval diff modal to terminal rows, windowed to the viewport.

        The modal must fit on screen so the flow renderer's in-place redraw
        stays aligned (no native-scroll duplication). The header row and the
        deny-comment input are pinned (top and bottom); only the diff middle is
        a scrollable window honoring ``_approval_scroll`` (↑/↓/PgUp/PgDn/
        Home/End), with up/down hint rows — so truncated diff lines stay
        reachable and the in-progress comment stays visible as it's typed."""
        header, diff, comment = self._approval_parts()
        width = max(1, self._console.width)

        def fold(widget: Text) -> list[str]:
            segs = widget.split("\n")
            if segs and not segs[-1].plain:
                segs.pop()
            out: list[str] = []
            for seg in segs:
                wrapped = list(seg.wrap(self._console, width)) or [Text("")]
                for wr in wrapped:
                    out.append(_ansi_row(wr, self._console))
            return out

        header_rows = fold(header)
        diff_rows = fold(diff)
        comment_rows = fold(comment)
        height = self._console.height
        # No overflow: the whole modal (header + diff + comment) fits.
        if not height or len(header_rows) + len(diff_rows) + len(comment_rows) <= height - 3:
            rows = header_rows + [""] + diff_rows
            if comment_rows:
                rows += comment_rows
            return rows
        return self._window_approval_rows(header_rows, diff_rows, comment_rows, height - 3)

    def _window_approval_rows(
        self, header: list[str], diff: list[str], comment: list[str], capacity: int
    ) -> list[str]:
        """Keep the modal header (top) and deny-comment (bottom) pinned; scroll
        only the diff window in between, honoring ``_approval_scroll`` (rows
        below the diff's bottom; negative sentinel = open anchored at the
        bottom, clamped below).

        Up/down hint rows appear when the diff is scrolled; the stored offset is
        clamped back after windowing so overscroll at either end can't
        accumulate (coming back the other way reacts on the first keypress)."""
        n_diff = len(diff)
        avail = max(1, capacity - len(header) - len(comment) - 1 - 2)  # -1 blank, -2 hints
        if n_diff <= 1:
            avail = max(1, capacity - len(header) - len(comment) - 1)
        max_start = max(0, n_diff - avail)
        if self._approval_scroll < 0:
            start = max_start  # open showing the diff's bottom (latest changes)
        else:
            start = min(max_start, self._approval_scroll)
        # Clamp back so overscroll at either end can't accumulate.
        self._approval_scroll = start
        window = diff[start:start + avail]
        out = list(header)
        out.append("")
        if n_diff and start > 0:
            out.append(self._t.t("picker.more_up", n=start))
        out.extend(window)
        if start + len(window) < n_diff:
            out.append(self._t.t("picker.more_down", n=n_diff - start - len(window)))
        if comment:
            out += comment
        return out

    def _flush_flow(self) -> None:
        """Write the growing transcript APPEND-style on the normal buffer.

        Each body row is written to the terminal once, so it lands in the
        terminal's native scrollback exactly once (no duplicate copies). Each
        rewrite anchors at the ABSOLUTE bottom of the viewport (CUP to the last
        row) before moving up the small tail+footer, so the cursor arithmetic
        stays inside the viewport even after the terminal scrolls — no stray
        erasing of content above, no misalignment."""
        self.drain_nowait()
        self.reveal()
        self._tick_spinner()
        if self._flow_started and not self._force_full and not self._needs_flush():
            return
        rows = self._body_terminal_rows(True)
        footer = (self._render_prompt(), self._status, self._context_label())
        modal = self._awaiting is not None and self._approval_preview is not None

        # Approval modal open: the modal body IS the screen — window the
        # transcript so the frame fits the viewport, and re-render the whole
        # thing in place. The modal's rows are windowed output, not append
        # content, so they must never run through the incremental
        # common-prefix rewrite below (a modal -> transcript swap would then
        # move the cursor up over the modal rows and native-scroll the screen).
        if modal:
            # Keep the one-shot flag lifecycle explicit: a stale True from a
            # previous modal must not force a spurious redraw after this one's
            # first append frame. `_flow_modal_frame` re-arms it anyway.
            self._post_modal_frame = False
            self._flow_modal_frame(rows, footer)
            self._emitted_modal = True
            return

        # In-app scrollback: when the user has scrolled up (PageUp/Home/↑/wheel),
        # window the full in-memory transcript honoring `_scroll` with the footer
        # pinned, and re-render that window in place. This makes the WHOLE
        # history browsable even when the session exceeds the terminal's native
        # scrollback buffer (which evicts the top on long resumes) — plain
        # append-style would leave the earliest lines unreachable.
        if self._scroll > 0:
            self._scrolled_view = True
            self._flow_modal_frame(rows, footer)
            return

        # Returned to the bottom from a non-append view (in-app scrollback or
        # the approval modal): redraw the live bottom frame in place — clear
        # and write from the top so the whole frame overwrites the viewport
        # with no scrollback churn. The user must NOT see the transcript jump
        # or the view scroll just because the modal closed or the scrollback
        # view ended. (A cursor-up incremental rewrite here is what used to
        # produce the reported scroll: cursor-up arithmetic over modal rows
        # moved the cursor over content the terminal had already scrolled.)
        if self._scrolled_view or self._emitted_modal:
            self._scrolled_view = False
            self._post_modal_frame = False
            self._emitted_modal = False
            self._flow_modal_frame(rows, footer)
            return

        if self._flow_started and rows == self._emitted_rows and footer == self._emitted_footer:
            return
        # One-shot: the first frame after a viewport redraw must also be drawn
        # in place (see `_post_modal_frame` in __init__).
        if self._post_modal_frame:
            self._flow_modal_frame(rows, footer)
            # `_flow_modal_frame` re-arms the flag; this redraw consumes it.
            self._post_modal_frame = False
            return
        k = 0
        while (
            k < len(self._emitted_rows) and k < len(rows) and rows[k] == self._emitted_rows[k]
        ):
            k += 1
        old_tail = len(self._emitted_rows) - k  # previously-emitted rows being replaced
        prev_footer_h = self._emitted_footer_h  # real height, prompt may wrap
        file = self._console.file
        text = "".join(r + "\n" for r in rows[k:])
        text += "\n"
        text += f"> {footer[0]}"
        text += "\n" + footer[2]  # context bar, always visible
        if footer[1]:
            text += "\n" + footer[1]
        if self._force_full:
            # Modal switch (picker open/close): redraw the whole visible screen.
            file.write("\x1b[H\r\x1b[J")
        elif self._flow_started:
            # Move up to the top row this update replaces. From the end of the
            # previous footer to the first replaced body row k is
            # old_tail + prev_footer_h - 1 rows (prev_footer_h counts the blank
            # separator + every wrapped prompt/status line that was written).
            up = old_tail + prev_footer_h - 1
            if up > 0:
                file.write(f"\x1b[{up}A")
            # CUU keeps the column (end of the status line); return to column 0
            # so \x1b[J clears whole lines and the rewrite starts at the left
            # edge (no leftover prefix / no shifted indentation). Clear runs to
            # the end of the screen, erasing the entire old footer region even
            # when it wrapped across several rows.
            file.write("\r\x1b[J")
        file.write(text)
        file.flush()
        self._sync_cursor(file)
        self._emitted_rows = rows
        self._emitted_footer = footer
        self._emitted_footer_h = self._footer_rows()
        self._emitted_modal = False
        self._flow_started = True
        self._force_full = False
        self._mark_flushed()

    def _flow_scroll_text(self, rows: list[str], footer) -> str:
        """Terminal text for one in-app scrollback frame: an ``_scroll``-offset
        window of the full transcript rows plus the pinned prompt/status footer.

        Mirrors ``compose(height)`` windowing (footer pinned at the bottom) so
        scrolling up reveals older history even when the terminal's native
        scrollback buffer has evicted the earliest lines."""
        height = max(1, self._console.height)
        avail = max(0, height - self._footer_rows())
        total = len(rows)
        # 'scroll' hides rows below the viewport; its bottom edge sits at
        # `total - scroll`. Clamp the edge so the window never runs off the top:
        # once fewer than `avail` rows remain below it (i.e. we've scrolled deep),
        # anchor at the very top and fill the viewport (Home reaches line 0).
        end = min(total, max(avail, total - self._scroll))
        start = min(end, max(0, end - avail))
        window = rows[start:end]
        text = "".join(r + "\n" for r in window)
        text += "\n"
        text += f"> {footer[0]}"
        text += "\n" + footer[2]
        if footer[1]:
            text += "\n" + footer[1]
        return text

    def _flow_modal_frame(self, rows: list[str], footer) -> None:
        """Draw one viewport-sized frame in place: ``_scroll``-offset window of
        the body rows plus the pinned prompt/status footer.

        Used for every non-append frame: the approval modal (its rows are
        windowed output, not scrollback content), the in-app scrollback view,
        and clean-anchor redraws when returning to the bottom (from a scrollback
        view or after the approval modal closes). The frame is always at most
        one screen and is drawn from the top of the screen, so writing it never
        native-scrolls the buffer."""
        file = self._console.file
        file.write("\x1b[H\r\x1b[J")
        file.write(self._flow_scroll_text(rows, footer))
        file.flush()
        self._sync_cursor(file)
        self._emitted_rows = rows
        self._emitted_footer = footer
        self._emitted_footer_h = self._footer_rows()
        self._flow_started = True
        self._force_full = False
        self._mark_flushed()
        # Arm the one-shot guard in `_flush_flow`: the next incremental frame
        # must be an in-place redraw, not a bottom-anchored append.
        self._post_modal_frame = True

    # ---------------------------------------------------------- commit -----

    def _append_line(self, text: str, style: str = "") -> None:
        self._lines.append(Text(text, style=style))
        self._dirty = True

    def _append_diff(self, diff: str) -> None:
        # No truncation: the flow renderer writes every row into the terminal's
        # native scrollback, so a long diff is fully reachable by scrolling back.
        for raw in diff.splitlines():
            line = raw.rstrip("\n")
            if line.startswith("--- ") or line.startswith("+++ "):
                continue
            if line == r"\ No newline at end of file":
                continue
            if line.startswith("@@"):
                style = "cyan"
            elif line.startswith("+"):
                style = "green"
            elif line.startswith("-"):
                style = "red"
            elif line.startswith(" "):
                style = "dim"
            else:
                style = ""
            self._append_line(line, style)

    def _append_tool_body(self, content: str, metadata: dict, style: str) -> None:
        """Render a tool's output below its ``└─ [ok]/[error]`` line.

        For edits this is the colored diff (metadata["diff"]); for every other
        tool it's the returned ``content`` (bash stdout/stderr, read/write
        acknowledgements, ...), truncated to bound huge reads. Mirrored by
        ``_append_history`` so resumed sessions render identically.
        """
        diff = (metadata or {}).get("diff")
        if diff:
            self._append_diff(diff)
            return
        if content:
            if len(content) > _MAX_TOOL_OUTPUT:
                content = (
                    content[:_MAX_TOOL_OUTPUT]
                    + f"\n…<truncated {len(content) - _MAX_TOOL_OUTPUT} chars>"
                )
            for line in content.splitlines():
                self._append_line(line, style)

    def _commit_live(self) -> None:
        """Flush ALL streamed (and still-pending) thinking/answer into the
        transcript at a boundary (tool call / agent end).

        Model text that precedes tool calls streams in via reveal() at read-pace;
        without draining the pending buffers here, only the revealed prefix would
        be committed before the ⚙ header, leaving the rest to render below the
        tool line it precedes (and below its output after approval). Draining
        before a tool header keeps the model's text above the tool call + output.
        """
        if self._pending_t:
            self._thinking += self._pending_t
            self._pending_t = ""
        if self._pending_a:
            self._answer += self._pending_a
            self._pending_a = ""
        if self._thinking.strip():
            self._lines.append(Text("··· " + self._thinking, style="dim italic"))
        if self._answer.strip():
            self._lines.append(Text(self._answer, style="white"))
        self._thinking = ""
        self._answer = ""
        self._dirty = True

    def _set_status(self, model: str | None = None) -> None:
        # While an approval is awaiting a decision, the approve/deny prompt owns
        # the status line — don't let event-driven model/usage updates clobber it.
        # Model name only; the context length/fill live on their own pinned footer
        # line (_context_label) so they stay visible regardless of the transient
        # status (spinner, approval prompt, …).
        if self._awaiting is not None:
            return
        self._status = model or ""
        self._dirty = True

    def _context_label(self) -> str:
        """Always-visible ``context <tokens> · <pct>% / <window>k`` footer line.

        Between runs it is cached by ``_base_messages`` identity (the loop
        copies the transcript and reassigns only after a run/load/compaction).
        During a run each :class:`UsageReport` carries the endpoint-exact
        prompt size of the last request, which replaces the cached chars//4
        estimate so the indicator tracks real context growth live."""
        if self._context_window <= 0:
            return self._t.t("ctx.na")
        if self._live_prompt_tokens is not None:
            # Endpoint-exact count wins during a run (the chars//4 scan misses
            # in-flight growth and differs from the real prompt size).
            tok = self._live_prompt_tokens
        else:
            sig = (id(self._base_messages), bool(self._compact_auto))
            if sig == self._ctx_sig and self._ctx_label:
                return self._ctx_label
            self._ctx_sig = sig
            tok = self._context_tokens()
        pct = tok / self._context_window * 100
        label = self._t.t("ctx.line", tok=tok, pct=pct, window=self._context_window // 1000)
        if self._compact_auto:
            label += self._t.t("ctx.auto_suffix")
        self._ctx_label = label
        self._dirty = True
        return self._ctx_label

    def _spinner_glyph(self) -> str:
        """Current spinner frame (plain text) for the waiting status line."""
        if self._spinner is None:
            try:
                from rich.spinner import Spinner

                self._spinner = Spinner("dots", style="yellow")
            except ImportError:
                self._spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        gly = self._spinner
        if isinstance(gly, str):
            return gly[int(self._spinner_elapsed * 10) % len(gly)]
        return gly.render(self._spinner_elapsed).plain

    def _render_prompt(self) -> str:
        """Prompt text for the footer. When the caret is pulled back from the
        end it's drawn as a reverse-video block (the hardware cursor hides in
        that state); at the end the plain text + visible cursor are used."""
        p = self._prompt
        i = self._cursor
        if i < len(p):
            return p[:i] + "\x1b[7m" + p[i] + "\x1b[0m" + p[i + 1:]
        return p

    def _sync_cursor(self, file) -> None:
        """Show the hardware cursor only while idle at the end of the prompt
        (editing); hide it during streaming/waiting so it doesn't blink or get
        dragged by the in-place redraw on Windows conhost."""
        use = (
            not self._busy
            and self._awaiting is None
            and self._picker is None
            and self._cursor == len(self._prompt)
        )
        if use != self._cursor_visible:
            file.write("\x1b[?25h" if use else "\x1b[?25l")
            self._cursor_visible = use

    def _tick_spinner(self) -> None:
        """Animate the status line while the agent is busy but no text is
        streaming, so a quiet wait (initial API round-trip, a backgrounded
        tool) reads as activity instead of a hang. Gated on ``_active_tools``
        to name the specific tool awaited; otherwise it's the model reply."""
        waiting = (
            self._busy
            and not (self._pending_t or self._pending_a)
            and not (self._thinking or self._answer)
            and self._awaiting is None
            and self._picker is None
        )
        if self._spinner_active and not waiting:
            # The wait ended (streaming resumed / run finished): drop the
            # still-label once. Do NOT call _set_status here — the
            # event-driven _set_status calls run on the agent event queue
            # and can land AFTER this cleanup, clobbering the spinner
            # (seen as a frozen "waiting for <tool>…" after a tool
            # finished while the next model request was already
            # streaming). Releasing the flag is enough.
            self._spinner_active = False
            return
        if not waiting:
            return
        self._spinner_active = True
        self._spinner_elapsed += _FRAME_S
        glyph = self._spinner_glyph()
        if self._active_tool:
            label = self._t.t("wait.tool", tool=self._active_tool)
        else:
            label = self._t.t("wait.model")
        self._status = f"{glyph} {label}"
        self._dirty = True

    def _context_tokens(self) -> int:
        """Character-based estimate; overridden by the endpoint-exact count
        (``_live_prompt_tokens``) while a run is in flight."""
        return sum(estimate_tokens(m) for m in (self._base_messages or []))

    # ------------------------------------------------------------- events --

    def _on_event(self, event) -> None:
        if isinstance(event, AgentStart):
            # Fresh run: drop the previous run's endpoint-exact count so the
            # indicator falls back to the transcript scan until the first
            # UsageReport of this run.
            self._live_prompt_tokens = None
            self._set_status(model=event.model or "(default)")
            self._model = event.model or ""
            self._append_line(self._t.t("event.model", model=event.model or "(default)"), "bold cyan")
        elif isinstance(event, TurnStart):
            self._append_line(self._t.t("event.turn", turn=event.turn), "dim")
        elif isinstance(event, MessageReasoning):
            self._pending_t += event.text
            self._dirty = True
        elif isinstance(event, MessageDelta):
            self._pending_a += event.text
            self._dirty = True
        elif isinstance(event, ToolExecutionStart):
            self._commit_live()
            self._active_tool = event.name
            self._active_tools += 1
            desc = format_tool_call(event.name, event.arguments)
            if len(desc) > _MAX_TOOL_ARGS:
                desc = desc[:_MAX_TOOL_ARGS] + "..."
            self._append_line(f"⚙ {event.name} {desc}", "yellow")
            self._dirty = True
        elif isinstance(event, ToolExecutionEnd):
            mark = "ok" if not event.is_error else "error"
            self._active_tools = max(0, self._active_tools - 1)
            if not self._active_tools:
                self._active_tool = None
            self._append_line(f"  └─ [{mark}] ({event.duration_s:.2f}s)", "dim")
            self._append_tool_body(event.result, event.metadata, "red" if event.is_error else "dim")
        elif isinstance(event, UsageReport):
            self._set_status()
            if event.request_prompt_tokens is not None:
                self._live_prompt_tokens = event.request_prompt_tokens
            # Persist cumulative usage so a mid-run quit doesn't lose accounting.
            if self._store is not None and self._session_id is not None:
                self._store.update_usage(self._session_id, event.usage)
        elif isinstance(event, JudgeResult):
            # The judge verdict is internal bookkeeping — persist it but never
            # surface it as a transcript row (it would spam "⚖ judge: …").
            if self._store is not None and self._session_id is not None:
                self._store.record_judge(
                    self._session_id,
                    event.verdict,
                    event.answer,
                    event.message_tail,
                    event.question,
                )
        elif isinstance(event, MessageCommitted):
            # Incremental persistence: each finalized message batch is written as
            # soon as it completes, so quitting mid-run only ever loses the
            # in-flight (not-yet-finalized) turn — never the whole session.
            if (
                self._store is not None
                and self._session_id is not None
                and event.messages
            ):
                self._store.append_messages(self._session_id, event.messages)
        elif isinstance(event, CompactionStart):
            self._append_line(self._t.t("event.compact_start"), "dim")
        elif isinstance(event, CompactionEnd):
            if event.error == NOTHING_TO_COMPACT:
                self._append_line(f"── {self._t.t('compact.nothing')} ──", "dim")
            elif event.error:
                self._append_line(self._t.t("event.compact_fail", error=event.error), "red")
            else:
                self._append_line(self._t.t("event.compact_done", kept=event.kept), "bold")
                self._set_status()
            if event.run_prompt:
                self._run_prompt(event.run_prompt)
        elif isinstance(event, AgentEnd):
            self._commit_live()
            self._apply_pending_compact()
            if event.finish_reason == "error":
                self._append_line(self._t.t("event.error_end"), "red")
                if event.error:
                    self._append_line(event.error, "red")
                # Last-resort overflow recovery: the loop's in-run compact+retry
                # already failed (or was unavailable). Compact once here and
                # re-run the same prompt — bounded to ONE retry per prompt via
                # ``_overflow_retried`` (no retry storms on repeated overflow).
                if (
                    event.error_kind == "context_overflow"
                    and not self._overflow_retried
                    and self._agent is not None
                ):
                    self._overflow_retried = True
                    self._append_line(self._t.t("event.compact_overflow"), "yellow")
                    self._pending_prompt = self._current_prompt
                    threading.Thread(target=self._compact_worker, daemon=True).start()
                    return
            elif event.finish_reason in ("turn_limit", "truncated", "unfinished"):
                reason = {
                    "turn_limit": self._t.t("event.reason.turn_limit", turns=event.turns),
                    "truncated": self._t.t("event.reason.truncated"),
                    "unfinished": self._t.t("event.reason.unfinished"),
                }.get(event.finish_reason, event.finish_reason)
                self._append_line(
                    self._t.t("event.interrupted", reason=reason),
                    "yellow",
                )
            else:
                self._append_line(
                    self._t.t("event.done", reason=event.finish_reason, turns=event.turns),
                    "bold",
                )
                if event.total_usage.seen:
                    usage = event.total_usage
                    stats = (
                        f"{usage.prompt_tokens} prompt / "
                        f"{usage.completion_tokens} output"
                    )
                    if (
                        usage.cached_tokens is not None
                        and usage.prompt_tokens > 0
                    ):
                        rate = usage.cached_tokens / usage.prompt_tokens * 100
                        stats += self._t.t("stats.cache", rate=rate)
                    self._append_line(stats, "dim")
            if self._store is not None and self._session_id is not None:
                self._store.update_finish_reason(self._session_id, event.finish_reason)
            self._busy = False
            self._live_prompt_tokens = None
            self._dirty = True

    # --------------------------------------------------------- history ui ---

    def _append_history(self) -> None:
        if self._store is None or self._session_id is None:
            return
        history = self._store.load_branch(self._session_id)
        if not history:
            return
        self._append_line(self._t.t("event.history"), "dim")
        for m in history:
            if m.role == "system":
                continue
            if m.role == "assistant":
                for block in m.content:
                    if isinstance(block, Thinking):
                        if block.text.strip():
                            self._append_line("··· " + block.text, "dim italic")
                    elif isinstance(block, TextContent) and block.text.strip():
                        self._append_line(block.text, "white")
                    elif isinstance(block, ToolCall):
                        desc = format_tool_call(block.name, block.arguments)
                        if len(desc) > _MAX_TOOL_ARGS:
                            desc = desc[:_MAX_TOOL_ARGS] + "..."
                        self._append_line(f"⚙ {block.name} {desc}", "yellow")
                continue
            if m.role == "user":
                self._append_line(f"> {_user_text(m)}", "bold blue")
            elif m.role == "tool":
                meta = m.metadata or {}
                style = "red" if meta.get("is_error") else "dim"
                self._append_tool_body(m.content or "", meta, style)

    def _clear_transcript(self) -> None:
        self._lines = []
        self._committed_rows = []
        self._lines_committed = 0
        self._thinking = ""
        self._answer = ""
        self._pending_t = ""
        self._pending_a = ""
        self._dirty = False

    # -------------------------------------------------------------- input ---

    def _start_input(self) -> threading.Thread | None:
        try:
            import termios
            import tty
        except ImportError:
            # Windows: no termios. Drive per-char input through msvcrt in a
            # background thread so the interactive features work — slash
            # autocomplete, picker arrow navigation, Ctrl+C quit — via the same
            # token stream the POSIX raw reader produces (not line-mode).
            try:
                import msvcrt  # noqa: F401
            except ImportError:
                self._input_mode = "line"
                return None
            self._input_mode = "raw"
            # Announce bracketed paste like the POSIX path: terminals that
            # support it (Windows Terminal, modern conhost) then wrap pastes
            # in \x1b[200~...\x1b[201~ and skip the "paste N lines?" dialog;
            # _read_key_win decodes the markers into one ("paste", text)
            # token. Terminals without the support still deliver the old
            # char-per-key stream, which _input_reader_win coalesces into a
            # paste as a fallback.
            try:
                sys.stdout.write("\x1b[?2004h")
                sys.stdout.flush()
            except (OSError, ValueError):
                pass
            th = threading.Thread(target=self._input_reader_win, daemon=True)
            th.start()
            return th
        self._input_mode = "raw"
        fd = sys.stdin.fileno()
        import termios
        import tty

        self._termios_old = termios.tcgetattr(fd)
        tty.setraw(fd)
        # tty.setraw disables output post-processing (OPOST/ONLCR) on the shared
        # terminal, so a bare "\n" moves the cursor DOWN without returning to
        # column 0 — every frame row after the first would be offset right by
        # the previous row's length (the broken side-by-side stacking). Re-enable
        # CRLF translation on the OUTPUT side; input stays raw (per-char, no
        # echo, ISIG off -> we handle Ctrl+C as a byte ourselves).
        try:
            attrs = list(termios.tcgetattr(fd))
            attrs[1] |= termios.OPOST | termios.ONLCR
            termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
        except (OSError, ValueError):
            pass
        # Bracketed paste: the terminal wraps pasted text in \x1b[200~...\x1b[201~,
        # so multi-line pastes reach the prompt as literal text instead of each
        # newline triggering a send.
        try:
            sys.stdout.write("\x1b[?2004h")
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
        th = threading.Thread(target=self._input_reader, args=(fd,), daemon=True)
        th.start()
        return th

    def _input_reader(self, fd: int) -> None:
        while not self._quit:
            try:
                import select

                r, _, _ = select.select([fd], [], [], 0.1)
                if not r:
                    continue
                token = self._read_key(fd)
            except (OSError, ValueError):
                break
            if token is None:
                continue
            self._input_q.put(token)
            if token == "ctrl_c":
                break

    def _read_key(self, fd: int):
        import os as _os

        first = _os.read(fd, 1)
        if not first:
            return "ctrl_c"  # EOF -> treat as quit
        if first == b"\x03":
            return "ctrl_c"
        if first in (b"\r", b"\n"):
            return "enter"
        if first in (b"\x7f", b"\x08"):
            return "backspace"
        if first == b"\x1b":
            nxt = _os.read(fd, 1)
            if not nxt:
                return "escape"
            if nxt == b"[":
                c = _os.read(fd, 1)
                if not c:
                    return "escape"
                if c == b"<":
                    # SGR mouse: \x1b[<Cb;Cx;Cy M/m  (wheel up=64, down=65)
                    seq = b"<"
                    while True:
                        cc = _os.read(fd, 1)
                        if not cc:
                            return "escape"
                        seq += cc
                        if cc in (b"M", b"m"):
                            break
                    try:
                        button = int(seq[1:-1].split(b";")[0])
                    except (ValueError, IndexError):
                        return "escape"
                    if button == 64:      # wheel up -> view older
                        return ("scroll", 3)
                    if button == 65:      # wheel down -> view newer
                        return ("scroll", -3)
                    return "escape"
                if c == b"~":
                    d = _os.read(fd, 1)
                    return ("key", b"[" + c + d) if d else "escape"
                if c in b"0123456789":
                    # Numeric CSI (e.g. [1~ [5~ [200~ [201~). Bracketed paste
                    # uses 200~/201~; read until the closing '~'.
                    digits = c
                    while True:
                        cc = _os.read(fd, 1)
                        if not cc:
                            return "escape"
                        if cc in b"0123456789":
                            digits += cc
                            continue
                        if cc == b"~":
                            if digits == b"200":
                                return self._read_paste(fd)
                            if digits == b"201":
                                return "escape"  # stray paste-end; ignore
                            return ("key", b"[" + digits + b"~")
                        return ("key", b"[" + digits + cc)
                return ("key", b"[" + c)
            if nxt == b"O":
                c = _os.read(fd, 1)
                return ("key", b"O" + c) if c else "escape"
            return "escape"
        return self._read_char(fd, first)

    def _input_reader_win(self) -> None:
        """Windows raw-input thread: msvcrt.getwch -> the same token stream."""
        while not self._quit:
            try:
                tokens = self._win_read_tokens()
            except (KeyboardInterrupt, EOFError):
                tokens = ["ctrl_c"]
            except Exception:
                break
            for token in tokens:
                self._input_q.put(token)
            if "ctrl_c" in tokens:
                break

    def _win_read_tokens(self) -> list:
        """Decode one console read into a token list, collapsing a
        back-to-back char burst into a single paste token (see
        ``_win_collect_burst``)."""
        token = self._read_key_win()
        if token is None:
            return []
        if not (isinstance(token, tuple) and token[0] == "char"):
            return [token]
        import msvcrt

        if not msvcrt.kbhit():
            time.sleep(0.002)  # settle: rule out a paste mid-flush
            if not msvcrt.kbhit():
                return [token]  # isolated keystroke: typing, not a paste
        return self._win_collect_burst(token[1])

    def _read_key_win(self):
        """Decode one Windows console key press (msvcrt) to a TUI token.

        Handles both console flavors: legacy conhost reports function keys as
        ``\xe0``/``\x00`` plus a scan-code char; Windows Terminal / modern
        conhost with virtual-terminal input report them as ``\x1b[<letter>``
        sequences. msvcrt echoes nothing, so the re-rendered frame stays the
        only visible copy of input (matching POSIX raw mode).
        """
        import msvcrt

        ch = msvcrt.getwch()
        if ch == "\x03":
            return "ctrl_c"  # Ctrl+C (also caught above if delivered as a signal)
        if ch in ("\r", "\n"):
            return "enter"
        if ch in ("\x08", "\x7f"):
            return "backspace"
        if ch == "\t":
            return ("char", "\t")  # _process_input routes Tab to _autocomplete
        if ch in ("\xe0", "\x00"):
            # Legacy function-key prefix: the scan code follows immediately.
            return _WIN_FNKEY.get(msvcrt.getwch())
        if ch == "\x1b":
            return self._win_vt_or_escape()
        return ("char", ch)  # printable incl. multi-byte Unicode (e.g. Cyrillic)

    def _win_vt_or_escape(self):
        """A lone ESC key, or a VT key sequence (Windows Terminal arrows)."""
        import msvcrt

        if not msvcrt.kbhit():
            return "escape"
        if msvcrt.getwch() != "[":
            return None
        buf = ""
        while msvcrt.kbhit():
            c = msvcrt.getwch()
            buf += c
            if c == "~":
                if buf == "200~":
                    # Bracketed-paste begin (\x1b[200~): consume until \x1b[201~.
                    return self._win_read_paste()
                for seq, token in (("5", b"[5~"), ("6", b"[6~"), ("3", b"[3~")):
                    if seq in buf:
                        return ("key", token)
                return None
            if c in "ABCDHF":
                key = {
                    "A": "[A", "B": "[B", "C": "[C",
                    "D": "[D", "H": "[H", "F": "[F",
                }[c]
                return ("key", key.encode())
            if c not in "0123456789;":
                return None
        return ("key", buf.encode()) if buf else None

    def _win_read_paste(self):
        """Read a bracketed-paste payload (past the \\x1b[200~ prefix) until
        the \\x1b[201~ terminator; return a ("paste", text) token, or
        "ctrl_c" if Ctrl+C arrives before any payload.

        Windows Terminal / conhost deliver a paste as one burst; kbhit-gated
        reads are safe here, with a short settle so a payload spanning
        console flushes is not cut short. The payload is consumed even when
        the terminator does not arrive (stray paste-start), so no stray
        bytes leak into the next decode.
        """
        import msvcrt

        text = ""
        end = "\x1b[201~"
        found = False
        idle_ms = 0
        while not found:
            if not msvcrt.kbhit():
                if idle_ms >= 20:
                    break  # sustained silence: payload over / stray marker
                time.sleep(0.002)
                idle_ms += 2
                continue
            idle_ms = 0
            ch = msvcrt.getwch()
            if ch == "\x03" and not text:
                # Ctrl+C as the first payload char: the char is already
                # consumed, so surface it as the quit token instead of
                # swallowing it (a None return would be skipped by the
                # reader and Ctrl+C would never quit).
                return "ctrl_c"
            text += ch
            if text.endswith(end):
                found = True
        if found:
            text = text[:-len(end)]
        return ("paste", text.replace("\r\n", "\n").replace("\r", "\n"))

    def _win_collect_burst(self, first) -> list:
        """Fallback for terminals that ignore bracketed paste (2004h): a
        paste arrives as a back-to-back burst of chars (``kbhit()`` stays
        true across it), unlike typed keystrokes, which are separated by
        gaps. Collect the whole burst, then fold it.

        Fold rule: a newline WITH content after it means multi-line pasted
        text -> one ("paste", text) token, so the newlines do not submit the
        prompt line by line. A trailing newline ("x\\n") is a real submit and
        is NOT folded. The reader is the sole queue producer, so the burst is
        held here (never queued) until resolved — no re-ordering is possible.
        """
        import msvcrt

        chars = [first]
        while True:
            if not msvcrt.kbhit():
                time.sleep(0.002)  # settle: a paste may span console flushes
                if not msvcrt.kbhit():
                    break
            chars.append(msvcrt.getwch())
        # Collapse CRLF / CR to a single LF (the console sends CRLF for Enter).
        text = "".join(chars).replace("\r\n", "\n").replace("\r", "\n")
        if "\n" in text and any(text.split("\n")[1:]):
            return [("paste", text)]
        # Not a multi-line paste: emit the chars as normal tokens.
        return ["enter" if c == "\n" else ("char", c) for c in text]


    def _read_paste(self, fd: int):
        """Read a bracketed-paste payload (already past the \\x1b[200~ prefix)
        until the \\x1b[201~ terminator; return a ('paste', text) token.

        Reads in chunks gated by ``select``: a tight one-byte-at-a-time loop
        double-delivers buffered data on some terminal backends (WSL2 ptys),
        which pasted text twice."""
        import os as _os
        import select as _sel

        end = b"\x1b[201~"
        buf = b""
        while end not in buf:
            ready, _, _ = _sel.select([fd], [], [], 0.1)
            if not ready:
                break
            chunk = _os.read(fd, 4096)
            if not chunk:
                break
            buf += chunk
        idx = buf.find(end)
        text = (buf[:idx] if idx >= 0 else buf).decode("utf-8", "replace")
        return ("paste", text.replace("\r\n", "\n").replace("\r", "\n"))

    @staticmethod
    def _read_char(fd: int, first: bytes):
        """Decode one printable character (ASCII or a full multi-byte UTF-8
        sequence) so non-Latin input (e.g. Cyrillic) reaches the prompt."""
        b = first[0]
        if b < 0x80:
            return ("char", chr(b))
        if 0xC2 <= b <= 0xDF:      # 2-byte UTF-8
            n = 2
        elif 0xE0 <= b <= 0xEF:    # 3-byte UTF-8
            n = 3
        elif 0xF0 <= b <= 0xF4:    # 4-byte UTF-8
            n = 4
        else:
            return None  # stray continuation/invalid lead — drop
        raw = first
        while len(raw) < n:
            more = os.read(fd, 1)
            if not more:
                break
            raw += more
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        return ("char", text)

    def _process_input(self) -> None:
        while True:
            try:
                token = self._input_q.get_nowait()
            except queue.Empty:
                return
            if token == "ctrl_c":
                self._quit = True
            elif self._awaiting is not None:
                if token == "enter":
                    if self._approval_comment.strip():
                        self._submit_approval_comment()
                    else:
                        self._resolve_approval(True)
                elif token == "escape":
                    self._approval_comment = ""
                    self._resolve_approval(False)
                elif token == "backspace":
                    self._approval_comment = self._approval_comment[:-1]
                    self._update_approval_status()
                elif isinstance(token, tuple) and token[0] == "paste":
                    self._approval_comment += token[1]
                    self._update_approval_status()
                elif isinstance(token, tuple) and token[0] == "char":
                    # Every printable char goes to the deny-comment — approving
                    # is Enter (empty comment), denying is Esc or text+Enter.
                    # Never treat y/n as approve/deny shortcuts here: that would
                    # fire the decision on the first char of a comment.
                    self._approval_comment += token[1]
                    self._update_approval_status()
                elif (
                    isinstance(token, tuple)
                    and token[0] in ("key", "scroll")
                    and self._approval_preview is not None
                ):
                    # Arrow keys / mouse wheel while the edit/write diff modal is
                    # open scroll its window. (This branch can't be reached from
                    # the generic "key"/"scroll" handlers below — the outer
                    # ``elif self._awaiting is not None`` already matched and
                    # would swallow them, so route them here explicitly.)
                    if token[0] == "key":
                        self._approval_scroll_move(token[1])
                    else:
                        self._approval_scroll = max(0, self._approval_scroll + token[1])
                    self._dirty = True
            elif token == "enter":
                if self._picker is not None:
                    self._pick_select()
                elif self._ac_items:
                    # A command is highlighted in the autocomplete popup: run it
                    # (e.g. Enter with /resume selected opens the picker,
                    # /exit quits) instead of sending the raw "/" to the chat.
                    name = self._ac_items[self._ac_idx]
                    self._ac_items = None
                    self._prompt = ""
                    self._cursor = 0
                    self._dirty = True
                    self.submit("/" + name)
                else:
                    self.submit(self._prompt)
                    self._prompt = ""
                    self._cursor = 0
                    self._dirty = True
            elif token == "backspace":
                if self._picker is not None:
                    self._close_picker()
                else:
                    i = self._cursor
                    if i > 0:
                        self._prompt = self._prompt[: i - 1] + self._prompt[i:]
                        self._cursor = i - 1
                    self._update_ac()
                    self._dirty = True
            elif token == "escape":
                if self._picker is not None:
                    self._close_picker()
                elif self._ac_items:
                    self._ac_items = None
                    self._dirty = True
            elif isinstance(token, tuple) and token[0] == "key":
                if self._picker is not None:
                    self._pick_move(token[1])
                elif self._ac_items:
                    self._ac_move(token[1])
                elif self._awaiting is not None and self._approval_preview is not None:
                    self._approval_scroll_move(token[1])
                else:
                    self._handle_key(token[1])
            elif isinstance(token, tuple) and token[0] == "scroll":
                if self._awaiting is not None and self._approval_preview is not None:
                    self._approval_scroll = max(0, self._approval_scroll + token[1])
                else:
                    self._scroll = max(0, self._scroll + token[1])
                self._dirty = True
            elif isinstance(token, tuple) and token[0] == "paste":
                i = self._cursor
                self._prompt = self._prompt[:i] + token[1] + self._prompt[i:]
                self._cursor = i + len(token[1])
                self._update_ac()
                self._dirty = True
            elif isinstance(token, tuple) and token[0] == "char":
                ch = token[1]
                if ch == "\t":
                    self._autocomplete()
                else:
                    i = self._cursor
                    self._prompt = self._prompt[:i] + ch + self._prompt[i:]
                    self._cursor = i + len(ch)
                    self._update_ac()
                    self._dirty = True

    def _resolve_approval(self, allowed: bool, comment: str = "") -> None:
        if self._awaiting is not None:
            self._policy.gate.resolve(self._awaiting, allowed, comment)
        self._approval_done()

    def _submit_approval_comment(self) -> None:
        """Deny the pending tool with a typed follow-up comment as the reason."""
        comment = self._approval_comment
        self._approval_comment = ""
        self._resolve_approval(False, comment)

    def _update_approval_status(self) -> None:
        """Repaint the pending-approval status, showing the typed comment."""
        if self._awaiting is None:
            return
        if self._approval_preview is not None:
            # edit/write: the modal body carries the diff + comment; status idle.
            self._dirty = True
            return
        req = self._awaiting
        desc = format_tool_call(req.name, req.args)
        if len(desc) > 60:
            desc = desc[:60] + "…"
        self._status = self._t.t("approval.status", tool=req.name, desc=desc)
        if self._approval_comment:
            self._status += f"\n> {self._approval_comment}"
        self._dirty = True

    def _approval_done(self) -> None:
        self._awaiting = None
        self._approval_preview = None
        self._approval_comment = ""
        self._status = ""
        self._force_full = True  # swap the diff modal back to the transcript
        self._dirty = True

    def _update_ac(self) -> None:
        """Recompute the slash-command suggestion list for the current prompt."""
        p = self._prompt
        if not p.startswith("/") or " " in p:
            self._ac_items = None
            return
        query = p[1:]
        scored = [
            (score, c["name"])
            for c in self._t.slashes
            if (score := self._fuzzy_score(query, c["name"])) is not None
        ]
        scored.sort()
        self._ac_items = [name for _, name in scored] or None
        if self._ac_items:
            self._ac_idx = min(self._ac_idx, len(self._ac_items) - 1)

    @staticmethod
    def _fuzzy_score(query: str, text: str) -> int | None:
        """Subsequence fuzzy score (lower = better). None if the query doesn't match."""
        if not query:
            return 0
        qi = 0
        prev = -2
        score = 0
        for i, ch in enumerate(text):
            if qi < len(query) and ch == query[qi]:
                gap = i - prev - 1
                score += 10 - min(gap, 10)
                prev = i
                qi += 1
            else:
                score += 1
        if qi != len(query):
            return None
        if text.startswith(query):
            score -= 20
        return score

    def _ac_move(self, seq: bytes) -> None:
        if not self._ac_items:
            return
        n = len(self._ac_items)
        if seq == b"[A":
            self._ac_idx = max(0, self._ac_idx - 1)
        elif seq == b"[B":
            self._ac_idx = min(n - 1, self._ac_idx + 1)
        else:
            return
        self._dirty = True

    def _accept_ac(self) -> None:
        if not self._ac_items:
            return
        name = self._ac_items[self._ac_idx]
        self._prompt = f"/{name} "
        self._cursor = len(self._prompt)
        self._ac_items = None
        self._dirty = True

    def _autocomplete(self) -> None:
        """Tab: accept the highlighted command suggestion, else prefix-complete."""
        if self._ac_items:
            self._accept_ac()
            return
        if not self._prompt.startswith("/"):
            return
        for cmd in ("/resume", "/allow"):
            if cmd.startswith(self._prompt) and not self._prompt == cmd:
                self._prompt = cmd + " "
                self._cursor = len(self._prompt)
                self._dirty = True
                return

    def _handle_key(self, seq: bytes) -> None:
        if seq == b"[A":  # Up
            self._scroll += 1
        elif seq == b"[B":  # Down
            self._scroll = max(0, self._scroll - 1)
        elif seq == b"[C":  # Right -> move caret forward
            self._cursor = min(len(self._prompt), self._cursor + 1)
            self._dirty = True
        elif seq == b"[D":  # Left -> move caret back
            self._cursor = max(0, self._cursor - 1)
            self._dirty = True
        elif seq in (b"[H", b"[1~", b"OH"):  # Home -> prompt start (or scroll top)
            if self._scroll == 0:
                self._cursor = 0
            else:
                self._scroll = 10**6
            self._dirty = True
        elif seq in (b"[F", b"[4~", b"OF"):  # End -> prompt end (or scroll latest)
            if self._scroll == 0:
                self._cursor = len(self._prompt)
            else:
                self._scroll = 0
            self._dirty = True
        elif seq == b"[5~":  # PageUp
            self._scroll += 10
        elif seq == b"[6~":  # PageDown
            self._scroll = max(0, self._scroll - 10)

    def _approval_scroll_move(self, seq: bytes) -> None:
        """Scroll the overflowing approval diff window (modal-visible keys).

        Down/PgDn increase the leading-row offset (reveal lower lines); the
        upper bound is enforced in ``_window_approval_rows``, which clamps the
        stored offset after each window, so pressing Down at the end can't
        accumulate dead offset that Up must first "consume"."""
        if seq == b"[B":  # Down -> further down the diff
            self._approval_scroll += 1
        elif seq == b"[A":  # Up -> toward the top
            self._approval_scroll = max(0, self._approval_scroll - 1)
        elif seq == b"[6~":  # PageDown
            self._approval_scroll += 10
        elif seq == b"[5~":  # PageUp
            self._approval_scroll = max(0, self._approval_scroll - 10)
        elif seq in (b"[F", b"[4~", b"OF"):  # End -> bottom
            self._approval_scroll = 10**6
        elif seq in (b"[H", b"[1~", b"OH"):  # Home -> top
            self._approval_scroll = 0
        else:
            return
        self._dirty = True

    async def _line_input_loop(self) -> None:
        """Windows fallback: read whole lines off stdin (no scroll keys)."""
        loop = asyncio.get_running_loop()
        while not self._quit:
            val = await loop.run_in_executor(None, sys.stdin.readline)
            if not val:
                self._quit = True
                break
            self.submit(val.rstrip("\n"))

    def _restore_input(self) -> None:
        try:
            sys.stdout.write("\x1b[?2004l")
            sys.stdout.flush()
        except (OSError, ValueError):
            pass
        if self._input_mode == "raw" and self._termios_old is not None:
            try:
                import termios

                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._termios_old)
            except (OSError, ValueError):
                pass

    # --------------------------------------------------------------- run ----

    def submit(self, prompt: str) -> None:
        prompt = (prompt or "").strip()
        if not prompt:
            return

        # Built-in commands always work, even while a run is in progress.
        if prompt.startswith("/exit"):
            self._quit = True
            return
        if prompt.startswith("/allow"):
            self._open_allow_picker()
            return
        if prompt.startswith("/resume"):
            rest = prompt[len("/resume"):].strip()
            if rest:
                self._do_resume(rest)
            else:
                self._open_picker()
            return
        if prompt.startswith("/compact"):
            if self._busy:
                return  # ignore mid-run
            self._ensure_runtime()
            if self._store is None or self._session_id is None or not self._base_messages:
                self._append_line(self._t.t("menu.compact.no_msgs"), "dim")
                return
            self._pending_prompt = ""
            threading.Thread(target=self._compact_worker, daemon=True).start()
            return

        if prompt.startswith("/tools"):
            self._open_menu()
            return

        if self._busy or self._agent is None and self._agent_factory is None:
            return

        self._ensure_runtime()
        if self._busy:
            return
        # Lazy session creation, bound to the launch folder: a fresh TUI run
        # gets its own persistent session so it shows up in /resume (cwd-scoped)
        # and survives via _on_run_done.
        if self._store is not None and self._session_id is None:
            self._session_id = self._store.create_session(self._cwd)
            self._first_user_prompt = prompt
        if (
            self._compact_auto
            and self._session_id is not None
            and self._base_messages
            and self._needs_compact()
        ):
            self._busy = True
            self._pending_prompt = prompt
            threading.Thread(target=self._compact_worker, daemon=True).start()
            return
        # A fresh user submit re-arms the ONE last-resort overflow retry;
        # the post-compaction resume path (CompactionEnd -> _run_prompt) must
        # NOT re-arm it, or a persistently-overflowing prompt loops forever.
        self._overflow_retried = False
        self._run_prompt(prompt)

    def _run_prompt(self, prompt: str) -> None:
        """Start a run for ``prompt`` (assumes not busy) — shared by ``submit``
        and by the post-compaction resume path."""
        self._busy = True
        self._current_prompt = prompt
        self._pending_prompt = ""
        self._live_prompt_tokens = None
        self._pending_a = ""
        self._append_line(f"> {prompt}", "bold blue")
        self._dirty = True
        self._agent.run_in_background(
            prompt,
            self._sink,
            self._on_run_done,
            initial_messages=self._base_messages,
            initial_usage=self._cum_usage,
            compact=self._compact_for_loop,
        )

    def _compact_for_loop(self, messages: list[Message]) -> list[Message]:
        """Mid-run overflow recovery callback (called on the agent thread).

        Summarizes the old prefix of the loop's transcript exactly like
        :meth:`_compact_worker`. Returns the loop's input object unchanged when
        there is nothing to compact, which the loop treats as unrecoverable and
        ends the run with ``error_kind="context_overflow"``.

        Persistence is deliberately NOT done here: this callback runs on the
        agent thread while ``MessageCommitted`` DB appends run on the UI
        thread (event consumer) — persisting from here races those appends and
        hides the wrong tail. The store is reconciled instead at ``AgentEnd``,
        when every committed message of the run has been appended.
        """
        try:
            new_base, usage = compact_transcript(
                self._agent.models,
                messages,
                keep_recent_tokens=self._compact_keep_recent,
            )
        except Exception:
            logger.exception("mid-run compaction failed")
            return messages
        if new_base is messages:
            return messages
        self._pending_compact = new_base
        self._pending_compact_usage = usage
        return new_base

    def _apply_pending_compact(self) -> None:
        # Apply the mid-run compacted transcript stashed by the loop's
        # overflow callback. AgentEnd is the first event guaranteed to arrive
        # AFTER every committed message of the run was appended (agent thread
        # emits MessageCommitted then AgentEnd; QueueSink is FIFO; this handler
        # runs on the UI thread) — the only safe point to reconcile the store.
        new_base = self._pending_compact
        if new_base is None:
            return
        self._pending_compact = None
        usage = self._pending_compact_usage
        self._pending_compact_usage = Usage()
        self._base_messages = new_base
        self._live_prompt_tokens = None
        # Summarization usage never reaches AgentEnd's total_usage — add it
        # here so the cumulative (in-memory and, via _on_run_done, the store)
        # stays correct.
        self._cum_usage.prompt_tokens += usage.prompt_tokens
        self._cum_usage.completion_tokens += usage.completion_tokens
        if usage.cached_tokens is not None:
            cached = self._cum_usage.cached_tokens or 0
            self._cum_usage.cached_tokens = cached + usage.cached_tokens
        if self._store is not None and self._session_id is not None:
            rows = self._store.load_active(self._session_id)
            tail_first = new_base[2] if len(new_base) > 2 else None
            idx = next(
                (
                    i
                    for i, m in enumerate(rows)
                    if serialize_message(m) == serialize_message(tail_first)
                ),
                None,
            )
            if idx is not None:
                # The DB already holds every committed message, including those
                # appended AFTER the compact (the retry's assistant answer).
                # soft_compact keeps the LAST `keep_active` rows as the verbatim
                # tail, so keep the tail messages from `idx` on:
                #   keep_active = len(rows) - idx
                # (rows[0] is the system prompt; soft_compact never hides it and
                # inserts the summary at seq=1, yielding [system, summary, tail]).
                self._store.soft_compact(
                    self._session_id, keep_active=len(rows) - idx, summary=new_base[1]
                )
                self._store.update_usage(self._session_id, self._cum_usage)
            else:
                # Tail message not found among active rows — cannot reconcile the
                # store safely; keep memory-only and log so the discrepancy is
                # visible instead of hiding the wrong tail.
                logger.warning(
                    "mid-run compact: tail message not found in active rows; "
                    "store not reconciled"
                )

    def _needs_compact(self) -> bool:
        # The live endpoint-exact count is only meaningful for the CURRENT run;
        # it is cleared when a run ends, so this check always uses the
        # transcript scan of the settled state.
        return (
            self._context_window > 0
            and self._context_tokens() > self._context_window - self._compact_reserve
        )

    def _compact_worker(self) -> None:
        """Summarize the old prefix of ``_base_messages`` on a background thread.

        Only mutates ``_base_messages`` (a reference) and ``_cum_usage``, calls
        thread-safe store methods, and pushes queue events — all UI writes happen
        on the UI thread inside ``_on_event``, like the existing run worker.
        """
        models = self._agent.models
        self._sink.emit(CompactionStart())
        run_prompt = self._pending_prompt
        try:
            new_base, usage = compact_transcript(
                models,
                self._base_messages or [],
                keep_recent_tokens=self._compact_keep_recent,
            )
        except Exception as exc:
            self._sink.emit(CompactionEnd(error=str(exc), run_prompt=run_prompt))
            return
        if new_base is self._base_messages:
            # Unchanged (nothing to compact / empty summary): no persistence.
            self._sink.emit(CompactionEnd(kept=0, error=NOTHING_TO_COMPACT, run_prompt=run_prompt))
            return
        self._base_messages = new_base
        self._live_prompt_tokens = None
        self._cum_usage.prompt_tokens += usage.prompt_tokens
        self._cum_usage.completion_tokens += usage.completion_tokens
        if self._store is not None and self._session_id is not None:
            # Soft persistence: the summarized prefix is marked hidden (full
            # history stays in the DB), the summary becomes the active system
            # message, and the kept tail stays active.
            self._store.soft_compact(
                self._session_id, keep_active=len(new_base) - 2, summary=new_base[1]
            )
            self._store.update_usage(self._session_id, self._cum_usage)
        # The compaction succeeded (transcript shrank): re-arm the ONE
        # last-resort overflow retry for the resumed run — the resumed prompt
        # has not had its retry yet.
        self._overflow_retried = False
        self._sink.emit(CompactionEnd(kept=len(new_base) - 2, run_prompt=run_prompt))

    def _open_picker(self) -> None:
        if self._store is None:
            self._append_line(self._t.t("menu.no_store"), "dim")
            return
        sessions = [
            s for s in self._store.list_sessions(self._cwd, limit=50) if s.message_count > 0
        ]
        if not sessions:
            self._append_line(self._t.t("menu.no_sessions"), "dim")
            return
        self._picker = sessions
        self._pick_kind = "sessions"
        self._pick_idx = 0
        self._prompt = ""
        self._cursor = 0
        # Redraw in place via the modal-frame path (viewport-windowed), not a
        # full-history rewrite: a long transcript overflowed and native-scrolled.
        self._emitted_modal = True
        self._dirty = True

    def _open_menu(self) -> None:
        """Open the /tools toggle picker (web_search + each MCP server)."""
        cfg = self._cfg
        rows: list[dict] = []
        search_cfg = (cfg.search if cfg else None) or {}
        rows.append({
            "kind": "search",
            "name": "web_search",
            "enabled": bool(search_cfg.get("enabled", True)),
        })
        for sname, entry in ((cfg.mcp_servers if cfg else None) or {}).items():
            rows.append({
                "kind": "mcp",
                "name": str(sname),
                "enabled": bool(entry.get("enabled", True)),
            })
        self._picker = rows
        self._pick_kind = "tools"
        self._pick_idx = 0
        self._prompt = ""
        self._cursor = 0
        # In-place viewport redraw (see _open_picker); never a full rewrite.
        self._emitted_modal = True
        self._dirty = True

    def _toggle_menu_row(self, row: dict) -> None:
        """Flip one /tools row: live-apply to the running agent + persist config."""
        if self._busy:
            self._append_line(self._t.t("menu.busy"), "dim")
            return
        if self._agent is None:
            self._ensure_runtime()
        target = not row["enabled"]
        if row["kind"] == "search":
            self._set_search_enabled(target)
        else:
            self._set_mcp_enabled(row["name"], target)
        row["enabled"] = target
        self._dirty = True

    def _set_search_enabled(self, enabled: bool) -> None:
        agent = self._agent
        cfg = self._cfg
        reg = agent.registry
        if not enabled:
            if reg.remove("web_search") is not None:
                self._append_line(self._t.t("menu.search.off"), "bold")
            else:
                self._append_line(self._t.t("menu.search.already_off"), "dim")
        else:
            if reg.get("web_search") is not None:
                self._append_line(self._t.t("menu.search.already_on"), "dim")
            else:
                from uzoocode.tools.search import WebSearchTool, build_search_provider
                search_cfg = dict((cfg.search if cfg else None) or {})
                search_cfg["enabled"] = True
                provider = build_search_provider(search_cfg)
                if provider is not None:
                    reg.add(WebSearchTool(provider))
                    self._append_line(self._t.t("menu.search.on"), "bold")
                else:
                    self._append_line(self._t.t("menu.search.fail"), "dim")
        self._persist_menu({"search": {"enabled": enabled}})

    def _set_mcp_enabled(self, name: str, enabled: bool) -> None:
        agent = self._agent
        cfg = self._cfg
        if not enabled:
            removed = 0
            for srv in [s for s in list(agent._mcp_servers) if s.name == name]:
                for t in list(srv.tools):
                    if agent.registry.remove(t.name) is not None:
                        removed += 1
                srv.close()
                agent._mcp_servers.remove(srv)
            if removed:
                self._append_line(self._t.t("menu.mcp.off", name=name, count=removed), "bold")
            else:
                self._append_line(self._t.t("menu.mcp.not_connected", name=name), "dim")
        else:
            entry = ((cfg.mcp_servers if cfg else None) or {}).get(name)
            if not entry:
                self._append_line(self._t.t("menu.mcp.no_config", name=name), "dim")
                return
            from uzoocode.tools.mcp import connect_mcp
            try:
                servers = connect_mcp({name: {**entry, "enabled": True}})
            except Exception as exc:
                self._append_line(self._t.t("menu.mcp.fail_exc", name=name, exc=exc), "dim")
                return
            if not servers:
                self._append_line(self._t.t("menu.mcp.fail", name=name), "dim")
                return
            srv = servers[0]
            added = 0
            for t in srv.tools:
                if agent.registry.get(t.name) is None:
                    agent.registry.add(t)
                    added += 1
            agent._mcp_servers.append(srv)
            self._append_line(self._t.t("menu.mcp.on", name=name, count=added), "bold")
        self._persist_menu({"mcp_servers": {name: {"enabled": enabled}}})

    def _persist_menu(self, updates: dict) -> None:
        cfg = self._cfg
        if cfg is None:
            return
        from uzoocode.config import config_write_path, update_config
        try:
            update_config(config_write_path(cfg), updates)
        except OSError as exc:
            self._append_line(self._t.t("menu.config.fail", exc=exc), "dim")

    def _open_allow_picker(self) -> None:
        """Open the /allow preset picker (mode highlight; Enter applies+persists)."""
        if self._policy is None:
            self._append_line(self._t.t("menu.no_policy"), "dim")
            return
        from uzoocode.policy import PRESETS

        presets = list(PRESETS)
        try:
            cur = presets.index(self._policy.mode)
        except ValueError:
            cur = 0
        self._picker = presets
        self._pick_kind = "presets"
        self._pick_idx = cur
        self._prompt = ""
        self._cursor = 0
        # In-place viewport redraw (see _open_picker); never a full rewrite.
        self._emitted_modal = True
        self._dirty = True

    def _close_picker(self) -> None:
        self._picker = None
        # Closing the picker swaps the body back to the transcript. Redraw that
        # as one in-place viewport frame (the approval-modal mechanism): the
        # incremental _force_full path would rewrite the WHOLE transcript from
        # the top of the screen and native-scroll it whenever the session is
        # taller than the viewport.
        self._emitted_modal = True
        self._dirty = True

    def _pick_move(self, seq: bytes) -> None:
        if not self._picker:
            return
        n = len(self._picker)
        if seq == b"[A":
            self._pick_idx = max(0, self._pick_idx - 1)
        elif seq == b"[B":
            self._pick_idx = min(n - 1, self._pick_idx + 1)
        elif seq == b"[5~":
            self._pick_idx = max(0, self._pick_idx - 10)
        elif seq == b"[6~":
            self._pick_idx = min(n - 1, self._pick_idx + 10)
        elif seq in (b"[H", b"[1~", b"OH"):
            self._pick_idx = 0
        elif seq in (b"[F", b"[4~", b"OF"):
            self._pick_idx = n - 1
        else:
            return
        self._dirty = True

    def _pick_select(self) -> None:
        picker = self._picker or []
        if self._pick_kind == "tools" and picker:
            if 0 <= self._pick_idx < len(picker):
                self._toggle_menu_row(picker[self._pick_idx])
            return
        if self._pick_kind == "presets" and picker:
            from pathlib import Path
            from uzoocode.policy import FOLDER_CONFIG_NAME, write_policy_file

            chosen = picker[self._pick_idx]
            self._policy.mode = chosen
            cfg_path = Path(self._policy.root) / FOLDER_CONFIG_NAME
            try:
                write_policy_file(cfg_path, chosen)
            except OSError as exc:
                self._append_line(self._t.t("menu.config.fail", exc=exc), "dim")
            self._close_picker()
            self._append_line(f"tools: {chosen}", "bold")
            return
        sid = picker[self._pick_idx].id if picker else None
        self._close_picker()
        if sid is not None:
            self._do_resume(sid)

    def _do_resume(self, arg: str) -> None:
        if self._store is None:
            self._append_line(self._t.t("menu.no_store"), "dim")
            return
        sessions = [
            s for s in self._store.list_sessions(self._cwd, limit=50) if s.message_count > 0
        ]
        if arg.isdigit() and sessions:
            idx = int(arg)
            if 1 <= idx <= len(sessions):
                arg = sessions[idx - 1].id
        session = self._store.get_session(arg)
        if session is None:
            self._append_line(self._t.t("menu.no_resume"), "dim")
            return
        self._session_id = session.id
        self._base_messages = self._store.load_active(session.id)
        self._cum_usage = session.usage
        self._live_prompt_tokens = None
        self._clear_transcript()
        self._append_history()
        self._title_done = True
        title = session.title or self._t.t("session.untitled")
        self._append_line(
            self._t.t("session.resume_line", title=title, count=len(self._base_messages)), "dim"
        )
        # Redraw the replaced transcript as one in-place viewport frame (the
        # approval-modal mechanism), not an append: the incremental path would
        # rewrite against the stale emitted rows and native-scroll the screen.
        self._scroll = 0
        self._emitted_modal = True
        self._dirty = True

    def _on_run_done(self, result) -> None:
        transcript, usage = result
        # Messages are persisted incrementally (via MessageCommitted events) and
        # usage on each UsageReport, so no bulk write is needed here — a mid-run
        # quit already left every finalized message in the store.
        if self._store is not None and self._session_id is not None:
            self._store.update_usage(self._session_id, usage)
        self._base_messages = transcript
        self._cum_usage = usage
        # The run's endpoint-exact count is stale once the final transcript is
        # known; the next run resets it at AgentStart.
        self._live_prompt_tokens = None
        self._set_status()
        # Auto-title a fresh session (one short topic name via the model).
        if (
            self._store is not None
            and self._session_id is not None
            and not self._title_done
            and self._agent is not None
        ):
            self._title_done = True
            sid = self._session_id
            prompt = self._first_user_prompt
            models = self._agent.models
            threading.Thread(
                target=self._generate_title, args=(sid, prompt, models), daemon=True
            ).start()

    def _generate_title(self, session_id: str, prompt: str, models) -> None:
        """Best-effort short topic title; on any failure keep the heuristic."""
        try:
            title = self._ask_title(models, prompt)
            if title and self._store is not None:
                self._store.set_title(session_id, title)
        except Exception:
            # Title is cosmetic; never fail the session over it.
            pass

    def _ask_title(self, models, prompt: str) -> str:
        """One-shot: ask the model for a short (2-6 word) session title."""
        sys = self._t.t("title.prompt")
        text = "".join(
            c.text
            for c in models.stream(
                [Message.system(sys), Message.user(prompt)], tools=None
            )
            if c.text
        )
        text = " ".join(text.split())
        if len(text) > 60:
            text = text[:60].rsplit(" ", 1)[0]
        return text

    async def run(self) -> None:
        self._ensure_runtime()
        if self._resume and self._store is not None:
            resumed = self._store.latest_session(self._cwd)
            if resumed is not None:
                self._session_id = resumed.id
                self._base_messages = self._store.load_active(self._session_id)
                self._cum_usage = resumed.usage
                self._live_prompt_tokens = None
                self._title_done = True
                self._append_history()
                # First frame draws the resumed history in place (bottom
                # window, footer pinned) instead of filling the fresh screen
                # and native-scrolling it.
                self._scroll = 0
                self._emitted_modal = True
        self._dirty = False

        input_thread = self._start_input()
        line_loop: asyncio.Task | None = None
        if self._input_mode == "line":
            line_loop = asyncio.create_task(self._line_input_loop())
        console = self._console
        # omp-style: NORMAL screen buffer so the terminal's NATIVE scrollbar
        # works (normal buffer keeps real scrollback). "Isolation" from bash =
        # clearing screen + scrollback on entry ("\x1b[2J\x1b[H\x1b[3J"), like
        # pi's main screen. We write the transcript APPEND-style (each line
        # once), so it accumulates in native scrollback exactly once — no
        # duplicate copies — while only the tail + prompt/status reset in place.
        # The cursor stays visible; the flow renderer leaves it resting at the
        # end of the input prompt after each frame.
        sys.stdout.write("\x1b[2J\x1b[H\x1b[3J")
        sys.stdout.flush()
        try:
            while not self._quit:
                tick_start = time.monotonic()
                req = (
                    self._policy.gate.pending()
                    if self._policy is not None and self._policy.gate is not None
                    else None
                )
                if req is not None and req is not self._awaiting:
                    self._awaiting = req
                    self._approval_comment = ""
                    if req.preview:
                        # edit/write: show the dry-run diff as a modal whose
                        # header carries the Enter=apply / Esc=deny / text=deny+
                        # comment prompt; the status line stays empty. The
                        # diff window opens anchored at its bottom (sentinel
                        # resolved by _window_approval_rows); the transcript
                        # scroll is cleared so the modal (a bottom-anchored
                        # viewport frame) owns the screen.
                        self._approval_preview = req.preview
                        self._approval_scroll = -1
                        self._scroll = 0
                        self._status = ""
                        self._force_full = True
                    else:
                        self._update_approval_status()
                    self._dirty = True
                self._process_input()
                self._flush_flow()
                elapsed = time.monotonic() - tick_start
                await asyncio.sleep(max(0.0, _FRAME_S - elapsed))
        finally:
            self._restore_input()
            console.show_cursor(True)
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.flush()
            if line_loop is not None:
                line_loop.cancel()
            # Release per-run MCP resources; _agent is guaranteed by
            # _ensure_runtime() at the top of run(), and the TUI holds one
            # agent per app session, so this is the single shutdown point.
            if self._agent is not None:
                self._agent.close()


def _user_text(m) -> str:
    if isinstance(m.content, str):
        return m.content
    return "".join(c.text for c in m.content if isinstance(c, TextContent))


def run_tui(
    agent_factory: Callable[[], Agent],
    store=None,
    cwd: str = "",
    resume: bool = False,
    policy=None,
    context_window: int = 128_000,
    compact: dict | None = None,
    cfg=None,
    language: str = "",
) -> None:
    try:
        asyncio.run(
            StreamUI(
                agent_factory,
                store=store,
                cwd=cwd,
                resume=resume,
                policy=policy,
                context_window=context_window,
                compact=compact,
                cfg=cfg,
                language=language,
            ).run()
        )
    except KeyboardInterrupt:
        # A residual/non-raw Ctrl+C that escaped the reader: exit cleanly with
        # no traceback (run()'s finally already restored the terminal).
        return
