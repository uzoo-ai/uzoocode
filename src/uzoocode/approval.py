"""Thread-safe blocking approval handshake between tool workers and the TUI.

A tool worker thread calls :meth:`ApprovalGate.request`, which blocks until the
TUI's main loop surfaces the request as an approve/deny prompt and the user
answers via :meth:`ApprovalGate.resolve`. The TUI polls :meth:`ApprovalGate.pending`
each frame. No TUI import here, so this module stays decoupled.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class ApprovalDecision:
    """Result of a user's approval: whether to run and an optional reason.

    A denial can carry a free-text ``comment`` (typed by the user) explaining
    why; ``_exec_tool_call`` surfaces it in the tool result so the model sees
    it as follow-up feedback.
    """

    approved: bool
    comment: str = ""


class ApprovalRequest:
    """A single pending approval with a blocking ``wait()``."""

    def __init__(self, name: str, args: dict, preview: str | None = None) -> None:
        self.name = name
        self.args = args
        # Optional dry-run diff (edit/write) shown to the user before deciding.
        self.preview = preview
        self._event = threading.Event()
        self._decision = ApprovalDecision(approved=False)

    def wait(self) -> ApprovalDecision:
        """Block the calling (worker) thread until resolved; returns decision."""
        self._event.wait()
        return self._decision

    def resolve(self, approved: bool, comment: str = "") -> None:
        self._decision = ApprovalDecision(approved=approved, comment=comment)
        self._event.set()


class ApprovalGate:
    """Ordered queue of unresolved requests + the resolve handshake."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: list[ApprovalRequest] = []

    def request(
        self, name: str, args: dict, preview: str | None = None
    ) -> ApprovalDecision:
        """Enqueue a request and block until the user decides. Returns decision."""
        req = ApprovalRequest(name, args, preview)
        with self._lock:
            self._pending.append(req)
        return req.wait()

    def pending(self) -> ApprovalRequest | None:
        """Oldest unresolved request, or None. Called by the TUI every frame."""
        with self._lock:
            return self._pending[0] if self._pending else None

    def resolve(
        self, req: ApprovalRequest, approved: bool, comment: str = ""
    ) -> None:
        """Answer a request: unblock its worker thread and drop it from the queue."""
        with self._lock:
            if req in self._pending:
                self._pending.remove(req)
        req.resolve(approved, comment)
