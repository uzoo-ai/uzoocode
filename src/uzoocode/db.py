"""Session persistence — SQLite (WAL) store of sessions and entries.

Per the project decision: SQLite instead of JSONL. Schema keeps a tree shape
(``sessions.parent_id`` and ``entries.parent_id``) so the active branch
(leaf -> root) can be rebuilt — the same model pi uses, but indexed.

Thread-safety: a fresh connection is opened per operation, so the agent thread
and the UI thread never share a connection (SQLite connections are not
thread-safe by default). Writes are infrequent (per turn end, not per token).

Token accounting: usage is persisted on the session (cumulative), sourced only
from the provider's ``usage`` field.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass
from typing import Any

from uzoocode.ai.types import Message, TextContent, Thinking, ToolCall, Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY,
  parent_id TEXT,
  cwd TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  usage_json TEXT NOT NULL DEFAULT '{}',
  title TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS entries(
  id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL,
  parent_id TEXT,
  seq INTEGER NOT NULL,
  role TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  hidden INTEGER NOT NULL DEFAULT 0,
  FOREIGN KEY(session_id) REFERENCES sessions(id)
);
CREATE INDEX IF NOT EXISTS idx_entries_session ON entries(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_sessions_cwd ON sessions(cwd, created_at);
"""


@dataclass
class Session:
    id: str
    cwd: str
    usage: Usage
    title: str = ""
    created_at: int = 0
    message_count: int = 0


def default_db_path() -> str:
    data_home = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
    return os.path.join(data_home, "uzoocode", "sessions.db")


class SessionStore:
    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._connect().close()  # create + apply schema eagerly

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(_SCHEMA)
        self._migrate(conn)
        return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        scol = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
        if "title" not in scol:
            conn.execute("ALTER TABLE sessions ADD COLUMN title TEXT NOT NULL DEFAULT ''")
        if "last_finish_reason" not in scol:
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN last_finish_reason TEXT NOT NULL DEFAULT ''"
            )
        if "judge_log" not in scol:
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN judge_log TEXT NOT NULL DEFAULT '[]'"
            )
        ecols = {r[1] for r in conn.execute("PRAGMA table_info(entries)")}
        if "hidden" not in ecols:
            conn.execute("ALTER TABLE entries ADD COLUMN hidden INTEGER NOT NULL DEFAULT 0")

    # -------------------------------------------------------------- sessions --

    def create_session(self, cwd: str, parent_id: str | None = None) -> str:
        sid = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions(id, parent_id, cwd, created_at, usage_json) VALUES (?,?,?,?, '{}')",
                (sid, parent_id, cwd, int(time.time())),
            )
        return sid

    _SELECT = (
        "SELECT s.id, s.cwd, s.created_at, s.title, s.usage_json, COUNT(e.id) AS message_count "
        "FROM sessions s LEFT JOIN entries e ON e.session_id = s.id"
    )

    def latest_session(self, cwd: str) -> Session | None:
        with self._connect() as conn:
            row = conn.execute(
                self._SELECT
                + " WHERE s.cwd = ? GROUP BY s.id ORDER BY s.created_at DESC, s.id DESC LIMIT 1",
                (cwd,),
            ).fetchone()
        return self._row_to_session(row) if row else None

    def get_session(self, session_id: str) -> Session | None:
        with self._connect() as conn:
            row = conn.execute(
                self._SELECT + " WHERE s.id = ? GROUP BY s.id", (session_id,)
            ).fetchone()
        return self._row_to_session(row) if row else None

    def list_sessions(self, cwd: str | None = None, limit: int = 50) -> list[Session]:
        sql = self._SELECT
        params: tuple = ()
        if cwd is not None:
            sql += " WHERE s.cwd = ?"
            params = (cwd,)
        sql += " GROUP BY s.id ORDER BY s.created_at DESC, s.id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(sql, params + (limit,)).fetchall()
        return [self._row_to_session(r) for r in rows]

    def update_usage(self, session_id: str, usage: Usage) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET usage_json=? WHERE id=?",
                (_usage_json(usage), session_id),
            )

    def update_finish_reason(self, session_id: str, reason: str) -> None:
        """Record how the last run for this session ended (stop / turn_limit /
        truncated / error / …), so the stop is reconstructable after the fact.
        """
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET last_finish_reason=? WHERE id=?",
                (reason, session_id),
            )

    def record_judge(
        self,
        session_id: str,
        verdict: "bool | None",
        answer: str,
        message_tail: str = "",
        question: str = "",
    ) -> None:
        """Append an unexpected-stop judge decision to the session's judge_log
        (a JSON array), so misclassifications are reconstructable after the fact.
        The full classifier prompt and the model's full raw answer are stored
        verbatim (no truncation) for post-hoc audit.
        """
        import time as _time

        with self._connect() as conn:
            row = conn.execute(
                "SELECT judge_log FROM sessions WHERE id=?", (session_id,)
            ).fetchone()
            if row is None:
                return
            try:
                log = json.loads(row["judge_log"] or "[]")
            except json.JSONDecodeError:
                log = []
            log.append(
                {
                    "at": int(_time.time()),
                    "verdict": verdict,
                    "question": question,
                    "answer": answer,
                    "message": message_tail,
                }
            )
            conn.execute(
                "UPDATE sessions SET judge_log=? WHERE id=?",
                (json.dumps(log, ensure_ascii=False), session_id),
            )

    def set_title(self, session_id: str, title: str) -> None:
        """Set the auto-generated session title (no-op if the session is gone)."""
        with self._connect() as conn:
            conn.execute("UPDATE sessions SET title=? WHERE id=?", (title, session_id))

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Session:
        keys = row.keys()
        usage = Usage(**json.loads(row["usage_json"]))
        return Session(
            id=row["id"],
            cwd=row["cwd"],
            usage=usage,
            title=row["title"] if "title" in keys else "",
            created_at=row["created_at"] if "created_at" in keys else 0,
            message_count=row["message_count"] if "message_count" in keys else 0,
        )

    # -------------------------------------------------------------- entries --

    def append_messages(self, session_id: str, messages: list[Message]) -> None:
        """Append messages as new entries, continuing seq numbering (no collisions)."""
        with self._connect() as conn:
            row = conn.execute("SELECT title FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise ValueError(f"unknown session: {session_id}")
            max_seq = conn.execute(
                "SELECT COALESCE(MAX(seq), -1) AS m FROM entries WHERE session_id=?",
                (session_id,),
            ).fetchone()["m"]
            now = int(time.time())
            if not row["title"]:
                title = _first_user_text(messages)
                if title:
                    conn.execute("UPDATE sessions SET title=? WHERE id=?", (title, session_id))
            for offset, m in enumerate(messages):
                conn.execute(
                    "INSERT INTO entries(id, session_id, parent_id, seq, role, payload_json, created_at, hidden) "
                    "VALUES (?,?,?,?,?,?,?,0)",
                    (
                        str(uuid.uuid4()),
                        session_id,
                        None,
                        max_seq + 1 + offset,
                        m.role,
                        serialize_message(m),
                        now,
                    ),
                )

    def load_branch(self, session_id: str) -> list[Message]:
        """Return the session's FULL message history in insertion order (leaf
        branch of this session), including messages hidden by auto-compaction.

        Used for terminal history display. The active context (what is sent to
        the model) is :meth:`load_active`.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, payload_json FROM entries WHERE session_id=? ORDER BY rowid",
                (session_id,),
            ).fetchall()
        return [deserialize_message(row["payload_json"]) for row in rows]

    def load_active(self, session_id: str) -> list[Message]:
        """Return the session's ACTIVE messages (not hidden by compaction), in
        context order — the transcript actually sent to the model.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT role, payload_json FROM entries WHERE session_id=? AND hidden=0 ORDER BY seq",
                (session_id,),
            ).fetchall()
        return [deserialize_message(row["payload_json"]) for row in rows]

    def soft_compact(
        self, session_id: str, keep_active: int, summary: Message
    ) -> None:
        """Soft compaction: summarize-was-applied persistence that PRESERVES history.

        Marks the summarized prefix of the active transcript as ``hidden`` (the
        original rows stay for history), inserts ``summary`` as the active system
        summary, and renumbers the surviving active rows so :meth:`load_active`
        yields ``[system, summary, ...tail]`` in order. Nothing is deleted — full
        history remains available via :meth:`load_branch`.
        """
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, role FROM entries WHERE session_id=? AND hidden=0 ORDER BY seq",
                (session_id,),
            ).fetchall()
            if not rows:
                return
            # rows[0] is the agent system prompt — never hidden. Keep the last
            # `keep_active` non-system active rows as the verbatim tail; hide the rest.
            tail = rows[len(rows) - keep_active:] if keep_active > 0 else []
            tail_ids = {r["id"] for r in tail}
            for r in rows[1:]:
                if r["id"] not in tail_ids:
                    conn.execute("UPDATE entries SET hidden=1 WHERE id=?", (r["id"],))
            conn.execute(
                "INSERT INTO entries(id, session_id, parent_id, seq, role, payload_json, created_at, hidden) "
                "VALUES (?,?,?,?,?,?,?,0)",
                (
                    str(uuid.uuid4()),
                    session_id,
                    None,
                    1,
                    summary.role,
                    serialize_message(summary),
                    int(time.time()),
                ),
            )
            # Renumber surviving active rows so active order is [system, summary, tail…].
            for offset, r in enumerate(tail):
                conn.execute(
                    "UPDATE entries SET seq=? WHERE id=?", (offset + 2, r["id"])
                )


# ------------------------------------------------------------- serialization --

def serialize_message(m: Message) -> str:
    if isinstance(m.content, list):
        content: Any = []
        for c in m.content:
            if isinstance(c, TextContent):
                content.append({"type": "text", "text": c.text})
            elif isinstance(c, Thinking):
                content.append({"type": "thinking", "text": c.text})
            elif isinstance(c, ToolCall):
                content.append(
                    {"type": "tool_call", "id": c.id, "name": c.name, "arguments": c.arguments}
                )
    else:
        content = m.content
    return json.dumps(
        {
            "role": m.role,
            "content": content,
            "name": m.name,
            "tool_call_id": m.tool_call_id,
            "metadata": m.metadata or {},
        }
    )


def deserialize_message(payload: str) -> Message:
    d = json.loads(payload)
    content = d["content"]
    if isinstance(content, list):
        items: list[Any] = []
        for it in content:
            if it["type"] == "text":
                items.append(TextContent(it["text"]))
            elif it["type"] == "thinking":
                items.append(Thinking(it["text"]))
            elif it["type"] == "tool_call":
                items.append(ToolCall(it["id"], it["name"], it["arguments"]))
        content = items
    return Message(
        role=d["role"],
        content=content,
        name=d.get("name"),
        tool_call_id=d.get("tool_call_id"),
        metadata=d.get("metadata") or {},
    )


def _first_user_text(messages: list[Message]) -> str:
    """First non-empty user line, normalized and truncated — used as session title."""
    for m in messages:
        if m.role != "user":
            continue
        content = m.content
        if isinstance(content, str):
            text = content
        else:
            text = "".join(c.text for c in content if isinstance(c, TextContent))
        text = " ".join(text.split())
        if text:
            return text[:60]
    return ""


def _usage_json(usage: Usage) -> str:
    data = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
    if usage.cached_tokens is not None:
        data["cached_tokens"] = usage.cached_tokens
    if usage.seen:
        data["seen"] = True
    return json.dumps(data)
