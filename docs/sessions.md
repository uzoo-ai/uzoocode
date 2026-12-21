# Sessions

Every run — print mode or TUI — persists to a SQLite (WAL) session store.

## Storage

- Default database: `$XDG_DATA_HOME/uzoocode/sessions.db`, i.e.
  `~/.local/share/uzoocode/sessions.db` when `XDG_DATA_HOME` is unset.
- `--db <path>` overrides the location.
- Sessions are keyed by working directory (`cwd`), so `--continue` and the
  TUI session picker only see sessions from the directory you launch in.

Each session stores its message tree, cumulative token usage (taken solely
from the provider's `usage` field), a title, and a finish reason
(`stop`, `turn_limit`, `truncated`, `unfinished`, ...).

## Tree model

Sessions and entries carry `parent_id` links, forming a tree: branching off a
shared history keeps the old branch intact and rebuilds the active branch as
the leaf-to-root path. Writes happen per turn end, not per token; each
operation opens a fresh connection, so the agent thread and the UI thread
never share one.

## Resume

- Print mode: `uzoo --continue` resumes the latest session for `--cwd`
  (messages, usage, and finish reason are restored before the run; the new
  turn is appended afterwards).
- TUI: `/resume` opens a picker of this directory's sessions; picking one
  restores its context into the UI.

## Compaction-aware persistence

When a session is compacted (manually via `/compact` or automatically near
the context limit), the store is soft-compacted: the old prefix is replaced
by a summary message while the kept tail stays active, and cumulative usage
is updated. The session keeps resuming from the compacted state.