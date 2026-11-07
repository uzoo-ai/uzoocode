# uzoocode

Terminal coding agent (pi-inspired) in Python.

**Design decisions**
- Business logic (agent loop, tool execution) on **threads** — no asyncio outside the TUI layer; free-threaded Python 3.14 targeted.
- Provider seam injects a `StreamFn`; the loop is transport-agnostic.
- Token accounting purely from the endpoint's `usage` field (`stream_options.include_usage`).
- OpenAI-compatible wire (targets vLLM), `Authorization: Bearer`.
- Session storage will be SQLite (WAL) — planned; packaged as a single binary via PyInstaller.

**Layers**
- `ai/` — types, provider seam, OpenAI-compatible adapter, faux provider, `Models` facade.
- `agent/` — event lifecycle + threaded loop with parallel tool calls.
- `tools/` — read/write/edit/bash/grep/glob + registry.
- `tui/` — Textual UI (renders agent events; agent stays in a background thread).
- `cli.py`, `config.py`, `print_mode.py`.

## Usage

Configure `~/.config/uzoocode/config.yml`:

```yaml
base_url: https://host/v1
api_key: <key>
model: <model>
```

One-shot (print mode):

```
uv run uzoocode "list the .py files in src/"
```

Interactive TUI:

```
uv run uzoocode -i
```

## Status

- [x] M1 — provider + threaded agent loop + core tools (verified against a live OpenAI-compatible endpoint)
- [x] M2 — Textual TUI (agent on background thread, event queue → UI)
- [ ] Session storage (SQLite), compaction, PyInstaller single binary, free-threaded 3.14 verification
