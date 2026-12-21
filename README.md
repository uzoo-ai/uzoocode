# uzoocode

Terminal coding agent (pi-inspired) in Python.

uzoocode runs a threaded agent loop against any OpenAI-compatible endpoint
(e.g. vLLM): the model calls tools in your repository, results stream back,
and you watch everything live in a terminal UI or one-shot print mode.

## Requirements

- Python >= 3.12
- An OpenAI-compatible chat-completions endpoint with streaming (e.g. vLLM)

## Install

From a checkout:

```
uv sync
```

This provides the `uzoo` console script. From a repo checkout, run it via
`uv run uzoo ...`.

## Quickstart

Configure `~/.uzoo/config.yml`:

```yaml
base_url: https://host/v1
api_key: <key>
model: <model>
```

One-shot (print mode):

```
uv run uzoo "list the .py files in src/"
```

Interactive TUI:

```
uv run uzoo -i
```

## CLI

```
uzoo [prompt] [-i] [-c CONFIG] [--cwd DIR] [-m MODEL] [--db PATH] [--continue]
```

| Flag | Meaning |
| --- | --- |
| `prompt` (positional) | Run one prompt in print mode |
| `-i`, `--interactive` | Launch the TUI |
| `-c`, `--config` | Path to `config.yml` |
| `--cwd` | Working directory for tools |
| `-m`, `--model` | Override the configured model |
| `--db` | Path to the SQLite session database |
| `--continue` | Resume the latest session for `--cwd` |

Without a prompt, uzoocode launches the TUI when stdin is a terminal.

## Environment variables

| Variable | Meaning |
| --- | --- |
| `UZOOCODE_CONFIG` | Path to the config file (checked before `~/.uzoo/config.yml`) |
| `UZOOCODE_BASE_URL` | Fills an empty `base_url` |
| `UZOOCODE_API_KEY` | Fills an empty `api_key` |
| `TAVILY_API_KEY` | Web search via Tavily (see [Tools](docs/tools.md)) |
| `BRAVE_API_KEY` | Web search via Brave (see [Tools](docs/tools.md)) |

## Features

- **Tools** — `read`, `write`, `edit`, `bash`, `grep`, `glob`, plus
  `web_search` and external MCP servers exposed as `mcp__<server>__<tool>`.
  Per-tool allow/deny policy with folder presets.
  See [docs/tools.md](docs/tools.md).
- **Configuration** — layered YAML config with env overrides: provider,
  context window, compaction, search, MCP servers.
  See [docs/configuration.md](docs/configuration.md).
- **TUI** — streaming transcript, session resume, tool-approval prompts,
  context auto-compaction, slash commands. See [docs/tui.md](docs/tui.md).
- **Sessions** — SQLite (WAL) session store keyed by working directory,
  with resume and compaction-aware persistence.
  See [docs/sessions.md](docs/sessions.md).

uzoocode is in early beta (version 0.1.0). Expect rough edges; please report
issues.

## Design decisions

- Business logic (agent loop, tool execution) on **threads** — no asyncio
  outside the TUI layer.
- Provider seam injects a `StreamFn`; the loop is transport-agnostic.
- Token accounting purely from the endpoint's `usage` field
  (`stream_options.include_usage`).
- OpenAI-compatible wire (targets vLLM), `Authorization: Bearer`.
- Session storage is SQLite (WAL), packaged as a single binary via
  PyInstaller (packaging is on the roadmap).

## Status

- [x] M1 — provider + threaded agent loop + core tools (verified against a
      live OpenAI-compatible endpoint)
- [x] M2 — Textual TUI (agent on background thread, event queue → UI)
- [x] Session storage (SQLite WAL) + resume
- [x] Context auto-compaction
- [ ] PyInstaller single binary