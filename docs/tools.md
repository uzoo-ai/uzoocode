# Tools

The agent acts on your repository through a registry of tools. Tool calls are
executed in parallel (up to 8 concurrent) and their results are fed back to
the model each turn.

## Built-in tools

| Tool | Purpose |
| --- | --- |
| `read` | Read a file's contents as text; optional 1-based line window for large files. |
| `write` | Create or fully overwrite a file. |
| `edit` | Replace an exact substring in a file (must appear exactly once unless `replace_all`); returns a diff. |
| `bash` | Run a shell command in a subprocess; returns stdout/stderr and exit code. |
| `grep` | Search file contents for a regular expression, recursively. |
| `glob` | List files/directories matching a glob pattern. |

File tools (`read`, `write`, `edit`, `grep`, `glob`) resolve paths against
the agent's working directory (`--cwd`, default: the launch directory).
Tool output is bounded (truncated) so a huge command or file read cannot blow
up the context.

## `web_search`

Present only when `search.enabled` is not `false` (default: on).

Backend selection, in order:

1. Explicit `search.backend`: `tavily`, `brave`, or `public`.
2. Auto: Tavily if `search.tavily_api_key` or `TAVILY_API_KEY` resolves.
3. Auto: Brave if `search.brave_api_key` or `BRAVE_API_KEY` resolves.
4. Otherwise the `public` aggregate — parallel key-free scrapers
   (DuckDuckGo, Mojeek, Ecosia), merged by URL, so a single engine's
   bot-wall never takes the tool down.

## MCP tools

External [Model Context Protocol](https://modelcontextprotocol.io) servers
configured under `mcp_servers` (see [configuration.md](configuration.md)) are
connected at agent start and exposed to the model as
`mcp__<server>__<tool>` (server and tool names are sanitized to
`[A-Za-z0-9_]`).

- Transports: HTTP (`url`, optional `headers`, `auth.bearer` /
  `auth.api_key`) or stdio (`command` + `args`). stdio `env`/`cwd` keys are
  unsupported and ignored with a warning.
- `enabled: false` skips a server; failures to connect are logged and the
  server skipped — they never block the run.
- In the TUI, `/tools` toggles each server (and `web_search`) live and
  persists the choice to the config file.

## Tool policy

Guardrails consulted on every tool call. The top-level `tools:` config key is
reserved for this feature.

```yaml
tools:
  policy: all            # all | this_folder | require_approval
  allow: [bash]          # explicitly allowed tools
  deny: [web_search]     # explicitly denied tools
```

Modes:

- `all` (default) — everything allowed.
- `this_folder` — file tools and `bash` are restricted to the launch folder
  root; calls targeting paths outside it are denied.
- `require_approval` — every tool call needs an explicit user decision. In
  the TUI this shows an approve/deny prompt (see [tui.md](tui.md)). In print
  mode there is no interactive gate, so such calls fail closed with an error
  result instead of executing.

Precedence: explicit `deny` > explicit `allow` > mode default.

### Folder configs

A nearest `.uzoo/config.yml` (walking up from the working directory) deep-
merges its `tools` section over the global config's — lists replace, they do
not union. The folder config's parent directory becomes the `this_folder`
root. In the TUI, `/allow` applies a preset and persists it to the config
file.