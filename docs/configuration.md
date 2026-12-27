# Configuration

uzoocode reads a single YAML config file. Layered overrides:

1. `-c/--config <path>` — explicit path, if given.
2. `UZOOCODE_CONFIG` env var — path to the config file.
3. `~/.uzoo/config.yml` — the default.

The first existing candidate wins; if none exists, built-in defaults apply.
Unknown top-level keys are ignored.

## Reference

| Key | Type | Default | Meaning |
| --- | --- | --- | --- |
| `base_url` | string | `""` | OpenAI-compatible endpoint base URL (e.g. `https://host/v1`). Required. |
| `api_key` | string | `null` | Bearer token. Falls back to `UZOOCODE_API_KEY`. |
| `model` | string | `""` | Model name sent with every request. |
| `context_window` | int | `128000` | Model context size used for compaction and the context indicator. |
| `system_prompt` | string | bundled | System prompt. Empty → the bundled `prompts/system_prompt.md`. |
| `extra_body` | map | `{}` | Extra fields merged into every request body (vLLM/OpenAI extensions). |
| `extra_headers` | map | `{}` | Extra HTTP headers on every request. |
| `tools` | map | `{}` | Reserved for the tool policy (`policy`, `allow`, `deny`) — see [tools.md](tools.md). |
| `search` | map | `{}` | Web search backend config — see below. |
| `compact` | map | `{}` | Context auto-compaction — see below. |
| `mcp_servers` | map | `{}` | External MCP servers — see below. |
| `turn_limit` | int | `0` | Max tool-call rounds before the loop stops. `0` → unlimited. A low value silently cuts long multi-step tasks off mid-step; raise it for heavy work. |
| `unexpected_stop` | bool | `true` | Guard against a final text-only turn that announced an action but stopped without calling a tool. |
| `judge_model` | string | `""` | Route the unexpected-stop judge to a cheaper model. Empty → the session model. |
| `language` | string | `"ru"` | TUI interface language: `ru` or `en`. Unknown values fall back to `ru`. |

Environment variables fill empty fields only: `UZOOCODE_BASE_URL` →
`base_url`, `UZOOCODE_API_KEY` → `api_key`. The config file's own values win.

## `compact` — context auto-compaction

When the conversation nears the model's context window, uzoocode summarizes
the old prefix into a structured summary and keeps a recent verbatim tail.

```yaml
compact:
  auto: true              # compact between turns near the limit (default)
  reserve_tokens: 16384   # compact when context_tokens > context_window - reserve
  keep_recent_tokens: 20000  # approximate tokens of recent tail kept verbatim
```

Compaction can also be triggered manually in the TUI with `/compact`
(see [tui.md](tui.md)).

Mid-run overflow recovery works the same way: if the provider rejects a
request mid-run as exceeding the context window, the transcript is compacted
and retried in the same turn, bounded to one in-run retry (plus one
last-resort TUI retry per prompt). The context indicator also shows the
endpoint-exact prompt-token count while a run is streaming — see
[tui.md](tui.md).

## `search` — web search

```yaml
search:
  enabled: true           # false removes the web_search tool entirely
  backend: tavily         # tavily | brave | public (omit for auto)
  tavily_api_key: <key>   # or env TAVILY_API_KEY
  brave_api_key: <key>    # or env BRAVE_API_KEY
```

Without an explicit `backend`, the provider is auto-selected: Tavily if its
key resolves, then Brave, else the key-free `public` aggregate. Details in
[tools.md](tools.md).

## `mcp_servers` — external MCP servers

Each entry becomes a set of tools named `mcp__<server>__<tool>`.

HTTP transport:

```yaml
mcp_servers:
  searxng:
    url: https://search.example.com/mcp
    auth:
      bearer: <token>     # → Authorization: Bearer <token>
    headers:              # any extra HTTP headers
      X-Trace: on
```

stdio transport:

```yaml
mcp_servers:
  myserver:
    command: my-mcp-server    # string or non-empty list
    args: ["--port", "8931"]
```

Per-server options: `enabled: false` skips the server; `auth.api_key` sends
`X-Api-Key` instead of `Authorization`. stdio `env`/`cwd` keys are
unsupported and ignored (with a warning). A misconfigured server is logged
and skipped — it never blocks the run. Details in [tools.md](tools.md).

## Full example

```yaml
base_url: https://host/v1
api_key: <key>
model: my-model
context_window: 128000

extra_body:
  chat_template_kwargs:
    thinking: false

search:
  enabled: true
  backend: tavily
  tavily_api_key: <tavily-key>

compact:
  auto: true
  reserve_tokens: 16384
  keep_recent_tokens: 20000

tools:
  policy: all            # all | this_folder | require_approval

mcp_servers:
  searxng:
    url: https://search.example.com/mcp
    auth:
      bearer: <token>

turn_limit: 0
unexpected_stop: true
judge_model: ""
```