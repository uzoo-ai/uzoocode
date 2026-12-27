# TUI

The interface language is selectable — `language: ru` (default) or
`language: en` in `config.yml` (see [docs/configuration.md](configuration.md));
this page documents it in English.

## Launching

- `uzoo -i`, or
- `uzoo` with no prompt in an interactive terminal (the TUI is the default).

The agent runs on a background thread; its events (streamed text, tool calls,
usage) are pushed through a queue and rendered live. The status line shows
the current model and the context usage: tokens, percentage of
`context_window`, and `(auto)` when auto-compaction is enabled.

## Input and keys

| Input | Action |
| --- | --- |
| Enter | Submit the prompt (or run the highlighted `/` suggestion) |
| Tab | Autocomplete a slash command |
| Ctrl+C | Quit |
| Up / Down | Scroll the transcript |
| PageUp / PageDown | Scroll by 10 lines |
| Home / End | Jump to the oldest / newest output (move caret to prompt start/end when already at the bottom) |
| Mouse wheel | Scroll |
| Bracketed paste | Insert pasted text into the prompt |

Bracketed paste is announced (`\x1b[?2004h`) on both POSIX terminals and
Windows (Windows Terminal, and modern conhost), so pasted multi-line text
arrives as one `200~ … 201~` bracketed token and lands in the prompt intact —
its newlines do not submit it line by line. On a legacy console that ignores
the announcement, a paste arrives as a back-to-back burst of keystrokes; the
reader coalesces that burst into one paste token (a burst whose newlines have
content after them is a paste; a trailing Enter is a real submit).

On terminals without raw-input support (Windows without a msvcrt path), the
TUI falls back to line mode: slash autocomplete and scroll keys are
unavailable, but prompts and commands still work.

## Slash commands

Type `/` to get a fuzzy-matched autocomplete popup; Enter runs the highlighted
command.

| Command | Meaning |
| --- | --- |
| `/resume [<number\|id>]` | Open the session picker for this working directory, or resume the given session directly. |
| `/allow` | Open the tool-policy preset picker (`all`, `this_folder`, `require_approval`); applying a preset persists it to the config file. |
| `/compact` | Summarize the old context now (ignored while a run is in progress). |
| `/tools` | Toggle `web_search` and each MCP server on/off; changes apply live to the running agent and persist to the config file. |
| `/exit` | Quit (works even mid-run). |

The pickers (`/resume`, `/allow`, `/tools`) open, navigate, and close in
place — the screen is redrawn as one viewport-sized frame, so selecting an
item never scrolls the transcript, however long the session is.

## Approvals

When the tool policy requires approval (`require_approval`, or a policy
`ask`), a modal shows the tool call and — for `edit`/`write` — a diff preview
you can scroll (Up/Down, PageUp/PageDown, Home/End, mouse wheel).

- **Enter** — approve (only with an empty comment box).
- **Escape** — deny.
- Typing text and pressing Enter — deny with a free-text comment; the comment
  is returned to the model as tool-result feedback so it can adjust.

## Auto-compaction

With `compact.auto: true` (default), when the conversation exceeds
`context_window - reserve_tokens`, uzoocode summarizes the old prefix into a
structured checkpoint and keeps a recent verbatim tail before starting the
next run. Settings live under the `compact` key — see
[configuration.md](configuration.md). `/compact` triggers the same
procedure manually.

Overflow mid-run is also recovered automatically: if the provider rejects a
request as exceeding the context window during a run, the transcript is
compacted and the request retried in the same turn (bounded: one in-run
retry). If recovery fails, the TUI offers a last-resort compact + rerun —
also bounded to ONE retry per prompt. Recovered transcripts are persisted
via soft compaction when the run ends, so full history stays in the session
store.

The context indicator (`context N tok. · X% / Wk (auto)`) shows the exact
prompt-token count reported by the endpoint for the current run while it is
streaming — not a chars//4 estimate — and refreshes on every model response.
After the run ends it reverts to the transcript-based estimate.