"""uzoocode CLI — entry point for the console script."""

from __future__ import annotations

import argparse
import logging
import sys

from uzoocode.ai.models import Models
from uzoocode.ai.openai_compat import OpenAICompatProvider
from uzoocode.agent import loop as _loop
from uzoocode.agent.agent import Agent
from uzoocode.config import Config
from uzoocode.policy import load_tool_policy
from uzoocode.print_mode import run_print
from uzoocode.tools import create_coding_registry
from uzoocode.tools.mcp import connect_mcp
from uzoocode.tools.search import build_search_provider


def build_agent(cfg: Config, policy=None) -> Agent:
    provider = OpenAICompatProvider(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_model=cfg.model,
        context_window=cfg.context_window,
        extra_headers=cfg.extra_headers,
        extra_body=cfg.extra_body,
    )
    models = Models(provider, default_model=cfg.model, context_window=cfg.context_window)
    mcp_servers = connect_mcp(cfg.mcp_servers)
    registry = create_coding_registry(
        cfg.cwd,
        search=build_search_provider(cfg.search),
        extra_tools=[t for s in mcp_servers for t in s.tools],
    )
    return Agent(
        models,
        registry,
        system_prompt=cfg.system_prompt,
        policy=policy,
        turn_limit=cfg.turn_limit or _loop.DEFAULT_TURN_LIMIT,
        unexpected_stop=cfg.unexpected_stop,
        judge_model=cfg.judge_model,
        mcp_servers=mcp_servers,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uzoocode", description="Terminal coding agent")
    parser.add_argument("prompt", nargs="?", help="Run one prompt in print mode")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch the TUI")
    parser.add_argument("-c", "--config", help="Path to config.yml")
    parser.add_argument("--cwd", help="Working directory for tools")
    parser.add_argument("-m", "--model", help="Override model")
    parser.add_argument("--db", help="Path to the SQLite session database")
    parser.add_argument("--continue", dest="resume", action="store_true",
                        help="Resume the latest session for --cwd")
    parser.add_argument("--capture",
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="uzoocode %(levelname)s: %(message)s")

    cfg = Config.load(args.config)
    if args.cwd:
        cfg.cwd = args.cwd
    if args.model:
        cfg.model = args.model

    if not cfg.base_url:
        print("error: no base_url configured (set UZOOCODE_BASE_URL or config.yml)", file=sys.stderr)
        return 2

    if args.capture:
        from uzoocode.capture import capture_stream

        prompt = args.prompt or (sys.stdin.read() if not sys.stdin.isatty() else "")
        if not prompt:
            print("usage: uzoocode --capture <out.jsonl> <prompt>", file=sys.stderr)
            return 2
        n = capture_stream(cfg.base_url, cfg.api_key, cfg.model, args.capture, prompt)
        print(f"captured {n} chunks -> {args.capture}")
        return 0

    from uzoocode.db import SessionStore, default_db_path

    store = SessionStore(args.db or default_db_path())

    policy = load_tool_policy(cfg, cfg.cwd)
    agent_factory = lambda: build_agent(cfg, policy)

    # Default to the TUI when interactive terminal and no one-shot prompt given.
    if args.interactive or (not args.prompt and sys.stdin.isatty()):
        from uzoocode.tui import run_tui

        run_tui(
            agent_factory,
            store=store,
            cwd=cfg.cwd,
            resume=args.resume,
            policy=policy,
            context_window=cfg.context_window,
            compact=cfg.compact,
            language=cfg.language,
            cfg=cfg,
        )
        return 0

    prompt = args.prompt or (sys.stdin.read() if not sys.stdin.isatty() else "")
    if not prompt:
        print("usage: uzoocode <prompt> | uzoocode -i", file=sys.stderr)
        return 2

    # --- resolve session (fresh or resumed) ---
    session_id: str | None = None
    base_messages = None
    initial_usage = None
    if args.resume:
        session = store.latest_session(cfg.cwd)
        if session is not None:
            session_id = session.id
            base_messages = store.load_active(session_id)
            initial_usage = session.usage
            print(f"resuming session {session_id} ({len(base_messages)} messages)", file=sys.stderr)
    if session_id is None:
        session_id = store.create_session(cfg.cwd)
        print(f"new session {session_id}", file=sys.stderr)

    agent = agent_factory()
    transcript, usage, finish_reason = run_print(
        agent, prompt,
        initial_messages=base_messages,
        initial_usage=initial_usage,
    )

    base = base_messages or []
    store.append_messages(session_id, transcript[len(base):])
    store.update_usage(session_id, usage)
    store.update_finish_reason(session_id, finish_reason)
    agent.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
