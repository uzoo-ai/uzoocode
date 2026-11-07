"""uzoocode CLI — entry point for the console script."""

from __future__ import annotations

import argparse
import sys

from uzoocode.ai.models import Models
from uzoocode.ai.openai_compat import OpenAICompatProvider
from uzoocode.agent.agent import Agent
from uzoocode.config import Config
from uzoocode.print_mode import run_print
from uzoocode.tools import create_coding_registry


def build_agent(cfg: Config) -> Agent:
    provider = OpenAICompatProvider(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        default_model=cfg.model,
        context_window=cfg.context_window,
        extra_headers=cfg.extra_headers,
        extra_body=cfg.extra_body,
    )
    models = Models(provider, default_model=cfg.model, context_window=cfg.context_window)
    registry = create_coding_registry(cfg.cwd)
    return Agent(models, registry, system_prompt=cfg.system_prompt)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="uzoocode", description="Terminal coding agent")
    parser.add_argument("prompt", nargs="?", help="Run one prompt in print mode")
    parser.add_argument("-i", "--interactive", action="store_true", help="Launch the TUI")
    parser.add_argument("-c", "--config", help="Path to config.yml")
    parser.add_argument("--cwd", help="Working directory for tools")
    parser.add_argument("-m", "--model", help="Override model")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    if args.cwd:
        cfg.cwd = args.cwd
    if args.model:
        cfg.model = args.model

    if not cfg.base_url:
        print("error: no base_url configured (set UZOOCODE_BASE_URL or config.yml)", file=sys.stderr)
        return 2

    agent_factory = lambda: build_agent(cfg)

    # Default to the TUI when interactive terminal and no one-shot prompt given.
    if args.interactive or (not args.prompt and sys.stdin.isatty()):
        from uzoocode.tui import run_tui

        run_tui(agent_factory)
        return 0

    prompt = args.prompt or (sys.stdin.read() if not sys.stdin.isatty() else "")
    if not prompt:
        print("usage: uzoocode <prompt> | uzoocode -i", file=sys.stderr)
        return 2

    run_print(agent_factory(), prompt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
