"""Config loading — layered YAML with env/CLI overrides (M1: single file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_DEFAULT_PROMPT_PATH = Path(__file__).parent / "prompts" / "system_prompt.md"


def default_system_prompt() -> str:
    """The omp-derived default constitution (empty string if the file is gone)."""
    try:
        return _DEFAULT_PROMPT_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""

DEFAULT_CONFIG_PATHS = [
    Path(os.environ.get("UZOOCODE_CONFIG", "")) if os.environ.get("UZOOCODE_CONFIG") else None,
    Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")) / "uzoocode" / "config.yml",
]
DEFAULT_CONFIG_PATHS = [p.expanduser() for p in DEFAULT_CONFIG_PATHS if p]


@dataclass
class Config:
    base_url: str = ""
    api_key: str | None = None
    model: str = ""
    context_window: int = 128_000
    cwd: str = field(default_factory=os.getcwd)
    system_prompt: str = ""
    # vLLM/OpenAI-compatible extensions passed through to the request body.
    extra_body: dict = field(default_factory=dict)
    extra_headers: dict = field(default_factory=dict)
    # Tool policy guardrails (see uzoocode/policy.py). Reserved key.
    tools: dict = field(default_factory=dict)
    # web_search backend config (backend + API keys). See tools/search.py.
    search: dict = field(default_factory=dict)
    # TUI context auto-compaction near the model's context window. See
    # agent/compact.py.
    #   compact:
    #     auto: true            # auto-compact between turns near the limit (default)
    #     reserve_tokens: 16384 # compact when context_tokens > context_window - reserve
    #     keep_recent_tokens: 20000 # approximate tokens of recent tail kept verbatim
    compact: dict = field(default_factory=dict)
    # Max tool-call rounds before the loop stops and hands back to the user.
    # 0 (default) → the built-in default. A low value silently cuts long
    # multi-step tasks off mid-step; raise it for heavy work.
    turn_limit: int = 0
    # Unexpected-stop guard (omp-analogue): a text-only final turn that the
    # cheap signals miss is classified by a judge model; if it announced an
    # action but stopped without calling a tool, the loop nudges it to continue.
    # Set judge_model to route judging to a cheaper model (default: session model).
    unexpected_stop: bool = True
    judge_model: str = ""

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        source = None
        if path:
            source = Path(path).expanduser()
        else:
            for candidate in DEFAULT_CONFIG_PATHS:
                if candidate.exists():
                    source = candidate
                    break
        data: dict = {}
        if source and source.exists():
            loaded = yaml.safe_load(source.read_text()) or {}
            if isinstance(loaded, dict):
                data = loaded
        cfg = cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        # Extra passthrough keys are kept separately.
        cfg.extra_body = data.get("extra_body", {})
        cfg.extra_headers = data.get("extra_headers", {})
        cfg.tools = data.get("tools", {}) or {}
        cfg.search = data.get("search", {}) or {}
        cfg.compact = data.get("compact", {}) or {}
        # env overrides
        cfg.api_key = cfg.api_key or os.environ.get("UZOOCODE_API_KEY")
        cfg.base_url = cfg.base_url or os.environ.get("UZOOCODE_BASE_URL", "")
        if not cfg.system_prompt:
            cfg.system_prompt = default_system_prompt()
        return cfg
