"""Coding toolset assembly — mirrors pi's createCodingTools."""

from __future__ import annotations

import difflib

from uzoocode.tools.base import Tool, ToolRegistry
from uzoocode.tools.bash import BashTool
from uzoocode.tools.edit import EditTool
from uzoocode.tools.glob import GlobTool
from uzoocode.tools.grep import GrepTool
from uzoocode.tools.read import ReadTool
from uzoocode.tools.search import WebSearchProvider, WebSearchTool
from uzoocode.tools.write import WriteTool


def create_coding_tools(cwd: str, search: WebSearchProvider | None = None) -> list[Tool]:
    """Build the M1 core toolset bound to a working directory.

    ``search`` is the resolved web-search provider; ``None`` omits the
    ``web_search`` tool entirely (e.g. ``search.enabled: false`` in config).
    """
    tools = [
        ReadTool(cwd),
        WriteTool(cwd),
        EditTool(cwd),
        BashTool(cwd),
        GrepTool(cwd),
        GlobTool(cwd),
    ]
    if search is not None:
        tools.append(WebSearchTool(search))
    return tools


def create_coding_registry(
    cwd: str,
    search: WebSearchProvider | None = None,
    extra_tools: list[Tool] | None = None,
) -> ToolRegistry:
    registry = ToolRegistry(create_coding_tools(cwd, search=search))
    for t in (extra_tools or []):
        registry.add(t)
    return registry


def _cap(s: str, limit: int) -> str:
    return s if len(s) <= limit else s[:limit] + "…"


def _inline_diff(old: str, new: str, limit: int = 100) -> str:
    """A compact single-line diff of two strings (no header/# lines)."""
    if old == new:
        return ""
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile="a",
        tofile="b",
        n=1,
    )
    bits = [ln for ln in "".join(diff).splitlines()
            if not ln.startswith("---") and not ln.startswith("+++") and not ln.startswith("@@")]
    compact = " ".join(bits).strip()
    return _cap(compact, limit)


def format_tool_call(name: str, args) -> str:
    """Human-readable one-line description of a tool call.

    The raw ``args`` dict (often huge/truncated) conveys no effect; per-tool
    formatting surfaces what the call will actually do.
    """
    d = args if isinstance(args, dict) else {}
    if name == "bash":
        return _cap(str(d.get("command", "")), 400)
    if name == "read":
        path = d.get("path", "?")
        try:
            off = int(d.get("offset", 1))
            cnt = int(d.get("count", 0))
        except (TypeError, ValueError):
            off, cnt = 1, 0
        if cnt and cnt > 0:
            return f"{path}, lines {off}-{off + cnt - 1}"
        return path if off == 1 else f"{path}, from line {off}"
    if name == "grep":
        return f"{d.get('path', '?')} | {d.get('pattern', '')}"
    if name == "edit":
        path = d.get("path", "?")
        diff = _inline_diff(d.get("old", ""), d.get("new", ""))
        return f"{path} {diff}".rstrip()
    if name == "write":
        content = d.get("content", "")
        nlines = content.count("\n") + (1 if content else 0)
        return f"{d.get('path', '?')} ({nlines} lines)"
    if name == "web_search":
        return f"web: {d.get('query', '')}"
    return _cap(repr(d) if d else name, 200)


__all__ = [
    "create_coding_tools",
    "create_coding_registry",
    "format_tool_call",
]
