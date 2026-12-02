"""Grep tool — pure-Python recursive line search over files (no external deps)."""

from __future__ import annotations

import fnmatch
import os
import re
from typing import Any

from uzoocode.tools.base import Tool, ToolResult

_SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "target",
    "dist",
    "build",
    # Tool caches: huge minified (often single-line) payloads that bloat grep
    # output — a single matched line can be hundreds of KB, and recursing into
    # one produced a ~16 MB tool result that blew the model's context window.
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".nox",
    ".tox",
}
_MAX_MATCHES = 200
_BINARY_BYTES = 4096


class GrepTool(Tool):
    name = "grep"
    description = (
        "Search file contents for a regular expression, recursively. Returns "
        "file:line:match hits plus a count."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for"},
            "path": {
                "type": "string",
                "description": "Directory or file to search (default: session cwd)",
            },
            "include": {
                "type": "string",
                "description": "Optional glob (e.g. '*.py') to restrict files",
            },
            "case": {"type": "boolean", "description": "Case-sensitive match (default true)"},
        },
        "required": ["pattern"],
    }

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd

    def execute(self, args: dict[str, Any]) -> ToolResult:
        try:
            rx = re.compile(args.get("pattern", ""), 0 if args.get("case", True) else re.IGNORECASE)
        except re.error as exc:
            return ToolResult(f"invalid regex: {exc}", is_error=True)

        root = os.path.join(self.cwd, args.get("path", ""))
        include = args.get("include")
        if not os.path.exists(root):
            return ToolResult(f"no such path: {root}", is_error=True)

        hits: list[str] = []
        for file, rel in _walk(root, self.cwd, include):
            try:
                with open(file, "rb") as fh:
                    head = fh.read(_BINARY_BYTES)
                if b"\x00" in head:
                    continue  # skip binary files
                with open(file, "r", encoding="utf-8", errors="replace") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if rx.search(line):
                            hits.append(f"{rel}:{lineno}: {line.rstrip()}")
                            if len(hits) >= _MAX_MATCHES:
                                return ToolResult(
                                    "\n".join(hits) + f"\n...<{_MAX_MATCHES} match limit hit>",
                                    metadata={"count": len(hits)},
                                )
            except OSError:
                continue

        if not hits:
            return ToolResult(f"no matches for {args.get('pattern')!r}")
        return ToolResult("\n".join(hits), metadata={"count": len(hits)})


def _walk(root: str, base: str, include: str | None):
    if os.path.isfile(root):
        yield root, os.path.relpath(root, base)
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for name in sorted(filenames):
            if include and not fnmatch.fnmatch(name, include):
                continue
            full = os.path.join(dirpath, name)
            yield full, os.path.relpath(full, base)
