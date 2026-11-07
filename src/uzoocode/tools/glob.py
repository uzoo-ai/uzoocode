"""Glob tool — list paths matching a glob pattern."""

from __future__ import annotations

import glob as _glob
import os
from typing import Any

from uzoocode.tools.base import Tool, ToolResult

_MAX_PATHS = 200


class GlobTool(Tool):
    name = "glob"
    description = (
        "List files and directories matching a glob pattern (e.g. 'src/**/*.py'). "
        "Patterns are resolved relative to the session cwd."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern, e.g. 'src/**/*.py'"},
            "path": {
                "type": "string",
                "description": "Base directory for the search (default: session cwd)",
            },
        },
        "required": ["pattern"],
    }

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd

    def execute(self, args: dict[str, Any]) -> ToolResult:
        pattern = args.get("pattern", "")
        base = os.path.join(self.cwd, args.get("path", ""))
        full_pattern = os.path.join(base, pattern) if not os.path.isabs(pattern) else pattern

        matches = sorted(_glob.glob(full_pattern, recursive=True))
        if not matches:
            return ToolResult(f"no paths matched {pattern!r}")
        shown = matches[:_MAX_PATHS]
        truncated = len(matches) - len(shown)
        suffix = f"\n...<{truncated} more>" if truncated > 0 else ""
        return ToolResult("\n".join(shown) + suffix, metadata={"count": len(matches)})
