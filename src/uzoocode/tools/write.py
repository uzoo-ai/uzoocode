"""Write tool — create or overwrite a file."""

from __future__ import annotations

import os
from typing import Any

from uzoocode.tools.base import Tool, ToolResult


class WriteTool(Tool):
    name = "write"
    description = "Create or fully overwrite a file with the given content."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to write"},
            "content": {"type": "string", "description": "Full new file content"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = os.path.join(self.cwd, args.get("path", ""))
        content = args.get("content", "")
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
        except OSError as exc:
            return ToolResult(f"cannot write {path!r}: {exc}", is_error=True)
        return ToolResult(f"wrote {len(content)} chars to {path}")
