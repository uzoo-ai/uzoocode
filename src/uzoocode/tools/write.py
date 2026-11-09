"""Write tool — create or overwrite a file."""

from __future__ import annotations

import difflib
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

    def preview(self, args: dict[str, Any]) -> str | None:
        """Dry-run unified diff of the write (no file change).

        For an existing file this is the change vs its current content; for a
        new file it's an all-addition diff. None when content is unchanged."""
        path = os.path.join(self.cwd, args.get("path", ""))
        content = args.get("content", "")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                old_text = fh.read()
        except OSError:
            old_text = ""
        if old_text == content:
            return None
        return "".join(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile="a/" + path,
                tofile="b/" + path,
                n=2,
            )
        )
