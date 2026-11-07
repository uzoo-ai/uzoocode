"""Read tool — read a file, optionally a line window, with line-number anchors."""

from __future__ import annotations

import os
from typing import Any

from uzoocode.tools.base import Tool, ToolResult


class ReadTool(Tool):
    name = "read"
    description = (
        "Read a file's contents as text. Supports an optional 1-based line window "
        "(offset..offset+count) for large files."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file to read"},
            "offset": {
                "type": "integer",
                "description": "1-based first line to show (default 1)",
            },
            "count": {
                "type": "integer",
                "description": "Max lines to show (default: the whole file)",
            },
        },
        "required": ["path"],
    }

    def __init__(self, cwd: str, *, max_bytes: int = 200_000) -> None:
        self.cwd = cwd
        self.max_bytes = max_bytes

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = os.path.join(self.cwd, args.get("path", ""))
        offset = int(args.get("offset", 1))
        count = int(args.get("count", 0))

        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()
        except OSError as exc:
            return ToolResult(f"cannot read {path!r}: {exc}", is_error=True)

        length = len(lines)
        start = max(offset - 1, 0)
        end = length if count <= 0 else min(start + count, length)
        window = lines[start:end]

        body = "".join(window)
        if len(body) > self.max_bytes:
            body = body[: self.max_bytes] + "\n...<truncated>"

        meta = {"total_lines": length, "start_line": start + 1}
        header = f"{path} ({end - start} lines shown of {length})"
        return ToolResult(f"{header}\n{body}", metadata=meta)
