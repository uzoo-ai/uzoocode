"""Edit tool — surgical string replacement in an existing file."""

from __future__ import annotations

import difflib
import os
from typing import Any

from uzoocode.tools.base import Tool, ToolResult


class EditTool(Tool):
    name = "edit"
    description = (
        "Replace an exact substring in a file. The old_string must appear exactly once "
        "(unless replace_all is set). Returns a diff of the change."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to edit"},
            "old": {"type": "string", "description": "Exact text to find and replace"},
            "new": {"type": "string", "description": "Replacement text"},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring uniqueness",
            },
        },
        "required": ["path", "old", "new"],
    }

    def __init__(self, cwd: str) -> None:
        self.cwd = cwd

    def execute(self, args: dict[str, Any]) -> ToolResult:
        path = args.get("path", "")
        old = args.get("old", "")
        new = args.get("new", "")
        replace_all = bool(args.get("replace_all", False))
        full = os.path.join(self.cwd, path)

        if not old:
            return ToolResult("old (text to find) must not be empty", is_error=True)
        try:
            with open(full, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            return ToolResult(f"cannot read {full!r}: {exc}", is_error=True)

        count = text.count(old)
        if not replace_all and count != 1:
            return ToolResult(
                f"expected old text to appear exactly once, found {count} occurrences",
                is_error=True,
            )
        new_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)

        try:
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(new_text)
        except OSError as exc:
            return ToolResult(f"cannot write {full!r}: {exc}", is_error=True)

        metadata: dict[str, Any] = {}
        if new_text != text:
            metadata["diff"] = self._make_diff(path, text, new_text)

        return ToolResult(
            f"replaced {count if replace_all else 1} occurrence(s) in {full}",
            metadata=metadata,
        )

    def preview(self, args: dict[str, Any]) -> str | None:
        """Dry-run unified diff of the would-be edit (no file change).

        Returns None when the old text is absent/empty, the file cannot be read,
        or the replacement would not change the content (so no diff to show)."""
        path = args.get("path", "")
        old = args.get("old", "")
        new = args.get("new", "")
        replace_all = bool(args.get("replace_all", False))
        full = os.path.join(self.cwd, path)
        if not old:
            return None
        try:
            with open(full, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            return None
        new_text = text.replace(old, new) if replace_all else text.replace(old, new, 1)
        if new_text == text:
            return None
        return self._make_diff(path, text, new_text)

    @staticmethod
    def _make_diff(path: str, old_text: str, new_text: str) -> str:
        return "".join(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile="a/" + path,
                tofile="b/" + path,
                n=2,
            )
        )
