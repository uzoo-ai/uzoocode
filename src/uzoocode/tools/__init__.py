"""Coding toolset assembly — mirrors pi's createCodingTools."""

from __future__ import annotations

from uzoocode.tools.base import Tool, ToolRegistry
from uzoocode.tools.bash import BashTool
from uzoocode.tools.edit import EditTool
from uzoocode.tools.glob import GlobTool
from uzoocode.tools.grep import GrepTool
from uzoocode.tools.read import ReadTool
from uzoocode.tools.write import WriteTool


def create_coding_tools(cwd: str) -> list[Tool]:
    """Build the M1 core toolset bound to a working directory."""
    return [
        ReadTool(cwd),
        WriteTool(cwd),
        EditTool(cwd),
        BashTool(cwd),
        GrepTool(cwd),
        GlobTool(cwd),
    ]


def create_coding_registry(cwd: str) -> ToolRegistry:
    return ToolRegistry(create_coding_tools(cwd))


__all__ = ["create_coding_tools", "create_coding_registry"]
