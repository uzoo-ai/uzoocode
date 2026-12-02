"""Tool contract and registry.

Each tool declares a JSON-Schema ``parameters`` dict (the vLLM/OpenAI wire uses
it as ``tools``), plus an ``execute`` that runs in a worker thread. Mirror of
pi's ``create*Tool`` factories, collapsed into plain instances for M1.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    # Tool implementations may attach structured metadata (exit code, ...).
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    name: str
    description: str = ""
    parameters: dict[str, Any] = {}  # JSON Schema

    @abstractmethod
    def execute(self, args: dict[str, Any]) -> ToolResult:
        """Run the tool with validated args. Must be thread-safe."""

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Ordered name -> Tool map; emits wire definitions for the provider."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def remove(self, name: str) -> Tool | None:
        """Drop a tool by name; returns the removed tool (None if absent)."""
        return self._tools.pop(name, None)

    def definitions(self) -> list[dict[str, Any]]:
        return [t.definition() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)
