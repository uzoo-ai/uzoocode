"""Bash tool — run a shell command and capture output."""

from __future__ import annotations

import subprocess
from typing import Any

from uzoocode.tools.base import Tool, ToolResult

_MAX_OUTPUT = 30_000  # keep tool messages bounded


class BashTool(Tool):
    name = "bash"
    description = (
        "Run a shell command in a subprocess and return its stdout/stderr and exit code. "
        "Use for builds, git, and other terminal work."
    )
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run"},
            "cwd": {
                "type": "string",
                "description": "Optional working directory (defaults to session cwd)",
            },
            "timeout": {
                "type": "integer",
                "description": "Seconds before the command is killed (default 120)",
            },
        },
        "required": ["command"],
    }

    def __init__(self, cwd: str, *, timeout: float = 120.0) -> None:
        self.cwd = cwd
        self.default_timeout = timeout

    def execute(self, args: dict[str, Any]) -> ToolResult:
        command = args.get("command", "")
        cwd = args.get("cwd") or self.cwd
        timeout = float(args.get("timeout", self.default_timeout))
        if not command.strip():
            return ToolResult("empty command", is_error=True)

        try:
            proc = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(f"command timed out after {timeout:.0f}s", is_error=True)
        except FileNotFoundError as exc:
            return ToolResult(f"cannot run command: {exc}", is_error=True)

        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > _MAX_OUTPUT:
            out = out[-_MAX_OUTPUT:] + f"\n...<truncated {len(out) - _MAX_OUTPUT} chars>"

        body = out if out else "(no output)"
        status = f"[exit {proc.returncode}]"
        return ToolResult(
            f"{status}\n{body}" if body else status,
            is_error=proc.returncode != 0,
            metadata={"exit_code": proc.returncode},
        )
