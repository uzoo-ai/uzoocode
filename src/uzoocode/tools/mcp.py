"""External MCP tools, connected via the mcpager client.

Each configured server in ``mcp_servers`` (see config.py) is connected eagerly
at agent build; its tools are exposed to the model namespaced
``mcp__<server>__<tool>`` (mirroring pi) and rendered to plain text when
called. mcpager's stock :class:`~mcpager.adapters.LangGraphBackend` is
langchain-shaped and incompatible with uzoocode's :class:`Tool`/``ToolResult``,
so we supply our own :class:`BackendAdapter` — the library's intended extension
point.

mcpager is imported lazily (only inside the connect path) so an agent with no
``mcp_servers`` configured never imports it.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from uzoocode.tools.base import Tool, ToolResult

logger = logging.getLogger("uzoocode.mcp")

_MAX_OUTPUT = 30_000  # keep tool messages bounded (mirrors tools/bash.py)


def _sanitize(name: str) -> str:
    """Map an arbitrary server/tool name to a safe identifier fragment."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def _argv(entry: dict) -> list[str]:
    """Build the argv for a stdio transport from a config entry."""
    command = entry.get("command")
    if isinstance(command, list):
        if not command:
            raise ValueError("mcp stdio 'command' list is empty")
        return [str(c) for c in command]
    if isinstance(command, str) and command:
        argv = [command]
        args = entry.get("args")
        if args:
            if not isinstance(args, list):
                raise ValueError("mcp stdio 'args' must be a list")
            argv.extend(str(a) for a in args)
        return argv
    raise ValueError("mcp stdio 'command' must be a string or non-empty list")


def _build_transport(entry: dict):
    """Build an mcpager transport from a config entry (HTTP or stdio)."""
    from mcpager.client import HttpTransport, StdioTransport

    headers = dict(entry.get("headers") or {})
    auth = entry.get("auth") or {}
    if auth.get("bearer"):
        headers["Authorization"] = f"Bearer {auth['bearer']}"
    elif auth.get("api_key"):
        headers["X-Api-Key"] = auth["api_key"]

    url = entry.get("url")
    if url:
        return HttpTransport(url, headers=headers)

    if "command" in entry:
        # mcpager's StdioTransport takes argv only; accept-and-ignore (with a
        # warning) the common-but-unsupported env/cwd keys rather than failing.
        for unsupported in ("env", "cwd"):
            if entry.get(unsupported):
                logger.warning(
                    "mcp stdio 'command' entry: %r is unsupported and ignored",
                    unsupported,
                )
        return StdioTransport(_argv(entry))

    raise ValueError("mcp server entry needs 'url' (HTTP) or 'command' (stdio)")


def _new_backend():
    """Construct uzoocode's mcpager backend (lazy: needs mcpager imported)."""
    from mcpager.adapters import BackendAdapter

    class McpPagerBackend(BackendAdapter):
        def initialize(self, session, **kwargs) -> dict:
            return session.initialize(**kwargs)

        def list_tools(self, session) -> list[dict]:
            return session.list_tools()

        def call_tool(self, session, name: str, **kwargs: dict) -> dict:
            # Same internal tools/call the stock LangGraphBackend makes; Session
            # exposes no public call-tool helper.
            return session._send_request("tools/call", {"name": name, "arguments": kwargs})

    return McpPagerBackend()


class McpServer:
    """A connected MCP server with a list of :class:`McpTool` exports."""

    def __init__(self, name: str, entry: dict) -> None:
        from mcpager.client import MCPClient, Session

        self.name = name
        self.session = Session(_build_transport(entry))
        self.client = MCPClient(_new_backend(), self.session)
        self.client.initialize(client_name="uzoocode")
        self.tools: list[McpTool] = [McpTool(self, raw) for raw in self.client.list_tools()]

    def list_tools(self) -> list[McpTool]:
        return self.tools

    def call_tool(self, raw_name: str, args: dict) -> dict:
        return self.client.call_tool(raw_name, **args)

    def close(self) -> None:
        self.session.close()


def _content_block_to_text(block: dict) -> str:
    if not isinstance(block, dict):
        return str(block)
    btype = block.get("type")
    if btype == "text":
        return block.get("text", "")
    if btype in ("image", "audio"):
        return f"[MCP {btype} block; not representable as text]"
    return f"[MCP {btype} block]"


def _render_result(result: dict, server: str, tool: str) -> tuple[str, bool]:
    """Flatten an MCP tools/call result into a text string plus error flag."""
    is_error = bool(result.get("isError"))
    parts = [_content_block_to_text(b) for b in (result.get("content") or [])]
    text = "\n".join(p for p in parts if p).strip()
    # Fall back to the structured payload when nothing rendered as text.
    if not text and result.get("structuredContent") is not None:
        text = json.dumps(result["structuredContent"], ensure_ascii=False, default=str)
    if not text and is_error:
        text = f"MCP tool {server}/{tool} returned an error"
    if len(text) > _MAX_OUTPUT:
        text = text[:_MAX_OUTPUT] + "\n...<truncated>"
    return text, is_error


class McpTool(Tool):
    """Adapts one remote MCP tool to uzoocode's :class:`Tool` contract."""

    def __init__(self, server: McpServer, raw: dict) -> None:
        self._server = server
        self._raw_name = raw.get("name", "")
        ns = _sanitize(server.name)
        self.name = f"mcp__{ns}__{_sanitize(self._raw_name)}"
        self.description = raw.get("description", "") or ""
        schema = raw.get("inputSchema")
        if schema:
            self.parameters = {
                **schema,
                "type": "object",
                "properties": schema.get("properties") or {},
            }
        else:
            self.parameters = {"type": "object", "properties": {}}

    def execute(self, args: dict[str, Any]) -> ToolResult:
        try:
            result = self._server.call_tool(self._raw_name, dict(args or {}))
            text, is_err = _render_result(result, self.name, self._raw_name)
            return ToolResult(text, is_error=is_err)
        except Exception as exc:
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)


def connect_mcp(servers_cfg: dict) -> list[McpServer]:
    """Connect every enabled MCP server, tolerating per-server failures.

    A misconfigured server is logged and skipped; it never blocks the run.
    """
    servers: list[McpServer] = []
    for name, entry in servers_cfg.items():
        if not entry.get("enabled", True):
            continue
        try:
            servers.append(McpServer(name, entry))
        except Exception as exc:
            logger.warning("mcp server %r failed: %s", name, exc)
    return servers
