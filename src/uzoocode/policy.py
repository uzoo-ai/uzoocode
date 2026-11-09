"""Tool execution policy — per-tool allow/deny, folder containment, /allow presets.

Layers (highest wins): session > folder `.uzoo/config.yml` > global `config.yml`
> built-in default (`all`). The ``tools`` top-level config key is RESERVED for
this feature — a user's unrelated ``tools:`` section would collide; documented
intent.

Preset semantics:
- ``all``              — everything allowed (current default behavior).
- ``this_folder``      — file tools + bash restricted to the launch folder root.
- ``require_approval`` — every tool call needs an explicit user decision.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from uzoocode.config import Config
from uzoocode.tools.base import Tool

if TYPE_CHECKING:
    from uzoocode.approval import ApprovalGate

FOLDER_CONFIG_NAME = ".uzoo/config.yml"
PRESETS = ("all", "this_folder", "require_approval")

# File tools carry an explicit ``path`` arg resolved against the tool's cwd.
_PATH_TOOLS = {"read", "write", "edit", "grep", "glob"}


class ToolPolicy:
    """Effective policy consulted on every tool call.

    ``gate`` is attached by the TUI before the agent starts so ``require_approval``
    can block the worker thread on a real user decision; when it stays ``None``,
    ``require_approval`` fails closed (tool result, no execution).
    """

    def __init__(
        self,
        mode: str = "all",
        allow: set[str] | None = None,
        deny: set[str] | None = None,
        root: str | None = None,
        gate: "ApprovalGate | None" = None,
    ) -> None:
        self.mode = mode
        self.allow: set[str] = set(allow or ())
        self.deny: set[str] = set(deny or ())
        self.root: str = os.path.realpath(
            os.path.abspath(root) if root else os.getcwd()
        )
        self.gate: "ApprovalGate | None" = gate

    def decide(self, tool: Tool, args: dict) -> str:
        """Return ``"allow"`` | ``"deny"`` | ``"ask"`` for one tool call.

        Precedence: explicit ``deny`` > explicit ``allow`` > mode default.
        """
        name = tool.name
        if name in self.deny:
            return "deny"
        if name in self.allow:
            return "allow"
        if self.mode == "require_approval":
            return "ask"
        if self.mode == "this_folder":
            target: object | None = None
            if name in _PATH_TOOLS:
                target = args.get("path")
            elif name == "bash":
                target = args.get("cwd")
            if target is not None and not self._within_root(str(target), tool.cwd):
                return "deny"
            return "allow"
        # mode == "all" (or an unknown mode string): everything allowed.
        return "allow"

    def _within_root(self, path: str, base: str) -> bool:
        """True if ``path`` (absolute or relative to ``base``) is under ``root``."""
        candidate = (
            os.path.abspath(path)
            if os.path.isabs(path)
            else os.path.abspath(os.path.join(base, path))
        )
        root = os.path.realpath(self.root)
        try:
            return os.path.commonpath([os.path.realpath(candidate), root]) == root
        except ValueError:  # e.g. different drives on Windows
            return False


def find_folder_config(start: str) -> Path | None:
    """Nearest ``.uzoo/config.yml`` walking up from ``start``, or None."""
    cur = Path(start).resolve()
    for p in (cur, *cur.parents):
        candidate = p / FOLDER_CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def load_tool_policy(cfg: Config, cwd: str) -> ToolPolicy:
    """Build the effective policy from global config + optional folder config.

    Global baseline comes from ``cfg.tools``; if a folder ``.uzoo/config.yml``
    exists it deep-merges ``tools`` (lists replace, not union). Root is the
    folder config's parent if found, else ``cwd``.
    """
    global_tools = cfg.tools or {}
    mode = global_tools.get("policy", "all")
    allow: list = list(global_tools.get("allow", []) or [])
    deny: list = list(global_tools.get("deny", []) or [])

    folder_cfg = find_folder_config(cwd)
    root = cwd
    if folder_cfg is not None:
        # folder_cfg is <root>/.uzoo/config.yml -> root is the dir holding .uzoo.
        root = str(folder_cfg.parent.parent.resolve())
        try:
            data = yaml.safe_load(folder_cfg.read_text()) or {}
        except Exception:
            data = {}
        if isinstance(data, dict):
            ft = data.get("tools", {})
            if isinstance(ft, dict):
                mode = ft.get("policy", mode)
                allow = list(ft.get("allow", allow) or [])
                deny = list(ft.get("deny", deny) or [])

    return ToolPolicy(mode=mode, allow=set(allow), deny=set(deny), root=root)


def write_policy_file(path: Path, mode: str) -> None:
    """Set ``tools.policy`` in a config file, preserving other keys."""
    data: dict = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text()) or {}
        except Exception:
            loaded = {}
        if isinstance(loaded, dict):
            data = loaded
    tools = data.get("tools", {})
    if not isinstance(tools, dict):
        tools = {}
    tools["policy"] = mode
    data["tools"] = tools
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
