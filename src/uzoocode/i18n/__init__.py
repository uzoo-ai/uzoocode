"""UI message catalogs (ru default, en). Language is chosen by `language:` in
config.yml; invalid values fall back to ru. TUI chrome only — CLI/print-mode stay English."""
from __future__ import annotations

from uzoocode.i18n import en, ru

LOCALES = {"ru": ru.STR, "en": en.STR}
DEFAULT_LOCALE = "ru"


def pick_locale(value: str) -> str:
    """Normalize a configured language code; anything unknown → DEFAULT_LOCALE."""
    return value if value in LOCALES else DEFAULT_LOCALE


class T:
    """Translates message keys for one locale. ``t(key, **kw)`` formats the
    template with ``str.format``; an unknown key or a format failure returns the
    raw key/template instead of raising — chrome must never crash the render loop."""

    def __init__(self, locale: str) -> None:
        self.locale = pick_locale(locale)
        self._str = LOCALES[self.locale]

    def t(self, key: str, **kw) -> str:
        template = self._str.get(key)
        if template is None:
            return key
        if not kw:
            return template
        try:
            return template.format(**kw)
        except (KeyError, IndexError, ValueError):
            return template

    @property
    def slashes(self) -> list[dict]:
        """Slash-command list for the autocomplete popup (per locale)."""
        return self._str["slash"]


__all__ = ["LOCALES", "DEFAULT_LOCALE", "pick_locale", "T"]