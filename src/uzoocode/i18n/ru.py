"""Russian catalog — exact current TUI strings. Keep byte-identical to the
pre-localization text; placeholders are ``str.format`` fields."""
from __future__ import annotations

STR: dict[str, str] = {
    # --- context / status labels ---
    "ctx.init": "контекст 0 ток. · 0.0% / n/a",
    "ctx.na": "контекст: n/a",
    "ctx.line": "контекст {tok:,} ток. · {pct:.1f}% / {window}k",
    "ctx.auto_suffix": " (auto)",
    # --- spinner ---
    "wait.tool": "ждём результат {tool}…",
    "wait.model": "ждём ответ модели…",
    # --- event banners ---
    "event.model": "── модель: {model} ──",
    "event.turn": "── оборот {turn} ──",
    "event.compact_start": "── сжатие контекста… ──",
    "event.compact_fail": "── сжатие не удалось: {error} ──",
    "event.compact_done": "── контекст сжат, удержано {kept} сообщений ──",
    "compact.nothing": "нечего сжимать",
    "event.compact_overflow": "── переполнение контекста: сжимаю сейчас, затем повторю… ──",
    "event.error_end": "── завершение с ошибкой ──",
    "event.reason.turn_limit": "достигнут лимит оборотов ({turns})",
    "event.reason.truncated": "ответ оборван лимитом вывода до выполнения инструмента",
    "event.reason.unfinished": "незавершённый/повторяющийся ответ без действия",
    "event.interrupted": "── прервано: {reason}, задача не завершена — отправьте следующее сообщение, чтобы продолжить ──",
    "event.done": "── готово ({reason}, {turns} об.)",
    "stats.cache": ", кэш {rate:.1f}%",
    "event.history": "── история сессии ──",
    # --- picker/modal chrome ---
    "picker.more_up": "  … ещё {n} вверх",
    "picker.more_down": "  … ещё {n} вниз",
    "picker.tools_title": "· Инструменты (↑/↓ — выбрать, Enter — вкл/выкл, Esc — отмена)",
    "picker.allow_title": "· Разрешения (↑/↓ — выбрать, Enter — применить+сохранить, Esc — отмена)",
    "picker.sessions_title": "· Сессии из этой папки (↑/↓ — выбрать, Enter — открыть, Esc — отмена)",
    "picker.toggle_on": "вкл",
    "picker.toggle_off": "выкл",
    "preset.all": "all — все инструменты разрешены",
    "preset.this_folder": "this folder — только в этой папке",
    "preset.require_approval": "require approval — спрашивать на каждый вызов",
    "session.untitled": "Без названия",
    "session.line": "{i}. {title} · {cwd} · {count} смс",
    "session.resume_line": "· продолжаем сессию {title!r} ({count} сообщений)",
    "approval.header": "· {tool}: предпросмотр изменений · Enter=применить · Esc=отклонить · текст+Enter=отклонить с комм.",
    "approval.status": "approve {tool} {desc}? [Enter=да | Esc=нет | текст=отказ+комм.]",
    # --- menu / command result lines ---
    "menu.compact.no_msgs": "· нечего сжимать (нет сообщений сессии)",
    "menu.no_store": "· нет хранилища сессий (запусти с --db)",
    "menu.no_sessions": "· нет сессий в базе для этого каталога",
    "menu.busy": "· подождите завершения текущего запуска",
    "menu.search.off": "· web_search выключен",
    "menu.search.already_off": "· web_search и так выключен",
    "menu.search.already_on": "· web_search уже включен",
    "menu.search.on": "· web_search включен",
    "menu.search.fail": "· не удалось включить web_search",
    "menu.mcp.off": "· mcp {name} выключен ({count} tools)",
    "menu.mcp.not_connected": "· mcp {name} не подключен",
    "menu.mcp.no_config": "· нет конфига для mcp {name}",
    "menu.mcp.fail_exc": "· не удалось подключить mcp {name}: {exc}",
    "menu.mcp.fail": "· не удалось подключить mcp {name}",
    "menu.mcp.on": "· mcp {name} включен ({count} tools)",
    "menu.config.fail": "· не удалось записать конфиг: {exc}",
    "menu.no_policy": "· политика инструментов недоступна",
    "menu.no_resume": "· нет сессии для resume",
    # --- session title generation (system prompt sent to the model) ---
    "title.prompt": (
        "Ты — помощник, дающий краткое название диалогу по его теме. "
        "Ответь ТОЛЬКО одним коротким названием в 2-6 слов, без кавычек, "
        "без пояснений и без точки."
    ),
    # --- slash commands (autocomplete popup; names stay untranslated) ---
    "slash": [
        {"name": "resume", "description": "продолжить сессию", "argumentHint": "<номер|id>"},
        {"name": "allow", "description": "разрешения на инструменты"},
        {"name": "compact", "description": "сжать контекст сессии"},
        {"name": "tools", "description": "инструменты и MCP-серверы"},
        {"name": "exit", "description": "завершить приложение"},
    ],
}