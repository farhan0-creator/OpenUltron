"""Rolling non-sensitive clipboard watcher & helpers (last 10 items)."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from ultron.server import memory_db
from ultron.server.ultron_safety import looks_secret

_SENSITIVE_EXTRA = re.compile(
    r"(AIza[0-9A-Za-z_-]{20,}|AQ\.[0-9A-Za-z_-]{20,}|\b[a-z]{16}\b|password\s*[:=]|GMAIL_APP_PASSWORD)",
    re.I,
)
_STARTED = False


def is_sensitive(text: str) -> bool:
    if not text or not text.strip():
        return True
    return bool(looks_secret(text) or _SENSITIVE_EXTRA.search(text))


def record_clipboard(text: str) -> bool:
    """Record clipboard text into rolling SQLite history if non-sensitive. Returns True if stored."""
    clean = (text or "").strip()
    if is_sensitive(clean):
        return False
    memory_db.add_clipboard(clean)
    return True


def latest_copied() -> str:
    hist = memory_db.get_clipboard_history(1)
    if hist:
        return hist[0]
    try:
        from ultron.server import assistant_tools

        cur = assistant_tools._clipboard().strip()
        if cur and not is_sensitive(cur):
            memory_db.add_clipboard(cur)
            return cur
    except Exception:
        pass
    return ""


def save_copied_to_file(filename: str) -> str:
    text = latest_copied()
    if not text:
        return "Clipboard is empty or contains sensitive text I won't save."
    safe_name = Path(filename.strip()).name
    if not safe_name:
        return "Please provide a valid filename."
    dest = Path.home() / "Documents" / safe_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    return f"Saved copied text to {dest}."


def start_watcher(stop_flag: Any = None) -> None:
    global _STARTED
    if _STARTED or os.name != "nt":
        return
    _STARTED = True

    def _loop() -> None:
        from ultron.server import assistant_tools

        last = ""
        while not (stop_flag and getattr(stop_flag, "done", False)):
            time.sleep(3)
            try:
                cur = assistant_tools._clipboard().strip()
                if cur and cur != last:
                    last = cur
                    record_clipboard(cur)
            except Exception:
                pass

    threading.Thread(target=_loop, daemon=True, name="ultron-clip-watch").start()
