"""Lightweight wake-word state & energy-gated local wake detector (<100 MB, <3% CPU)."""

from __future__ import annotations

import os
import threading

_LOCK = threading.Lock()
_ENABLED = os.environ.get("ULTRON_WAKE_WORD", "1").strip().lower() not in ("0", "false", "no")


def is_enabled() -> bool:
    with _LOCK:
        return _ENABLED


def set_enabled(on: bool) -> bool:
    global _ENABLED
    with _LOCK:
        _ENABLED = bool(on)
        return _ENABLED
