"""Automated Afternoon (15:05) & Evening (22:30) Telegram briefings + on-demand brief."""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime

_STARTED = False


def format_briefing(kind: str = "afternoon", thread_id: str | None = None) -> str:
    """Build a compact ranked briefing via watchdog_briefings."""
    from ultron.server import watchdog_briefings

    return watchdog_briefings.compose_ranked_briefing(kind=kind, thread_id=thread_id)


def send_briefing(kind: str = "afternoon") -> str:
    from ultron.server import assistant_tools

    text = format_briefing(kind)
    assistant_tools._telegram(text)
    return text


def start_scheduler(stop_flag: object = None) -> None:
    global _STARTED
    if _STARTED:
        return
    _STARTED = True
    from ultron.server import watchdog_briefings

    watchdog_briefings.start_watchdog(stop_flag)
