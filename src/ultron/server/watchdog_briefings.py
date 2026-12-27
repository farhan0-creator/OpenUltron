"""Proactive ranked briefings & event-driven watchdog loop for OpenUltron."""

from __future__ import annotations

import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Callable

from ultron.server import dialogue_state

_STARTED = False
_COOLDOWN_LOCK = threading.Lock()
_ALERT_COOLDOWNS: dict[str, float] = {}
DEFAULT_COOLDOWN_S = 900.0  # 15 min duplicate-alert guard

_URGENT_MAIL_RE = re.compile(
    r"\b(invoice|overdue|payment|failed|alert|security|urgent|action required|due|otp|code)\b",
    re.I,
)


def _telegram_thread_ids() -> list[str]:
    try:
        from ultron.server.cloud_router import _load_keys

        keys = _load_keys()
        raw = os.environ.get("TELEGRAM_CHAT_ID") or keys.get("TELEGRAM_CHAT_ID", "")
        ids = [f"telegram:{c.strip()}" for c in raw.split(",") if c.strip()]
        return ids or ["telegram:default"]
    except Exception:
        return ["telegram:default"]


def _can_alert(alert_key: str, cooldown_s: float = DEFAULT_COOLDOWN_S) -> bool:
    now = time.time()
    with _COOLDOWN_LOCK:
        last = _ALERT_COOLDOWNS.get(alert_key, 0.0)
        if now - last < cooldown_s:
            return False
        _ALERT_COOLDOWNS[alert_key] = now
        return True


def reset_cooldowns() -> None:
    """Clear cooldowns (primarily for tests)."""
    with _COOLDOWN_LOCK:
        _ALERT_COOLDOWNS.clear()


def collect_signals(
    *,
    email_fn: Callable[[int, str], dict[str, Any]] | None = None,
    reminders_fn: Callable[[], list[dict[str, Any]]] | None = None,
    system_fn: Callable[[], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Gather Gmail, reminder, and system signals and rank them into urgent vs. good items."""
    items: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"mail_count": 0, "reminder_count": 0, "ram_pct": 0.0}

    # 1. Gmail signals
    try:
        if email_fn is None:
            from ultron.server import ultron_brain

            email_fn = ultron_brain.check_email
        mail = email_fn(6, "") or {}
        msgs = mail.get("messages") or []
        total = int(mail.get("matched_total", len(msgs)) or 0)
        meta["mail_count"] = total
        urgent_mails = [
            m for m in msgs
            if _URGENT_MAIL_RE.search(f"{m.get('subject', '')} {m.get('preview', '')}")
        ]
        if urgent_mails:
            top = urgent_mails[0]
            subj = str(top.get("subject", "Urgent email"))[:60]
            items.append(
                {
                    "id": "mail_urgent",
                    "rank": 1,
                    "kind": "urgent",
                    "title": f"{len(urgent_mails)} urgent email(s) (of {total} unread)",
                    "metric": subj,
                    "detail": f"Latest from {top.get('from', 'unknown')}: {subj}",
                    "primary_move": f"Review and reply to '{subj}'",
                    "fallback": "Flag for Sir on Telegram if unactioned",
                    "deadline": "today 6:00 PM",
                    "watch_kind": "email",
                    "watch_target": subj,
                }
            )
        elif total > 0:
            items.append(
                {
                    "id": "mail_unread",
                    "rank": 2,
                    "kind": "info",
                    "title": f"{total} unread email(s), 0 urgent",
                    "metric": str(msgs[0].get("subject", ""))[:45],
                    "detail": f"Top subject: {msgs[0].get('subject', '')[:55]}",
                    "primary_move": "Skim unread digest when free",
                    "fallback": "Roll into evening recap",
                    "deadline": "10:30 PM",
                    "watch_kind": "email",
                    "watch_target": "unread",
                }
            )
        else:
            items.append(
                {
                    "id": "mail_clear",
                    "rank": 8,
                    "kind": "good",
                    "title": "Inbox clear (0 unread)",
                    "metric": "0 unread",
                    "detail": "No pending unread messages.",
                }
            )
    except Exception:
        items.append(
            {
                "id": "mail_err",
                "rank": 3,
                "kind": "urgent",
                "title": "Gmail check failed",
                "metric": "IMAP unavailable",
                "detail": "Could not reach Gmail IMAP.",
                "primary_move": "Verify GMAIL_APP_PASSWORD in cloud-keys.env",
                "fallback": "Check Gmail manually on phone",
                "deadline": "in 1h",
            }
        )

    # 2. Reminders
    rems: list[dict[str, Any]] = []
    try:
        if reminders_fn is not None:
            rems = reminders_fn()
        else:
            from ultron.server import assistant_tools, memory_db

            res = assistant_tools.run("list_reminders", {}, "")
            for r in (res.get("reminders") if isinstance(res, dict) else []) or []:
                rems.append({"text": r.get("text"), "due": r.get("when")})
            for r in memory_db.list_reminders("pending", 5):
                rems.append({"text": r.get("text"), "due": r.get("due")})
    except Exception:
        pass
    meta["reminder_count"] = len(rems)
    if rems:
        first = rems[0]
        items.append(
            {
                "id": "reminders_due",
                "rank": 2,
                "kind": "urgent",
                "title": f"{len(rems)} reminder(s) due",
                "metric": f"{first.get('text', '')} ({first.get('due', 'soon')})",
                "detail": "; ".join(f"{r.get('text')} ({r.get('due')})" for r in rems[:3]),
                "primary_move": f"Complete '{first.get('text', 'reminder')}'",
                "fallback": "Snooze or reschedule before EOD",
                "deadline": str(first.get("due") or "today"),
                "watch_kind": "reminder",
                "watch_target": str(first.get("text") or "reminder"),
            }
        )
    else:
        items.append(
            {
                "id": "reminders_clear",
                "rank": 9,
                "kind": "good",
                "title": "Reminders clear (0 due)",
                "metric": "0 due",
                "detail": "No pending reminders.",
            }
        )

    # 3. System health
    try:
        if system_fn is None:
            from ultron.server import pc_control

            hlth = pc_control.run("system_monitor", {}, "")
        else:
            hlth = system_fn()
        if isinstance(hlth, dict):
            used = float(hlth.get("ram_used_gb") or 0)
            tot = float(hlth.get("ram_total_gb") or 24)
            cpu = float(hlth.get("cpu_pct") or 0)
            ram_pct = round((used / tot) * 100, 1) if tot else 0.0
            meta["ram_pct"] = ram_pct
            if used >= 9.5 or ram_pct >= 80.0:
                items.append(
                    {
                        "id": "sys_ram_high",
                        "rank": 1,
                        "kind": "urgent",
                        "title": f"RAM pressure at {used:.1f}/{tot:.1f} GB ({ram_pct}%)",
                        "metric": f"{used:.1f} GB",
                        "detail": f"CPU {cpu}%, RAM {used:.1f}/{tot:.1f} GB.",
                        "primary_move": "Trim background RAM hogs now",
                        "fallback": "Escalate to Sir if RAM stays above 9.5 GB",
                        "deadline": "in 10m",
                        "watch_kind": "system",
                        "watch_target": "ram_pressure",
                    }
                )
            else:
                items.append(
                    {
                        "id": "sys_healthy",
                        "rank": 10,
                        "kind": "good",
                        "title": f"System nominal ({used:.1f}/{tot:.1f} GB RAM, {cpu}% CPU)",
                        "metric": f"{used:.1f} GB",
                        "detail": "Well under 10 GB ceiling.",
                    }
                )
    except Exception:
        pass

    items.sort(key=lambda x: (0 if x.get("kind") == "urgent" else (1 if x.get("kind") == "info" else 2), x.get("rank", 9)))
    return items, meta


def compose_ranked_briefing(
    kind: str = "afternoon",
    thread_id: str | None = None,
    *,
    email_fn: Callable[[int, str], dict[str, Any]] | None = None,
    reminders_fn: Callable[[], list[dict[str, Any]]] | None = None,
    system_fn: Callable[[], dict[str, Any]] | None = None,
) -> str:
    """Build a headline-first ranked briefing and persist items in dialogue_state."""
    items, _meta = collect_signals(email_fn=email_fn, reminders_fn=reminders_fn, system_fn=system_fn)
    urgent = [i for i in items if i.get("kind") == "urgent"]
    good = [i for i in items if i.get("kind") == "good"]
    info = [i for i in items if i.get("kind") == "info"]

    target_threads = [thread_id] if thread_id else [*_telegram_thread_ids(), "voice"]
    for tid in target_threads:
        dialogue_state.set_briefing_items(tid, items)

    label = "Evening Recap" if kind == "evening" else "Afternoon Briefing"
    headline = (
        f"Ultron {label} ({datetime.now():%I:%M %p}): "
        f"{len(urgent)} urgent, {len(info)} info, {len(good)} cleared."
    )
    lines = [headline]
    if urgent:
        top = urgent[0]
        lines.append(
            f"Top gap: {top['title']} ({top.get('metric', '')}). "
            f"Move: {top.get('primary_move')}. Fallback by {top.get('deadline', 'EOD')}: {top.get('fallback')}."
        )
    if good:
        cleared = ", ".join(g["title"] for g in good[:2])
        lines.append(f"Cleared: {cleared}.")
    return "\n".join(lines)


def handle_condition_change(
    thread_id: str,
    trigger_kind: str,
    target: str,
    new_state: str,
    summary: str,
    *,
    send_fn: Callable[[str], bool] | None = None,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
) -> dict[str, Any]:
    """Event-driven push: advance matching decision/trigger and send concise Telegram alert."""
    t = dialogue_state.get_thread(thread_id)
    now = time.time()

    # Respect snooze on matching decisions
    for d in t.get("pending_decisions") or []:
        if d.get("status") == "snoozed" and float(d.get("snooze_until") or 0) > now:
            if not target or target.lower() in d.get("action", "").lower():
                return {"sent": False, "reason": "snoozed"}

    alert_key = f"{thread_id}:{trigger_kind}:{target}:{new_state}"
    if not _can_alert(alert_key, cooldown_s=cooldown_s):
        return {"sent": False, "reason": "cooldown"}

    dec_status = "completed" if new_state in ("cleared", "paid", "resolved", "arrived") else "pending"
    updated_dec = dialogue_state.advance_decision(thread_id, target, dec_status, note=summary)

    updated_trg = None
    for trg in t.get("watch_triggers") or []:
        if trg.get("status") == "active" and (
            trg.get("kind") == trigger_kind or target.lower() in trg.get("target", "").lower()
        ):
            trg_status = "cleared" if dec_status == "completed" else "triggered"
            updated_trg = dialogue_state.update_trigger(thread_id, trg["id"], trg_status, note=summary)
            break

    msg = f"Ultron Watchdog [{new_state.upper()}]: {summary}"
    if updated_dec:
        msg += f" Decision [{updated_dec['id']}] -> {updated_dec['status']}."

    sent = False
    if send_fn is not None:
        sent = bool(send_fn(msg))
    else:
        try:
            from ultron.server import assistant_tools

            sent = bool(assistant_tools._telegram(msg))
        except Exception:
            sent = False

    return {
        "sent": sent,
        "message": msg,
        "decision": updated_dec,
        "trigger": updated_trg,
    }


def poll_once(
    *,
    email_fn: Callable[[int, str], dict[str, Any]] | None = None,
    system_fn: Callable[[], dict[str, Any]] | None = None,
    send_fn: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Run one lightweight watchdog pass across all threads with active triggers."""
    events: list[dict[str, Any]] = []
    threads = dialogue_state.list_all_threads()
    if not threads:
        return events

    items, meta = collect_signals(email_fn=email_fn, system_fn=system_fn)
    urgent_by_id = {it["id"]: it for it in items if it.get("kind") == "urgent"}

    for tid, tdata in threads.items():
        if not tid.startswith("telegram:"):
            continue
        for trg in tdata.get("watch_triggers") or []:
            if trg.get("status") != "active":
                continue
            kind = trg.get("kind", "")
            target = trg.get("target", "")
            if kind == "system" and target == "ram_pressure" and "sys_ram_high" not in urgent_by_id:
                res = handle_condition_change(
                    tid,
                    "system",
                    "ram_pressure",
                    "cleared",
                    f"RAM pressure cleared ({meta.get('ram_pct', 0)}% used).",
                    send_fn=send_fn,
                )
                if res.get("sent"):
                    events.append(res)
            elif kind == "email" and "mail_urgent" not in urgent_by_id and meta.get("mail_count", 0) == 0:
                res = handle_condition_change(
                    tid,
                    "email",
                    target,
                    "cleared",
                    f"Watched email '{target}' cleared; inbox at 0 unread.",
                    send_fn=send_fn,
                )
                if res.get("sent"):
                    events.append(res)
    return events


def start_watchdog(stop_flag: object = None) -> None:
    """Start the background ranked-briefing & watchdog poller."""
    global _STARTED
    if _STARTED:
        return
    _STARTED = True
    aft = os.environ.get("ULTRON_BRIEF_AFTERNOON", "15:05").strip()
    eve = os.environ.get("ULTRON_BRIEF_EVENING", "22:30").strip()
    poll_s = max(30, int(os.environ.get("ULTRON_WATCHDOG_POLL_S", "120") or 120))

    def _loop() -> None:
        sent_today: set[str] = set()
        last_day = ""
        last_poll = 0.0
        while not (stop_flag and getattr(stop_flag, "done", False)):
            now = datetime.now()
            day = now.strftime("%Y-%m-%d")
            if day != last_day:
                sent_today.clear()
                last_day = day
            hm = now.strftime("%H:%M")
            if hm == aft and "afternoon" not in sent_today:
                sent_today.add("afternoon")
                text = compose_ranked_briefing("afternoon")
                try:
                    from ultron.server import assistant_tools

                    assistant_tools._telegram(text)
                except Exception:
                    pass
            elif hm == eve and "evening" not in sent_today:
                sent_today.add("evening")
                text = compose_ranked_briefing("evening")
                try:
                    from ultron.server import assistant_tools

                    assistant_tools._telegram(text)
                except Exception:
                    pass

            if time.time() - last_poll >= poll_s:
                last_poll = time.time()
                try:
                    poll_once()
                except Exception:
                    pass
            time.sleep(25)

    threading.Thread(target=_loop, daemon=True, name="ultron-watchdog").start()
