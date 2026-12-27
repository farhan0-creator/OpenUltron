"""Per-thread two-way conversational state machine for HUD and Telegram."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_STATE_FILE = Path(os.path.expanduser("~")) / ".openjarvis" / "dialogue_state.json"

_ORDINAL_MAP = {
    "first": 0,
    "1st": 0,
    "1": 0,
    "one": 0,
    "second": 1,
    "2nd": 1,
    "2": 1,
    "two": 1,
    "third": 2,
    "3rd": 2,
    "3": 2,
    "three": 2,
}


def _now() -> float:
    return time.time()


def _load_all() -> dict[str, Any]:
    try:
        if _STATE_FILE.is_file():
            data = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {"threads": {}, "cooldowns": {}}


def _save_all(data: dict[str, Any]) -> None:
    _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = _STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(_STATE_FILE)


def normalize_thread_id(conv: str = "", chat_id: str = "") -> str:
    """Return canonical thread key: telegram:<chat_id> or session_id."""
    if chat_id:
        return f"telegram:{chat_id.strip()}"
    c = (conv or "voice").strip()
    return c or "voice"


def _ensure_thread(data: dict[str, Any], thread_id: str) -> dict[str, Any]:
    threads = data.setdefault("threads", {})
    t = threads.setdefault(
        thread_id,
        {
            "last_briefing_items": [],
            "pending_decisions": [],
            "watch_triggers": [],
            "recent_turns": [],
            "updated_at": _now(),
        },
    )
    return t


def get_thread(thread_id: str) -> dict[str, Any]:
    with _LOCK:
        data = _load_all()
        return json.loads(json.dumps(_ensure_thread(data, thread_id)))


def record_turn(thread_id: str, role: str, text: str) -> None:
    clean = (text or "").strip()
    if not clean:
        return
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        turns = t.setdefault("recent_turns", [])
        turns.append({"role": role, "text": clean[:400], "ts": _now()})
        t["recent_turns"] = turns[-6:]
        t["updated_at"] = _now()
        _save_all(data)


def set_briefing_items(thread_id: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Store ranked briefing items for follow-up resolution."""
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        t["last_briefing_items"] = items[:10]
        t["updated_at"] = _now()
        _save_all(data)
        return items[:10]


def add_pending_decision(
    thread_id: str,
    action: str,
    owner: str = "Ultron",
    channel: str = "telegram",
    deadline: str = "today",
    status: str = "pending",
) -> dict[str, Any]:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        decisions = t.setdefault("pending_decisions", [])
        dec = {
            "id": f"dec_{int(_now() * 1000) % 1000000}",
            "action": action.strip(),
            "owner": owner,
            "channel": channel,
            "deadline": deadline,
            "status": status,
            "created_at": _now(),
            "updated_at": _now(),
            "snooze_until": 0.0,
        }
        decisions.append(dec)
        t["pending_decisions"] = decisions[-12:]
        t["updated_at"] = _now()
        _save_all(data)
        return dec


def add_watch_trigger(
    thread_id: str,
    kind: str,
    target: str,
    condition: str,
    note: str = "",
) -> dict[str, Any]:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        triggers = t.setdefault("watch_triggers", [])
        trg = {
            "id": f"trg_{int(_now() * 1000) % 1000000}",
            "kind": kind,
            "target": target,
            "condition": condition,
            "status": "active",
            "created_at": _now(),
            "last_checked": 0.0,
            "note": note,
        }
        triggers.append(trg)
        t["watch_triggers"] = triggers[-12:]
        t["updated_at"] = _now()
        _save_all(data)
        return trg


def advance_decision(
    thread_id: str,
    match_text: str,
    new_status: str,
    note: str = "",
) -> dict[str, Any] | None:
    """Update the first matching pending/approved decision."""
    needle = (match_text or "").strip().lower()
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        for d in reversed(t.get("pending_decisions", [])):
            if d.get("status") in ("completed", "cancelled"):
                continue
            if (
                not needle
                or needle == d.get("id", "").lower()
                or needle in d.get("action", "").lower()
            ):
                d["status"] = new_status
                d["updated_at"] = _now()
                if note:
                    d["note"] = note
                _save_all(data)
                return dict(d)
        return None


def update_trigger(
    thread_id: str,
    trigger_id: str,
    new_status: str,
    note: str = "",
) -> dict[str, Any] | None:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        for trg in t.get("watch_triggers", []):
            if trg.get("id") == trigger_id:
                trg["status"] = new_status
                trg["last_checked"] = _now()
                if note:
                    trg["note"] = note
                _save_all(data)
                return dict(trg)
        return None


def list_all_threads() -> dict[str, dict[str, Any]]:
    with _LOCK:
        data = _load_all()
        return json.loads(json.dumps(data.get("threads", {})))


def _parse_index(text: str) -> int | None:
    m = re.search(r"#?(\b(?:first|1st|second|2nd|third|3rd|one|two|three|1|2|3)\b)", text, re.I)
    if not m:
        return None
    return _ORDINAL_MAP.get(m.group(1).lower())


def _parse_deadline(text: str) -> str:
    m = re.search(
        r"\b(?:by|before|until|deadline)\s+([0-9]{1,2}(?::[0-9]{2})?\s*(?:am|pm)?|today|tonight|tomorrow|eod)\b",
        text,
        re.I,
    )
    if m:
        return m.group(1).strip()
    m2 = re.search(r"\bin\s+(\d+\s*(?:m|min|mins|minutes|h|hr|hrs|hours))\b", text, re.I)
    if m2:
        return f"in {m2.group(1).strip()}"
    return "today"


def _parse_snooze_seconds(text: str) -> float:
    m = re.search(r"(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b", text, re.I)
    if not m:
        return 3600.0
    val = int(m.group(1))
    unit = m.group(2).lower()
    return float(val * 3600 if unit.startswith("h") else val * 60)


def resolve_followup(thread_id: str, user_text: str) -> dict[str, Any] | None:
    """Deterministically resolve follow-up questions, approvals, snoozes, and status checks."""
    txt = (user_text or "").strip()
    if not txt:
        return None
    low = txt.lower()
    t = get_thread(thread_id)
    items = t.get("last_briefing_items") or []
    decisions = t.get("pending_decisions") or []
    triggers = t.get("watch_triggers") or []

    # 1. "What about the bad news?" / urgent / blockers
    if re.search(r"\b(bad news|urgent|blocker|blockers|problems?|risks?)\b", low):
        urgent = [it for it in items if it.get("kind") == "urgent"]
        if urgent:
            top = urgent[0]
            rest = f" (+{len(urgent) - 1} more)" if len(urgent) > 1 else ""
            reply = (
                f"{len(urgent)} urgent item(s){rest}: {top['title']} ({top.get('metric', 'active')}). "
                f"Primary move: {top.get('primary_move', 'Review and execute immediately')}. "
                f"Fallback by {top.get('deadline', 'EOD')}: {top.get('fallback', 'Escalate to Sir on Telegram')}."
            )
            return {"handled": True, "intent": "urgent_detail", "reply": reply}
        if items:
            return {"handled": True, "intent": "urgent_detail", "reply": "Zero urgent blockers in the latest briefing. All tracked items are clear."}

    # 2. "What's the good news?" / cleared items
    if re.search(r"\b(good news|cleared|wins?|green)\b", low):
        good = [it for it in items if it.get("kind") == "good"]
        if good:
            summary = "; ".join(f"{g['title']} ({g.get('metric', 'ok')})" for g in good[:3])
            return {"handled": True, "intent": "good_news", "reply": f"{len(good)} item(s) cleared: {summary}."}
        if items:
            return {"handled": True, "intent": "good_news", "reply": "No cleared items logged yet in this cycle."}

    # 3. Snooze pending decision / escalation
    if re.search(r"\bsnooze\b", low):
        secs = _parse_snooze_seconds(low)
        until = _now() + secs
        with _LOCK:
            data = _load_all()
            th = _ensure_thread(data, thread_id)
            updated = 0
            for d in th.get("pending_decisions", []):
                if d.get("status") in ("pending", "approved", "snoozed"):
                    d["status"] = "snoozed"
                    d["snooze_until"] = until
                    d["updated_at"] = _now()
                    updated += 1
            _save_all(data)
        mins = max(1, int(secs // 60))
        if updated:
            return {
                "handled": True,
                "intent": "snooze",
                "reply": f"Snoozed {updated} pending decision(s) for {mins} minute(s). Watchdog stays quiet until then.",
            }
        return {"handled": True, "intent": "snooze", "reply": "No active decisions to snooze."}

    # 4. Approve / "do the first one" / "lock that in"
    if re.search(
        r"\b(do the (?:first|second|third|1st|2nd|3rd) one|approve|lock (?:that|it) in|go ahead with #?\d|execute #?\d)\b",
        low,
    ):
        idx = _parse_index(low)
        deadline = _parse_deadline(txt)
        channel = "telegram" if thread_id.startswith("telegram:") else "hud"
        target_item = None
        if idx is not None and 0 <= idx < len(items):
            target_item = items[idx]
        elif idx is None and items:
            urgent = [it for it in items if it.get("kind") == "urgent"]
            target_item = urgent[0] if urgent else items[0]

        if target_item is not None:
            action = target_item.get("primary_move") or target_item.get("title") or "Execute briefing item"
            dec = add_pending_decision(
                thread_id,
                action=action,
                owner="Ultron",
                channel=channel,
                deadline=deadline,
                status="approved",
            )
            add_watch_trigger(
                thread_id,
                kind=target_item.get("watch_kind", "decision"),
                target=target_item.get("watch_target", target_item.get("title", action)),
                condition="resolved_or_deadline",
                note=f"Linked to {dec['id']} (deadline {deadline})",
            )
            return {
                "handled": True,
                "intent": "approve_plan",
                "decision": dec,
                "reply": (
                    f"Locked in [{dec['id']}]: {action}. "
                    f"Deadline: {deadline}. Fallback if unresolved: {target_item.get('fallback', 'escalate on Telegram')}."
                ),
            }

        # Approve existing pending decision
        dec = advance_decision(thread_id, "", "approved", note=f"Approved with deadline {deadline}")
        if dec:
            return {
                "handled": True,
                "intent": "approve_plan",
                "decision": dec,
                "reply": f"Approved [{dec['id']}]: {dec['action']} (deadline: {dec.get('deadline', deadline)}).",
            }

    # 5. Cancel / drop
    if re.search(r"\b(cancel|drop|abort)\b", low) and (decisions or re.search(r"#?\d|first|plan|decision", low)):
        dec = advance_decision(thread_id, "", "cancelled", note="Cancelled by user")
        if dec:
            return {"handled": True, "intent": "cancel", "reply": f"Cancelled [{dec['id']}]: {dec['action']}."}

    # 6. Live status check on decisions & triggers
    if re.search(r"\b(live status|decision status|watch status|pending decisions|active triggers)\b", low):
        active_dec = [d for d in decisions if d.get("status") in ("pending", "approved", "snoozed")]
        active_trg = [g for g in triggers if g.get("status") == "active"]
        if not active_dec and not active_trg:
            return {"handled": True, "intent": "status", "reply": "0 pending decisions, 0 active watch triggers. Slate is clear."}
        dec_txt = "; ".join(f"{d['action']} [{d['status']}, due {d['deadline']}]" for d in active_dec[:3])
        return {
            "handled": True,
            "intent": "status",
            "reply": f"{len(active_dec)} decision(s) ({dec_txt or 'none'}), {len(active_trg)} active watch trigger(s).",
        }

    return None


def context_snippet(thread_id: str) -> str:
    """Compact (<120 tokens) state summary for LLM system context."""
    t = get_thread(thread_id)
    parts: list[str] = []
    items = t.get("last_briefing_items") or []
    if items:
        brief = "; ".join(f"#{i+1}[{it.get('kind','info')}] {it.get('title','')}" for i, it in enumerate(items[:4]))
        parts.append(f"LastBriefing: {brief}")
    decs = [d for d in (t.get("pending_decisions") or []) if d.get("status") in ("pending", "approved", "snoozed")]
    if decs:
        dtxt = "; ".join(f"{d['action']}({d['status']}, due {d['deadline']})" for d in decs[:3])
        parts.append(f"Decisions: {dtxt}")
    trgs = [g for g in (t.get("watch_triggers") or []) if g.get("status") == "active"]
    if trgs:
        ttxt = "; ".join(f"{g['kind']}:{g['target']}" for g in trgs[:3])
        parts.append(f"Watches: {ttxt}")
    return "\n".join(parts)


def add_order(
    thread_id: str,
    raw_text: str,
    intent: str,
    target_tool: str,
    args: dict[str, Any] | None = None,
    *,
    destructive: bool = False,
    status: str = "queued",
) -> dict[str, Any]:
    """Create and persist a typed Telegram/voice order."""
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        orders = t.setdefault("orders", [])
        oid = f"ord_{int(_now() * 1000) % 1000000}"
        order = {
            "id": oid,
            "raw_text": raw_text.strip()[:300],
            "intent": intent,
            "target_tool": target_tool,
            "args": args or {},
            "destructive": bool(destructive),
            "status": status,
            "result": "",
            "created_at": _now(),
            "updated_at": _now(),
        }
        orders.append(order)
        t["orders"] = orders[-25:]
        t["updated_at"] = _now()
        _save_all(data)
        return dict(order)


def update_order(thread_id: str, order_id: str, status: str, result: str = "") -> dict[str, Any] | None:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        for ord_item in reversed(t.get("orders", [])):
            if ord_item.get("id") == order_id:
                ord_item["status"] = status
                ord_item["updated_at"] = _now()
                if result:
                    ord_item["result"] = result[:500]
                _save_all(data)
                return dict(ord_item)
        return None


def get_order(thread_id: str, order_id: str) -> dict[str, Any] | None:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        for ord_item in reversed(t.get("orders", [])):
            if ord_item.get("id", "").lower() == order_id.strip().lower():
                return dict(ord_item)
        return None


def list_orders(thread_id: str, limit: int = 8) -> list[dict[str, Any]]:
    with _LOCK:
        data = _load_all()
        t = _ensure_thread(data, thread_id)
        return [dict(o) for o in (t.get("orders") or [])[-limit:]]
