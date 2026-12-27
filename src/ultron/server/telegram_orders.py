"""Stateful, safety-gated Telegram & voice order execution engine."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from ultron.server import dialogue_state, ultron_persona

logger = logging.getLogger("ultron.telegram_orders")

_STANDBY_MODE = False

_DESTRUCTIVE_RE = re.compile(
    r"\b(delete|remove|rm|wipe|erase|kill|terminate|taskkill|registry|hklm|hkcr|"
    r"send email|send_email|pay|payment|deploy|shutdown|restart|reboot|format)\b",
    re.I,
)


def _load_env_map() -> dict[str, str]:
    merged: dict[str, str] = {}
    candidates = [
        Path.home() / ".openjarvis" / "cloud-keys.env",
        Path(__file__).resolve().parents[3] / ".env",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            merged[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def allowed_telegram_ids() -> set[str]:
    env = _load_env_map()
    raw = env.get("TELEGRAM_ALLOWED_IDS") or env.get("TELEGRAM_CHAT_ID") or ""
    return {x.strip() for x in raw.split(",") if x.strip()}


def is_allowed_telegram(chat_id: str | int | None, user_id: str | int | None = None) -> bool:
    allowed = allowed_telegram_ids()
    if not allowed:
        return False
    c_ok = str(chat_id or "").strip() in allowed
    u_ok = (user_id is None) or (str(user_id).strip() in allowed)
    return c_ok and u_ok


def is_standby() -> bool:
    return _STANDBY_MODE


def set_standby(val: bool) -> None:
    global _STANDBY_MODE
    _STANDBY_MODE = bool(val)


def parse_order_intent(text: str) -> dict[str, Any]:
    """Parse text/VN transcript into a typed order targeting pc_internal/pc_external/brain."""
    raw = (text or "").strip()
    low = re.sub(r"^/order\s+", "", raw, flags=re.I).strip().lower()

    if _DESTRUCTIVE_RE.search(low):
        if "kill" in low or "terminate" in low:
            m = re.search(r"(?:kill|terminate)\s+([a-z0-9_.-]+)", low)
            proc = m.group(1) if m else "target"
            return {
                "intent": "kill_process",
                "target_tool": "pc_internal",
                "args": {"action": "kill_process", "name": proc},
                "destructive": True,
            }
        if any(w in low for w in ("delete", "remove", "wipe", "erase")):
            return {
                "intent": "delete_file",
                "target_tool": "pc_internal",
                "args": {"action": "delete", "query": raw},
                "destructive": True,
            }
        return {
            "intent": "gated_action",
            "target_tool": "pc_internal",
            "args": {"command": raw},
            "destructive": True,
        }

    if any(k in low for k in ("ram", "cpu", "status", "health", "memory", "disk", "telemetry")):
        return {
            "intent": "system_telemetry",
            "target_tool": "pc_internal",
            "args": {"action": "system_telemetry"},
            "destructive": False,
        }
    if any(k in low for k in ("spotify", "pause", "resume", "next track", "play ", "volume", "mute")):
        return {
            "intent": "media_control",
            "target_tool": "pc_external",
            "args": {"action": "media", "query": raw},
            "destructive": False,
        }
    if any(k in low for k in ("open ", "launch ", "focus ", "maximize", "minimize")):
        return {
            "intent": "window_app",
            "target_tool": "pc_external",
            "args": {"action": "app", "query": raw},
            "destructive": False,
        }
    return {
        "intent": "brain_query",
        "target_tool": "ultron_brain",
        "args": {"query": raw},
        "destructive": False,
    }


def _execute_order(thread_id: str, order: dict[str, Any]) -> str:
    dialogue_state.update_order(thread_id, order["id"], "running")
    tool = order.get("target_tool", "")
    intent = order.get("intent", "")
    args = order.get("args") or {}
    try:
        if intent == "system_telemetry":
            from ultron.server import pc_internal

            res = pc_internal.system_telemetry()
            out = (
                f"Order {order['id']} done: CPU {res.get('cpu_pct', 0)}%, "
                f"RAM {res.get('ram_used_gb', 0)}/{res.get('ram_total_gb', 0)} GB ({res.get('ram_used_pct', 0)}%)."
            )
            dialogue_state.update_order(thread_id, order["id"], "done", out)
            return out

        if intent == "kill_process":
            from ultron.server import pc_internal

            res = pc_internal.kill_process(str(args.get("name", "")))
            out = f"Order {order['id']} done: {res}"
            dialogue_state.update_order(thread_id, order["id"], "done", out)
            return out

        if tool == "pc_external":
            from ultron.server import pc_control

            out = str(pc_control.run("open_app" if intent == "window_app" else "spotify_control", args, order["raw_text"]))
            dialogue_state.update_order(thread_id, order["id"], "done", out)
            return f"Order {order['id']} done: {out}"

        from ultron.server import ultron_brain

        rep, _pending = ultron_brain.reply(thread_id, [{"role": "user", "content": order["raw_text"]}])
        dialogue_state.update_order(thread_id, order["id"], "done", rep)
        return rep
    except Exception as exc:
        err = f"Order {order['id']} failed: {exc}. Primary move: retry or inspect logs. Fallback in 5m: run manually on PC."
        dialogue_state.update_order(thread_id, order["id"], "failed", err)
        return err


def handle_message(
    chat_id: str | int,
    user_id: str | int | None,
    text: str,
    *,
    execute_fn: Any = None,
) -> dict[str, Any]:
    """Allowlisted entry point for Telegram text, commands, and transcribed VNs."""
    if not is_allowed_telegram(chat_id, user_id):
        logger.warning("Blocked unauthorized Telegram update from chat=%s user=%s", chat_id, user_id)
        return {"allowed": False, "reply": ""}

    thread_id = dialogue_state.normalize_thread_id(chat_id=str(chat_id))
    raw = (text or "").strip()
    low = raw.lower()

    # /kill -> immediate abort + STANDBY
    if low == "/kill":
        set_standby(True)
        try:
            from ultron.server import realtime_audio

            realtime_audio.get_pipeline().fence.bump(barge_in=True)
        except Exception:
            pass
        return {"allowed": True, "status": "standby", "reply": "STANDBY: all active audio/tool turns aborted."}

    if low in ("/status", "status"):
        orders = dialogue_state.list_orders(thread_id, limit=5)
        pending = [o for o in orders if o["status"] in ("queued", "running", "needs_confirm")]
        state_line = f"STANDBY={_STANDBY_MODE} | {len(pending)} active/pending order(s)."
        if orders:
            latest = orders[-1]
            state_line += f" Latest [{latest['id']}]: {latest['intent']} ({latest['status']})."
        return {"allowed": True, "status": "ok", "reply": state_line}

    if low == "/callstatus":
        from ultron.server import ultron_call_server

        st = ultron_call_server.server_status()
        return {
            "allowed": True,
            "status": "ok",
            "call_status": st,
            "reply": (
                f"Call state={st['state']} | active={st['active_calls']} | "
                f"server_8765={'up' if st['server_running'] else 'down'} | url={st['public_url']}"
            ),
        }

    if low.startswith("/call"):
        import asyncio
        from ultron.server import ntfy_caller

        reason = raw[5:].strip() or "Telegram Requested Call"
        try:
            try:
                asyncio.get_running_loop()
                import concurrent.futures

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    res = pool.submit(
                        lambda: asyncio.run(
                            ntfy_caller.initiate_ultron_call(
                                reason=reason,
                                summary="Sir, initiated via Telegram /call.",
                                urgent=True,
                                cooldown_s=0,
                            )
                        )
                    ).result(timeout=20)
            except RuntimeError:
                res = asyncio.run(
                    ntfy_caller.initiate_ultron_call(
                        reason=reason,
                        summary="Sir, initiated via Telegram /call.",
                        urgent=True,
                        cooldown_s=0,
                    )
                )
        except Exception as exc:
            return {"allowed": True, "status": "error", "reply": f"Call failed ({type(exc).__name__}): {exc}"}
        if res.get("ok"):
            return {
                "allowed": True,
                "status": "ringing",
                "call": {k: v for k, v in res.items() if k != "token"},
                "reply": f"Ringing you now ({reason}). 1-tap link valid for 120s.",
            }
        return {
            "allowed": True,
            "status": "failed",
            "reply": f"Call failed: {res.get('error') or 'no channel delivered'}.",
        }

    if low in ("/hangup", "/endcall"):
        from ultron.server import ultron_call_server

        ultron_call_server.end_calls("", all_calls=True)
        return {"allowed": True, "status": "ended", "reply": "All active Ultron calls ended."}

    if low.startswith("/cancel"):
        parts = raw.split(maxsplit=1)
        if len(parts) > 1:
            ord_item = dialogue_state.update_order(thread_id, parts[1].strip(), "cancelled", "Cancelled by user")
            if ord_item:
                return {"allowed": True, "order": ord_item, "reply": f"Cancelled {ord_item['id']}."}
        orders = dialogue_state.list_orders(thread_id, limit=5)
        for o in reversed(orders):
            if o["status"] in ("queued", "needs_confirm", "running"):
                dialogue_state.update_order(thread_id, o["id"], "cancelled", "Cancelled by user")
                return {"allowed": True, "order": o, "reply": f"Cancelled {o['id']}."}
        return {"allowed": True, "reply": "No active orders to cancel."}

    if low.startswith("/snooze"):
        follow = dialogue_state.resolve_followup(thread_id, raw.lstrip("/"))
        return {"allowed": True, "reply": follow["reply"] if follow else "Snoozed active alerts for 60 minutes."}

    # Explicit confirmation gate: YES <order_id> or NO <order_id>
    m_yes = re.match(r"^(?:yes|confirm)\s+(ord_\d+)\b", low)
    if m_yes:
        oid = m_yes.group(1)
        ord_item = dialogue_state.get_order(thread_id, oid)
        if not ord_item:
            return {"allowed": True, "reply": f"Order {oid} not found."}
        if ord_item["status"] != "needs_confirm":
            return {"allowed": True, "order": ord_item, "reply": f"Order {oid} is already {ord_item['status']}."}
        out = execute_fn(thread_id, ord_item) if execute_fn else _execute_order(thread_id, ord_item)
        return {"allowed": True, "order": dialogue_state.get_order(thread_id, oid), "reply": ultron_persona.format_executive_reply(out, "telegram")}

    m_no = re.match(r"^(?:no|deny|reject)\s+(ord_\d+)\b", low)
    if m_no:
        oid = m_no.group(1)
        ord_item = dialogue_state.update_order(thread_id, oid, "cancelled", "Denied by user")
        return {"allowed": True, "order": ord_item, "reply": f"Order {oid} cancelled." if ord_item else f"Order {oid} not found."}

    # Check dialogue_state follow-ups ("what about the bad news?", "do the first one")
    follow = dialogue_state.resolve_followup(thread_id, raw)
    if follow and follow.get("handled"):
        return {"allowed": True, "reply": ultron_persona.format_executive_reply(follow["reply"], "telegram")}

    if _STANDBY_MODE:
        set_standby(False)

    parsed = parse_order_intent(raw)
    if parsed["destructive"]:
        ord_item = dialogue_state.add_order(
            thread_id,
            raw,
            parsed["intent"],
            parsed["target_tool"],
            parsed["args"],
            destructive=True,
            status="needs_confirm",
        )
        msg = (
            f"Confirmation required [{ord_item['id']}]: {parsed['intent']} ({raw[:80]}). "
            f"Reply 'YES {ord_item['id']}' to execute or 'NO {ord_item['id']}' to abort."
        )
        return {"allowed": True, "order": ord_item, "reply": msg}

    ord_item = dialogue_state.add_order(
        thread_id,
        raw,
        parsed["intent"],
        parsed["target_tool"],
        parsed["args"],
        destructive=False,
        status="queued",
    )
    out = execute_fn(thread_id, ord_item) if execute_fn else _execute_order(thread_id, ord_item)
    return {
        "allowed": True,
        "order": dialogue_state.get_order(thread_id, ord_item["id"]),
        "reply": ultron_persona.format_executive_reply(out, "telegram"),
    }
