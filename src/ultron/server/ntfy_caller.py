"""Free outbound live calling trigger via ntfy.sh + single-use HMAC call tokens.

Hardened for Windows multi-process safety, secret redaction, active-session reconnects,
and accurate delivery/cooldown reporting.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from ultron.server import dialogue_state, telegram_orders

logger = logging.getLogger("ultron.ntfy_caller")

_LOCK = threading.RLock()
_TOKENS_FILE = Path.home() / ".openjarvis" / "call_tokens.json"
_TOKENS: dict[str, dict[str, Any]] = {}
_COOLDOWNS: dict[str, float] = {}
_LAST_CALL_STATE: dict[str, Any] = {
    "state": "idle",  # idle | ringing | connecting | connected | ended | failed
    "reason": "",
    "summary": "",
    "error": "",
    "call_id": "",
    "expires_at": 0.0,
    "connected_at": 0.0,
    "ntfy_sent": False,
    "telegram_sent": False,
    "updated_at": 0.0,
}

DEFAULT_TTL_S = 120.0
DEFAULT_COOLDOWN_S = 900.0  # 15 minutes
ENDED_DISPLAY_S = 6.0
FAILED_DISPLAY_S = 12.0


def set_last_call_state(
    state: str,
    *,
    reason: str | None = None,
    summary: str | None = None,
    error: str | None = None,
    call_id: str | None = None,
    expires_at: float | None = None,
    connected_at: float | None = None,
    ntfy_sent: bool | None = None,
    telegram_sent: bool | None = None,
) -> dict[str, Any]:
    with _LOCK:
        _LAST_CALL_STATE["state"] = state
        _LAST_CALL_STATE["updated_at"] = time.time()
        if state == "idle":
            _LAST_CALL_STATE["expires_at"] = 0.0
            _LAST_CALL_STATE["connected_at"] = 0.0
        elif state in ("ended", "failed"):
            _LAST_CALL_STATE["connected_at"] = 0.0
            _LAST_CALL_STATE["expires_at"] = 0.0
        if reason is not None:
            _LAST_CALL_STATE["reason"] = reason[:120]
        if summary is not None:
            _LAST_CALL_STATE["summary"] = summary[:240]
        if error is not None:
            _LAST_CALL_STATE["error"] = error[:240]
        if call_id is not None:
            _LAST_CALL_STATE["call_id"] = call_id[:40]
        if expires_at is not None:
            _LAST_CALL_STATE["expires_at"] = float(expires_at)
        if connected_at is not None:
            _LAST_CALL_STATE["connected_at"] = float(connected_at)
        if ntfy_sent is not None:
            _LAST_CALL_STATE["ntfy_sent"] = bool(ntfy_sent)
        if telegram_sent is not None:
            _LAST_CALL_STATE["telegram_sent"] = bool(telegram_sent)
        return dict(_LAST_CALL_STATE)


def get_last_call_state() -> dict[str, Any]:
    """Return authoritative call state with automatic expiration/reset of stale states."""
    now = time.time()
    with _LOCK:
        st = _LAST_CALL_STATE["state"]
        updated = float(_LAST_CALL_STATE.get("updated_at") or 0.0)
        exp = float(_LAST_CALL_STATE.get("expires_at") or 0.0)
        if st == "ringing" and exp > 0 and now > exp:
            _LAST_CALL_STATE.update(
                state="idle",
                error="Call link expired (no answer)",
                expires_at=0.0,
                connected_at=0.0,
                updated_at=now,
            )
        elif st == "ended" and updated > 0 and (now - updated) > ENDED_DISPLAY_S:
            _LAST_CALL_STATE.update(
                state="idle",
                error="",
                expires_at=0.0,
                connected_at=0.0,
                updated_at=now,
            )
        elif st == "failed" and updated > 0 and (now - updated) > FAILED_DISPLAY_S:
            _LAST_CALL_STATE.update(
                state="idle",
                expires_at=0.0,
                connected_at=0.0,
                updated_at=now,
            )
        out = dict(_LAST_CALL_STATE)
        conn_at = float(out.get("connected_at") or 0.0)
        out["duration_s"] = int(max(0.0, now - conn_at)) if out["state"] == "connected" and conn_at > 0 else 0
        return out


def _load_tokens() -> dict[str, dict[str, Any]]:
    try:
        if _TOKENS_FILE.is_file():
            raw = json.loads(_TOKENS_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                _TOKENS.clear()
                _TOKENS.update(raw)
                return _TOKENS
    except Exception as exc:
        logger.warning("Failed reading call token store (%s); keeping in-memory store", type(exc).__name__)
    return _TOKENS


def _save_tokens(store: dict[str, dict[str, Any]]) -> bool:
    try:
        _TOKENS_FILE.parent.mkdir(parents=True, exist_ok=True)
        unique_tmp = _TOKENS_FILE.with_name(
            f"{_TOKENS_FILE.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        unique_tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
        unique_tmp.replace(_TOKENS_FILE)
        return True
    except Exception as exc:
        logger.warning("Failed persisting call token store (%s)", type(exc).__name__)
        return False


def _signing_secret() -> bytes:
    env = telegram_orders._load_env_map()
    sec = (env.get("CALL_SIGNING_SECRET") or "").strip()
    if not sec:
        sec = os.environ.setdefault("_ULTRON_EPHEMERAL_CALL_SECRET", secrets.token_hex(32))
        logger.warning("CALL_SIGNING_SECRET not set in .env; using ephemeral per-process secret")
    return sec.encode("utf-8")


def _sign_token(nonce: str, exp_int: int) -> str:
    return hmac.new(_signing_secret(), f"{nonce}:{exp_int}".encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def _verify_hmac(token: str, rec: dict[str, Any]) -> bool:
    parts = token.split(".", 1)
    if len(parts) != 2:
        return False
    nonce, sig = parts
    try:
        exp_int = int(rec.get("exp_int") or 0)
    except (TypeError, ValueError):
        return False
    if exp_int <= 0:
        return False
    expected = _sign_token(nonce, exp_int)
    return hmac.compare_digest(sig, expected)


def _in_quiet_hours() -> bool:
    hr = datetime.now().hour
    return hr >= 23 or hr < 7


def _is_expired(rec: dict[str, Any]) -> bool:
    try:
        return time.time() > float(rec.get("expires_at", 0))
    except (TypeError, ValueError):
        return True


def mint_call_token(
    reason: str,
    summary: str,
    *,
    ttl_s: float = DEFAULT_TTL_S,
    thread_id: str = "voice",
) -> dict[str, Any]:
    """Mint a single-use HMAC-signed CSPRNG call token bound to reason, summary, and briefing items."""
    nonce = secrets.token_urlsafe(18)
    now = time.time()
    exp = now + max(10.0, float(ttl_s))
    exp_int = int(exp)
    sig = _sign_token(nonce, exp_int)
    token = f"{nonce}.{sig}"
    call_id = f"call_{nonce[:8]}"
    try:
        thread = dialogue_state.get_thread(thread_id)
        brief_items = (thread.get("last_briefing_items") or [])[:5]
    except Exception:
        brief_items = []
    payload: dict[str, Any] = {
        "token": token,
        "call_id": call_id,
        "exp_int": exp_int,
        "reason": (reason or "Live Call").strip()[:160],
        "summary": (summary or "Sir, Ultron is requesting a live check-in.").strip()[:400],
        "last_briefing_items": brief_items,
        "expires_at": exp,
        "consumed": False,
        "ended": False,
        "session_id": "",
        "created_at": now,
    }
    with _LOCK:
        store = _load_tokens()
        for k in [k for k, v in list(store.items()) if now > float(v.get("expires_at", 0)) + 300]:
            store.pop(k, None)
        store[token] = payload
        _save_tokens(store)
    return dict(payload)


def inspect_call_token(token: str) -> tuple[int, dict[str, Any] | None]:
    """Validate token without consuming it. Returns (200|401|410, payload)."""
    tok = (token or "").strip()
    if not tok or "." not in tok:
        return 401, None
    with _LOCK:
        store = _load_tokens()
        rec = store.get(tok)
        if not isinstance(rec, dict) or not _verify_hmac(tok, rec):
            return 401, None
        if rec.get("ended") or rec.get("consumed") or _is_expired(rec):
            return 410, dict(rec)
        return 200, dict(rec)


def consume_call_token(token: str, *, session_id: str = "") -> tuple[int, dict[str, Any] | None]:
    """Atomically validate and consume a single-use call token on WS connect.

    Allows reconnect only if *session_id* matches the active, non-ended session.
    """
    tok = (token or "").strip()
    if not tok or "." not in tok:
        return 401, None
    with _LOCK:
        store = _load_tokens()
        rec = store.get(tok)
        if not isinstance(rec, dict) or not _verify_hmac(tok, rec):
            return 401, None
        if rec.get("ended"):
            return 410, dict(rec)
        # Reconnect grace for the exact active WebSocket session
        if rec.get("consumed"):
            active_sid = str(rec.get("session_id") or "")
            if session_id and active_sid and hmac.compare_digest(session_id, active_sid):
                # Allow reconnect within 10 minutes of creation while call isn't ended
                if time.time() - float(rec.get("created_at") or 0) <= 600.0:
                    return 200, dict(rec)
            return 410, dict(rec)
        if _is_expired(rec):
            return 410, dict(rec)
        rec["consumed"] = True
        rec["session_id"] = secrets.token_urlsafe(12)
        rec["connected_at"] = time.time()
        _save_tokens(store)
        return 200, dict(rec)


def mark_call_ended(token: str) -> None:
    """Permanently retire a call token so replay or stale reconnect is blocked."""
    tok = (token or "").strip()
    if not tok:
        return
    with _LOCK:
        store = _load_tokens()
        rec = store.get(tok)
        if isinstance(rec, dict):
            rec["consumed"] = True
            rec["ended"] = True
            rec["session_id"] = ""
            rec["ended_at"] = time.time()
            _save_tokens(store)


def reset_caller_state() -> None:
    """Clear tokens, cooldowns, and last state (for tests)."""
    with _LOCK:
        _TOKENS.clear()
        _COOLDOWNS.clear()
        _LAST_CALL_STATE.update(
            state="idle",
            reason="",
            summary="",
            error="",
            call_id="",
            ntfy_sent=False,
            telegram_sent=False,
            updated_at=0.0,
        )
        _save_tokens({})


def get_public_call_base_url() -> str:
    env = telegram_orders._load_env_map()
    base = (env.get("PUBLIC_CALL_BASE_URL") or "http://127.0.0.1:8765").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"https://{base}"
    return base


def _build_call_url(token: str) -> str:
    return f"{get_public_call_base_url()}/call?token={quote(token, safe='')}"


async def initiate_ultron_call(
    reason: str,
    summary: str,
    urgent: bool = True,
    dedupe_key: str | None = None,
    *,
    ntfy_post_fn: Callable[..., Any] | None = None,
    tg_send_fn: Callable[[str], bool] | None = None,
    cooldown_s: float = DEFAULT_COOLDOWN_S,
) -> dict[str, Any]:
    """Ring the user's phone via ntfy.sh with a single-use 1-tap call link + Telegram backup."""
    clean_reason = (reason or "Live Briefing").strip()[:160]
    clean_summary = (summary or "Sir, Ultron is calling for a live check-in.").strip()[:400]

    if not urgent and _in_quiet_hours():
        return {"ok": False, "skipped": "quiet_hours", "state": "idle", "error": "quiet_hours"}

    dkey = (dedupe_key or clean_reason).strip().lower()
    now = time.time()
    if cooldown_s > 0:
        with _LOCK:
            last = _COOLDOWNS.get(dkey, 0.0)
            if now - last < cooldown_s:
                rem = int(cooldown_s - (now - last))
                return {
                    "ok": False,
                    "skipped": "cooldown",
                    "state": "idle",
                    "retry_after_s": rem,
                    "error": f"Cooldown active ({rem}s remaining)",
                }

    tok_rec = mint_call_token(clean_reason, clean_summary)
    call_url = _build_call_url(tok_rec["token"])
    local_url = f"http://127.0.0.1:8765/call?token={quote(tok_rec['token'], safe='')}"

    env = telegram_orders._load_env_map()
    topic = (env.get("NTFY_TOPIC") or "").strip()
    ntfy_sent = False
    ntfy_error = ""
    if topic:
        ntfy_url = f"https://ntfy.sh/{topic.lstrip('/')}"
        headers = {
            "Title": "ULTRON CALLING",
            "Priority": "urgent" if urgent else "default",
            "Tags": "rotating_light,phone" if urgent else "phone",
            "Click": call_url,
            "Actions": f"view, Answer Ultron, {call_url}, clear=true",
        }
        body = f"{clean_reason}: {clean_summary}\n{call_url}"
        try:
            if ntfy_post_fn is not None:
                ntfy_post_fn(ntfy_url, content=body, headers=headers)
                ntfy_sent = True
            else:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    r = await client.post(ntfy_url, content=body.encode("utf-8"), headers=headers)
                    ntfy_sent = r.is_success
                    if not ntfy_sent:
                        ntfy_error = f"HTTP {r.status_code}"
        except Exception as exc:
            ntfy_error = type(exc).__name__
            logger.warning("ntfy.sh publish failed: %s", ntfy_error)
    else:
        ntfy_error = "NTFY_TOPIC not configured"

    tg_msg = f"ULTRON CALLING ({clean_reason}): {clean_summary}\n1-tap answer (120s TTL): {call_url}"
    tg_sent = False
    tg_error = ""
    if tg_send_fn is not None:
        try:
            tg_sent = bool(tg_send_fn(tg_msg))
            if not tg_sent:
                tg_error = "tg_send_fn returned False"
        except Exception as exc:
            tg_error = type(exc).__name__
    else:
        try:
            from ultron.server import assistant_tools

            tg_sent = bool(assistant_tools._telegram(tg_msg))
            if not tg_sent:
                tg_error = "Telegram delivery returned False"
        except Exception as exc:
            tg_error = type(exc).__name__
            logger.warning("Telegram call backup failed: %s", tg_error)

    ok = ntfy_sent or tg_sent
    if ok and cooldown_s > 0:
        with _LOCK:
            _COOLDOWNS[dkey] = time.time()

    err_parts = []
    if not ntfy_sent and ntfy_error:
        err_parts.append(f"ntfy: {ntfy_error}")
    if not tg_sent and tg_error:
        err_parts.append(f"telegram: {tg_error}")
    combined_err = "; ".join(err_parts)

    set_last_call_state(
        "ringing" if ok else "failed",
        reason=clean_reason,
        summary=clean_summary,
        error="" if ok else (combined_err or "No notification channel delivered"),
        call_id=tok_rec["call_id"],
        expires_at=tok_rec["expires_at"] if ok else 0.0,
        connected_at=0.0,
        ntfy_sent=ntfy_sent,
        telegram_sent=tg_sent,
    )

    return {
        "ok": ok,
        "state": "ringing" if ok else "failed",
        "call_id": tok_rec["call_id"],
        "token": tok_rec["token"],
        "call_url": call_url,
        "url": call_url,
        "local_url": local_url,
        "ntfy_sent": ntfy_sent,
        "telegram_sent": tg_sent,
        "ntfy_error": ntfy_error,
        "telegram_error": tg_error,
        "error": "" if ok else (combined_err or "delivery_failed"),
        "expires_at": tok_rec["expires_at"],
    }
