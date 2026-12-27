"""Lightweight FastAPI + WebSocket call server backed by the fused 3-provider router.

Includes:
- Safe logging under pythonw.exe (log_config=None, access_log=False, file log).
- Real PC tool execution during calls via ultron_brain.reply() (e.g. Recycle Bin, apps, screen, RAM).
- Real-time transcript sync into ~/.openjarvis/ultron_history.jsonl so the HUD updates live.
- Server-side Ultron TTS synthesis endpoint (POST /call/tts -> audio/wav or audio/mpeg) for iPhone/mobile.
- Hardened STT audio upload endpoint (POST /call/audio) accepting webm/mp4/ogg/wav + session_id auth.
- Authoritative call state transitions (idle -> ringing -> connected -> ended -> idle).
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import shutil
import tempfile
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from ultron.server import ntfy_caller, realtime_audio, telegram_orders, ultron_persona

logger = logging.getLogger("ultron.call_server")

CALL_UI_PATH = Path(__file__).with_name("call_ui.html")
HISTORY_PATH = Path.home() / ".openjarvis" / "ultron_history.jsonl"
app = FastAPI(title="Ultron Live Call Server")

_ACTIVE_CALLS: dict[str, dict[str, Any]] = {}
_SERVER_META: dict[str, Any] = {
    "running": False,
    "host": "127.0.0.1",
    "port": 8765,
    "started_at": 0.0,
    "last_error": "",
}

_CALL_CSP = (
    "default-src 'self'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "connect-src 'self' ws: wss:; "
    "media-src 'self' blob: data:; "
    "img-src 'self' data:"
)

_CALL_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Type": "text/html; charset=utf-8",
    "X-Content-Type-Options": "nosniff",
    "Permissions-Policy": "microphone=(self), autoplay=(self), camera=()",
    "Content-Security-Policy": _CALL_CSP,
}


def _ram_telemetry() -> dict[str, Any]:
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    rss_mb = round(proc.memory_info().rss / (1024 ** 2), 1)
    sys_gb = round(vm.used / (1024 ** 3), 2)
    return {
        "rss_mb": rss_mb,
        "system_ram_used_gb": sys_gb,
        "system_ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "under_10gb": sys_gb < 10.0,
    }


def _sync_call_history(role: str, text: str, call_id: str = "") -> None:
    """Append call transcript turns straight into ultron_history.jsonl for live HUD sync."""
    clean = (text or "").strip()[:4000]
    if not clean or role not in ("user", "ultron"):
        return
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        ts = time.time()
        entry = {
            "id": f"call-{call_id or 'live'}-{int(ts * 1000)}-{uuid.uuid4().hex[:4]}",
            "ts": ts,
            "role": role,
            "text": clean,
            "from": "call",
        }
        with HISTORY_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as exc:
        logger.warning("Failed syncing call transcript (%s)", type(exc).__name__)


def active_call_count() -> int:
    return sum(1 for v in _ACTIVE_CALLS.values() if not v.get("closed"))


def server_status() -> dict[str, Any]:
    last = ntfy_caller.get_last_call_state()
    cnt = active_call_count()
    state = "connected" if cnt > 0 else last.get("state", "idle")
    return {
        "ok": True,
        "server_running": bool(_SERVER_META["running"]),
        "host": _SERVER_META["host"],
        "port": _SERVER_META["port"],
        "last_error": _SERVER_META["last_error"],
        "public_url": ntfy_caller.get_public_call_base_url(),
        "tailscale": bool(shutil.which("tailscale")),
        "cloudflared": bool(shutil.which("cloudflared")),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "active_calls": cnt,
        "state": state,
        "last_call": last,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    last = ntfy_caller.get_last_call_state()
    cnt = active_call_count()
    return {
        "ok": True,
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "cloudflared": bool(shutil.which("cloudflared")),
        "tailscale": bool(shutil.which("tailscale")),
        "standby": telegram_orders.is_standby(),
        "active_calls": cnt,
        "state": "connected" if cnt > 0 else last.get("state", "idle"),
        "duration_s": last.get("duration_s", 0),
        "telemetry": realtime_audio.get_pipeline().snapshot(),
        **_ram_telemetry(),
    }


@app.get("/call/status")
def call_status() -> dict[str, Any]:
    return server_status()


def _error_card_html(title: str, detail: str, status_code: int, code_label: str = "") -> HTMLResponse:
    safe_title = html.escape(title)
    safe_detail = html.escape(detail)
    safe_code = html.escape(code_label or f"HTTP_{status_code}")
    body = (
        "<!doctype html><html lang='en' style='background:#07080c;color:#eef1f7;color-scheme:dark'>"
        "<head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<meta name='color-scheme' content='dark'>"
        f"<title>{safe_title}</title>"
        "<style>"
        "html,body{background:#07080c;color:#eef1f7;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "display:flex;align-items:center;justify-content:center;min-height:100dvh;margin:0;padding:24px;box-sizing:border-box}"
        ".card{max-width:420px;width:100%;background:#10131a;border:1px solid #3c1b20;border-radius:16px;padding:24px;text-align:center;"
        "box-shadow:0 20px 50px rgba(0,0,0,.55)}"
        ".code{display:inline-block;font-size:11px;letter-spacing:.12em;color:#ff8e86;background:rgba(255,40,30,.12);"
        "border:1px solid rgba(255,40,30,.35);padding:4px 10px;border-radius:999px;margin-bottom:14px}"
        "h1{color:#ff5138;font-size:20px;margin:0 0 10px}p{color:#c0c8d8;font-size:14px;line-height:1.5;margin:0 0 18px}"
        ".actions{display:flex;gap:10px;justify-content:center}"
        "button{border:0;border-radius:10px;padding:10px 16px;font-size:13px;font-weight:600;cursor:pointer}"
        ".btn-retry{background:#ff281e;color:#fff}"
        "</style></head><body><div class='card'>"
        f"<div class='code'>{safe_code}</div>"
        f"<h1>{safe_title}</h1><p>{safe_detail}</p>"
        "<div class='actions'>"
        "<button class='btn-retry' onclick='location.reload()'>Retry / Reload</button>"
        "</div></div></body></html>"
    )
    return HTMLResponse(content=body, status_code=status_code, headers=_CALL_HEADERS)


@app.get("/call")
def call_page(token: str = Query(default="")) -> HTMLResponse:
    req_id = uuid.uuid4().hex[:8]
    try:
        code, rec = ntfy_caller.inspect_call_token(token)
        logger.info("call_page req_id=%s status=%d", req_id, code)
        if code == 401:
            return _error_card_html(
                "Invalid Call Link (401)",
                "Missing or invalid token, or this link predates a secret/store reset. Tap 'Call me' in the HUD or send /call in Telegram for a fresh link.",
                401,
                "ERR_INVALID_TOKEN",
            )
        if code == 410:
            return _error_card_html(
                "Call Link Expired (410)",
                "This single-use link expired or the call already ended. Tap 'Call me' in the HUD or send /call in Telegram for a fresh link.",
                410,
                "ERR_TOKEN_EXPIRED",
            )
        if not CALL_UI_PATH.is_file():
            logger.error("call_page req_id=%s missing call_ui.html", req_id)
            return _error_card_html("UI Unavailable (500)", "call_ui.html is missing on the server.", 500, "ERR_MISSING_UI")
        raw_html = CALL_UI_PATH.read_text(encoding="utf-8")
        if not raw_html.strip():
            logger.error("call_page req_id=%s empty call_ui.html", req_id)
            return _error_card_html("UI Empty (500)", "call_ui.html rendered empty.", 500, "ERR_EMPTY_UI")
        reason_safe = html.escape((rec or {}).get("reason", "Live Briefing"))
        call_id_safe = html.escape((rec or {}).get("call_id", req_id))
        rendered = raw_html.replace("__REASON__", reason_safe).replace("__CALL_ID__", call_id_safe)
        logger.info("call_page req_id=%s status=200 bytes=%d", req_id, len(rendered.encode("utf-8")))
        return HTMLResponse(content=rendered, status_code=200, headers=_CALL_HEADERS)
    except Exception as exc:
        logger.error("call_page req_id=%s unhandled error: %s\n%s", req_id, exc, traceback.format_exc())
        return _error_card_html("Call Page Error (500)", f"Unexpected server error ({req_id}). Check call-server.log.", 500, f"ERR_SERVER_{req_id}")


def end_calls(token: str = "", *, all_calls: bool = False) -> tuple[int, dict[str, Any]]:
    """Programmatic hangup helper safe to call directly (no FastAPI Query objects)."""
    ended = 0
    tok = token.strip() if isinstance(token, str) else ""
    if tok:
        rec = _ACTIVE_CALLS.get(tok)
        if rec is not None:
            rec["closed"] = True
            ended += 1
        ntfy_caller.mark_call_ended(tok)
    elif all_calls:
        for t, rec in list(_ACTIVE_CALLS.items()):
            rec["closed"] = True
            ntfy_caller.mark_call_ended(t)
            ended += 1
    else:
        active_toks = [t for t, r in _ACTIVE_CALLS.items() if not r.get("closed")]
        if len(active_toks) == 1:
            t0 = active_toks[0]
            _ACTIVE_CALLS[t0]["closed"] = True
            ntfy_caller.mark_call_ended(t0)
            ended = 1
        elif len(active_toks) > 1:
            return (
                400,
                {"ok": False, "error": "token_required", "detail": "Multiple calls active; pass ?token=... or ?all=true."},
            )
    realtime_audio.get_pipeline().fence.bump(barge_in=True)
    if active_call_count() == 0:
        ntfy_caller.set_last_call_state("ended", error="")
    return 200, {"ok": True, "state": "ended", "ended_calls": ended}


@app.post("/hangup")
def hangup(token: str = Query(default=""), all: bool = Query(default=False)) -> JSONResponse:
    status_code, body = end_calls(token, all_calls=all)
    return JSONResponse(body, status_code=status_code)


def _authorize_active_call(token: str, session_id: str = "") -> bool:
    if token and token in _ACTIVE_CALLS and not _ACTIVE_CALLS[token].get("closed"):
        if not session_id or _ACTIVE_CALLS[token].get("session_id") == session_id:
            return True
    code, _rec = ntfy_caller.inspect_call_token(token)
    return code == 200


class _TTSReq(BaseModel):
    token: str = ""
    session_id: str = ""
    text: str = ""


def _synth_call_audio(text: str) -> tuple[bytes, str]:
    """Synthesize Ultron's deep metallic voice (WAV), falling back to raw Edge-TTS MP3."""
    clean = (text or "").strip()[:700]
    if not clean:
        return b"", "audio/wav"
    try:
        from ultron import ultron_voice

        audio, sr = ultron_voice.synth(clean)
        return ultron_voice.wav_bytes(audio, sr, fmt="WAV"), "audio/wav"
    except Exception as exc:
        logger.warning("ultron_voice synth failed (%s); trying raw edge_tts MP3", type(exc).__name__)
    try:
        import edge_tts

        async def _grab() -> bytes:
            buf = b""
            async for ch in edge_tts.Communicate(clean, "en-US-ChristopherNeural", rate="+12%", pitch="-10Hz").stream():
                if ch["type"] == "audio":
                    buf += ch["data"]
            return buf

        mp3 = asyncio.run(_grab())
        return mp3, "audio/mpeg"
    except Exception as exc:
        logger.warning("edge_tts fallback failed (%s)", type(exc).__name__)
        return b"", "audio/mpeg"


@app.post("/call/tts")
async def call_tts(req: _TTSReq) -> Response:
    """Synthesize Ultron's reply and stream audio back to the phone speaker."""
    if not _authorize_active_call(req.token, req.session_id):
        raise HTTPException(status_code=401, detail="Invalid or inactive call session")
    data, mime = await asyncio.to_thread(_synth_call_audio, req.text)
    if not data:
        return JSONResponse({"ok": False, "error": "tts_unavailable"}, status_code=503)
    return Response(content=data, media_type=mime, headers={"Cache-Control": "no-store"})


@app.post("/call/audio")
async def call_audio_stt(
    token: str = Query(default=""),
    session_id: str = Query(default=""),
    audio: UploadFile = File(...),
) -> JSONResponse:
    """Server-side STT upload for mobile/iOS/Firefox browsers without reliable Web Speech API."""
    if not _authorize_active_call(token, session_id):
        raise HTTPException(status_code=401, detail="Invalid or inactive call session")
    fname = audio.filename or "clip.webm"
    ctype = (audio.content_type or "").lower()
    if "mp4" in ctype or "m4a" in ctype or "aac" in ctype:
        suffix = ".mp4"
    elif "ogg" in ctype:
        suffix = ".ogg"
    elif "wav" in ctype:
        suffix = ".wav"
    else:
        suffix = Path(fname).suffix or ".webm"

    tmp_path: Path | None = None
    try:
        data = await audio.read()
        if not data or len(data) < 256:
            return JSONResponse({"ok": False, "error": "audio_too_short", "transcript": ""}, status_code=400)
        if len(data) > 6 * 1024 * 1024:
            return JSONResponse({"ok": False, "error": "audio_too_large", "transcript": ""}, status_code=400)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        text, avg_logprob, stt_ms = await asyncio.to_thread(
            realtime_audio.get_pipeline().stt.transcribe_file,
            str(tmp_path),
        )
        return JSONResponse(
            {
                "ok": True,
                "transcript": text,
                "avg_logprob": round(avg_logprob, 3),
                "stt_ms": round(stt_ms, 1),
                "silent": not bool(text.strip()),
            }
        )
    except Exception as exc:
        logger.warning("call_audio_stt failed (%s): %s", type(exc).__name__, exc)
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}", "transcript": ""}, status_code=500)
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _format_tool_reply(raw: str) -> str:
    """Turn structured JSON tool results (e.g. recycle bin) into crisp spoken output."""
    s = (raw or "").strip()
    if s.startswith("{") and s.endswith("}"):
        try:
            d = json.loads(s)
            if isinstance(d, dict):
                if "already_empty" in d:
                    return "Recycle Bin was already empty. Nothing to clear."
                if "items_removed" in d and d.get("ok"):
                    n = int(d.get("items_removed") or 0)
                    mb = float(d.get("size_mb") or 0.0)
                    return f"Done. Cleared {n} item{'s' if n != 1 else ''} ({mb:.1f} MB) from the Recycle Bin."
                if "items" in d and "size_mb" in d:
                    return f"Recycle Bin has {d['items']} item{'s' if d['items'] != 1 else ''} ({d['size_mb']} MB)."
        except Exception:
            pass
    return s


async def _live_reply(
    prompt: str,
    context_str: str,
    history: list[dict[str, str]] | None = None,
    *,
    call_id: str = "",
) -> tuple[str, str]:
    """Execute live call turns via ultron_brain (real PC tools + pragmatics + fused router)."""
    from ultron.server import ultron_brain, ultron_router

    # Check direct instant commands & PC tools first (e.g. empty recycle bin, RAM, screen, apps)
    conv_id = f"call:{call_id or 'live'}"
    sys_inst = ultron_persona.build_system_instruction("voice", state_context=context_str)
    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_inst}]
    for m in (history or [])[-10:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})

    # Try full ultron_brain.reply() so tool calls (Recycle Bin, apps, screen, etc.) ACTUALLY execute.
    try:
        rep_text, _pending = await asyncio.to_thread(ultron_brain.reply, conv_id, messages)
        cleaned = ultron_persona.format_executive_reply(_format_tool_reply(rep_text), "voice")
        model_used = str((ultron_router.last_route() or {}).get("model") or ultron_brain._BRAIN.get("model") or "fused")
        if cleaned:
            return cleaned, model_used
    except Exception as exc:
        logger.warning("Call ultron_brain.reply failed (%s): %s; trying direct router", type(exc).__name__, exc)

    # Fast fallback straight through the fused 3-provider router
    try:
        res = await ultron_router.chat_async(messages, tools=None, temperature=0.25, max_tokens=220)
        raw = ((res.get("message") or {}).get("content") or "").strip()
        model_used = str(res.get("model") or "")
        if raw:
            return ultron_persona.format_executive_reply(raw, "voice"), model_used
        return "Brain returned nothing. Repeat that.", model_used
    except Exception as exc:
        logger.warning("Live call router failed (%s): %s", type(exc).__name__, exc)
        return (
            f"All live brain routes failed ({type(exc).__name__}). Retry in 5s or use Telegram.",
            f"error:{type(exc).__name__}",
        )


def _warm_call_media() -> None:
    try:
        from ultron import ultron_voice

        ultron_voice.warm()
    except Exception:
        pass


@app.websocket("/ws/call")
async def ws_call(
    ws: WebSocket,
    token: str = Query(default=""),
    session_id: str = Query(default=""),
) -> None:
    code, rec = ntfy_caller.consume_call_token(token, session_id=session_id)
    if code != 200 or rec is None:
        await ws.close(code=4401 if code == 401 else 4410, reason="invalid_or_expired_token")
        return

    await ws.accept()
    sid = str(rec.get("session_id") or "")
    cid = str(rec.get("call_id") or "")
    is_reconnect = bool(session_id and session_id == sid and token in _ACTIVE_CALLS)
    call_entry = _ACTIVE_CALLS.get(token) if is_reconnect else None
    if call_entry is None:
        call_entry = {
            "closed": False,
            "started_at": time.time(),
            "session_id": sid,
            "call_id": cid,
            "history": [],
        }
        _ACTIVE_CALLS[token] = call_entry
        _warm_call_media()

    ntfy_caller.set_last_call_state(
        "connected",
        reason=rec.get("reason", "Live Briefing"),
        call_id=cid,
        connected_at=call_entry["started_at"],
        error="",
    )

    fence = realtime_audio.get_pipeline().fence
    ctx = f"CallReason: {rec['reason']}\nSummary: {rec['summary']}\nBriefingItems: {rec.get('last_briefing_items', [])}"

    await ws.send_json(
        {
            "type": "session",
            "session_id": sid,
            "call_id": cid,
            "reconnect": is_reconnect,
            "state": "connected",
            "started_at": call_entry["started_at"],
        }
    )

    if not is_reconnect:
        greeting = ultron_persona.format_executive_reply(
            f"Connected. {rec['reason']}. {rec['summary']} What do you need?",
            "voice",
        )
        call_entry["history"].append({"role": "assistant", "content": greeting})
        _sync_call_history("ultron", greeting, cid)
        await ws.send_json({"type": "ultron", "text": greeting, "model": "system", "tts": True})

    ended_normally = False
    try:
        while not call_entry["closed"]:
            if time.time() - call_entry["started_at"] > 600:
                await ws.send_json({"type": "bye", "reason": "max_duration"})
                ended_normally = True
                break
            data = await asyncio.wait_for(ws.receive_json(), timeout=120)
            mtype = data.get("type")
            if mtype == "ping":
                await ws.send_json(
                    {
                        "type": "pong",
                        "ts": time.time(),
                        "duration_s": int(max(0.0, time.time() - call_entry["started_at"])),
                    }
                )
            elif mtype == "hangup":
                call_entry["closed"] = True
                ended_normally = True
                await ws.send_json({"type": "bye", "reason": "user_hangup"})
                break
            elif mtype == "user_text":
                turn_id, _ = fence.bump(barge_in=True)
                await ws.send_json({"type": "barge_in"})
                utext = str(data.get("text") or "").strip()
                if not utext:
                    continue
                call_entry["history"].append({"role": "user", "content": utext})
                call_entry["history"] = call_entry["history"][-12:]
                _sync_call_history("user", utext, cid)

                model_used = "orders"
                if utext.lower().startswith(("/order", "/status", "/cancel", "/snooze", "/kill", "yes ord_", "no ord_")):
                    allowed = telegram_orders.allowed_telegram_ids()
                    chat_default = next(iter(allowed), "")
                    if chat_default:
                        ord_res = telegram_orders.handle_message(chat_default, None, utext)
                        rep = ord_res.get("reply") or "Order processed."
                    else:
                        rep = "Telegram allowlist is not configured in .env; cannot run order."
                else:
                    rep, model_used = await _live_reply(
                        utext,
                        ctx,
                        history=call_entry["history"][:-1],
                        call_id=cid,
                    )

                if fence.is_current(turn_id):
                    call_entry["history"].append({"role": "assistant", "content": rep})
                    call_entry["history"] = call_entry["history"][-12:]
                    _sync_call_history("ultron", rep, cid)
                    await ws.send_json({"type": "ultron", "text": rep, "model": model_used, "tts": True})
    except WebSocketDisconnect:
        if call_entry.get("closed"):
            ended_normally = True
    except asyncio.TimeoutError:
        ended_normally = True
        try:
            await ws.send_json({"type": "bye", "reason": "idle_timeout"})
        except Exception:
            pass
    except Exception as exc:
        logger.warning("ws_call error (%s): %s", type(exc).__name__, exc)
        ended_normally = True
    finally:
        if ended_normally or call_entry.get("closed"):
            call_entry["closed"] = True
            _ACTIVE_CALLS.pop(token, None)
            ntfy_caller.mark_call_ended(token)
            if active_call_count() == 0:
                ntfy_caller.set_last_call_state("ended", error="")


def _configure_call_file_logger() -> None:
    try:
        log_path = Path.home() / ".openjarvis" / "call-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            logger.addHandler(fh)
            logger.setLevel(logging.INFO)
    except Exception:
        pass


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the call server safely under BOTH python.exe and pythonw.exe (no tty required)."""
    import uvicorn

    _configure_call_file_logger()
    _SERVER_META.update(host=host, port=port, running=False, last_error="")
    if not shutil.which("cloudflared") and not shutil.which("tailscale"):
        logger.warning("Neither cloudflared nor tailscale found in PATH; call server bound locally on %s:%d", host, port)
    try:
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_config=None,
            access_log=False,
            log_level="warning",
            ws_ping_interval=20.0,
            ws_ping_timeout=20.0,
        )
        server = uvicorn.Server(config)
        _SERVER_META.update(running=True, started_at=time.time())
        logger.info("Ultron call server starting on %s:%d", host, port)
        server.run()
    except Exception as exc:
        _SERVER_META["last_error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("Ultron call server crashed on %s:%d", host, port)
        raise
    finally:
        _SERVER_META["running"] = False
