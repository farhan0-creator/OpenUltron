"""Bidirectional Telegram voice notes (OGG/Opus via edge-tts + ffmpeg & fast STT)."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import httpx

from ultron.server import telegram_orders

logger = logging.getLogger("ultron.telegram_voice")

_VOICE_CACHE = Path.home() / ".openjarvis" / "tg_voice_cache"
_TTS_VOICE = os.environ.get("ULTRON_TG_VOICE", "en-GB-RyanNeural")


def _bot_token() -> str:
    env = telegram_orders._load_env_map()
    return (env.get("TELEGRAM_BOT_TOKEN") or "").strip()


def synthesize_ogg_opus(text: str, out_ogg: Path | None = None) -> Path | None:
    """Synthesize speech with edge-tts and transcode to OGG/Opus for Telegram sendVoice."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.warning("ffmpeg missing; falling back to text-only Telegram message")
        return None
    clean = (text or "").strip()[:900]
    if not clean:
        return None

    _VOICE_CACHE.mkdir(parents=True, exist_ok=True)
    target = out_ogg or (_VOICE_CACHE / f"vn_{abs(hash(clean)) % 1000000}.ogg")
    if target.is_file() and target.stat().st_size > 256:
        return target

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
        mp3_path = Path(tmp_mp3.name)
    try:
        import edge_tts

        async def _save() -> None:
            comm = edge_tts.Communicate(clean, _TTS_VOICE, rate="-4%", pitch="-8Hz")
            await comm.save(str(mp3_path))

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            # Run in a separate thread if called inside an active event loop
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(lambda: asyncio.run(_save())).result(timeout=20)
        else:
            asyncio.run(_save())

        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(mp3_path),
                "-c:a",
                "libopus",
                "-application",
                "voip",
                "-b:a",
                "32k",
                str(target),
            ],
            capture_output=True,
            timeout=20,
        )
        if proc.returncode == 0 and target.is_file() and target.stat().st_size > 128:
            return target
        logger.warning("ffmpeg opus encode failed (%s)", proc.returncode)
        return None
    except Exception as exc:
        logger.warning("synthesize_ogg_opus failed: %s", type(exc).__name__)
        return None
    finally:
        try:
            mp3_path.unlink(missing_ok=True)
        except OSError:
            pass


def build_send_voice_payload(chat_id: str | int, caption: str, ogg_path: Path) -> dict[str, Any]:
    """Build multipart payload descriptor for Telegram sendVoice."""
    short_cap = "\n".join((caption or "").splitlines()[:3])[:1024]
    return {
        "chat_id": str(chat_id),
        "caption": short_cap,
        "voice_file": str(ogg_path),
        "mime_type": "audio/ogg",
    }


def send_voice_reply(chat_id: str | int, text: str, caption: str | None = None) -> dict[str, Any]:
    """Send OGG/Opus voice note via Telegram sendVoice, degrading gracefully to sendMessage."""
    token = _bot_token()
    if not token:
        return {"ok": False, "mode": "none", "reason": "missing_bot_token"}
    if not telegram_orders.is_allowed_telegram(chat_id):
        return {"ok": False, "mode": "blocked", "reason": "not_in_allowlist"}

    cap = "\n".join((caption or text).splitlines()[:3])[:1024]
    ogg = synthesize_ogg_opus(text)
    if ogg is not None:
        try:
            with ogg.open("rb") as fh:
                r = httpx.post(
                    f"https://api.telegram.org/bot{token}/sendVoice",
                    data={"chat_id": str(chat_id), "caption": cap},
                    files={"voice": (ogg.name, fh, "audio/ogg")},
                    timeout=20,
                )
            if r.is_success:
                return {"ok": True, "mode": "voice", "file": str(ogg)}
        except Exception as exc:
            logger.warning("Telegram sendVoice error: %s", type(exc).__name__)

    # Graceful text fallback
    try:
        r = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": str(chat_id), "text": cap},
            timeout=15,
        )
        return {"ok": r.is_success, "mode": "text_fallback"}
    except Exception as exc:
        return {"ok": False, "mode": "error", "reason": str(exc)}


def handle_incoming_voice(
    chat_id: str | int,
    user_id: str | int | None,
    file_id: str | None = None,
    *,
    local_audio_path: str | None = None,
    transcribe_fn: Any = None,
    execute_fn: Any = None,
) -> dict[str, Any]:
    """Download Telegram voice/audio, run fast STT, and route into telegram_orders."""
    if not telegram_orders.is_allowed_telegram(chat_id, user_id):
        return {"allowed": False, "reply": ""}

    tmp_file: Path | None = None
    audio_path = local_audio_path
    try:
        if not audio_path:
            token = _bot_token()
            if not token or not file_id:
                return {"allowed": True, "reply": "Cannot fetch voice note: missing token or file_id."}
            meta = httpx.get(
                f"https://api.telegram.org/bot{token}/getFile",
                params={"file_id": file_id},
                timeout=15,
            )
            meta.raise_for_status()
            fpath = (meta.json().get("result") or {}).get("file_path") or ""
            dl = httpx.get(f"https://api.telegram.org/file/bot{token}/{fpath}", timeout=25)
            dl.raise_for_status()
            with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as tf:
                tf.write(dl.content)
                tmp_file = Path(tf.name)
            audio_path = str(tmp_file)

        if transcribe_fn is not None:
            transcript, avg_logprob, stt_ms = transcribe_fn(audio_path)
        else:
            from ultron.server import realtime_audio

            transcript, avg_logprob, stt_ms = realtime_audio.get_pipeline().stt.transcribe_file(audio_path)

        if not transcript:
            return {"allowed": True, "transcript": "", "stt_ms": stt_ms, "reply": "Voice note was silent or unintelligible."}

        res = telegram_orders.handle_message(chat_id, user_id, transcript, execute_fn=execute_fn)
        reply = res.get("reply", "")
        if avg_logprob < -0.65:
            reply = f"[Heard: \"{transcript}\"] {reply}"
        res.update({"transcript": transcript, "avg_logprob": avg_logprob, "stt_ms": round(stt_ms, 2), "reply": reply})
        return res
    finally:
        if tmp_file is not None:
            try:
                tmp_file.unlink(missing_ok=True)
            except OSError:
                pass
