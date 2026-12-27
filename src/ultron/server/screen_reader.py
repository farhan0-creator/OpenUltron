"""Continuous background screen-capture worker with rolling ring buffer & zero-wait cache.

Keeps RAM bounded (<1 MB for 4 downscaled JPEGs), computes 64-bit perceptual dHash
to skip redundant vision calls when the screen hasn't changed, and respects
configurable window-title privacy exclusions.
"""

from __future__ import annotations

import collections
import ctypes
import io
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger("ultron.screen_reader")

_RING_MAX = 4
_ACTIVE_INTERVAL_S = float(os.environ.get("ULTRON_SCREEN_INTERVAL_S", "1.5"))
_IDLE_INTERVAL_S = float(os.environ.get("ULTRON_SCREEN_IDLE_INTERVAL_S", "4.0"))
_MAX_DIM = (1280, 720)
_JPEG_QUALITY = 72
_PHASH_DIFF_THRESHOLD = 4

_DEFAULT_EXCLUDE = "1password,bitwarden,keepass,lastpass,inprivate,incognito,windows security"


@dataclass
class ScreenFrame:
    ts: float
    jpeg_bytes: bytes
    phash: int
    width: int
    height: int
    fg_title: str
    changed: bool


_LOCK = threading.Lock()
_RING: collections.deque[ScreenFrame] = collections.deque(maxlen=_RING_MAX)
_SUMMARY_CACHE: dict[str, Any] = {"phash": 0, "q": "", "text": "", "model": "", "ts": 0.0}
_LAST_ERROR: str = ""
_EXCLUDED_STATE: dict[str, Any] = {"excluded": False, "title": "", "ts": 0.0}

_WORKER: threading.Thread | None = None
_STOP = threading.Event()
_PAUSED = threading.Event()


def _exclude_patterns() -> list[str]:
    raw = os.environ.get("ULTRON_SCREEN_EXCLUDE_TITLES", _DEFAULT_EXCLUDE)
    return [p.strip().lower() for p in raw.split(",") if p.strip()]


def _foreground_title() -> str:
    if os.name != "nt":
        return ""
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value.strip()
    except Exception:
        return ""


def _is_privacy_excluded(fg_title: str) -> bool:
    if os.environ.get("ULTRON_SCREEN_PRIVACY", "").strip().lower() in ("1", "true", "yes"):
        return True
    if not fg_title:
        return False
    low = fg_title.lower()
    return any(pat in low for pat in _exclude_patterns())


def compute_phash(img: Any) -> int:
    """Compute a fast 64-bit difference hash (dHash) from a PIL Image."""
    small = img.convert("L").resize((9, 8))
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def phash_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _capture_frame(hide_hud: bool = False) -> ScreenFrame:
    from PIL import ImageGrab

    fg_title = _foreground_title()
    if _is_privacy_excluded(fg_title):
        raise PermissionError(f"Privacy guard active for window: {fg_title or 'screen'}")

    hidden: list[int] = []
    user32 = ctypes.windll.user32 if os.name == "nt" else None
    if hide_hud and user32 is not None:
        try:
            from ultron.server.assistant_tools import _visible_windows

            _, wins = _visible_windows(20)
            for hwnd, title in wins:
                if "ultron" in title.lower():
                    user32.ShowWindow(hwnd, 0)
                    hidden.append(hwnd)
            if hidden:
                time.sleep(0.06)
        except Exception:
            pass

    img = None
    buf = None
    try:
        try:
            img = ImageGrab.grab()
        except OSError:
            img = ImageGrab.grab(all_screens=True)
        img = img.convert("RGB")
        img.thumbnail(_MAX_DIM)
        w, h = img.size
        ph = compute_phash(img)
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=_JPEG_QUALITY)
        jpeg_bytes = buf.getvalue()
        with _LOCK:
            prev_ph = _RING[-1].phash if _RING else 0
            changed = (not _RING) or (phash_distance(ph, prev_ph) > _PHASH_DIFF_THRESHOLD)
        return ScreenFrame(
            ts=time.time(),
            jpeg_bytes=jpeg_bytes,
            phash=ph,
            width=w,
            height=h,
            fg_title=fg_title,
            changed=changed,
        )
    finally:
        for hwnd in hidden:
            try:
                if user32 is not None:
                    user32.ShowWindow(hwnd, 5)
            except Exception:
                pass
        del img, buf


def _worker_loop() -> None:
    global _LAST_ERROR
    unchanged_streak = 0
    while not _STOP.is_set():
        if _PAUSED.is_set() or os.environ.get("ULTRON_SCREEN_PAUSED", "").strip() == "1":
            _STOP.wait(1.0)
            continue
        try:
            frame = _capture_frame(hide_hud=False)
            with _LOCK:
                _RING.append(frame)
                _LAST_ERROR = ""
                _EXCLUDED_STATE.update(excluded=False, title=frame.fg_title, ts=frame.ts)
            unchanged_streak = 0 if frame.changed else min(unchanged_streak + 1, 10)
        except PermissionError as exc:
            with _LOCK:
                _EXCLUDED_STATE.update(excluded=True, title=_foreground_title(), ts=time.time())
                _LAST_ERROR = str(exc)
        except Exception as exc:
            with _LOCK:
                _LAST_ERROR = f"{type(exc).__name__}: {exc}"
            logger.debug("Screen capture tick skipped: %s", _LAST_ERROR)

        delay = _IDLE_INTERVAL_S if unchanged_streak >= 3 else _ACTIVE_INTERVAL_S
        _STOP.wait(delay)


def start() -> None:
    """Start the background screen-capture daemon thread if not already running."""
    global _WORKER
    with _LOCK:
        if _WORKER is not None and _WORKER.is_alive():
            return
        _STOP.clear()
        _WORKER = threading.Thread(target=_worker_loop, daemon=True, name="screen-capture-worker")
        _WORKER.start()


def stop() -> None:
    _STOP.set()


def pause() -> None:
    _PAUSED.set()


def resume() -> None:
    _PAUSED.clear()


def ring_stats() -> dict[str, Any]:
    with _LOCK:
        latest = _RING[-1] if _RING else None
        return {
            "frames": len(_RING),
            "max_frames": _RING_MAX,
            "latest_ts": latest.ts if latest else 0.0,
            "latest_phash": hex(latest.phash) if latest else "",
            "latest_bytes": len(latest.jpeg_bytes) if latest else 0,
            "fg_title": latest.fg_title if latest else "",
            "last_error": _LAST_ERROR,
            "excluded": bool(_EXCLUDED_STATE["excluded"]),
        }


def get_latest_screen_context(
    question: str = "Describe what is on this screen.",
    *,
    hide_hud: bool = False,
    force_vision: bool = False,
) -> dict[str, Any]:
    """Non-blocking cache lookup + fast vision summary over the latest captured frame."""
    start()
    q_norm = (question or "Describe what is on this screen.").strip()
    q_key = q_norm.lower()

    with _LOCK:
        excluded = bool(_EXCLUDED_STATE["excluded"])
        excl_title = str(_EXCLUDED_STATE["title"])
        latest = _RING[-1] if _RING else None
        cached = dict(_SUMMARY_CACHE)

    if excluded and _is_privacy_excluded(_foreground_title()):
        return {
            "ok": False,
            "source": "privacy_guard",
            "text": f"Screen capture paused by privacy guard ({excl_title or 'protected window'}).",
            "model": "",
            "cache_hit": False,
        }

    # Grab immediately if buffer is empty, stale (>5s), or caller asked to hide HUD
    if latest is None or (time.time() - latest.ts > 5.0) or hide_hud:
        try:
            latest = _capture_frame(hide_hud=hide_hud)
            with _LOCK:
                _RING.append(latest)
        except PermissionError as exc:
            return {
                "ok": False,
                "source": "privacy_guard",
                "text": str(exc),
                "model": "",
                "cache_hit": False,
            }
        except Exception as exc:
            logger.warning("Screen frame capture failed (%s): %s", type(exc).__name__, exc)
            return {
                "ok": False,
                "source": "capture_error",
                "error": f"{type(exc).__name__}: {exc}",
                "text": "",
                "model": "",
                "cache_hit": False,
            }

    # Sub-millisecond cache hit when pHash is unchanged and question matches
    if (
        not force_vision
        and cached["text"]
        and cached["q"] == q_key
        and phash_distance(latest.phash, cached["phash"]) <= _PHASH_DIFF_THRESHOLD
        and (time.time() - cached["ts"] < 15.0)
    ):
        return {
            "ok": True,
            "source": "cache",
            "text": cached["text"],
            "model": cached["model"],
            "phash": hex(latest.phash),
            "fg_title": latest.fg_title,
            "cache_hit": True,
        }

    # Fast vision call via direct 3-provider fused router
    from ultron.server import ultron_router

    prompt = f"{q_norm} Answer in 1-2 crisp spoken sentences based on what is visible on the screen."
    try:
        res = ultron_router.vision_sync(prompt, latest.jpeg_bytes, temperature=0.2, max_tokens=260)
        text = (res.get("text") or "").strip()
        model = str(res.get("model") or "")
        if text:
            with _LOCK:
                _SUMMARY_CACHE.update(
                    phash=latest.phash,
                    q=q_key,
                    text=text,
                    model=model,
                    ts=time.time(),
                )
            return {
                "ok": True,
                "source": "vision",
                "text": text,
                "model": model,
                "ms": res.get("ms", 0),
                "phash": hex(latest.phash),
                "fg_title": latest.fg_title,
                "cache_hit": False,
            }
    except Exception as exc:
        logger.warning("Vision routing failed in get_latest_screen_context (%s): %s", type(exc).__name__, exc)
        return {
            "ok": False,
            "source": "vision_error",
            "error": f"{type(exc).__name__}: {exc}",
            "text": "",
            "model": "",
            "cache_hit": False,
        }

    return {
        "ok": False,
        "source": "vision_empty",
        "error": "Empty vision response",
        "text": "",
        "model": "",
        "cache_hit": False,
    }
