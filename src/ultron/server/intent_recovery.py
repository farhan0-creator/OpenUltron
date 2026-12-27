"""Intent Recovery (Smart Hear) for voice STT biasing, post-correction, and safe execution.

- Biases faster-whisper with active window title, recent conversation turns, and
  configurable domain vocabulary (Antigravity, Ultron, Groq, OpenRouter, Gemini, etc.).
- Runs a fast cleanup pass via ultron_router when ENABLE_INTENT_RECOVERY is enabled.
- Allows silent recovery for read/query/chat turns; requires confirmation for
  high-impact actions (closing apps, deleting files, system commands) if the raw
  transcript was heavily garbled.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("ultron.intent_recovery")

DEFAULT_VOCAB = (
    "Antigravity, Ultron, Groq, OpenRouter, Gemini, GitHub, VS Code, "
    "Chrome, Edge, Task Manager, PowerShell, Telegram, Gmail, Pilot mode"
)

_RISKY_ACTION_RE = re.compile(
    r"\b(close|kill|quit|exit|terminate|delete|remove|erase|rm|uninstall|"
    r"shut ?down|restart|reboot|sleep|lock|format|wipe|send|email|transfer)\b",
    re.I,
)

_LOCK = threading.Lock()
_LAST_RECOVERY: dict[str, Any] = {
    "raw": "",
    "recovered": "",
    "changed": False,
    "risky": False,
    "needs_confirmation": False,
    "ts": 0.0,
}


def _desktop_settings_path() -> Path:
    from ultron.core.paths import get_config_dir

    return get_config_dir() / "desktop.json"


def is_enabled() -> bool:
    """Return whether Intent Recovery (Smart Hear) is enabled."""
    try:
        p = _desktop_settings_path()
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if "intent_recovery" in data:
                return bool(data["intent_recovery"])
    except Exception:
        pass
    try:
        from ultron.server.ultron_router import load_env_keys

        val = load_env_keys().get("ENABLE_INTENT_RECOVERY")
        if val is not None and val.strip() != "":
            return val.strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        pass
    env_val = os.environ.get("ENABLE_INTENT_RECOVERY", "true").strip().lower()
    return env_val in ("1", "true", "yes", "on")


def set_enabled(enabled: bool) -> bool:
    """Persist Intent Recovery toggle to desktop.json and process env."""
    val = bool(enabled)
    os.environ["ENABLE_INTENT_RECOVERY"] = "true" if val else "false"
    try:
        p = _desktop_settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        data["intent_recovery"] = val
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not persist intent_recovery setting: %s", exc)
    return val


def get_vocab() -> list[str]:
    raw = os.environ.get("ULTRON_STT_VOCAB", "")
    if not raw.strip():
        try:
            from ultron.server.ultron_router import load_env_keys

            raw = load_env_keys().get("ULTRON_STT_VOCAB", "")
        except Exception:
            pass
    raw = raw.strip() or DEFAULT_VOCAB
    return [w.strip() for w in raw.split(",") if w.strip()]


def build_stt_bias(
    base_hints: str = "",
    recent_turns: list[str] | None = None,
    active_window: str = "",
) -> tuple[str, str]:
    """Return (initial_prompt, hotwords) biased with domain vocab, window title, and recent turns."""
    vocab = get_vocab()
    if not active_window:
        try:
            from ultron.server.screen_reader import _foreground_title

            active_window = _foreground_title()
        except Exception:
            active_window = ""

    hotword_parts = list(vocab)
    if active_window:
        win_words = [w for w in re.findall(r"[A-Za-z0-9._-]{3,}", active_window)][:6]
        hotword_parts.extend(win_words)
    if os.environ.get("ULTRON_STT_HOTWORDS", "").strip():
        hotword_parts.extend(
            w.strip() for w in os.environ["ULTRON_STT_HOTWORDS"].split(",") if w.strip()
        )

    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq_hotwords: list[str] = []
    for w in hotword_parts:
        low = w.lower()
        if low not in seen:
            seen.add(low)
            uniq_hotwords.append(w)

    prompt_bits = [b.strip() for b in (base_hints, ", ".join(vocab)) if b.strip()]
    if active_window:
        prompt_bits.append(f"Active window: {active_window[:80]}.")
    if recent_turns:
        tail = " | ".join(t.strip()[:80] for t in recent_turns[-2:] if t.strip())
        if tail:
            prompt_bits.append(f"Recent context: {tail}.")

    return " ".join(prompt_bits), ", ".join(uniq_hotwords[:24])


def last_recovery() -> dict[str, Any]:
    with _LOCK:
        return dict(_LAST_RECOVERY)


def _record_recovery(res: dict[str, Any]) -> None:
    with _LOCK:
        _LAST_RECOVERY.update(
            raw=res["raw"],
            recovered=res["recovered"],
            changed=res["changed"],
            risky=res["risky"],
            needs_confirmation=res["needs_confirmation"],
            ts=time.time(),
        )


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def recover_intent(
    raw_text: str,
    *,
    active_window: str = "",
    recent_turns: list[str] | None = None,
    enabled: bool | None = None,
) -> dict[str, Any]:
    """Normalize garbled STT text into intended command/query with high-impact safety guard."""
    raw = (raw_text or "").strip()
    active = is_enabled() if enabled is None else bool(enabled)
    if not active or not raw:
        res = {
            "raw": raw,
            "recovered": raw,
            "changed": False,
            "risky": bool(_RISKY_ACTION_RE.search(raw)),
            "needs_confirmation": False,
            "confirmation_prompt": "",
            "enabled": active,
        }
        _record_recovery(res)
        return res

    if not active_window:
        try:
            from ultron.server.screen_reader import _foreground_title

            active_window = _foreground_title()
        except Exception:
            active_window = ""

    vocab_str = ", ".join(get_vocab())
    ctx_str = " | ".join(t.strip()[:100] for t in (recent_turns or [])[-3:] if t.strip())
    sys_prompt = (
        "You are an STT post-corrector for a voice assistant named Ultron. "
        "Fix obvious speech-to-text homophones, split/merged words, and typos using the "
        f"vocabulary ({vocab_str}), active window ({active_window or 'unknown'}), "
        f"and recent context ({ctx_str or 'none'}). "
        "Keep the exact user intent; do NOT invent new actions. "
        "Return ONLY valid JSON: "
        '{"recovered":"<cleaned text>","risky":true|false,"garble_score":0.0}. '
        "Set risky=true ONLY for destructive/high-impact actions (closing/killing apps, "
        "deleting files, shutdown/restart/lock, sending emails/messages). "
        "garble_score is 0.0 (clear) to 1.0 (heavily garbled)."
    )

    recovered = raw
    risky = bool(_RISKY_ACTION_RE.search(raw))
    garble_score = 0.0

    try:
        from ultron.server import ultron_router

        resp = ultron_router.chat_sync(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": raw},
            ],
            tools=None,
            temperature=0.0,
            max_tokens=140,
        )
        content = ((resp.get("message") or {}).get("content") or "").strip()
        m = re.search(r"\{.*\}", content, re.S)
        if m:
            parsed = json.loads(m.group(0))
            cand = str(parsed.get("recovered") or "").strip()
            if cand:
                recovered = cand
            risky = bool(parsed.get("risky", risky)) or bool(_RISKY_ACTION_RE.search(recovered))
            garble_score = float(parsed.get("garble_score") or 0.0)
    except Exception as exc:
        logger.warning("Intent recovery skipped (%s); using literal transcript", type(exc).__name__)
        recovered = raw

    changed = recovered.lower().strip() != raw.lower().strip()
    sim = _similarity(raw, recovered)

    # Safe Execution Guard:
    # - Read/query/chat turns recover silently.
    # - High-impact actions require confirmation if the raw transcript lacked the risky verb
    #   or was heavily garbled.
    needs_confirmation = False
    confirmation_prompt = ""
    raw_has_risky = bool(_RISKY_ACTION_RE.search(raw))
    if risky and changed and (not raw_has_risky or garble_score >= 0.40 or sim < 0.80):
        needs_confirmation = True
        confirmation_prompt = f'I heard "{raw}". Did you mean "{recovered}"? Say yes to proceed.'

    res = {
        "raw": raw,
        "recovered": recovered,
        "changed": changed,
        "risky": risky,
        "garble_score": round(garble_score, 2),
        "similarity": round(sim, 2),
        "needs_confirmation": needs_confirmation,
        "confirmation_prompt": confirmation_prompt,
        "enabled": True,
    }
    _record_recovery(res)
    return res
