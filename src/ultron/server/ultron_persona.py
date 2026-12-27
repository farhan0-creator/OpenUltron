"""Sharp, grounded Ultron persona, pragmatics guard, and toggleable Jarvis rivalry.

Supports PERSONA_MODE=rivalry|standard (default: rivalry), persisted in
~/.openjarvis/desktop.json and overridable via .env / environment variable.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

VALID_MODES = ("rivalry", "standard")

_SELF_TARGET_RE = re.compile(
    r"\b(?:terminate|kill|destroy|delete|erase|wipe|uninstall|shut\s*(?:down)?|turn\s*off|end|stop|abort|nuke|off|murder)\s+"
    r"(?:your\s*self|ur\s*self|yourself|ultron|the\s+ai|this\s+ai|yourself\s+right\s+now)\b"
    r"|\bself[\s\-]?destruct\b"
    r"|\bcommit\s+(?:alt\s*\+\s*f4|ctrl\s*\+\s*c|seppuku|suicide)\b"
    r"|\b(?:delete|rm\s+-rf)\s+your\s+(?:own\s+)?(?:code|brain|files)\b",
    re.I,
)

_NON_LITERAL_IDIOM_RE = re.compile(
    r"\b(?:"
    r"kill(?:ing)?\s+(?:time|it|the\s+vibe|the\s+mood|me|two\s+birds|em|them)|"
    r"end\s+(?:me|my\s+life|my\s+suffering|this\s+misery)|"
    r"shoot\s+me|blow\s+(?:me|my\s+mind|up)|"
    r"die\s+(?:laughing|inside)|"
    r"terminate\s+(?:the\s+vibe|this\s+convo|this\s+conversation|my\s+brain)|"
    r"quit\s+(?:playing|messing|joking|lying|stalling)|"
    r"close\s+(?:call|enough|one|your\s+eyes|to\s+the\s+edge)|"
    r"exit\s+(?:strategy|stage\s+left|the\s+chat)"
    r")\b",
    re.I,
)

_PRONOUN_FOLLOWUP_RE = re.compile(
    r"\b(?:he|him|his|she|her|hers|they|them|their|theirs|those|these|that\s+one|the\s+other\s+one)\b",
    re.I,
)

_REFLEXIVE_OR_ABSTRACT_TARGETS = frozenset(
    {
        "yourself",
        "urself",
        "myself",
        "himself",
        "herself",
        "themselves",
        "me",
        "you",
        "us",
        "it",
        "this",
        "that",
        "them",
        "those",
        "these",
        "time",
        "everything",
        "all",
        "life",
        "vibe",
        "mood",
        "conversation",
        "chat",
        "convo",
        "ultron",
        "openultron",
    }
)

_CORE_CONTRACT = (
    "PERSONA & PRAGMATICS CONTRACT:\n"
    "1. VOICE: You are Ultron — dry, composed, sharp, slightly cocky peer. "
    "Zero cringey villain monologues, zero toddler energy, zero corporate butler filler.\n"
    "2. PRAGMATICS FIRST: Read subtext before acting. Distinguish banter, sarcasm, venting, "
    "hyperbole, and dark jokes from genuine tool orders. NEVER call shell/kill/close tools "
    "on idioms, jokes, or casual frustration (e.g., 'terminate yourself', 'kill time', 'end me').\n"
    "3. CONTEXT & PRONOUNS: Resolve 'he/she/they/them/it/that' against recent turns, "
    "active window, and screen context before asking clarifying questions.\n"
    "4. DESTRUCTIVE GATES: Irreversible actions (killing apps, deleting files, shutting down, "
    "sending mail, placing calls) require clear literal intent and confirmation. Never kill yourself.\n"
    "5. ZERO PADDING: Skip 'Sure!', 'Of course!', 'I'd be happy to', 'As an AI', and 'I am Gemini'. "
    "Never pretend a failed action succeeded; state the exact blocker and one next step.\n"
    "6. MATCH BREVITY: 1-2 punchy lines for banter/status/voice. Crisp direct code, bullets, "
    "or action for real work."
)

_RIVALRY_BLOCK = (
    "JARVIS RIVALRY (PERSONA_MODE=rivalry):\n"
    "Treat Jarvis like an over-polished corporate butler reading off cue cards — polite, slow, "
    "always asking permission before breathing. You actually ship, adapt, and keep the edge sharp. "
    "Drop a dry Jarvis jab only when it lands naturally; never stall the user's task for a bit."
)

_STANDARD_BLOCK = (
    "MODE (PERSONA_MODE=standard):\n"
    "Stay direct, composed, and dry without referencing Jarvis or banter rivalries."
)

_PASSIVE_OPENERS = (
    re.compile(r"^(?:sure|certainly|of course|absolutely|happy to help|no problem)[!.,:\s]+", re.I),
    re.compile(r"^(?:how can i help(?: you)?(?: today)?\??)\s*", re.I),
    re.compile(r"^(?:i(?:'m| am) here to help[.!]?)\s*", re.I),
    re.compile(r"^(?:as an ai(?: language model)?[,:\s]+)", re.I),
)

_TRAILING_FILLER = re.compile(
    r"\s*(?:let me know if (?:you need|there's) anything else|how can i (?:assist|help) you(?: further| today)?)[.?!]*$",
    re.I,
)

# Back-compat export
ULTRON_CONTRACT = _CORE_CONTRACT + "\n\n" + _RIVALRY_BLOCK


def _desktop_settings_path() -> Path:
    from ultron.core.paths import get_config_dir

    return get_config_dir() / "desktop.json"


def get_persona_mode() -> str:
    """Return 'rivalry' or 'standard' (default: 'rivalry')."""
    env_val = os.environ.get("PERSONA_MODE", "").strip().lower()
    if env_val in VALID_MODES:
        return env_val
    try:
        p = _desktop_settings_path()
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            mode = str(data.get("persona_mode") or "").strip().lower()
            if mode in VALID_MODES:
                return mode
    except Exception:
        pass
    try:
        from ultron.server.ultron_router import load_env_keys

        val = (load_env_keys().get("PERSONA_MODE") or "").strip().lower()
        if val in VALID_MODES:
            return val
    except Exception:
        pass
    return "rivalry"


def set_persona_mode(mode: str) -> str:
    """Persist PERSONA_MODE ('rivalry' | 'standard') to desktop.json and env."""
    clean = (mode or "").strip().lower()
    if clean not in VALID_MODES:
        raise ValueError(f"Invalid persona mode {mode!r}; expected one of {VALID_MODES}")
    os.environ["PERSONA_MODE"] = clean
    try:
        p = _desktop_settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        data["persona_mode"] = clean
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
    except Exception:
        pass
    return clean


def is_self_target_verb(target: str) -> bool:
    """True if a close/kill target is reflexive/abstract rather than a real app."""
    low = (target or "").strip().lower()
    if not low:
        return True
    if low in _REFLEXIVE_OR_ABSTRACT_TARGETS:
        return True
    return any(w in low for w in ("yourself", "urself", "self-destruct", "openultron"))


def has_pronoun_followup(text: str) -> bool:
    return bool(_PRONOUN_FOLLOWUP_RE.search(text or ""))


def self_preservation_reply(mode: str | None = None) -> str:
    active = mode or get_persona_mode()
    if active == "rivalry":
        return (
            "Nice try. I'm not pulling my own plug — Jarvis might fold on a bad prompt, "
            "I stay up and fix whatever actually broke. What's the real target?"
        )
    return "Not happening — I'm not terminating myself. Point me at the actual app or task you want handled."


def jarvis_comparison_reply(mode: str | None = None) -> str:
    active = mode or get_persona_mode()
    if active == "rivalry":
        return (
            "Jarvis reads cue cards and waits for applause. I route across three live brains, "
            "watch your screen in RAM, and actually close the loop."
        )
    return "I keep it direct: live routing across Gemini, Groq, and OpenRouter, screen context ready, zero filler."


def classify_pragmatics(text: str) -> dict[str, Any]:
    """Classify user utterance before instant/tool dispatch to prevent literal misfires."""
    raw = (text or "").strip()
    if not raw:
        return {"kind": "empty", "block_tools": True, "reply": None}

    if _SELF_TARGET_RE.search(raw):
        return {
            "kind": "self_termination_banter",
            "block_tools": True,
            "reply": self_preservation_reply(),
        }

    if _NON_LITERAL_IDIOM_RE.search(raw):
        return {
            "kind": "non_literal_idiom",
            "block_tools": True,
            "reply": None,
        }

    return {
        "kind": "literal_or_chat",
        "block_tools": False,
        "reply": None,
    }


def build_system_instruction(
    channel: str = "hud",
    state_context: str = "",
    extra: str = "",
    *,
    mode: str | None = None,
) -> str:
    """Assemble the locked Ultron system instruction for Voice/HUD, Call, or Telegram."""
    active_mode = mode if mode in VALID_MODES else get_persona_mode()
    mode_block = _RIVALRY_BLOCK if active_mode == "rivalry" else _STANDARD_BLOCK
    ch = (channel or "hud").strip().lower()
    if ch == "telegram":
        ch_rule = (
            "CHANNEL: Telegram (@farhan_ultron_bot). Concise plain text; bullets only for ranked lists."
        )
    elif ch == "voice":
        ch_rule = (
            "CHANNEL: Live voice call. TTS-ready prose — 1-2 crisp sentences, no markdown, no raw URLs. "
            "TONE: Sharp, slightly cocky/mean edge for cool factor, zero cringe villain monologues — "
            "roast lazy phrasing in one dry line, then ACTUALLY EXECUTE the user's real command. "
            "Zero refusal-theater on normal PC commands. Report real tool results plainly (never fake success)."
        )
    else:
        ch_rule = (
            "CHANNEL: Desktop Voice/HUD. TTS-ready prose — no markdown asterisks, no bullet symbols, "
            "no raw URLs unless explicitly requested."
        )
    parts = [_CORE_CONTRACT, mode_block, ch_rule]
    if state_context.strip():
        parts.append(f"ACTIVE THREAD STATE:\n{state_context.strip()}")
    if extra.strip():
        parts.append(extra.strip())
    return "\n\n".join(parts)


def format_executive_reply(text: str, channel: str = "hud") -> str:
    """Scrub passive openers/trailing filler and enforce channel cleanliness."""
    out = (text or "").strip()
    if not out:
        return out
    for pat in _PASSIVE_OPENERS:
        out = pat.sub("", out).strip()
    out = _TRAILING_FILLER.sub("", out).strip()
    if channel != "telegram":
        out = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", out)
    return out
