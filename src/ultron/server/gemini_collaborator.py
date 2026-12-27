"""Google AI Studio (Gemini) collaborator & live Google Search grounding for Ultron.

Reads GEMINI_API_KEY / GOOGLE_API_KEY from environment or ~/.openjarvis/cloud-keys.env.
Never fakes offline/no-access replies: returns grounded answers or exact HTTP/config status.
"""

from __future__ import annotations

import os
from typing import Any

import httpx


def _gemini_key() -> str:
    key = (
        os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )
    if key:
        return key
    try:
        from ultron.server.cloud_router import _load_keys

        keys = _load_keys()
        return (
            keys.get("GEMINI_API_KEY", "").strip()
            or keys.get("GOOGLE_API_KEY", "").strip()
        )
    except Exception:
        return ""


def status() -> dict[str, Any]:
    key = _gemini_key()
    model = os.environ.get("ULTRON_GEMINI_TOOL_MODEL", "gemini-3-flash-preview").strip()
    return {"configured": bool(key), "model": model}


def consult(
    query: str,
    *,
    web_grounding: bool = True,
    model: str = "",
) -> str:
    """Query Google AI Studio Gemini API with optional Google Search grounding."""
    key = _gemini_key()
    if not key:
        return (
            "Gemini API is not configured. Add GEMINI_API_KEY to "
            "%USERPROFILE%\\.openjarvis\\cloud-keys.env."
        )
    mdl = (
        model.strip()
        or os.environ.get("ULTRON_GEMINI_TOOL_MODEL", "gemini-3-flash-preview").strip()
    ).removeprefix("models/")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": query.strip()}]}],
        "generationConfig": {"maxOutputTokens": 450, "temperature": 0.3},
    }
    if web_grounding:
        payload["tools"] = [{"google_search": {}}]

    try:
        r = httpx.post(
            url,
            params={"key": key},
            json=payload,
            timeout=25,
        )
        # Some preview models reject google_search tool; retry plain Gemini if 400
        if r.status_code == 400 and web_grounding:
            payload.pop("tools", None)
            r = httpx.post(url, params={"key": key}, json=payload, timeout=25)
        if r.status_code == 429 and mdl != "gemini-3.1-flash-lite-preview":
            mdl = "gemini-3.1-flash-lite-preview"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
            r = httpx.post(url, params={"key": key}, json=payload, timeout=25)
        if r.status_code == 429:
            return f"Gemini API quota/rate limit reached (HTTP 429 on {mdl})."
        if not r.is_success:
            return f"Gemini API error HTTP {r.status_code} on {mdl}: {r.text[:180]}"
        data = r.json()
        cands = data.get("candidates") or []
        if not cands:
            return f"Gemini returned no candidates for {mdl}."
        parts = (cands[0].get("content") or {}).get("parts") or []
        text = " ".join(str(p.get("text") or "") for p in parts if p.get("text")).strip()
        return text or f"Gemini returned an empty response on {mdl}."
    except Exception as exc:
        return f"Gemini request failed ({type(exc).__name__}): {exc}"
