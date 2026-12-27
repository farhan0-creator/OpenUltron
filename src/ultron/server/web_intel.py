"""Live internet intelligence for Ultron using Google GenAI Search Grounding + HTTP fallback.

Never spawns headless browsers (keeps RAM < 10 GB) and never prints API keys.
"""

from __future__ import annotations

import os
import re
from typing import Any

import httpx

_URL_RE = re.compile(r"https?://[^\s<>'\"]+", re.I)


def _api_key() -> str:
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


def _fetch_url_summary(url: str) -> str:
    """Lightweight URL reader using httpx + BeautifulSoup (zero browser RAM)."""
    r = httpx.get(
        url,
        timeout=12,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Ultron/1.0"},
    )
    r.raise_for_status()
    html = r.text
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = (soup.title.string or "").strip() if soup.title else ""
        text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[:1200]
        return f"{title}: {text}" if title else text
    except Exception:
        clean = re.sub(r"<[^>]+>", " ", html)
        return re.sub(r"\s+", " ", clean).strip()[:1000]


def _ddg_fallback(query: str) -> str:
    """Lightweight HTTP fallback (ultron_brain.web_search + DuckDuckGo) when Gemini quota hits."""
    try:
        from ultron.server import ultron_brain

        hits = ultron_brain.web_search(query)
        if isinstance(hits, list) and hits:
            parts = []
            for h in hits[:3]:
                if isinstance(h, dict):
                    t = str(h.get("title") or "").strip()
                    s = str(h.get("snippet") or h.get("body") or "").strip()
                    u = str(h.get("url") or h.get("href") or "").strip()
                    if s or t:
                        parts.append(f"{t}: {s} ({u})".strip(": "))
            if parts:
                return " ".join(parts)[:500]
    except Exception:
        pass
    try:
        r = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            timeout=12,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        r.raise_for_status()
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
        clean = [re.sub(r"<[^>]+>", "", s).strip() for s in snippets[:3]]
        clean = [re.sub(r"\s+", " ", c) for c in clean if c]
        if clean:
            return " ".join(clean)[:450]
    except Exception:
        pass
    return "Live web lookup failed temporarily; please try again in a moment."


def search(query: str) -> str:
    """Answer a live web/news/weather/price/URL query in 1-3 punchy voice-ready sentences."""
    q = (query or "").strip()
    if not q:
        return "Nothing to search for."

    # Direct URL read if the user asked about a specific URL
    m_url = _URL_RE.search(q)
    if m_url and len(q.split()) <= 6:
        try:
            page_txt = _fetch_url_summary(m_url.group(0))
            return f"From {m_url.group(0)}: {page_txt[:350]}"
        except Exception as exc:
            return f"Couldn't read {m_url.group(0)}: {type(exc).__name__}"

    key = _api_key()
    if not key:
        return _ddg_fallback(q)

    model = (
        os.environ.get("ULTRON_GEMINI_TOOL_MODEL", "gemini-3-flash-preview").strip()
    ).removeprefix("models/")
    prompt = (
        "Answer in 1 to 3 concise spoken sentences (no markdown or asterisks). "
        "Include brief source title or domain if helpful.\n\nQuery: " + q
    )

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": 12000})
        for candidate in ("gemini-2.5-flash", model, "gemini-2.5-flash-lite"):
            try:
                resp = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                        max_output_tokens=300,
                        temperature=0.2,
                    ),
                )
                txt = (getattr(resp, "text", None) or "").strip()
                if txt:
                    return txt
            except Exception:
                continue
    except Exception:
        pass

    return _ddg_fallback(q)
