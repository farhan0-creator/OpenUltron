"""Lightweight persistent SQLite memory (<5 MB) for Ultron.

Stores preferences, reminders, rolling clipboard history (last 10 non-sensitive items),
and compact user-approved facts. Queries only the top 3-5 relevant rows per turn
so system prompts stay fast and under budget.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()


def db_path() -> Path:
    base = Path(os.environ.get("OPENJARVIS_HOME") or (Path.home() / ".openjarvis"))
    base.mkdir(parents=True, exist_ok=True)
    return base / "ultron_memory.db"


def _con() -> sqlite3.Connection:
    con = sqlite3.connect(db_path(), timeout=5)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS preferences (
            k TEXT PRIMARY KEY,
            v TEXT NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            due_text TEXT NOT NULL,
            text TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS clipboard_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL UNIQUE,
            created_at REAL NOT NULL
        );
        """
    )
    return con


def set_pref(key: str, value: str) -> None:
    with _LOCK, _con() as con:
        con.execute(
            "INSERT OR REPLACE INTO preferences (k, v, updated_at) VALUES (?, ?, ?)",
            (key.strip(), value.strip(), time.time()),
        )


def get_pref(key: str, default: str = "") -> str:
    with _LOCK, _con() as con:
        row = con.execute("SELECT v FROM preferences WHERE k = ?", (key.strip(),)).fetchone()
    return row[0] if row else default


def add_reminder(due_text: str, text: str) -> int:
    with _LOCK, _con() as con:
        cur = con.execute(
            "INSERT INTO reminders (due_text, text, status, created_at) VALUES (?, ?, 'pending', ?)",
            (due_text.strip(), text.strip(), time.time()),
        )
        return int(cur.lastrowid or 0)


def list_reminders(status: str = "pending", limit: int = 5) -> list[dict[str, Any]]:
    with _LOCK, _con() as con:
        rows = con.execute(
            "SELECT id, due_text, text, status FROM reminders WHERE status = ? ORDER BY id DESC LIMIT ?",
            (status, max(1, min(limit, 20))),
        ).fetchall()
    return [{"id": r[0], "due": r[1], "text": r[2], "status": r[3]} for r in rows]


def add_clipboard(text: str) -> None:
    val = text.strip()[:2000]
    if not val:
        return
    with _LOCK, _con() as con:
        last = con.execute("SELECT text FROM clipboard_history ORDER BY id DESC LIMIT 1").fetchone()
        if last and last[0] == val:
            return
        con.execute("INSERT INTO clipboard_history (text, created_at) VALUES (?, ?)", (val, time.time()))
        con.execute(
            "DELETE FROM clipboard_history WHERE id NOT IN (SELECT id FROM clipboard_history ORDER BY id DESC LIMIT 10)"
        )


def get_clipboard_history(limit: int = 10) -> list[str]:
    with _LOCK, _con() as con:
        rows = con.execute(
            "SELECT text FROM clipboard_history ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 10)),),
        ).fetchall()
    return [r[0] for r in rows]


def add_fact(fact: str) -> None:
    clean = fact.strip()[:300]
    if not clean:
        return
    with _LOCK, _con() as con:
        con.execute(
            "INSERT OR IGNORE INTO facts (fact, created_at) VALUES (?, ?)",
            (clean, time.time()),
        )


def relevant_context(query: str, limit: int = 4) -> str:
    """Return top 3-5 relevant memory rows (~120 tokens max) for the current prompt."""
    q_words = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    snippets: list[str] = []
    with _LOCK, _con() as con:
        facts = [r[0] for r in con.execute("SELECT fact FROM facts ORDER BY id DESC LIMIT 30").fetchall()]
        rems = con.execute(
            "SELECT due_text, text FROM reminders WHERE status = 'pending' ORDER BY id DESC LIMIT 3"
        ).fetchall()
        prefs = con.execute("SELECT k, v FROM preferences ORDER BY updated_at DESC LIMIT 4").fetchall()

    scored = []
    for f in facts:
        fw = set(re.findall(r"[a-z0-9]{3,}", f.lower()))
        scored.append((len(q_words & fw), f))
    scored.sort(key=lambda x: -x[0])
    for score, f in scored[:limit]:
        if score > 0 or len(snippets) < 2:
            snippets.append(f)
    for due, txt in rems[:2]:
        snippets.append(f"Reminder ({due}): {txt}")
    if prefs and len(snippets) < limit:
        for k, v in prefs[:2]:
            snippets.append(f"Pref {k}={v}")

    if not snippets:
        return ""
    out = " | ".join(snippets[:limit])[:460]
    return f" <memory_db>{out}</memory_db>"
