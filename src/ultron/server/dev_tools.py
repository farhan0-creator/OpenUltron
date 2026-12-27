"""Developer Mode: VS Code launcher, git status/diff summary, and Gemini terminal fixer."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ultron.core.utils import open_path

DEFAULT_REPO = Path(os.environ.get("ULTRON_DEV_REPO", r"C:\Users\Administrator\OpenUltron"))


def git_status_summary(repo: Path | None = None) -> str:
    cwd = repo or DEFAULT_REPO
    if not cwd.exists():
        return f"Repo path not found: {cwd}"
    r = subprocess.run(
        ["git", "status", "--short", "--branch"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=8,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return "Working tree clean."
    branch = lines[0].lstrip("# ").strip()
    changed = lines[1:]
    if not changed:
        return f"On {branch}. Working tree clean."
    preview = ", ".join(changed[:4]) + (f" (+{len(changed) - 4} more)" if len(changed) > 4 else "")
    return f"On {branch}: {len(changed)} changed file(s) — {preview}."


def git_diff_summary(repo: Path | None = None) -> str:
    cwd = repo or DEFAULT_REPO
    if not cwd.exists():
        return f"Repo path not found: {cwd}"
    r = subprocess.run(
        ["git", "diff", "--stat"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=8,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    out = (r.stdout or "").strip().splitlines()
    return out[-1].strip() if out else "No unstaged diff."


def fix_terminal_error() -> str:
    """Grab clipboard or active screen context and ask Gemini for the exact fix command."""
    from ultron.server import assistant_tools, gemini_collaborator

    ctx = assistant_tools._clipboard()[:1200].strip()
    if not ctx or not any(k in ctx.lower() for k in ("error", "traceback", "exception", "failed", "exit")):
        ctx = assistant_tools._read_screen_uia("terminal error")[:1200]
    if not ctx:
        return "Copy the terminal error or bring the terminal window forward, sir."
    prompt = (
        "Given this Windows/Python terminal error, reply in 1-2 short spoken sentences with the root cause "
        "and the exact fix command (never destructive without warning):\n\n" + ctx
    )
    return gemini_collaborator.consult(prompt, web_grounding=False)


def open_project_vscode(repo: Path | None = None) -> str:
    cwd = repo or DEFAULT_REPO
    try:
        subprocess.Popen(["code", str(cwd)], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return f"Opened {cwd.name} in VS Code."
    except Exception:
        open_path(str(cwd))
        return f"Opened {cwd} folder."
