"""One-command deterministic smart routines: Gaming Mode, Study Mode, Focus Reset."""

from __future__ import annotations

import os


def run_routine(name: str, dry_run: bool = False) -> str:
    mode = name.lower().strip()
    from ultron.server import assistant_tools, pc_control

    if "gaming" in mode:
        if dry_run:
            return "Dry-run: would enable Focus Assist, unload Ollama (keep_alive=0), and launch Steam."
        pc_control.run("focus_assist", {"on": True, "gaming_prep": True}, "gaming mode")
        steam = os.path.expandvars(r"%ProgramFiles(x86)%\Steam\Steam.exe")
        if os.path.exists(steam):
            pc_control.open_path(steam)
        else:
            pc_control.run("open_app", {"name": "steam"}, "open steam")
        assistant_tools._telegram("Gaming Mode active: Ollama unloaded, notifications muted, Steam launched.")
        return "Gaming mode engaged—memory cleared, notifications muted, Steam up."

    if "study" in mode:
        if dry_run:
            return "Dry-run: would enable Focus Assist, open VS Code, and start lo-fi focus playlist on Spotify."
        pc_control.run("focus_assist", {"on": True, "gaming_prep": False}, "study mode")
        pc_control.run("open_app", {"name": "vs code"}, "open vs code")
        pc_control.run("spotify_control", {"action": "play", "query": "lofi beats"}, "play lofi")
        return "Study mode active—notifications muted, VS Code open, and lo-fi queued on Spotify."

    if "focus reset" in mode or "reset" in mode:
        if dry_run:
            return "Dry-run: would pause media, show clean desktop, and disable Focus Assist."
        assistant_tools.run("media_control", {"action": "stop"}, "stop media")
        from ultron.server.desktop_control import press

        press("win+d")
        pc_control.run("focus_assist", {"on": False}, "focus reset")
        return "Focus reset complete—media stopped and desktop cleared, sir."

    return f"Unknown routine: {name}"
