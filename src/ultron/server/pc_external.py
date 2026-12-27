"""External App & GUI Control Engine for Ultron (Windows 11).

Window management + UI Automation (Accessibility Tree first via desktop_control)
+ Vision-guided mouse/keyboard fallback via google-genai + pyautogui.
"""

from __future__ import annotations

import ctypes
import gc
import io
import json
import os
import re
import threading
import time
from typing import Any

ABORT_EVENT = threading.Event()

_S = {"type": "string"}
_I = {"type": "integer"}


def _fn(name: str, desc: str, props: dict[str, Any], req: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                **({"required": req} if req else {}),
            },
        },
    }


TOOLS = [
    _fn(
        "gui_windows",
        "Control Windows apps/windows: action='list'|'launch'|'focus'|'minimize'|'maximize'|'snap_left'|'snap_right'|'close'.",
        {"action": _S, "app": _S},
        ["action"],
    ),
    _fn(
        "gui_uia",
        "Accessibility-tree UI control (fast & exact): action='inspect'|'click'|'type', app, target, text, id.",
        {"action": _S, "app": _S, "target": _S, "text": _S, "id": _I},
        ["action"],
    ),
    _fn(
        "gui_vision_input",
        "Mouse/keyboard & vision fallback: action='click'|'double_click'|'right_click'|'move'|'scroll'|'drag'|'type'|'hotkey'|'find_and_click', x, y, dx, dy, text, keys, target.",
        {"action": _S, "x": _I, "y": _I, "dx": _I, "dy": _I, "text": _S, "keys": _S, "target": _S},
        ["action"],
    ),
    _fn(
        "gui_clipboard_media",
        "Clipboard & media/Spotify: action='clip_read'|'clip_write'|'play_pause'|'next'|'previous'|'stop'|'spotify_play'|'spotify_status', text, query.",
        {"action": _S, "text": _S, "query": _S},
        ["action"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}


def _vision_locate(target: str) -> tuple[int, int] | None:
    """Capture downscaled active screen and ask Gemini for normalized (x, y) on 1000x1000 grid."""
    from PIL import ImageGrab
    from google import genai
    from google.genai import types
    from ultron.server import gemini_collaborator

    key = gemini_collaborator._gemini_key()
    if not key:
        return None
    img = None
    buf = None
    try:
        img = ImageGrab.grab()
        w, h = img.size
        thumb = img.copy()
        thumb.thumbnail((1280, 1280))
        buf = io.BytesIO()
        thumb.convert("RGB").save(buf, "JPEG", quality=75)
        client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        mdl = os.environ.get("ULTRON_GEMINI_TOOL_MODEL", "gemini-3-flash-preview").strip().removeprefix("models/")
        resp = client.models.generate_content(
            model=mdl,
            contents=[
                types.Part.from_text(
                    text=f"Locate the UI element '{target}'. Reply ONLY with JSON {{\"x\": int, \"y\": int}} in 0..1000 normalized screen coordinates."
                ),
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"),
            ],
            config=types.GenerateContentConfig(max_output_tokens=60, temperature=0.0),
        )
        raw = (getattr(resp, "text", None) or "").strip()
        m = re.search(r"\{[^{}]*\}", raw)
        if not m:
            return None
        pt = json.loads(m.group(0))
        nx, ny = int(pt["x"]), int(pt["y"])
        return round(nx * w / 1000), round(ny * h / 1000)
    except Exception:
        return None
    finally:
        del img, buf
        gc.collect()


def run(name: str, args: dict[str, Any], said: str = "") -> Any:
    if ABORT_EVENT.is_set():
        return "Aborted by panic hotkey."

    if name == "gui_windows":
        from ultron.server import assistant_tools, desktop_control, pc_control

        act = str(args.get("action", "list")).lower().strip()
        app = str(args.get("app", "")).strip()
        if act == "list":
            fg, wins = assistant_tools._visible_windows(15)
            return {"foreground": fg, "windows": [t for _, t in wins]}
        if act == "launch":
            return pc_control.run("open_app", {"name": app}, said)
        if act == "close":
            return pc_control.run("close_app", {"name": app}, said or "now")
        if act == "focus":
            hwnd = desktop_control.app_window(app) or desktop_control._find_hwnd(app.lower(), app.lower())
            if not hwnd:
                return f"No open window matching {app}."
            desktop_control.focus(hwnd)
            return f"Focused {app}."
        key_map = {
            "minimize": "win+down",
            "maximize": "win+up",
            "snap_left": "win+left",
            "snap_right": "win+right",
        }
        if act in key_map:
            if app:
                hwnd = desktop_control.app_window(app)
                if hwnd:
                    desktop_control.focus(hwnd)
                    time.sleep(0.1)
            desktop_control.press(key_map[act])
            return f"Window {act} applied."
        return f"Unknown gui_windows action: {act}"

    if name == "gui_uia":
        from ultron.server import desktop_control

        act = str(args.get("action", "inspect")).lower().strip()
        app = str(args.get("app", "")).strip()
        if act == "inspect":
            return desktop_control.run("desktop_elements", {"app": app}, said)
        if act == "click":
            return desktop_control.run(
                "desktop_click",
                {"app": app, "target": str(args.get("target", "")), "id": args.get("id")},
                said,
            )
        if act == "type":
            return desktop_control.run(
                "desktop_type",
                {"app": app, "text": str(args.get("text", "")), "field": str(args.get("target", "")), "id": args.get("id")},
                said,
            )
        return f"Unknown gui_uia action: {act}"

    if name == "gui_vision_input":
        import pyautogui
        from ultron.server import desktop_control

        pyautogui.FAILSAFE = True
        act = str(args.get("action", "")).lower().strip()
        x, y = int(args.get("x") or 0), int(args.get("y") or 0)
        if act == "find_and_click":
            target = str(args.get("target", "")).strip()
            coords = _vision_locate(target)
            if not coords:
                return f"Could not locate '{target}' on screen."
            pyautogui.click(coords[0], coords[1])
            return f"Clicked '{target}' at ({coords[0]}, {coords[1]})."
        if act == "click":
            pyautogui.click(x, y)
            return f"Clicked ({x}, {y})."
        if act == "double_click":
            pyautogui.doubleClick(x, y)
            return f"Double-clicked ({x}, {y})."
        if act == "right_click":
            pyautogui.rightClick(x, y)
            return f"Right-clicked ({x}, {y})."
        if act == "move":
            pyautogui.moveTo(x, y)
            return f"Moved cursor to ({x}, {y})."
        if act == "scroll":
            pyautogui.scroll(int(args.get("dy") or -300))
            return "Scrolled."
        if act == "drag":
            pyautogui.moveTo(x, y)
            pyautogui.dragRel(int(args.get("dx") or 0), int(args.get("dy") or 0), duration=0.25)
            return "Dragged."
        if act == "type":
            txt = str(args.get("text", ""))
            pyautogui.write(txt, interval=0.01)
            return f"Typed {len(txt)} chars."
        if act == "hotkey":
            keys = str(args.get("keys", "")).strip()
            desktop_control.press(keys)
            return f"Pressed {keys}."
        return f"Unknown gui_vision_input action: {act}"

    if name == "gui_clipboard_media":
        from ultron.server import assistant_tools, pc_control

        act = str(args.get("action", "clip_read")).lower().strip()
        if act == "clip_read":
            return pc_control.run("clipboard_tool", {"action": "read"}, said)
        if act == "clip_write":
            return pc_control.run("clipboard_tool", {"action": "write", "text": str(args.get("text", ""))}, said)
        if act in ("play_pause", "next", "previous", "stop"):
            return assistant_tools.run("media_control", {"action": act}, said)
        if act == "spotify_play":
            return pc_control.run("spotify_control", {"action": "play", "query": str(args.get("query", ""))}, said)
        if act == "spotify_status":
            return pc_control.run("spotify_control", {"action": "now_playing"}, said)
        return f"Unknown gui_clipboard_media action: {act}"

    return f"Unknown external GUI tool {name}"
