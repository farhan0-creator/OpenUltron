"""Ultron PC control (Windows): open/close apps, system status, temp cleanup,
startup apps.

Safety model (OWASP LLM06 "excessive agency"): read-only and low-risk actions
run directly. Anything that closes, deletes or changes settings is only
*prepared* here and returned as {"confirm": ...}; the brain holds it and runs
``execute()`` only after the user's next message is a clear yes. Websites the
user didn't name themselves also need a yes, so injected text can't use the
browser to leak data to an attacker's URL.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus, urlparse

import psutil

from ultron.core.utils import open_path

_MAC = sys.platform == "darwin"

# site -> when open_website last opened it. ponytail: time only; a tab closed
# within 3 minutes is "still open" until then.
_OPENED: dict[str, float] = {}


def _running(app: str) -> int | None:
    try:
        from ultron.server.desktop_control import app_window
    except Exception:  # not on Windows
        return None
    return app_window(app)


def _switch_to_tab(site: str) -> bool:
    try:
        from ultron.server.desktop_control import switch_to_tab
    except Exception:  # not on Windows
        return False
    return switch_to_tab(site)


def _showing(site: str) -> bool:
    """A window of the user's (not Ultron's) already shows this site, e.g. "GitHub - Edge"."""
    try:
        from ultron.server.desktop_control import _HWNDS, _find_hwnd
    except Exception:  # not on Windows
        return False
    name = site.split(".")[0]
    _HWNDS.pop(name, None)  # the tab may have changed since: look again
    return len(name) > 2 and _find_hwnd(name, name) is not None


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open/launch an app on the user's PC by name (e.g. Chrome, Edge, Notepad, VS Code, Spotify, Calculator, File Explorer, Settings).",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_website",
            "description": (
                "Open a website in the USER'S OWN everyday browser (Edge/Chrome, where they are signed in), or search "
                "Google when given plain words. To read or click on that page afterwards, use desktop_elements and "
                "desktop_click with app 'Edge' (or 'Chrome'). Never call this again for a site already open."
            ),
            "parameters": {
                "type": "object",
                "properties": {"url_or_search": {"type": "string"}},
                "required": ["url_or_search"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_status",
            "description": "Current CPU, RAM and disk usage plus the apps using the most memory/CPU.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_app",
            "description": "Close a running app by name (asks the user to confirm first; unsaved work may be lost).",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clean_temp_files",
            "description": "Free disk space by deleting temporary files older than a day (shows the size and asks the user to confirm first).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "startup_apps",
            "description": "List apps that start automatically with Windows and whether each is enabled.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_startup_app",
            "description": "Enable or disable an app starting with Windows (asks the user to confirm first).",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "enabled": {"type": "boolean"},
                },
                "required": ["name", "enabled"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "spotify_control",
            "description": "Control Spotify on the user's PC: open, play (optional song/artist query), pause, resume, next, previous, like, shuffle, or repeat.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "open",
                            "play",
                            "pause",
                            "resume",
                            "next",
                            "previous",
                            "like",
                            "shuffle",
                            "repeat",
                        ],
                    },
                    "query": {
                        "type": "string",
                        "description": "Song, artist, or playlist name when action is 'play'.",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pc_command",
            "description": "Run any Windows PowerShell command on the user's PC (create/delete files, install/uninstall apps, manage tasks/services) ONLY after the user confirms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "PowerShell command to execute.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Short plain-English description of what the command will do.",
                    },
                },
                "required": ["command", "summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_phone",
            "description": "Place a phone call via Windows Phone Link (requires iPhone/Android paired with Phone Link). Asks confirmation first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "Phone number to dial, or contact name to look up in Phone Link.",
                    }
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "resource_guard",
            "description": "Inspect live RAM, Ollama VRAM/RAM usage, and top memory-hogging processes, or optimize for gaming by unloading local AI models.",
            "parameters": {
                "type": "object",
                "properties": {
                    "optimize": {
                        "type": "boolean",
                        "description": "True to unload local Ollama models from RAM/VRAM for gaming.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_processes_windows",
            "description": "List the active foreground app, open visible windows, and top RAM-consuming processes (MB).",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clipboard_tool",
            "description": "Manage Windows clipboard: action='read', 'write' (with text), 'undo' (restore previous), or 'clear'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["read", "write", "undo", "clear"]},
                    "text": {"type": "string"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_health",
            "description": "Full diagnostics (system_monitor): CPU %, RAM used/free, top 5 RAM processes (MB), Ollama loaded models, uptime, and internet ping check.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_monitor",
            "description": "Live system monitor: CPU %, RAM used/free (GB), top 5 RAM processes (MB), and Ollama model status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "focus_assist",
            "description": "Toggle Windows Do-Not-Disturb / Focus Assist notifications (on=true/false) and optionally free RAM for gaming.",
            "parameters": {
                "type": "object",
                "properties": {
                    "on": {"type": "boolean"},
                    "gaming_prep": {"type": "boolean"},
                },
                "required": ["on"],
            },
        },
    },
]
NAMES = {t["function"]["name"] for t in TOOLS}

# Never offered for closing: killing these breaks Windows or Ultron itself.
_PROTECTED = {
    "system",
    "registry",
    "smss",
    "csrss",
    "wininit",
    "winlogon",
    "services",
    "lsass",
    "svchost",
    "dwm",
    "explorer",
    "fontdrvhost",
    "sihost",
    "ctfmon",
    "conhost",
    "audiodg",
    "memory compression",
    "python",
    "pythonw",
    "node",
    "uv",
    "ollama",
    "ollama app",
    "llama-server",
    "ultron",
    "msmpeng",
}

_ALIASES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "msedge",
    "microsoft edge": "msedge",
    "notepad": "notepad",
    "calculator": "calc",
    "calc": "calc",
    "paint": "mspaint",
    "file explorer": "explorer",
    "explorer": "explorer",
    "files": "explorer",
    "settings": "ms-settings:",
    "task manager": "taskmgr",
    "terminal": "wt",
    "cmd": "cmd",
    "command prompt": "cmd",
    "powershell": "powershell",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "control panel": "control",
    "spotify": os.path.expandvars(r"%APPDATA%\Spotify\Spotify.exe"),
    "antigravity": os.path.expandvars(r"%LOCALAPPDATA%\Programs\antigravity\Antigravity.exe"),
    "anti gravity": os.path.expandvars(r"%LOCALAPPDATA%\Programs\antigravity\Antigravity.exe"),
}


# -- helpers -------------------------------------------------------------------


def _app_dirs() -> list[Path]:
    """Where macOS keeps apps: the Start Menu's equivalent."""
    return [
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/Applications/Utilities"),
        Path.home() / "Applications",
    ]


def _start_menu_shortcuts() -> dict[str, Path]:
    """App name -> what opens it: Start Menu shortcuts on Windows, installed apps on macOS."""
    if _MAC:
        # One level only: an .app bundle nests its own helper apps.
        found: dict[str, Path] = {}
        for root in _app_dirs():
            for app in root.glob("*.app"):
                found.setdefault(app.stem.lower(), app)
        return found
    roots = [
        Path(os.environ.get("ProgramData", r"C:\ProgramData"))
        / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
    ]
    found: dict[str, Path] = {}
    for root in roots:
        if root.exists():
            for lnk in root.rglob("*.lnk"):
                found.setdefault(lnk.stem.lower(), lnk)
    return found


def _match_processes(name: str) -> list[psutil.Process]:
    """Running user apps whose exe or friendly name matches *name*."""
    from ultron.server.app_tracker import _NAMES

    want = name.lower().strip().removesuffix(".exe")
    exe_targets = {k for k, v in _NAMES.items() if want in v.lower() or want == k}
    exe_targets.add(_ALIASES.get(want, want))
    me = os.getpid()
    try:
        parent = psutil.Process(me).ppid()
    except psutil.Error:
        parent = -1
    procs = []
    for p in psutil.process_iter(["name", "username", "cmdline"]):
        if p.pid in (me, parent):
            continue
        exe = (p.info["name"] or "").lower().removesuffix(".exe")
        if exe in _PROTECTED or not p.info.get("username"):
            continue
        cmd = " ".join(p.info.get("cmdline") or []).lower()
        if "ultron.ultron_desktop" in cmd or "ultron.cli serve" in cmd or "ultron_call_server" in cmd:
            continue
        if exe in exe_targets or (len(want) >= 4 and want in exe):
            procs.append(p)
    return procs


def _dir_size(path: Path, older_than: float) -> tuple[int, int]:
    size = count = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                st = os.stat(os.path.join(root, f))
                if st.st_mtime < older_than:
                    size += st.st_size
                    count += 1
            except OSError:
                pass
    return size, count


def _temp_dirs() -> list[Path]:
    dirs = [Path(os.environ.get("TEMP", "")), Path(r"C:\Windows\Temp")]
    return [d for d in dict.fromkeys(dirs) if str(d) and d.exists()]


_RUN_KEYS = [
    ("HKCU", r"Software\Microsoft\Windows\CurrentVersion\Run"),
    ("HKLM", r"Software\Microsoft\Windows\CurrentVersion\Run"),
]
_APPROVED = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"


def _startup_entries() -> list[dict[str, Any]]:
    import winreg

    out = []
    for hive_name, key in _RUN_KEYS:
        hive = (
            winreg.HKEY_CURRENT_USER
            if hive_name == "HKCU"
            else winreg.HKEY_LOCAL_MACHINE
        )
        try:
            with winreg.OpenKey(hive, key) as k:
                i = 0
                while True:
                    try:
                        name, _cmd, _ = winreg.EnumValue(k, i)
                    except OSError:
                        break
                    i += 1
                    enabled = True
                    try:  # Task Manager's on/off flag: first byte 0x03 = disabled
                        with winreg.OpenKey(hive, _APPROVED) as a:
                            enabled = winreg.QueryValueEx(a, name)[0][0] != 3
                    except OSError:
                        pass
                    out.append({"name": name, "enabled": enabled, "scope": hive_name})
        except OSError:
            pass
    return out


# -- tools (called by the brain) ------------------------------------------------


def run(name: str, args: dict[str, Any], said: str) -> Any:
    """Run a tool. Returns a result, or {"confirm": text, "action": ..., "args": ...}."""
    if name == "open_app":
        target = str(args.get("name", "")).strip()
        # "the Edge browser", "Calculator app" -> "edge", "calculator"
        key = re.sub(
            r"^(the|my)\s+|\s+(browser|app|application|program)$", "", target.lower()
        ).strip()
        # Already open? Bring it forward rather than start one more copy each time.
        if not re.search(r"\bnew\b|\banother\b", said, re.I) and (
            hwnd := _running(key)
        ):
            from ultron.server.desktop_control import focus

            focus(hwnd)
            return f"{target} was already open; I brought it to the front."
        if key in _ALIASES and not _MAC:  # the list holds Windows targets
            open_path(_ALIASES[key])  # a fixed allow-list target
            return f"Opened {target}."
        norm_key = re.sub(r"[\s\-]+", "", key)
        for ak, av in _ALIASES.items():
            if re.sub(r"[\s\-]+", "", ak) == norm_key and not _MAC:
                open_path(av)
                return f"Opened {target}."
        lnks = _start_menu_shortcuts()
        hit = lnks.get(key)
        if hit is None:
            partial = [
                p
                for n, p in lnks.items()
                if key in n or norm_key in re.sub(r"[\s\-]+", "", n)
            ]
            if _MAC:  # whole words first, then the shortest name: "codex" -> Codex, not CodexBar
                partial.sort(
                    key=lambda p: (
                        not re.search(rf"\b{re.escape(key)}\b", p.stem.lower()),
                        len(p.stem),
                    )
                )
            hit = partial[0] if partial else None
        if hit:
            open_path(str(hit))  # noqa: S606 -- a Start Menu shortcut / installed app
            return f"Opened {hit.stem}."
        return f"I couldn't find an app called {target} on this PC."

    if name == "open_website":
        raw = str(args.get("url_or_search", "")).strip()[:300]
        if not raw:
            return "Nothing to open."
        looks_url = "." in raw.split()[0] and " " not in raw
        if not looks_url:
            webbrowser.open(f"https://www.google.com/search?q={quote_plus(raw)}")
            return f"Searching Google for {raw}."
        url = raw if raw.startswith(("http://", "https://")) else f"https://{raw}"
        host = (urlparse(url).hostname or "").lower()
        if urlparse(url).scheme not in ("http", "https") or not host:
            return "That isn't a web address I can open."
        base = host.removeprefix("www.")
        # The site in a tab already (any browser window): switch to it, no new tab.
        # Only for the bare site: "github.com/x/y" may be another page of it.
        if urlparse(url).path in ("", "/") and _switch_to_tab(base):
            return f"{host} was already open; I switched to its tab."
        if time.monotonic() - _OPENED.get(base, -1e9) < 180 or _showing(
            base
        ):  # no duplicate tabs
            return (
                f"{host} is already open in the user's browser. Use desktop_elements and "
                "desktop_click with app 'Edge' to read or click on it."
            )
        if base.split(".")[0] in said.lower() or base in said.lower():
            webbrowser.open(url)
            _OPENED[base] = time.monotonic()
            return f"Opened {host}."
        # Not named by the user: could be injected (data exfiltration via URL).
        return {
            "confirm": f"I'd like to open {host}. Say yes to open it, or cancel.",
            "action": "open_url",
            "args": {"url": url},
        }

    if name == "system_status":
        disk = shutil.disk_usage("C:\\")
        mem = psutil.virtual_memory()
        # ponytail: rank by memory only; timing CPU per process took ~10 s on
        # this laptop. Overall CPU % is still reported.
        heavy: dict[str, float] = {}
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                n = (p.info["name"] or "?").removesuffix(".exe")
                heavy[n] = heavy.get(n, 0.0) + p.info["memory_info"].rss / 2**20
            except (psutil.Error, AttributeError):
                pass
        top = sorted(heavy.items(), key=lambda kv: -kv[1])[:6]
        return {
            "cpu_pct": psutil.cpu_percent(0.3),
            "ram_used_pct": mem.percent,
            "ram_free_gb": round(mem.available / 2**30, 1),
            "disk_c_free_gb": round(disk.free / 2**30, 1),
            "disk_c_used_pct": round(disk.used / disk.total * 100),
            "top_apps_by_memory": [{"app": n, "ram_mb": round(m)} for n, m in top],
        }

    if name == "close_app":
        from ultron.server import ultron_persona

        target = str(args.get("name", "")).strip()
        if ultron_persona.is_self_target_verb(target):
            return ultron_persona.self_preservation_reply()
        procs = _match_processes(target)
        if not procs:
            return f"{target} isn't running (or it's protected so I won't kill it)."
        exe = procs[0].info["name"].removesuffix(".exe")
        # Require explicit confirmation gate for close_app (never let casual "now" bypass it).
        return {
            "confirm": f"Close {exe} ({len(procs)} process{'es' if len(procs) > 1 else ''})? Unsaved work will be lost. Say yes to confirm or no to cancel.",
            "action": "close_app",
            "args": {"name": target},
        }

    if name == "clean_temp_files":
        cutoff = time.time() - 86400
        total = count = 0
        for d in _temp_dirs():
            s, c = _dir_size(d, cutoff)
            total, count = total + s, count + c
        if not count:
            return "There are no old temp files to clean."
        return {
            "confirm": f"I can delete {count} temp files older than a day, freeing about {total / 2**20:.0f} MB. "
            "Say yes to clean them, or cancel.",
            "action": "clean_temp",
            "args": {},
        }

    if name == "startup_apps":
        return {"startup_apps": _startup_entries()}

    if name == "set_startup_app":
        target = str(args.get("name", "")).strip().lower()
        enable = bool(args.get("enabled"))
        hit = next(
            (e for e in _startup_entries() if target and target in e["name"].lower()),
            None,
        )
        if hit is None:
            return f"No startup app matches {target}."
        if hit["scope"] == "HKLM":
            return f"{hit['name']} is set for all users; changing it needs administrator rights, so use Task Manager > Startup apps."
        verb = "enable" if enable else "disable"
        return {
            "confirm": f"I'm about to {verb} {hit['name']} starting with Windows. Say yes to confirm, or cancel.",
            "action": "set_startup",
            "args": {"name": hit["name"], "enabled": enable},
        }

    if name == "spotify_control":
        action = str(args.get("action", "open")).strip().lower()
        query = str(args.get("query", "")).strip()
        if action in ("now_playing", "current", "current_track", "status"):
            from ultron.server.assistant_tools import _visible_windows

            _, wins = _visible_windows(20)
            sp = next(
                (t for _, t in wins if "spotify" in t.lower() or " - " in t),
                None,
            )
            hwnd = _running("spotify")
            if not hwnd:
                return "Spotify isn't open right now."
            import ctypes

            buf = ctypes.create_unicode_buffer(256)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
            title = buf.value.strip()
            if title and title.lower() not in ("spotify", "spotify free", "spotify premium"):
                return f"Currently playing on Spotify: {title}."
            return sp or "Spotify is open (paused or idle)."
        if action == "open":
            return run("open_app", {"name": "spotify"}, said)
        if action == "play" and query:
            open_path(f"spotify:search:{quote_plus(query)}")
            return f"Opened Spotify search for {query}."
        if action in ("play", "pause", "resume", "next", "previous"):
            from ultron.server import assistant_tools

            vk_action = (
                "play_pause" if action in ("play", "pause", "resume") else action
            )
            return assistant_tools.run("media_control", {"action": vk_action}, said)
        if action in ("like", "shuffle", "repeat"):
            hwnd = _running("spotify")
            if not hwnd:
                return "Spotify isn't open right now."
            from ultron.server.desktop_control import focus, press

            focus(hwnd)
            keys = {"like": "alt+shift+b", "shuffle": "ctrl+s", "repeat": "ctrl+r"}[
                action
            ]
            press(keys)
            return f"Done: Spotify {action}."
        return f"Unknown Spotify action: {action}."

    if name == "pc_command":
        if not said.strip():
            return "PC commands require a direct order from the user."
        cmd = str(args.get("command", "")).strip()
        summary = str(args.get("summary", "")).strip() or cmd[:100]
        if not cmd:
            return "No command provided."
        if re.search(r"\b(ultron\.exe|start\s+ultron\.cmd|ultron_desktop|ultron_brain)\b", cmd, re.I):
            return "Blocked: recursive Ultron launch inside pc_command is not allowed."
        return {
            "confirm": f"I'm about to {summary}. Say yes to run it, or cancel.",
            "action": "pc_command",
            "args": {"command": cmd, "summary": summary},
        }

    if name == "call_phone":
        if not said.strip():
            return "Phone calls require a direct order from the user."
        target = str(args.get("target", "")).strip()
        if not target:
            return "Who or what number should I call?"
        low_t = target.lower()
        if low_t in ("me", "myself", "my phone", "my iphone", "ultron", "owner", "sir"):
            return _initiate_self_call(reason="Ultron Live Call", summary=said.strip()[:240])
        digits = re.sub(r"[^+\d]", "", target)
        if len(digits) >= 3:
            if len(re.sub(r"\D", "", digits)) < 3:
                return f"Invalid phone number: {target!r}."
            return {
                "confirm": f"I'm about to dial {target} via Windows Phone Link. Say yes to call, or cancel.",
                "action": "call_phone",
                "args": {"uri": f"tel:{digits}", "target": target},
            }
        return {
            "confirm": f"I'll open Phone Link so you can call {target} (make sure your phone is paired in Phone Link). Say yes to open it, or cancel.",
            "action": "call_phone",
            "args": {"uri": "ms-phone:", "target": target},
        }

    if name == "resource_guard":
        import httpx

        unloaded: list[str] = []
        if args.get("optimize"):
            local_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip(
                "/"
            )
            try:
                ps = httpx.get(f"{local_url}/api/ps", timeout=3).json().get(
                    "models", []
                )
                for m in ps:
                    mname = m.get("name") or m.get("model")
                    if mname:
                        httpx.post(
                            f"{local_url}/api/generate",
                            json={"model": mname, "keep_alive": 0},
                            timeout=5,
                        )
                        unloaded.append(mname)
            except Exception:
                pass
        vm = psutil.virtual_memory()
        top: dict[str, float] = {}
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                mb = p.info["memory_info"].rss / 2**20
                n = (p.info["name"] or "?").removesuffix(".exe")
                top[n] = top.get(n, 0.0) + mb
            except (psutil.Error, TypeError, AttributeError):
                pass
        top_list = [
            {"app": n, "ram_mb": round(m)}
            for n, m in sorted(top.items(), key=lambda kv: -kv[1])[:6]
        ]
        return {
            "ram_used_gb": round((vm.total - vm.available) / 2**30, 1),
            "ram_total_gb": round(vm.total / 2**30, 1),
            "ram_free_gb": round(vm.available / 2**30, 1),
            "ram_used_pct": round(vm.percent, 1),
            "unloaded_models": unloaded,
            "top_ram_apps": top_list,
        }

    if name == "inspect_processes_windows":
        from ultron.server.assistant_tools import _visible_windows

        fg, wins = _visible_windows(12)
        res = run("resource_guard", {"optimize": False}, said)
        return {
            "foreground": fg or "none",
            "open_windows": [t for _, t in wins],
            "ram_used_gb": res["ram_used_gb"],
            "ram_free_gb": res["ram_free_gb"],
            "ram_used_pct": res["ram_used_pct"],
            "top_ram_apps": res["top_ram_apps"],
        }

    if name == "clipboard_tool":
        import subprocess
        from ultron.server import assistant_tools

        act = str(args.get("action", "read")).lower().strip()
        hist = getattr(assistant_tools, "_CLIP_HISTORY", None)
        if hist is None:
            hist = []
            assistant_tools._CLIP_HISTORY = hist
        if act == "read":
            txt = assistant_tools._clipboard()[:1500]
            return txt or "Clipboard is empty."
        if act == "clear":
            prev = assistant_tools._clipboard()
            if prev:
                hist.append(prev)
            subprocess.run(["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $null"], capture_output=True, timeout=4)
            return "Clipboard cleared."
        if act == "write":
            val = str(args.get("text", ""))
            prev = assistant_tools._clipboard()
            if prev:
                hist.append(prev)
            subprocess.run(["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"], input=val, text=True, capture_output=True, timeout=4)
            return "Copied text to clipboard."
        if act == "undo":
            if not hist:
                return "No previous clipboard entry to restore."
            prev = hist.pop()
            subprocess.run(["powershell", "-NoProfile", "-Command", "Set-Clipboard -Value $input"], input=prev, text=True, capture_output=True, timeout=4)
            return "Restored previous clipboard entry."
        return f"Unknown clipboard action: {act}."

    if name in ("system_health", "system_monitor"):
        import httpx
        import socket

        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=0.2)
        uptime_hrs = round((time.time() - psutil.boot_time()) / 3600, 1)
        top_ram = run("resource_guard", {"optimize": False}, said)["top_ram_apps"][:5]
        models: list[str] = []
        local_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        try:
            ps = httpx.get(f"{local_url}/api/ps", timeout=2).json().get("models", [])
            models = [str(m.get("name") or m.get("model")) for m in ps if m.get("name") or m.get("model")]
        except Exception:
            pass
        net_ok = False
        try:
            with socket.create_connection(("1.1.1.1", 53), timeout=1.5):
                net_ok = True
        except OSError:
            pass
        return {
            "cpu_pct": cpu,
            "ram_used_gb": round((vm.total - vm.available) / 2**30, 1),
            "ram_total_gb": round(vm.total / 2**30, 1),
            "ram_free_gb": round(vm.available / 2**30, 1),
            "ram_used_pct": round(vm.percent, 1),
            "ollama_loaded": models,
            "top_ram_apps": top_ram,
            "uptime_hours": uptime_hrs,
            "internet_ok": net_ok,
        }

    if name == "focus_assist":
        import subprocess

        on = bool(args.get("on", True))
        # Toggle Windows Quiet Hours / Focus Assist notification toast suppression in HKCU
        val = 1 if on else 0
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"New-Item -Path 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Notifications\\Settings' -Force | Out-Null; "
                f"Set-ItemProperty -Path 'HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Notifications\\Settings' -Name 'NOC_GLOBAL_SETTING_TOASTS_ENABLED' -Value {0 if on else 1}",
            ],
            capture_output=True,
            timeout=5,
        )
        msg = f"Do-Not-Disturb {'enabled' if on else 'disabled'}."
        if on and args.get("gaming_prep"):
            res = run("resource_guard", {"optimize": True}, said)
            msg += f" Freed local models; {res['ram_free_gb']} GB RAM free."
        return msg

    return f"Unknown PC tool {name}"


def _initiate_self_call(reason: str = "Ultron Live Call", summary: str = "") -> str:
    """Ring the owner's phone via ntfy_caller + Telegram backup (bypasses cooldown for explicit calls)."""
    import asyncio
    from ultron.server import ntfy_caller

    try:
        try:
            asyncio.get_running_loop()
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                res = pool.submit(
                    lambda: asyncio.run(
                        ntfy_caller.initiate_ultron_call(
                            reason=reason,
                            summary=summary or "Sir, you requested a live Ultron call.",
                            urgent=True,
                            cooldown_s=0,
                        )
                    )
                ).result(timeout=20)
        except RuntimeError:
            res = asyncio.run(
                ntfy_caller.initiate_ultron_call(
                    reason=reason,
                    summary=summary or "Sir, you requested a live Ultron call.",
                    urgent=True,
                    cooldown_s=0,
                )
            )
    except Exception as exc:
        return f"Call initiation failed ({type(exc).__name__}): {exc}"

    if res.get("ok"):
        channels = [c for c, ok in (("ntfy", res.get("ntfy_sent")), ("Telegram", res.get("telegram_sent"))) if ok]
        return f"Ringing you now via {' + '.join(channels)} (link expires in 120s)."
    return f"Call failed to deliver: {res.get('error') or 'no channel configured'}."


def execute(action: str, args: dict[str, Any]) -> str:
    """Run a user-approved action prepared by run()."""
    if action == "open_url":
        webbrowser.open(args["url"])
        return f"Opened {urlparse(args['url']).hostname}."

    if action == "close_app":
        procs = _match_processes(args["name"])
        total = len(procs)
        for p in procs:
            try:
                p.terminate()
            except psutil.Error:
                pass
        gone, alive = psutil.wait_procs(procs, timeout=5)
        for p in alive:
            try:
                p.kill()
            except psutil.Error:
                pass
        if alive:
            gone2, alive = psutil.wait_procs(alive, timeout=2)
            closed_count = len(gone) + len(gone2)
        else:
            closed_count = len(gone)
        return (
            f"Closed {args['name']} ({closed_count}/{total} processes terminated, 0 remaining)."
            if not alive
            else f"Closed {closed_count}/{total} {args['name']} processes; {len(alive)} protected/elevated remaining."
        )

    if action == "clean_temp":
        cutoff = time.time() - 86400
        freed = deleted = 0
        for d in _temp_dirs():
            for root, _dirs, files in os.walk(d):
                for f in files:
                    path = os.path.join(root, f)
                    try:
                        st = os.stat(path)
                        if st.st_mtime < cutoff:
                            os.remove(path)
                            freed += st.st_size
                            deleted += 1
                    except OSError:
                        pass  # in use or protected: skip
        return f"Done. Deleted {deleted} temp files and freed about {freed / 2**20:.0f} MB. Files in use were skipped."

    if action == "set_startup":
        import winreg

        flag = (b"\x02" if args["enabled"] else b"\x03") + b"\x00" * 11
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _APPROVED) as k:
            winreg.SetValueEx(k, args["name"], 0, winreg.REG_BINARY, flag)
        return f"{args['name']} will {'now' if args['enabled'] else 'no longer'} start with Windows."

    if action == "pc_command":
        import subprocess

        r = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                args["command"],
            ],
            capture_output=True,
            text=True,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = (r.stdout or r.stderr or "").strip()
        if r.returncode == 0:
            return out[:400] if out else f"Done: {args.get('summary', 'command ran')}."
        return f"Command failed (exit {r.returncode}): {out[:300]}"

    if action == "call_phone":
        from ultron.server import assistant_tools

        uri = str(args.get("uri") or "").strip()
        target = str(args.get("target") or "target").strip()
        if not uri:
            return "Call failed: missing target URI."
        try:
            open_path(uri)
            tg_ok = False
            try:
                tg_ok = bool(
                    assistant_tools._telegram(
                        f"High-priority Ultron alert: dialing {target} via Phone Link."
                    )
                )
            except Exception:
                tg_ok = False
            suffix = " (Telegram alert sent)." if tg_ok else "."
            return f"Dialing {target} via Phone Link{suffix}"
        except Exception as exc:
            tg_ok = False
            try:
                tg_ok = bool(
                    assistant_tools._telegram(
                        f"High-priority Ultron alert (Phone Link unavailable): please call {target}."
                    )
                )
            except Exception:
                tg_ok = False
            tail = " Sent Telegram alert instead." if tg_ok else " Telegram alert also unavailable."
            return f"Phone Link unavailable ({type(exc).__name__}: {exc}).{tail}"

    return f"Unknown action {action}"


if __name__ == "__main__":  # read-only self-check
    import json

    print(json.dumps(run("system_status", {}, ""), indent=1)[:600])
    print(run("startup_apps", {}, ""))
    print(
        "chrome procs:",
        len(_match_processes("chrome")),
        "| explorer protected:",
        _match_processes("explorer") == [],
    )
    print(
        "unnamed site:",
        run(
            "open_website", {"url_or_search": "evil.example/steal?x=1"}, "open my mail"
        )["action"],
    )
