"""Internal Windows 11 OS Control Engine for Ultron.

Provides structured Gemini function-calling tools for PowerShell/CMD execution,
process & service management, file system operations, hardware/settings telemetry,
and HKCU registry/startup management with a tiered safety confirmation gate.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

import psutil

_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}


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
        "os_shell",
        "Run a PowerShell or CMD command with timeout. Destructive commands require user confirmation.",
        {"shell": _S, "command": _S, "timeout": _I},
        ["command"],
    ),
    _fn(
        "os_processes",
        "Manage processes & services: action='list'|'launch'|'kill'|'restart'|'services', target, pid.",
        {"action": _S, "target": _S, "pid": _I},
        ["action"],
    ),
    _fn(
        "os_files",
        "File system control: action='read'|'write'|'edit'|'move'|'copy'|'search'|'zip'|'unzip'|'delete'|'recycle_status'|'empty_recycle_bin'.",
        {"action": _S, "path": _S, "dest": _S, "content": _S, "old": _S, "new": _S, "query": _S},
        ["action"],
    ),
    _fn(
        "os_hardware",
        "Hardware & OS settings: action='telemetry'|'volume_set'|'mute'|'brightness'|'wifi'|'power_plan'|'audio_outputs'|'lock'|'sleep'|'restart'|'shutdown'.",
        {"action": _S, "value": _I, "name": _S},
        ["action"],
    ),
    _fn(
        "os_registry_startup",
        "Registry (HKCU safe) & startup apps: action='reg_read'|'reg_write'|'startup_list'|'startup_toggle'.",
        {"action": _S, "key_path": _S, "name": _S, "value": _S, "enabled": _B},
        ["action"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}

_DESTRUCTIVE_SHELL = re.compile(
    r"\b(rm\s+-rf|del\s+/[fsq]|rmdir\s+/s|remove-item\b.*-recurse|format-volume|format\s+[a-z]:|"
    r"diskpart|bcdedit|shutdown|restart-computer|stop-computer|clear-disk|reg\s+(delete|add)\s+hk(lm|cr|u))\b",
    re.I,
)
_CRITICAL_PROCS = {
    "system", "smss", "csrss", "wininit", "services", "lsass", "svchost",
    "winlogon", "dwm", "explorer", "fontdrvhost", "registry", "memory compression",
}


def query_recycle_bin() -> dict[str, Any]:
    """Query Windows Recycle Bin item count and size safely (no modification)."""
    if os.name != "nt":
        return {"supported": False, "items": 0, "size_bytes": 0}
    import ctypes

    class _SHQUERYRBINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.c_ulong),
            ("i64Size", ctypes.c_longlong),
            ("i64NumItems", ctypes.c_longlong),
        ]

    info = _SHQUERYRBINFO()
    info.cbSize = ctypes.sizeof(_SHQUERYRBINFO)
    hr = ctypes.windll.shell32.SHQueryRecycleBinW(None, ctypes.byref(info))
    if hr != 0:
        return {"supported": True, "items": 0, "size_bytes": 0, "hresult": int(hr)}
    return {
        "supported": True,
        "items": int(max(0, info.i64NumItems)),
        "size_bytes": int(max(0, info.i64Size)),
        "size_mb": round(max(0, info.i64Size) / (1024 ** 2), 2),
    }


def empty_recycle_bin(*, dry_run: bool = False) -> dict[str, Any]:
    """Empty the Windows Recycle Bin cleanly and report actual items/bytes removed."""
    before = query_recycle_bin()
    if dry_run:
        return {"ok": True, "dry_run": True, "before": before, "emptied": False}
    if os.name != "nt":
        return {"ok": False, "error": "Recycle Bin only supported on Windows."}
    if before.get("items", 0) == 0:
        return {"ok": True, "already_empty": True, "items_removed": 0, "size_mb": 0.0}

    import ctypes

    # SHERB_NOCONFIRMATION (1) | SHERB_NOPROGRESSUI (2) | SHERB_NOSOUND (4) = 7
    hr = ctypes.windll.shell32.SHEmptyRecycleBinW(None, None, 7)
    if hr == 0:
        return {
            "ok": True,
            "items_removed": before.get("items", 0),
            "size_mb": before.get("size_mb", 0.0),
        }
    # Fallback via PowerShell Clear-RecycleBin
    ps = _run_ps("Clear-RecycleBin -Force -ErrorAction Stop", timeout=20)
    if ps.get("exit_code") == 0:
        return {
            "ok": True,
            "items_removed": before.get("items", 0),
            "size_mb": before.get("size_mb", 0.0),
            "method": "powershell",
        }
    return {
        "ok": False,
        "error": ps.get("stderr") or f"SHEmptyRecycleBinW HRESULT={hr}",
        "before": before,
    }


def _run_ps(command: str, timeout: int = 20, shell: str = "powershell") -> dict[str, Any]:
    cmd_list = (
        ["cmd", "/c", command]
        if shell.lower() == "cmd"
        else ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
    )
    r = subprocess.run(
        cmd_list,
        capture_output=True,
        text=True,
        timeout=max(1, min(int(timeout or 20), 90)),
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return {
        "exit_code": r.returncode,
        "stdout": (r.stdout or "").strip()[:2500],
        "stderr": (r.stderr or "").strip()[:1000],
    }


def run(name: str, args: dict[str, Any], said: str = "") -> Any:
    if name == "os_shell":
        cmd = str(args.get("command", "")).strip()
        sh = str(args.get("shell", "powershell")).strip().lower()
        timeout = int(args.get("timeout") or 20)
        if not cmd:
            return "No command provided."
        if re.search(r"\b(ultron\.exe|ultron_desktop|ultron_brain)\b", cmd, re.I):
            return "Blocked: recursive Ultron launch is not allowed."
        if _DESTRUCTIVE_SHELL.search(cmd):
            return {
                "confirm": f"I'm about to run a potentially destructive command: {cmd[:100]}. Say yes to execute, or cancel.",
                "action": "os_shell",
                "args": {"shell": sh, "command": cmd, "timeout": timeout},
            }
        return _run_ps(cmd, timeout=timeout, shell=sh)

    if name == "os_processes":
        act = str(args.get("action", "list")).lower().strip()
        target = str(args.get("target", "")).strip()
        pid = int(args.get("pid") or 0)
        if act == "list":
            heavy: dict[str, float] = {}
            for p in psutil.process_iter(["name", "memory_info"]):
                try:
                    n = (p.info["name"] or "?").removesuffix(".exe")
                    heavy[n] = heavy.get(n, 0.0) + p.info["memory_info"].rss / 2**20
                except (psutil.Error, AttributeError):
                    pass
            top = sorted(heavy.items(), key=lambda kv: -kv[1])[:10]
            return {"top_ram": [{"app": n, "ram_mb": round(m)} for n, m in top]}
        if act == "services":
            return _run_ps(
                "Get-Service | Where-Object {$_.Status -eq 'Running'} | Select-Object -First 15 Name,DisplayName | Format-Table -AutoSize | Out-String"
            )
        if act == "launch":
            if not target:
                return "Specify target process or path to launch."
            from ultron.core.utils import open_path

            open_path(target)
            return f"Launched {target}."
        if act in ("kill", "restart"):
            if target.lower().removesuffix(".exe") in _CRITICAL_PROCS:
                return {
                    "confirm": f"Killing critical Windows process {target} can destabilize your PC. Say yes to force it, or cancel.",
                    "action": "os_kill",
                    "args": {"target": target, "pid": pid},
                }
            return execute("os_kill", {"target": target, "pid": pid})
        return f"Unknown os_processes action: {act}"

    if name == "os_files":
        act = str(args.get("action", "read")).lower().strip()
        if act == "recycle_status":
            return query_recycle_bin()
        if act == "empty_recycle_bin":
            return empty_recycle_bin(dry_run=False)
        p = Path(os.path.expandvars(str(args.get("path", "")).strip())) if args.get("path") else None
        if act == "read":
            if not p or not p.is_file():
                return f"File not found: {p}"
            return p.read_text(encoding="utf-8", errors="replace")[:4000]
        if act == "write":
            if not p:
                return "Missing file path."
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content", "")), encoding="utf-8")
            return f"Wrote {p}."
        if act == "edit":
            if not p or not p.is_file():
                return f"File not found: {p}"
            txt = p.read_text(encoding="utf-8", errors="replace")
            old = str(args.get("old", ""))
            new = str(args.get("new", ""))
            if old not in txt:
                return f"Target text not found in {p.name}."
            p.write_text(txt.replace(old, new, 1), encoding="utf-8")
            return f"Edited {p.name}."
        if act == "move":
            dest = Path(os.path.expandvars(str(args.get("dest", "")).strip()))
            if not p or not p.exists():
                return f"Source not found: {p}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest))
            return f"Moved {p.name} to {dest}."
        if act == "copy":
            dest = Path(os.path.expandvars(str(args.get("dest", "")).strip()))
            if not p or not p.exists():
                return f"Source not found: {p}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if p.is_dir():
                shutil.copytree(p, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(p, dest)
            return f"Copied {p.name} to {dest}."
        if act == "search":
            root = p if (p and p.is_dir()) else Path.home()
            q = str(args.get("query", "")).lower().strip()
            hits = []
            for item in root.rglob("*"):
                if any(skip in item.parts for skip in (".git", "node_modules", "__pycache__", "AppData")):
                    continue
                if not q or q in item.name.lower():
                    hits.append(str(item))
                    if len(hits) >= 20:
                        break
            return {"matches": hits}
        if act == "zip":
            dest = Path(os.path.expandvars(str(args.get("dest", f"{p}.zip")).strip()))
            if not p or not p.exists():
                return f"Source not found: {p}"
            with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
                if p.is_dir():
                    for f in p.rglob("*"):
                        if f.is_file():
                            zf.write(f, f.relative_to(p))
                else:
                    zf.write(p, p.name)
            return f"Created {dest}."
        if act == "unzip":
            dest = Path(os.path.expandvars(str(args.get("dest", str(p.parent if p else "."))).strip()))
            if not p or not p.is_file():
                return f"Zip not found: {p}"
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(dest)
            return f"Extracted {p.name} to {dest}."
        if act == "delete":
            if not p or not p.exists():
                return f"Path not found: {p}"
            return {
                "confirm": f"I'm about to delete {p}. Say yes to confirm deletion, or cancel.",
                "action": "os_delete",
                "args": {"path": str(p)},
            }
        return f"Unknown os_files action: {act}"

    if name == "os_hardware":
        act = str(args.get("action", "telemetry")).lower().strip()
        if act == "telemetry":
            vm = psutil.virtual_memory()
            disk = shutil.disk_usage("C:\\")
            net = False
            try:
                with socket.create_connection(("1.1.1.1", 53), timeout=1.5):
                    net = True
            except OSError:
                pass
            return {
                "cpu_pct": psutil.cpu_percent(0.2),
                "ram_used_gb": round((vm.total - vm.available) / 2**30, 1),
                "ram_total_gb": round(vm.total / 2**30, 1),
                "ram_free_gb": round(vm.available / 2**30, 1),
                "ram_pct": round(vm.percent, 1),
                "disk_c_free_gb": round(disk.free / 2**30, 1),
                "internet_ok": net,
            }
        if act == "volume_set":
            from ultron.server import assistant_tools

            return assistant_tools.run("media_control", {"action": "set_volume", "level": int(args.get("value") or 50)}, said)
        if act == "mute":
            from ultron.server import assistant_tools

            return assistant_tools.run("media_control", {"action": "mute"}, said)
        if act == "brightness":
            from ultron.server import assistant_tools

            return assistant_tools.run("set_brightness", {"level": int(args.get("value") or 70)}, said)
        if act == "wifi":
            return _run_ps("netsh wlan show interfaces")
        if act == "power_plan":
            return _run_ps("powercfg /getactivescheme")
        if act == "audio_outputs":
            return _run_ps("Get-CimInstance Win32_SoundDevice | Select-Object Name,Status | Out-String")
        if act == "lock":
            from ultron.server import assistant_tools

            return assistant_tools.run("lock_pc", {}, said)
        if act in ("sleep", "restart", "shutdown"):
            return {
                "confirm": f"I'm about to {act} your PC. Say yes to confirm, or cancel.",
                "action": "os_power",
                "args": {"mode": act},
            }
        return f"Unknown os_hardware action: {act}"

    if name == "os_registry_startup":
        import winreg

        act = str(args.get("action", "startup_list")).lower().strip()
        if act == "startup_list":
            from ultron.server import pc_control

            return pc_control.run("startup_apps", {}, said)
        if act == "startup_toggle":
            from ultron.server import pc_control

            return pc_control.run(
                "set_startup_app",
                {"name": str(args.get("name", "")), "enabled": bool(args.get("enabled", True))},
                said,
            )
        kp = str(args.get("key_path", "")).strip()
        val_name = str(args.get("name", "")).strip()
        if act == "reg_read":
            if not kp.upper().startswith("HKCU\\"):
                return "Only HKCU registry reads are supported via reg_read."
            sub = kp[5:]
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub) as k:
                v, _ = winreg.QueryValueEx(k, val_name)
                return str(v)
        if act == "reg_write":
            if not kp.upper().startswith("HKCU\\"):
                return {
                    "confirm": f"Registry edit outside HKCU ({kp}) requires confirmation. Say yes or cancel.",
                    "action": "os_shell",
                    "args": {"shell": "powershell", "command": f"Set-ItemProperty -Path '{kp}' -Name '{val_name}' -Value '{args.get('value', '')}'", "timeout": 15},
                }
            sub = kp[5:]
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, sub) as k:
                winreg.SetValueEx(k, val_name, 0, winreg.REG_SZ, str(args.get("value", "")))
            return f"Updated HKCU\\{sub}\\{val_name}."
        return f"Unknown os_registry_startup action: {act}"

    return f"Unknown internal tool {name}"


def execute(action: str, args: dict[str, Any]) -> str:
    if action == "os_shell":
        res = _run_ps(args["command"], timeout=args.get("timeout", 20), shell=args.get("shell", "powershell"))
        return res["stdout"] or res["stderr"] or f"Command exited with {res['exit_code']}."
    if action == "os_kill":
        pid = int(args.get("pid") or 0)
        target = str(args.get("target", "")).lower().removesuffix(".exe")
        killed = 0
        for p in psutil.process_iter(["pid", "name"]):
            try:
                if (pid and p.pid == pid) or (target and target in (p.info["name"] or "").lower()):
                    p.terminate()
                    killed += 1
            except psutil.Error:
                pass
        return f"Terminated {killed} process(es)."
    if action == "os_delete":
        p = Path(args["path"])
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
        return f"Deleted {p}."
    if action == "os_power":
        from ultron.server import assistant_tools

        return assistant_tools.execute("power", {"action": args["mode"]})
    return f"Unknown internal action {action}"
