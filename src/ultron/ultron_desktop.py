"""Ultron desktop app: a tray icon that keeps Ultron running in the background
and always listening for "Ultron".

Run:  .venv\\Scripts\\pythonw.exe -m ultron.ultron_desktop
(the tray menu can also make it start with Windows).

Privacy by design:
- Microphone audio never leaves this PC. The wake word (openWakeWord) and
  speech-to-text (faster-whisper) both run locally. Only the sentence you say
  after "Ultron" is sent, as text, to the Ultron server on 127.0.0.1.
- After a reply Ultron listens for a follow-up for a few seconds only, so
  nearby conversation isn't transcribed and sent to the cloud.
- "Private voice" in the tray speaks with the offline Windows voice, so reply
  text isn't sent to Microsoft's online neural voice either.
- The mic pauses while the HUD page is listening (no double answers), and
  "Listening" in the tray turns it off completely.
"""

from __future__ import annotations

import collections
import ctypes
import json
import logging
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from ultron import voice_id
from ultron.core.paths import get_config_dir

ROOT = Path(__file__).resolve().parents[2]
HOME_DIR = get_config_dir()
KEYS = HOME_DIR / "cloud-keys.env"
SETTINGS = HOME_DIR / "desktop.json"
API = "http://127.0.0.1:8000"
HUD_PORT = 5173  # ensure_services moves API/HUD to free ports if other apps hold these
HUD = "http://localhost:5173/ultron"  # vite binds IPv6 localhost; 127.0.0.1 gives a network error
SR = 16000
CHUNK = 1280  # 80 ms, openWakeWord's frame size
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"

log = logging.getLogger("ultron.desktop")

_DEFAULTS = {
    "listening": True,
    "private_voice": False,
    "mic": "",
    "voice": "",  # "" = Ultron voice
    "wake_threshold": 0.5,
    "follow_up_s": 8,
    "pause_s": 1.1,
}
_HALLUCINATION = re.compile(
    r"^\W*(thank you|thanks for watching|you|bye|\.+|okay)\W*$", re.I
)
_STOP = re.compile(
    r"^\W*(stop|wait|enough|quiet|shut up|cancel|ruko|bas|chup)\b\W*$", re.I
)
# ponytail: speech-to-text spellings of "Ultron"; add more here if it misses you.
_ULTRON = r"(ultron|ultrons|iron ?tron|iron throne|ultran|ultrin|altron|alltron|all tron|ul tron|ultra on|ultraon|old ron|ultrón)"
_WAKE_PREFIX = re.compile(r"^\W*(hey|hi|he|okay|ok)?\W*" + _ULTRON + r"\b\W*", re.I)
_WAKE_ANY = re.compile(
    r"\b" + _ULTRON + r"\b", re.I
)  # detection: "Ultron" anywhere in the burst
_STT_HINTS = (
    "Ultron, open, close, maximize, minimize, full screen, sleep, lock, restart, shut down, "
    "Task Manager, Notepad, Chrome, Edge, Settings, Pilot mode, stop, cancel, yes, no, "
    "volume, mute, pause, resume, bug bounty, Telegram, Gmail, calendar, reminder, YouTube."
)
_VIRTUAL = re.compile(
    r"virtual|oculus|vad|stereo mix|sound mapper|primary sound capture|hands-free|"
    r"cable|vb-audio|voicemeeter|loopback|what u hear|wave out|system audio|"
    r"steam streaming|blackhole|soundflower|speakers|render|line in|aux",
    re.I,
)
_MEDIA_NOISE = re.compile(
    r"^(thank you( all)? for watching|thanks for watching|subscribe|like and subscribe|\[music\]|♪+|\s*)$",
    re.I,
)


# -- settings / environment --------------------------------------------------------


def load_settings() -> dict:
    try:
        s = {**_DEFAULTS, **json.loads(SETTINGS.read_text(encoding="utf-8"))}
        if s["voice"] == "en-GB-RyanNeural":  # the old Ultron voice -> Ultron's
            s["voice"] = ""
        return s
    except (OSError, ValueError):
        return dict(_DEFAULTS)


def save_settings(s: dict) -> None:
    SETTINGS.write_text(json.dumps(s, indent=1), encoding="utf-8")


def load_env() -> None:
    """Same environment as 'Start Ultron.cmd' (.env takes precedence over cloud-keys.env; never logged)."""
    for k, v in {
        "OMNIROUTE_SERVER_HOST": "127.0.0.1",
        "ULTRON_NUM_CTX": "8192",
        "ULTRON_NUM_GPU": "999",
        "UV_NO_SYNC": "1",
    }.items():
        os.environ.setdefault(k, v)
    os.environ["PATH"] += os.pathsep + r"C:\Program Files\eSpeak NG"
    repo_env = Path(__file__).resolve().parents[2] / ".env"
    for env_path in (KEYS, repo_env):
        try:
            if not env_path.is_file():
                continue
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip().strip('"').strip("'")
                    if val:
                        os.environ[k.strip()] = val
        except OSError:
            if env_path == KEYS:
                log.warning("No key file at %s", KEYS)


def _port_open(port: int) -> bool:
    # "localhost" resolves to both ::1 and 127.0.0.1, so this sees a server
    # bound to either family. Vite (the HUD) binds IPv6 localhost only, so a
    # 127.0.0.1-only check would wrongly report it down and open a dead URL.
    try:
        socket.create_connection(("localhost", port), 0.5).close()
        return True
    except OSError:
        return False


_CHILDREN: list[subprocess.Popen] = []


def _is_ultron(port: int) -> bool:
    try:
        return (
            "available"
            in httpx.get(f"http://127.0.0.1:{port}/v1/speech/health", timeout=2).json()
        )
    except (httpx.HTTPError, ValueError, TypeError):
        return False


def _is_hud(port: int) -> bool:
    try:
        return (
            "<title>Ultron</title>"
            in httpx.get(f"http://localhost:{port}/", timeout=2).text
        )
    except httpx.HTTPError:
        return False


def _pick_port(first: int, ours, env: str) -> int:
    """`first`, unless another app already holds it: then the next free port. `env` pins it."""
    if os.environ.get(env, "").isdigit():
        return int(os.environ[env])
    for port in range(first, first + 10):
        if not _port_open(port) or ours(port):
            return port
    return first


def _api_port() -> int:
    return _pick_port(8000, _is_ultron, "ULTRON_API_PORT")


def _uses_local_omniroute() -> bool:
    """Disabled: Ultron uses the direct 3-provider fused router instead of local OmniRoute/FreeLLMAPI."""
    return False


def _stt_language() -> str:
    return os.environ.get("ULTRON_STT_LANGUAGE", "").strip().lower() or "en"


def ensure_services() -> None:
    """Start OmniRoute and the Ultron server (hidden) unless already running."""
    global API, HUD, HUD_PORT
    out = open(HOME_DIR / "desktop-services.log", "ab")  # noqa: SIM115 -- lives as long as the children
    if _uses_local_omniroute() and not _port_open(20128):
        omni = Path(os.environ.get("APPDATA", "")) / "npm" / "omniroute.cmd"
        log.info("Starting OmniRoute")
        _CHILDREN.append(
            subprocess.Popen(
                [str(omni), "--no-open"],  # nosemgrep
                cwd=Path.home(),
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    port = _api_port()
    API = f"http://127.0.0.1:{port}"
    HUD_PORT = _pick_port(5173, _is_hud, "ULTRON_HUD_PORT")
    HUD = f"http://localhost:{HUD_PORT}/ultron"
    if (port, HUD_PORT) != (8000, 5173):
        log.info(
            "Default ports are used by another app; Ultron uses API %d, HUD %d",
            port,
            HUD_PORT,
        )
    # The server runs straight from Ultron's own Python: `ultron gui` would start it
    # through `uv`, which isn't installed everywhere ("uv is required"), so the HUD
    # alone goes through `ultron gui --no-server`.
    if not _port_open(port):
        log.info("Starting Ultron server")
        _CHILDREN.append(
            subprocess.Popen(
                [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "ultron.cli"]
                + ["serve", "--port", str(port)],
                cwd=ROOT,
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    if not _is_hud(HUD_PORT):
        log.info("Starting Ultron HUD")
        _CHILDREN.append(
            subprocess.Popen(
                [
                    str(ROOT / ".venv" / "Scripts" / "python.exe"),
                    "-m",
                    "ultron.cli",
                    "gui",
                    "--no-browser",
                    "--no-server",
                    "--api-port",
                    str(port),
                    "--frontend-port",
                    str(HUD_PORT),
                ],
                cwd=ROOT,
                stdout=out,
                stderr=out,
                creationflags=NOWIN,
            )
        )
    for _ in range(180):
        if (not _uses_local_omniroute() or _port_open(20128)) and _port_open(port):
            return
        time.sleep(1)
    log.warning("Services did not come up in time")


def stop_server() -> None:
    """Stop Ultron's own server on its port (to load new code), whoever started it."""
    import psutil

    port = int(API.rsplit(":", 1)[1])
    for c in psutil.net_connections("tcp"):
        if c.laddr and c.laddr.port == port and c.status == "LISTEN" and c.pid:
            try:
                proc = psutil.Process(c.pid)
                if "ultron.cli" in " ".join(proc.cmdline()):  # never another app's
                    for parent in proc.parents():  # the venv launcher above it
                        if "ultron.cli" in " ".join(parent.cmdline()):
                            parent.terminate()
                    for child in proc.children(recursive=True):  # e.g. a self-dev agent
                        child.terminate()
                    proc.terminate()
            except psutil.Error:
                pass


def stop_services() -> None:
    import psutil

    for p in _CHILDREN:
        try:
            for c in psutil.Process(p.pid).children(recursive=True):
                c.terminate()
            p.terminate()
        except psutil.Error:
            pass
    # Also stop Ollama / llama server and any orphaned ultron.cli backend workers.
    me = os.getpid()
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.pid == me:
                continue
            pname = (proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            if (
                pname in ("ollama.exe", "ollama app.exe", "ollama_llama_server.exe")
                or pname.startswith("ollama")
                or "ultron.cli" in cmd
            ):
                for c in proc.children(recursive=True):
                    c.terminate()
                proc.terminate()
        except psutil.Error:
            pass


def set_autostart(on: bool) -> None:
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
        if on:
            launcher = ROOT / "Ultron.exe"
            if launcher.exists():
                cmd = f'"{launcher}"'
            else:
                exe = ROOT / ".venv" / "Scripts" / "pythonw.exe"
                cmd = f'"{exe}" -m ultron.ultron_desktop'
            winreg.SetValueEx(k, "Ultron", 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(k, "Ultron")
            except FileNotFoundError:
                pass


def autostart_on() -> bool:
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            winreg.QueryValueEx(k, "Ultron")
            return True
    except OSError:
        return False


# -- presence ------------------------------------------------------------------------------


def report_state(state: str) -> None:
    """Tell the API our voice state, so the humanoid look in the Ultron window follows it."""

    def post():
        try:
            httpx.post(f"{API}/v1/ultron/presence", json={"state": state}, timeout=2)
        except Exception:
            pass

    threading.Thread(target=post, daemon=True).start()


def owner_voice(audio: np.ndarray) -> bool:
    """Ask the server whether the owner said this. Unlike the local voice_id check,
    it refuses a clip too short to judge while a send or PC action waits for a yes (#81)."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    try:
        r = httpx.post(
            f"{API}/v1/ultron/voice/check",
            params={"rate": SR, "conv": "desktop"},
            content=pcm,
            headers={"Content-Type": "application/octet-stream"},
            timeout=5,
        )
        r.raise_for_status()
        return r.json().get("owner") is not False
    except Exception as exc:
        log.warning("Voice check failed, checking locally: %s", exc)
        return voice_id.is_owner(audio)


# -- voice out ------------------------------------------------------------------------

# PortAudio is reset after a mic error; playback must not run while that happens.
AUDIO_LOCK = threading.Lock()


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2]


def is_echo(heard: str, said: list[str]) -> bool:
    """Most of what was heard is words Ultron just spoke."""
    words, spoken = _words(heard), set(_words(" ".join(said)))
    return len(words) >= 2 and sum(w in spoken for w in words) >= 0.7 * len(words)


def is_barge_in(heard: str, said: list[str]) -> bool:
    """The user talking over Ultron: 3+ real words, under 30% of them its own. Whisper
    invents words from short noise ("I'm sorry, I'm sorry"), so two isn't enough."""
    words, spoken = _words(heard), set(_words(" ".join(said)))
    return len(words) >= 3 and sum(w in spoken for w in words) < 0.3 * len(words)


class Mouth:
    """Speaks sentences in order on its own thread; stop() cuts it off at once."""

    def __init__(self, settings: dict):
        self.s = settings
        self.q: queue.Queue[tuple[int, str]] = queue.Queue()
        # Sentences are synthesized one ahead of playback, so there's no gap between them.
        self.ready: queue.Queue[tuple[int, str, object]] = queue.Queue()
        self.gen = 0
        self.busy = False
        self.last_spoke = 0.0
        self.said: collections.deque = collections.deque(maxlen=8)  # (time, sentence)
        self._sapi = None
        from ultron import ultron_voice

        ultron_voice.warm()  # so the first reply isn't held up by scipy's import
        threading.Thread(target=self._synth, daemon=True, name="ultron-voice").start()
        threading.Thread(target=self._loop, daemon=True, name="ultron-mouth").start()

    def say(self, text: str) -> None:
        if re.search(r"[a-z0-9]", text, re.I):
            self.q.put((self.gen, text))

    def stop(self) -> None:
        import sounddevice as sd

        self.gen += 1
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        while not self.ready.empty():
            try:
                self.ready.get_nowait()
            except queue.Empty:
                break
        sd.stop()
        if self._sapi is not None:
            try:
                self._sapi.Speak("", 3)  # SVSFlagsAsync | SVSFPurgeBeforeSpeak
            except Exception:
                pass

    def echo(self, heard: str) -> bool:
        """True when the mic only caught Ultron's own recent words (the desktop mic has no echo cancelling)."""
        return is_echo(heard, [t for at, t in self.said if time.time() - at < 20])

    @property
    def speaking(self) -> bool:
        return self.busy or not self.q.empty() or not self.ready.empty()

    def _edge(self, text: str) -> np.ndarray | None:
        from ultron import ultron_voice

        return ultron_voice.synth(text, self.s.get("voice") or None)

    def _local(self, text: str, gen: int) -> None:
        import comtypes.client

        if self._sapi is None:
            self._sapi = comtypes.client.CreateObject("SAPI.SpVoice")
            self._sapi.Rate = int(os.environ.get("ULTRON_SAPI_RATE", "2"))
        self._sapi.Speak(text, 1)  # async
        while gen == self.gen and not self._sapi.WaitUntilDone(100):
            pass

    def _synth(self) -> None:
        while True:
            gen, text = self.q.get()
            if gen != self.gen:
                continue
            audio = None
            if not self.s["private_voice"]:
                try:
                    audio = self._edge(text)
                except Exception as exc:
                    log.warning(
                        "Online voice failed (%s); using the offline voice",
                        type(exc).__name__,
                    )
            self.ready.put((gen, text, audio))

    def _loop(self) -> None:
        import comtypes
        import sounddevice as sd

        comtypes.CoInitialize()
        while True:
            gen, text, audio = self.ready.get()
            if gen != self.gen:
                continue
            self.busy = True
            self.said.append((time.time(), text))
            try:
                if gen == self.gen:
                    if audio is not None:
                        with AUDIO_LOCK:
                            sd.play(*audio)
                            sd.wait()
                    else:
                        self._local(text, gen)
            except Exception:
                log.warning("Speaking failed", exc_info=True)
            finally:
                self.busy = False
                self.last_spoke = time.time()


# -- brain --------------------------------------------------------------------------------


def _persona(text: str) -> str:
    from ultron.engine.openai_compat_engines import OmniRouteEngine

    text = OmniRouteEngine._persona(text)
    creator = os.environ.get("ULTRON_CREATOR", "").strip()
    if creator:  # swapped in on this PC only, right before speaking
        text = re.sub(
            r"\bcreated by (my|your) creator\b",
            f"created by {creator}",
            text,
            flags=re.I,
        )
    return text


class Brain:
    SYSTEM = (
        "You are Ultron — dry, composed, sharp, slightly cocky peer. Never cringey, never corporate, "
        "never 'As an AI'. Read subtext/jokes/banter first instead of treating every verb as a shell command. "
        "You are speaking out loud: 1–2 punchy sentences, no lists or markdown."
    )

    def __init__(self, mouth: Mouth):
        self.mouth = mouth
        self.history: list[dict] = []

    @classmethod
    def system_prompt(cls) -> str:
        from ultron.server import ultron_persona

        base = ultron_persona.build_system_instruction("voice")
        reply_language = os.environ.get("ULTRON_REPLY_LANGUAGE", "").strip()
        if not reply_language:
            return base
        return f"{base}\n\nAlways reply in {reply_language}, whatever language the request is in."

    def ask(self, text: str, on_text=None, raw_text: str = "") -> str:
        self.history.append({"role": "user", "content": text})
        messages = [
            {"role": "system", "content": self.system_prompt()},
            *self.history[-12:],
        ]
        gen = self.mouth.gen
        full = pending = ""
        try:
            with httpx.stream(
                "POST",
                f"{API}/v1/ultron/reply/stream",
                timeout=180,
                json={
                    "conversation_id": "desktop",
                    "messages": messages,
                    "spoken": True,
                },
            ) as r:
                r.raise_for_status()
                for delta in r.iter_text():
                    if gen != self.mouth.gen:  # interrupted
                        break
                    full += delta
                    pending += delta
                    while m := re.match(r"^([\s\S]*?[.!?…।])(\s+)", pending):
                        self.mouth.say(_persona(m.group(1)))
                        pending = pending[m.end() :]
        except Exception as exc:
            log.warning("Brain request failed: %s", exc)
            full = full or f"Brain request failed ({type(exc).__name__})."
            pending = pending or full
        if gen == self.mouth.gen and pending.strip():
            self.mouth.say(_persona(pending))
        # History goes back to the cloud, so it keeps "my creator" (no name).
        user_clean = re.sub(r"\b(?:id|ts|turn_id)=\S+", "", text).strip()
        reply_clean = re.sub(r"\b\d+\s*(?:bytes|kb|ms)\b|\bremaining\s*\.{2,}$", "", full, flags=re.I).strip()
        self.history.append({"role": "assistant", "content": reply_clean})
        if user_clean and reply_clean:
            try:
                ts = time.time()
                eid = f"desk-{int(ts * 1000)}"
                httpx.post(
                    f"{API}/v1/ultron/history",
                    json={
                        "entries": [
                            {
                                "id": f"{eid}-u",
                                "ts": ts,
                                "role": "user",
                                "text": user_clean,
                                **({"raw_text": raw_text[:400]} if raw_text and raw_text != user_clean else {}),
                            },
                            {"id": f"{eid}-a", "ts": ts + 0.01, "role": "ultron", "text": reply_clean},
                        ]
                    },
                    timeout=3,
                )
            except Exception:
                pass
        return full


# -- ears ------------------------------------------------------------------------------------


_ACTIVE_MIC_NAME: str = ""


def active_mic_name() -> str:
    """Return the currently active hardware microphone name, or the configured preference."""
    if _ACTIVE_MIC_NAME:
        return _ACTIVE_MIC_NAME
    idx = pick_mic(load_settings().get("mic", ""))
    if idx is not None:
        try:
            import sounddevice as sd

            return str(sd.query_devices(idx)["name"])
        except Exception:
            pass
    return ""


def _mic_env_config() -> tuple[str, str]:
    """Read MIC_DEVICE_NAME and MIC_DEVICE_INDEX from .env / environment."""
    env_map: dict[str, str] = {}
    try:
        from ultron.server.ultron_router import load_env_keys

        env_map = load_env_keys()
    except Exception:
        pass
    name = (env_map.get("MIC_DEVICE_NAME") or os.environ.get("MIC_DEVICE_NAME") or "").strip()
    idx = (env_map.get("MIC_DEVICE_INDEX") or os.environ.get("MIC_DEVICE_INDEX") or "").strip()
    return name, idx


def _is_hardware_mic(dev: dict, hostapi_name: str = "") -> bool:
    name = str(dev.get("name") or "")
    if int(dev.get("max_input_channels") or 0) <= 0:
        return False
    if "loopback" in hostapi_name.lower():
        return False
    return not _VIRTUAL.search(name)


def _mic_alive(idx: int) -> bool:
    """Return True if the input device produces non-flatline audio."""
    import numpy as np
    import sounddevice as sd

    try:
        with sd.InputStream(device=idx, channels=1, samplerate=16000, dtype="int16", blocksize=1280) as s:
            peak = max(int(np.max(np.abs(s.read(1280)[0][:, 0]))) for _ in range(3))
        return peak > 3
    except Exception:
        return False


def pick_mic(wanted: str) -> int | None:
    """Pick an explicit hardware microphone; never select loopback, Stereo Mix, or virtual audio."""
    import sounddevice as sd

    hostapis = {i: h["name"] for i, h in enumerate(sd.query_hostapis())}
    mme = next((i for i, n in hostapis.items() if n == "MME"), None)
    all_devs = list(sd.query_devices())
    mics = [
        (i, d["name"])
        for i, d in enumerate(all_devs)
        if (mme is None or d["hostapi"] == mme) and _is_hardware_mic(d, hostapis.get(d["hostapi"], ""))
    ]

    env_name, env_idx = _mic_env_config()
    if env_idx.isdigit():
        idx_num = int(env_idx)
        if 0 <= idx_num < len(all_devs):
            d = all_devs[idx_num]
            if _is_hardware_mic(d, hostapis.get(d["hostapi"], "")):
                return idx_num
            log.warning("MIC_DEVICE_INDEX=%s (%s) rejected as virtual/loopback", env_idx, d.get("name"))

    target = wanted.strip() or env_name
    if target:
        hit = next((i for i, n in mics if target.lower() in n.lower()), None)
        if hit is not None:
            return hit

    default = sd.default.device[0]
    candidates: list[int] = []
    if default is not None and default >= 0 and default < len(all_devs):
        d = all_devs[default]
        if _is_hardware_mic(d, hostapis.get(d["hostapi"], "")):
            candidates.append(default)
    for i, _n in mics:
        if i not in candidates:
            candidates.append(i)
    for i in candidates:
        if _mic_alive(i):
            return i
    return candidates[0] if candidates else None


def list_mics() -> list[str]:
    import sounddevice as sd

    hostapis = {i: h["name"] for i, h in enumerate(sd.query_hostapis())}
    mme = next((i for i, n in hostapis.items() if n == "MME"), None)
    return [
        d["name"]
        for d in sd.query_devices()
        if (mme is None or d["hostapi"] == mme) and _is_hardware_mic(d, hostapis.get(d["hostapi"], ""))
    ]


# "Learn my voice" opens the voice setup in the window (recording there, never by ear:
# by ear it learned Ultron's own prompts). The server answers it and "forget my voice".
_LEARN = re.compile(r"\b(learn|train on|record|set up|remember) my voice\b", re.I)


class Ears:
    def __init__(self, app: UltronApp):
        self.app = app
        self.restart = threading.Event()
        self._pending_intent: dict | None = None

    def _models(self):
        from faster_whisper import WhisperModel

        # No ready-made offline "Ultron" detector exists, so a tiny Whisper model checks the
        # first moment of every burst of speech (~0.3 s on an idle CPU), then base.en hears the rest.
        wake = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=2)
        stt = WhisperModel(
            os.environ.get("ULTRON_DESKTOP_STT", "base.en"),
            device="cpu",
            compute_type="int8",
        )
        return wake, stt

    @staticmethod
    def burst_text(wake, audio: np.ndarray) -> str:
        segs, _ = wake.transcribe(
            audio,
            language="en",
            beam_size=1,
            hotwords="Ultron",
            without_timestamps=True,
        )
        heard = " ".join(seg.text for seg in segs)
        log.info("Burst: %r", heard.strip()[:80])
        return heard

    def run(self) -> None:
        import sounddevice as sd

        wake, stt = self._models()
        log.info("Ears ready")
        voice_id.ensure_model()  # first start: fetch it now, for the voice setup
        while not getattr(self.app, "done", False):
            self.restart.clear()
            if not self.app.s.get("listening", True) or self.app.hud_listening:
                self.app.set_state("paused")
                time.sleep(0.25)
                continue
            dev = pick_mic(self.app.s["mic"])
            try:
                with sd.InputStream(
                    samplerate=SR,
                    channels=1,
                    dtype="int16",
                    blocksize=CHUNK,
                    device=dev,
                ) as stream:
                    global _ACTIVE_MIC_NAME
                    _ACTIVE_MIC_NAME = (
                        str(sd.query_devices(dev)["name"])
                        if dev is not None
                        else "default mic"
                    )
                    log.info("Listening on %s (mic-only)", _ACTIVE_MIC_NAME)
                    self._loop(stream, wake, stt)
            except Exception:
                log.warning("Microphone error; retrying in 5 s", exc_info=True)
                self.app.set_state("error")
                time.sleep(5)
                # A dead stream (device reset, sleep, a mic unplugged) leaves PortAudio in a bad
                # state; reopening on top of it can corrupt memory and kill the app. Start it fresh.
                try:
                    with AUDIO_LOCK:
                        sd._terminate()
                        sd._initialize()
                except Exception:
                    log.warning("Audio reset failed", exc_info=True)

    def _loop(self, stream, wake, stt) -> None:
        s = self.app.s
        mouth = self.app.mouth
        noise = 160.0
        try:
            settings_mtime = SETTINGS.stat().st_mtime
        except OSError:
            settings_mtime = 0.0
        last_stat = time.time()
        # The 0.4 s before the trigger: the soft start of "Ul-tron" is under the
        # loudness bar, and Whisper hears nothing without it.
        pre: collections.deque = collections.deque(maxlen=5)
        while not self.restart.is_set() and not getattr(self.app, "done", False):
            from ultron import wake_word

            if time.time() - last_stat > 2.0:
                last_stat = time.time()
                try:
                    mt = SETTINGS.stat().st_mtime
                    if mt != settings_mtime:
                        settings_mtime = mt
                        self.app.s.update(load_settings())
                        self.restart.set()
                        return
                except OSError:
                    pass

            if not s["listening"] or self.app.hud_listening or not wake_word.is_enabled():
                self.app.set_state("paused")
                return
            if mouth.speaking:  # pause wake-word capture while Ultron is speaking
                time.sleep(0.15)
                continue
            chunk = stream.read(CHUNK)[0][:, 0]
            level = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            strict_wake = os.environ.get("ULTRON_WAKE_PREFIX_ONLY", "").strip().lower() in ("1", "true", "yes")
            follow = (
                not strict_wake
                and not mouth.speaking
                and time.time() - mouth.last_spoke < s["follow_up_s"]
                and self.app.conversing
            )
            # While Ultron talks (and for the room's echo just after) its own voice reaches the
            # mic, so only a much louder voice counts.
            echoing = mouth.speaking or time.time() - mouth.last_spoke < 1.2
            loud = level > max(noise * (3.5 if echoing else 1.8), 650 if echoing else 320)
            if follow and loud:
                self.app.set_state("hearing")
                self._hear(stream, stt, [*pre, chunk], noise, wake_word=False)
                pre.clear()
            elif loud:
                frames, quiet, peak = [chunk], 0, level
                # Up to 1.6 s, or until 0.48 s of silence. Staying in needs a lower bar than
                # getting in: a quiet laptop mic dips below the trigger level mid-word.
                while len(frames) < 20 and quiet < 6:
                    c = stream.read(CHUNK)[0][:, 0]
                    frames.append(c)
                    lv = float(np.sqrt(np.mean(c.astype(np.float32) ** 2)))
                    peak = max(peak, lv)
                    quiet = quiet + 1 if lv < max(noise * 1.35, 180) else 0
                audio = np.concatenate([*pre, *frames]).astype(np.float32) / 32768.0
                audio = np.concatenate(
                    [audio, np.zeros(SR // 4, np.float32)]
                )  # Whisper mishears clipped endings
                log.info(
                    "Wake burst %.2fs, peak %.0f, noise %.0f",
                    len(audio) / SR,
                    peak,
                    noise,
                )
                frames = [*pre, *frames]
                pre.clear()
                heard = self.burst_text(wake, audio)
                if not heard or _MEDIA_NOISE.search(heard.strip()) or mouth.echo(heard):
                    continue
                wake_hit = (
                    _WAKE_PREFIX.match(heard) if strict_wake else _WAKE_ANY.search(heard)
                )
                if wake_hit and voice_id.is_owner(audio):
                    mouth.stop()
                    self.app.set_state("hearing")
                    self._hear(stream, stt, frames, noise, wake_word=True)
                elif (
                    mouth.speaking
                    and is_barge_in(
                        heard, [t for at, t in mouth.said if time.time() - at < 20]
                    )
                    and voice_id.is_owner(audio)
                ):
                    # You talked over Ultron: stop and listen, no wake word needed.
                    log.info("Barge-in")
                    mouth.stop()
                    self.app.set_state("hearing")
                    self._hear(stream, stt, frames, noise, wake_word=False)
            else:
                pre.append(chunk)
                noise = min(220.0, noise * 0.98 + level * 0.02) if not mouth.speaking else noise
                self.app.set_state(
                    "speaking" if mouth.speaking else "follow" if follow else "idle"
                )

    def _hear(self, stream, stt, frames, noise, wake_word: bool) -> None:
        s = self.app.s
        start = last_voice = time.time()
        voiced = bool(frames)
        while time.time() - start < 20:
            chunk = stream.read(CHUNK)[0][:, 0]
            frames.append(chunk)
            if float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) > max(
                noise * 2.5, 400
            ):
                last_voice, voiced = time.time(), True
            if voiced and time.time() - last_voice > s["pause_s"]:
                break
            if not voiced and time.time() - start > 5:
                self.app.set_state("idle")
                if wake_word:
                    self.app.mouth.say("Yes, sir?")
                    self.app.conversing = True
                return
        audio = np.concatenate(frames).astype(np.float32) / 32768.0
        self.app.set_state("thinking")
        # beam 5 + the words Ultron hears most: as fast as greedy here, fewer mishearings
        # ("bug boundary"). For more accuracy set ULTRON_DESKTOP_STT=small (about 4x slower on CPU).
        recent_turns = [
            str(m.get("content") or "")
            for m in self.app.brain.history[-4:]
            if m.get("role") == "user"
        ]
        try:
            from ultron.server import intent_recovery

            init_prompt, hotwords = intent_recovery.build_stt_bias(_STT_HINTS, recent_turns)
        except Exception:
            init_prompt = _STT_HINTS
            hotwords = os.environ.get("ULTRON_STT_HOTWORDS", "").strip() or ""

        segs, _ = stt.transcribe(
            audio,
            language=_stt_language(),
            beam_size=5,
            vad_filter=True,
            initial_prompt=init_prompt,
            hotwords=hotwords or None,
        )
        raw_text = " ".join(seg.text for seg in segs).strip()
        if (
            wake_word
            and os.environ.get("ULTRON_WAKE_PREFIX_ONLY", "").strip().lower() in ("1", "true", "yes")
            and not _WAKE_PREFIX.match(raw_text)
        ):
            log.info("Ignored (sentence did not start with Ultron): %s", raw_text[:200])
            return
        text = _WAKE_PREFIX.sub("", raw_text).strip()
        log.info("Heard: %s", text[:200])
        if not text or _HALLUCINATION.match(text):
            if wake_word:
                self.app.mouth.say("Yes, sir?")
                self.app.conversing = True
            return
        if not owner_voice(audio):
            log.info("Ignored: not the owner's voice")
            return
        if _LEARN.search(text):
            open_hud()
        if self.app.mouth.echo(text):
            log.info("Ignored: Ultron's own voice")
            return
        if _STOP.match(text):
            self._pending_intent = None
            self.app.mouth.stop()
            self.app.conversing = False
            return

        if self._pending_intent and time.time() - self._pending_intent["ts"] < 30.0:
            pend = self._pending_intent
            self._pending_intent = None
            if re.match(r"^\s*(yes|yeah|yep|ok|okay|sure|do it|proceed|go ahead|confirm)\b", text, re.I):
                self.app.conversing = True
                threading.Thread(
                    target=self.app.brain.ask,
                    args=(pend["text"], None, pend["raw"]),
                    daemon=True,
                ).start()
                return
            if re.match(r"^\s*(no|nope|nah|cancel|stop|never ?mind)\b", text, re.I):
                self.app.mouth.say("Cancelled, sir.")
                return

        recovered_text = text
        raw_for_log = ""
        try:
            from ultron.server import intent_recovery

            rec = intent_recovery.recover_intent(text, recent_turns=recent_turns)
            if rec.get("needs_confirmation"):
                self._pending_intent = {
                    "text": rec["recovered"],
                    "raw": text,
                    "ts": time.time(),
                }
                self.app.conversing = True
                self.app.mouth.say(rec["confirmation_prompt"])
                return
            recovered_text = rec.get("recovered") or text
            if rec.get("changed"):
                raw_for_log = text
                log.info("Intent recovered: %r -> %r", text[:120], recovered_text[:120])
        except Exception as exc:
            log.debug("Intent recovery skipped: %s", exc)

        self.app.conversing = True
        threading.Thread(
            target=self.app.brain.ask,
            args=(recovered_text, None, raw_for_log),
            daemon=True,
        ).start()


# -- HUD window + floating widget ------------------------------------------------------------------

EDGE = next(
    (
        p
        for p in (
            Path(os.environ.get("ProgramFiles(x86)", ""))
            / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", ""))
            / "Microsoft/Edge/Application/msedge.exe",
        )
        if p.is_file()
    ),
    None,
)


def _hud_window() -> int:
    """The open HUD app window (Edge, titled just "Ultron"), or 0."""
    from ctypes import wintypes

    user32, found = ctypes.windll.user32, []

    def check(hwnd, _):
        title, cls = ctypes.create_unicode_buffer(64), ctypes.create_unicode_buffer(64)
        user32.GetWindowTextW(hwnd, title, 64)
        user32.GetClassNameW(hwnd, cls, 64)
        if title.value == "Ultron" and cls.value == "Chrome_WidgetWin_1":
            found.append(hwnd)
        return True

    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(check)
    user32.EnumWindows(proc, 0)
    return found[0] if found else 0


_HUD_LAUNCH_LOCK = threading.Lock()


def _focus_hud() -> bool:
    """Bring an existing HUD window to the front, returning True if one was found."""
    hwnd = _hud_window()
    if not hwnd:
        return False
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    # Windows only lets a background app raise a window right after a key press.
    user32.keybd_event(0x12, 0, 0, 0)  # Alt down
    user32.keybd_event(0x12, 0, 2, 0)  # Alt up
    user32.SetForegroundWindow(hwnd)
    return True


def _acquire_hud_launch_guard() -> int | None:
    """Acquire an in-process lock and Windows named mutex so only one HUD launch runs at once."""
    if not _HUD_LAUNCH_LOCK.acquire(blocking=False):
        return None
    if sys.platform != "win32":
        return 0
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = k32.CreateMutexW(None, False, "Local\\UltronHudOpening")
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        if handle:
            k32.CloseHandle(handle)
        _HUD_LAUNCH_LOCK.release()
        return None
    return handle


def _release_hud_launch_guard(handle: int) -> None:
    try:
        if sys.platform == "win32" and handle:
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)
    finally:
        _HUD_LAUNCH_LOCK.release()


def open_hud() -> None:
    """Open the HUD in its own app window (no tabs, no address bar) once the web server
    is up, or bring the one already open to the front."""
    if _focus_hud():
        return
    guard = _acquire_hud_launch_guard()
    if guard is None:
        return

    def go():
        try:
            # Wait for Ultron's own HUD. Another app (e.g. a different vite site) may hold
            # the default port, so check the page itself, not just that the port is open.
            url = HUD
            for _ in range(120):
                env = os.environ.get("ULTRON_HUD_PORT", "")
                ports = [int(env)] if env.isdigit() else range(5173, 5183)
                port = next((p for p in ports if _is_hud(p)), None)
                if port:
                    url = f"http://localhost:{port}/ultron?app=1"  # app=1: the page can float
                    break
                time.sleep(1)
            if _focus_hud():
                return
            if EDGE:  # fixed exe paths, arg lists, no shell (semgrep false positive)
                subprocess.Popen(
                    [str(EDGE), f"--app={url}", "--window-size=1280,820"],  # nosemgrep
                    creationflags=NOWIN,
                )
            else:
                webbrowser.open(url)
            # Keep the guard briefly until Edge creates its window so rapid clicks don't duplicate it.
            for _ in range(20):
                if _hud_window():
                    break
                time.sleep(0.25)
        finally:
            _release_hud_launch_guard(guard)

    try:
        threading.Thread(target=go, daemon=True, name="ultron-open-hud").start()
    except BaseException:
        _release_hud_launch_guard(guard)
        raise


_HUD_RECT: list[int] = []  # where the HUD window was before it floated


def float_hud(on: bool) -> None:
    """Vision mode while Ultron works on the PC: shrink the HUD window to a small camera
    that stays on top of every app (drag it by its title bar), then put it back."""
    from ctypes import wintypes

    user32, hwnd = ctypes.windll.user32, _hud_window()
    if not hwnd or on == bool(_HUD_RECT):
        return
    flags = 0x0010 | 0x0040  # SWP_NOACTIVATE | SWP_SHOWWINDOW: never steal focus
    pos = (
        ctypes.WINFUNCTYPE(  # typed, so HWND_TOPMOST (-1) reaches Windows as a pointer
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.HWND,
            *[ctypes.c_int] * 4,
            wintypes.UINT,
        )(("SetWindowPos", user32))
    )
    if on:
        r = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(r))
        _HUD_RECT[:] = [r.left, r.top, r.right - r.left, r.bottom - r.top]
        user32.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE: un-maximize first
        work = wintypes.RECT()
        user32.SystemParametersInfoW(0x30, 0, ctypes.byref(work), 0)  # SPI_GETWORKAREA
        k = user32.GetDpiForSystem() / 96
        w, h = round(400 * k), round(290 * k)
        x, y = work.right - w - round(16 * k), work.bottom - h - round(16 * k)
        pos(hwnd, -1, x, y, w, h, flags)  # HWND_TOPMOST
    else:
        pos(hwnd, -2, *_HUD_RECT, flags)  # HWND_NOTOPMOST
        _HUD_RECT.clear()


def orb_frames(state: str, size: int):
    """Floating Ultron emblem: neural core enhanced with glowing crimson/state HUD rings."""
    import math
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageSequence

    look = {"follow": "hearing", "starting": "idle", "paused": "idle"}.get(state, state)
    palette = {
        "idle": ((255, 38, 28), (190, 18, 18)),
        "hearing": ((255, 72, 42), (255, 130, 60)),
        "follow": ((255, 88, 48), (255, 150, 70)),
        "thinking": ((255, 155, 30), (255, 210, 75)),
        "speaking": ((255, 30, 22), (255, 95, 65)),
        "error": ((195, 40, 240), (240, 90, 255)),
        "starting": ((125, 135, 150), (85, 95, 110)),
        "paused": ((110, 115, 125), (75, 80, 90)),
    }
    primary, accent = palette.get(state, palette["idle"])
    active = state in ("hearing", "follow", "thinking", "speaking")
    ss = size * 2  # 2x supersampling for crisp anti-aliased HUD rings

    frames = []
    with Image.open(Path(__file__).with_name("widget_orb") / f"{look}.webp") as im:
        raw_frames = list(ImageSequence.Iterator(im))
        n = max(1, len(raw_frames))
        for idx, f in enumerate(raw_frames):
            core = f.convert("RGBA").resize((ss, ss), Image.LANCZOS)
            gray = ImageOps.grayscale(core)
            if state in ("starting", "paused"):
                tinted = Image.merge(
                    "RGBA",
                    (*gray.convert("RGB").split(), core.getchannel("A")),
                )
            else:
                # Boost core contrast and tint with Ultron crimson/state energy
                boosted = ImageEnhance.Contrast(gray).enhance(1.35)
                tinted_rgb = ImageOps.colorize(
                    boosted, black=(12, 2, 4), mid=primary, white=(255, 225, 215)
                )
                tinted = Image.merge("RGBA", (*tinted_rgb.split(), core.getchannel("A")))

            # Soft radial outer glow behind the core
            halo = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
            hd = ImageDraw.Draw(halo)
            pad_h = round(ss * 0.14)
            hd.ellipse(
                (pad_h, pad_h, ss - pad_h, ss - pad_h),
                fill=(*primary, 95 if active else 62),
            )
            halo = halo.filter(ImageFilter.GaussianBlur(radius=max(4, round(ss * 0.08))))

            # Precision rotating HUD rings & angular Ultron crest ticks
            hud = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
            d = ImageDraw.Draw(hud)
            cx = cy = ss / 2.0
            rot = (idx / n) * 360.0 * (2.0 if active else 1.0)

            # Outer segmented arc ring
            r_out = ss * 0.44
            box_out = (cx - r_out, cy - r_out, cx + r_out, cy + r_out)
            w_out = max(2, round(ss * 0.018))
            for k in range(3):
                a0 = rot + k * 120
                d.arc(box_out, start=a0, end=a0 + 76, fill=(*primary, 215 if active else 165), width=w_out)

            # Counter-rotating inner tactical ring
            r_in = ss * 0.36
            box_in = (cx - r_in, cy - r_in, cx + r_in, cy + r_in)
            w_in = max(2, round(ss * 0.013))
            for k in range(4):
                a0 = -rot * 1.5 + k * 90 + 14
                d.arc(box_in, start=a0, end=a0 + 48, fill=(*accent, 210 if active else 140), width=w_in)

            # 4 diagonal Ultron visor/crest tick marks
            r_t0, r_t1 = ss * 0.39, ss * 0.48
            for deg in (45, 135, 225, 315):
                rad = math.radians(deg)
                x0, y0 = cx + r_t0 * math.cos(rad), cy + r_t0 * math.sin(rad)
                x1, y1 = cx + r_t1 * math.cos(rad), cy + r_t1 * math.sin(rad)
                d.line((x0, y0, x1, y1), fill=(*accent, 225 if active else 155), width=w_in)

            composed = Image.alpha_composite(halo, tinted)
            composed = Image.alpha_composite(composed, hud)
            frames.append(composed.resize((size, size), Image.LANCZOS))
    return frames


def widget_label_font(size: int) -> tuple[str, int, str]:
    """Font for the "ULTRON" label under the orb, which is ``size`` pixels wide.

    ``size`` is already scaled to real pixels for the display DPI. Tk reads a
    positive font size as points and scales points by the DPI again, so the
    size is given in pixels instead (a negative size). At 96 DPI the 15 pt
    label is 20 px tall, and it keeps that share of the orb at any scale.
    """
    return ("Segoe UI", -max(13, round(size * 0.16 * 96 / 72)), "bold")


class Widget:
    """Small always-on-top orb: dim when idle, bright while you talk to Ultron. Click = open Ultron, drag = move."""

    KEY = "#010203"  # this colour is see-through on Windows
    ALPHA = {
        "idle": 0.9,
        "follow": 1.0,
        "hearing": 1.0,
        "thinking": 1.0,
        "speaking": 1.0,
        "paused": 0.55,
        "error": 0.9,
        "starting": 0.6,
    }
    ACTIVE = ("hearing", "thinking", "speaking", "follow")
    SIZE = 96

    def __init__(self, app: UltronApp):
        import tkinter as tk

        self.app = app
        self.SIZE = round(
            96 * ctypes.windll.user32.GetDpiForSystem() / 96
        )  # same look at any display scale
        self.root = tk.Tk()
        self.root.withdraw()
        self.win = tk.Toplevel(self.root)
        self.win.overrideredirect(True)
        self.win.attributes(
            "-topmost", True, "-transparentcolor", self.KEY, "-alpha", 0.4
        )
        self.win.configure(bg=self.KEY)
        self.LABEL_H = round(self.SIZE * 0.3)
        self.canvas = tk.Canvas(
            self.win,
            width=self.SIZE,
            height=self.SIZE + self.LABEL_H,
            bg=self.KEY,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self.img = self.canvas.create_image(0, 0, anchor="nw")
        # "U L T R O N" tactical badge under the orb with glowing state accent bar.
        font = widget_label_font(self.SIZE)
        ty = self.SIZE + self.LABEL_H // 2 - 2
        self.canvas.create_text(
            self.SIZE // 2 + 1, ty + 1, text="U L T R O N", fill="#140202", font=font
        )
        self.label_text = self.canvas.create_text(
            self.SIZE // 2, ty, text="U L T R O N", fill="#ff3b2e", font=font
        )
        bar_w = round(self.SIZE * 0.56)
        bx0 = (self.SIZE - bar_w) // 2
        by = self.SIZE + self.LABEL_H - 4
        self.label_bar = self.canvas.create_line(
            bx0, by, bx0 + bar_w, by, fill="#ff2a1f", width=2
        )
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x, y = app.s.get("widget_pos") or (sw - self.SIZE - 24, sh - self.SIZE - 90)
        # keep it on screen, counting every monitor (the virtual desktop)
        m = ctypes.windll.user32.GetSystemMetrics
        vx, vy, vw, vh = m(76), m(77), m(78), m(79)
        x, y = (
            min(max(vx, x), vx + vw - self.SIZE),
            min(max(vy, y), vy + vh - self.SIZE),
        )
        self.win.geometry(f"{self.SIZE}x{self.SIZE + self.LABEL_H}+{x}+{y}")
        self.frames: dict[str, list] = {}
        self.tick, self.press, self.shown = 0, None, None
        # Rendering all looks takes a few seconds, so do it off the UI thread.
        self.pil: dict[str, list] = {}

        def render():
            try:
                for st in (
                    "idle",
                    "starting",
                    "paused",
                    "hearing",
                    "speaking",
                    "thinking",
                    "follow",
                    "error",
                ):
                    self.pil[st] = orb_frames(st, self.SIZE)
            except Exception:
                log.exception("Orb rendering failed")

        threading.Thread(target=render, daemon=True, name="ultron-orb").start()
        self._pill_init(tk, sw)
        self.menu = tk.Menu(self.win, tearoff=0)
        self.menu.add_command(label="Open Ultron", command=open_hud)
        self.menu.add_command(label="Hide this widget", command=app.toggle_widget)
        for ev, fn in (
            ("<ButtonPress-1>", self._down),
            ("<B1-Motion>", self._drag),
            ("<ButtonRelease-1>", self._up),
            ("<Button-3>", lambda e: self.menu.tk_popup(e.x_root, e.y_root)),
        ):
            self.canvas.bind(ev, fn)
        self._frame()

    def _pill_init(self, tk, sw: int) -> None:  # noqa: ANN001
        """Pilot mode's pill (drawn by pilot_pill): top centre, see-through to clicks."""
        from ultron import pilot_pill

        self.pill_k = self.SIZE / 96
        w, h = round(pilot_pill.W * self.pill_k), round(pilot_pill.H * self.pill_k)
        self.pill = tk.Toplevel(self.root)
        self.pill.overrideredirect(True)
        self.pill.attributes("-topmost", True, "-transparentcolor", self.KEY)
        self.pill.configure(bg=self.KEY)
        self.pill_label = tk.Label(self.pill, bg=self.KEY, bd=0, highlightthickness=0)
        self.pill_label.pack()
        self.pill.geometry(f"{w}x{h}+{(sw - w) // 2}+{round(10 * self.pill_k)}")
        self.pill.withdraw()
        self.pill_shown = False
        self.pill_last: tuple = ()
        self.pill.update_idletasks()
        user32 = ctypes.windll.user32
        hwnd = user32.GetParent(self.pill.winfo_id())
        ex = user32.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE: layered, click-through
        user32.SetWindowLongW(hwnd, -20, ex | 0x80000 | 0x20)

    def _pill_frame(self) -> None:
        from PIL import ImageTk

        from ultron import pilot_pill

        status, info = self.app.pilot, self.app.pilot_info
        if bool(status) != self.pill_shown:
            (self.pill.deiconify if status else self.pill.withdraw)()
            self.pill_shown = bool(status)
        if not status:
            return
        working = pilot_pill.mood(status) == "busy" and status != "ready"
        secs = (
            time.time() - info["since"] if working and info["since"] else info["took"]
        )
        frame = (status, info["step"], round(secs, 1), self.tick if working else 0)
        if frame == self.pill_last:  # idle: nothing moves, nothing to draw
            return
        self.pill_last = frame
        self.pill.attributes("-topmost", True)
        img = pilot_pill.render(status, info["step"], secs, self.tick, self.pill_k)
        self.pill_img = ImageTk.PhotoImage(img)  # kept: Tk drops unreferenced images
        self.pill_label.configure(image=self.pill_img)

    def _down(self, e):
        self.press = [e.x_root, e.y_root, self.win.winfo_x(), self.win.winfo_y(), False]

    def _drag(self, e):
        x0, y0, wx, wy, moved = self.press
        dx, dy = e.x_root - x0, e.y_root - y0
        if moved or abs(dx) + abs(dy) > 4:
            self.press[4] = True
            self.win.geometry(f"+{wx + dx}+{wy + dy}")

    def _up(self, _e):
        if self.press and self.press[4]:
            self.app.s["widget_pos"] = [self.win.winfo_x(), self.win.winfo_y()]
            save_settings(self.app.s)
        else:
            open_hud()
        self.press = None

    def _frame(self):
        if self.app.done:
            self.root.destroy()
            return
        self._pill_frame()
        state = self.app.state or "starting"
        visible = self.app.s.get("widget", True)
        if visible != self.shown:
            (self.win.deiconify if visible else self.win.withdraw)()
            self.shown = visible
        if visible:
            self.win.attributes("-topmost", True, "-alpha", self.ALPHA[state])
            from PIL import ImageTk

            for st in (
                state,
                "idle",
            ):  # the idle look stands in until this state's frames are drawn
                if st not in self.frames and st in self.pil:
                    self.frames[st] = [ImageTk.PhotoImage(f) for f in self.pil[st]]
            frames = self.frames.get(state) or self.frames.get("idle")
            if frames:
                self.tick += 1
                i = (
                    self.tick if state in self.ACTIVE else self.tick // 2
                )  # calm states turn slowly
                self.canvas.itemconfigure(self.img, image=frames[i % len(frames)])
            accent = {
                "idle": "#ff3b2e",
                "hearing": "#ff6a33",
                "follow": "#ff8833",
                "thinking": "#ffaa2b",
                "speaking": "#ff241a",
                "error": "#cc33ff",
                "paused": "#7a8290",
                "starting": "#8892a0",
            }.get(state, "#ff3b2e")
            self.canvas.itemconfigure(self.label_text, fill=accent)
            self.canvas.itemconfigure(self.label_bar, fill=accent)
        self.root.after(70, self._frame)

    def run(self):
        self.root.mainloop()


# -- tray app -----------------------------------------------------------------------------------


class UltronApp:
    COLORS = {
        "idle": (255, 40, 30),
        "follow": (255, 90, 40),
        "hearing": (255, 70, 50),
        "thinking": (255, 150, 30),
        "speaking": (255, 30, 20),
        "paused": (110, 110, 110),
        "error": (180, 0, 200),
        "starting": (110, 110, 110),
    }
    TIPS = {
        "idle": 'Ultron: say "Ultron"',
        "follow": "Ultron: listening for your follow-up",
        "hearing": "Ultron: hearing you",
        "thinking": "Ultron: thinking",
        "speaking": "Ultron: speaking",
        "paused": "Ultron: microphone off",
        "error": "Ultron: microphone problem (see desktop.log)",
        "starting": "Ultron: starting up",
    }

    def __init__(self):
        self.started = time.time()
        self.s = load_settings()
        self.mouth = Mouth(self.s)
        self.brain = Brain(self.mouth)
        self.ears = Ears(self)
        self.hud_listening = False
        self.vision_on = True  # Always-on live screen awareness from launch
        self.pilot = ""  # Pilot mode's status while it is on ("" = off)
        self.pilot_info = {"step": 0, "since": 0.0, "took": 0.0}
        self.conversing = False
        self.state = ""
        self.icon = None
        self.done = False

    def _image(self, rgb):
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((4, 4, 60, 60), outline=rgb + (255,), width=6)
        d.ellipse((22, 22, 42, 42), fill=rgb + (255,))
        return img

    def set_state(self, state: str) -> None:
        if state == self.state or self.icon is None:
            return
        self.state = state
        report_state(state)
        self.icon.icon = self._image(self.COLORS[state])
        self.icon.title = self.TIPS[state]

    def _events(self) -> None:
        """Speak reminders / morning brief, pause while HUD listens, and quit if HUD closes."""
        vision = False
        hud_seen = False
        while not getattr(self, "done", False):
            try:
                if _hud_window():
                    hud_seen = True
                elif hud_seen:
                    time.sleep(0.8)
                    if not _hud_window() and not getattr(self, "done", False):
                        log.info("Ultron HUD window closed; shutting down all services")
                        self.quit(self.icon, None)
                        return
                d = httpx.get(
                    f"{API}/v1/ultron/events", params={"client": "desktop"}, timeout=5
                ).json()
                self.hud_listening = bool(d.get("hud_listening"))
                vision = bool(d.get("vision_on"))
                self.vision_on = vision
                float_hud(vision and bool(d.get("vision_mini")))
                self.pilot = (
                    (d.get("pilot_status") or "ready") if d.get("pilot_on") else ""
                )
                self.pilot_info = {
                    k: d.get(f"pilot_{k}") or 0 for k in ("step", "since", "took")
                }
                if d.get("restart_at", 0) > self.started:  # "Ultron, restart yourself"
                    self._restart()
                for ev in d.get("events", []):
                    if (
                        time.time() - ev.get("ts", 0) < 600
                    ):  # don't read out stale reminders
                        self.mouth.say(_persona(ev["text"]))
                        if self.icon is not None:
                            self.icon.notify(ev["text"][:250], "Ultron")
            except Exception:
                pass
            # the float and Pilot's pill follow quickly
            time.sleep(1 if vision or self.pilot else 2)

    def _restart(self) -> None:
        """Finish speaking, stop the services this app started, and exit: the watchdog
        starts a fresh copy, which starts the server again on the current code.
        ponytail: a server this app didn't start keeps running its old code."""
        end = time.time() + 15
        while self.mouth.speaking and time.time() < end:
            time.sleep(0.2)
        log.info("Restarting on request")
        stop_services()
        stop_server()
        os._exit(3)  # nonzero: the watchdog restarts us

    def _set_pilot(self, on: bool) -> None:
        try:
            r = httpx.post(f"{API}/v1/ultron/pilot", params={"on": on}, timeout=5)
            self.pilot = ("ready" if r.json().get("on") else "") if r.is_success else ""
            self.mouth.say(r.json().get("say", ""))
        except Exception:
            log.warning("Couldn't switch Pilot mode", exc_info=True)

    def _toggle(self, key: str):
        def fn(_icon, _item):
            self.s[key] = not self.s[key]
            save_settings(self.s)
            if key == "listening" and not self.s[key]:
                self.mouth.stop()

        return fn

    def _set_mic(self, name: str):
        def fn(_icon, _item):
            self.s["mic"] = name
            save_settings(self.s)
            self.ears.restart.set()

        return fn

    def menu(self):
        import pystray
        from pystray import MenuItem as Item

        mics = [
            Item(
                n,
                self._set_mic(n),
                checked=lambda _i, n=n: self.s["mic"] == n,
                radio=True,
            )
            for n in list_mics()
        ]
        return pystray.Menu(
            Item("Open Ultron", lambda *_: open_hud(), default=True),
            Item(
                "Wake word ('Ultron')",
                lambda *_: __import__("ultron.wake_word", fromlist=["set_enabled"]).set_enabled(
                    not __import__("ultron.wake_word", fromlist=["is_enabled"]).is_enabled()
                ),
                checked=lambda _i: __import__("ultron.wake_word", fromlist=["is_enabled"]).is_enabled(),
            ),
            Item(
                "Floating widget",
                lambda *_: self.toggle_widget(),
                checked=lambda _i: self.s.get("widget", True),
            ),
            Item(
                'Listening ("Ultron")',
                self._toggle("listening"),
                checked=lambda _i: self.s["listening"],
            ),
            Item(
                "Private voice (offline, robotic)",
                self._toggle("private_voice"),
                checked=lambda _i: self.s["private_voice"],
            ),
            Item("Microphone", pystray.Menu(*mics)),
            Item(
                "Start with Windows",
                lambda *_: set_autostart(not autostart_on()),
                checked=lambda _i: autostart_on(),
            ),
            Item(
                "Pilot mode (I drive the PC)",
                lambda *_: self._set_pilot(not self.pilot),
                checked=lambda _i: bool(self.pilot),
            ),
            pystray.Menu.SEPARATOR,
            Item(
                "Support Ultron",
                lambda *_: webbrowser.open(
                    "https://github.com/codeWithNitish01/OpenUltron#support-ultron"
                ),
            ),
            Item("Quit Ultron", self.quit),
        )

    def toggle_widget(self) -> None:
        self.s["widget"] = not self.s.get("widget", True)
        save_settings(self.s)

    def quit(self, icon, _item) -> None:
        self.done = True
        try:
            (HOME_DIR / "clean_exit.flag").write_text("1", encoding="utf-8")
        except OSError:
            pass
        self.mouth.stop()
        stop_services()
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
        os._exit(0)

    def _boot(self) -> None:
        self.set_state("starting")
        ensure_services()
        # Online as soon as the brain answers; the voice models keep loading in the background.
        self.set_state("idle")
        threading.Thread(target=self._events, daemon=True, name="ultron-events").start()
        threading.Thread(target=self.ears.run, daemon=True, name="ultron-ears").start()
        threading.Thread(
            target=self._resource_guard, daemon=True, name="ultron-ram-guard"
        ).start()
        threading.Thread(
            target=self._vision_watcher, daemon=True, name="ultron-vision-watch"
        ).start()
        threading.Thread(
            target=self._telegram_listener, daemon=True, name="ultron-tg-listen"
        ).start()
        threading.Thread(
            target=self._hotkey_listener, daemon=True, name="ultron-panic-hotkey"
        ).start()
        try:
            from ultron.server import briefings, clipboard_watcher

            clipboard_watcher.start_watcher(self)
            briefings.start_scheduler(self)
            threading.Thread(
                target=self._supervise_call_server, daemon=True, name="ultron-call-srv"
            ).start()
        except Exception:
            log.warning("Failed to start background services/call server", exc_info=True)
        self.mouth.say("Sir, Ultron online. What are we doing today?")
        if os.environ.get("ULTRON_STARTUP_BRIEF", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        ):
            threading.Thread(
                target=self._startup_brief, daemon=True, name="ultron-brief"
            ).start()

    def _supervise_call_server(self) -> None:
        """Keep the local live call server (127.0.0.1:8765) alive without dying silently."""
        from ultron.server import ultron_call_server

        retries = 0
        while not getattr(self, "done", False):
            if _port_open(8765):
                time.sleep(5)
                continue
            try:
                log.info("Starting Ultron live call server on 127.0.0.1:8765 (attempt %d)", retries + 1)
                ultron_call_server.serve(host="127.0.0.1", port=8765)
            except Exception:
                log.exception("Ultron live call server crashed on 127.0.0.1:8765")
            retries += 1
            if retries > 5:
                log.error("Ultron live call server exceeded max restart attempts; stopping supervisor")
                return
            time.sleep(min(30, 2 * retries))

    def _startup_brief(self) -> None:
        try:
            r = httpx.post(
                f"{API}/v1/ultron/reply",
                json={"message": "Give me a brief startup update: my reminders, emails if connected, and PC status in two short sentences.", "conv": "startup"},
                timeout=30,
            )
            if r.is_success:
                text = (r.json().get("reply") or "").strip()
                if text:
                    self.mouth.say(text)
        except Exception:
            pass

    def _pick_ram_hog(self) -> tuple[list[Any], str] | tuple[None, str]:
        """Find the largest safe-to-close background RAM hog (never games, Windows, or Ultron)."""
        import psutil
        from ultron.server.pc_control import _PROTECTED

        fg_pid = 0
        try:
            fg = ctypes.windll.user32.GetForegroundWindow()
            if fg:
                pid_val = ctypes.c_ulong()
                ctypes.windll.user32.GetWindowThreadProcessId(fg, ctypes.byref(pid_val))
                fg_pid = pid_val.value
        except Exception:
            pass

        keep = set(_PROTECTED) | {
            "antigravity",
            "language_server_windows_x64",
            "msedgewebview2",
            "msedge",
            "steam",
            "steamwebhelper",
            "robloxplayerbeta",
            "epicgameslauncher",
            "riotclientservices",
            "valorant",
            "cs2",
            "dota2",
            "searchhost",
            "startmenuexperiencehost",
            "textinputhost",
            "shellexperiencehost",
        }
        groups: dict[str, list[Any]] = {}
        totals: dict[str, float] = {}
        for p in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                if p.info["pid"] == fg_pid:
                    continue
                name = (p.info["name"] or "").lower().removesuffix(".exe")
                if not name or name in keep:
                    continue
                mb = p.info["memory_info"].rss / 2**20
                groups.setdefault(name, []).append(p)
                totals[name] = totals.get(name, 0.0) + mb
            except (psutil.Error, TypeError, AttributeError):
                pass
        if not totals:
            return None, ""
        best = max(totals, key=lambda n: totals[n])
        if totals[best] < 250:
            return None, ""
        return groups[best], f"{best} ({round(totals[best])} MB)"

    def _smart_checkin(self, vm: Any) -> str:
        """Build a short, context-aware Ultron check-in referencing live app, RAM, or routine."""
        import random

        candidates: list[str] = []
        pct = round(vm.percent)
        free_gb = round(vm.available / (1024**3), 1)
        if pct >= 75:
            candidates.append(
                f"Sir, RAM is climbing to {pct} percent with {free_gb} gigs free. Say free RAM if you want me to clear headroom."
            )
        try:
            from ultron.server import app_tracker

            fg = app_tracker._current or app_tracker._foreground_app()
            if fg:
                candidates.append(
                    f"Still on {fg}, sir? {free_gb} gigs of RAM free and running smoother than Jarvis ever could."
                )
            rt = app_tracker.routine_summary()
            next_apps = rt.get("next_apps") or []
            if next_apps:
                top_next = next_apps[0]["app"]
                candidates.append(
                    f"Quick heads up, sir—you usually switch to {top_next} around this hour. Want me to open it?"
                )
        except Exception:
            pass
        try:
            from ultron.server import assistant_tools

            rem = assistant_tools.run("list_reminders", {}, "")
            items = rem.get("reminders") if isinstance(rem, dict) else None
            if items:
                txt = str(items[0].get("text") or "").strip()[:50]
                if txt:
                    candidates.append(
                        f"Friendly reminder, sir: {txt}. Say the word when you want it handled."
                    )
        except Exception:
            pass
        if not candidates:
            candidates.append(
                f"Systems nominal, sir—{free_gb} gigs of RAM free and standing by."
            )
        return random.choice(candidates)

    def _trigger_panic(self) -> None:
        """Stop TTS, clear pending confirmations, unload Ollama, and notify user."""
        self.mouth.stop()
        try:
            httpx.post(f"{API}/v1/ultron/panic", timeout=4)
        except Exception:
            pass
        self.set_state("idle")
        if self.icon is not None:
            try:
                self.icon.notify("Emergency reset complete — RAM cleared.", "Ultron")
            except Exception:
                pass

    def _hotkey_listener(self) -> None:
        """Register global Ctrl+Shift+U emergency reset hotkey via Win32 RegisterHotKey."""
        if os.name != "nt":
            return
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        MOD_CONTROL, MOD_SHIFT, VK_U, HOTKEY_ID = 0x0002, 0x0004, 0x55, 1
        if not user32.RegisterHotKey(None, HOTKEY_ID, MOD_CONTROL | MOD_SHIFT, VK_U):
            log.warning("Could not register Ctrl+Shift+U panic hotkey")
            return
        msg = wintypes.MSG()
        try:
            while not getattr(self, "done", False):
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                    if msg.message == 0x0312 and msg.wParam == HOTKEY_ID:  # WM_HOTKEY
                        self._trigger_panic()
                time.sleep(0.1)
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)

    def _telegram_listener(self) -> None:
        """Two-way Telegram command listener so commands sent on Telegram execute on PC."""
        from ultron.server import assistant_tools
        from ultron.server.cloud_router import _load_keys

        keys = _load_keys()
        token = (os.environ.get("TELEGRAM_BOT_TOKEN") or keys.get("TELEGRAM_BOT_TOKEN", "")).strip()
        allowed = {
            c.strip()
            for c in (os.environ.get("TELEGRAM_CHAT_ID") or keys.get("TELEGRAM_CHAT_ID", "")).split(",")
            if c.strip()
        }
        if not token or not allowed:
            return
        offset = 0
        try:
            r0 = httpx.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params={"timeout": 0, "limit": 5},
                timeout=5,
            )
            if r0.is_success:
                res = r0.json().get("result") or []
                if res:
                    offset = int(res[-1]["update_id"]) + 1
        except Exception:
            pass
        while not getattr(self, "done", False):
            try:
                r = httpx.get(
                    f"https://api.telegram.org/bot{token}/getUpdates",
                    params={"offset": offset, "timeout": 15, "allowed_updates": ["message"]},
                    timeout=20,
                )
                if not r.is_success:
                    time.sleep(5)
                    continue
                for upd in r.json().get("result") or []:
                    offset = max(offset, int(upd["update_id"]) + 1)
                    msg = upd.get("message") or {}
                    chat_id = str((msg.get("chat") or {}).get("id") or "")
                    user_id = str((msg.get("from") or {}).get("id") or "") or None
                    txt = str(msg.get("text") or "").strip()
                    vn = msg.get("voice") or msg.get("audio")
                    from ultron.server import telegram_orders, telegram_voice

                    if not telegram_orders.is_allowed_telegram(chat_id, user_id):
                        continue
                    if vn and vn.get("file_id"):
                        res = telegram_voice.handle_incoming_voice(chat_id, user_id, vn["file_id"])
                        rep = (res.get("reply") or "").strip()
                        if rep:
                            telegram_voice.send_voice_reply(chat_id, rep)
                        continue
                    if not txt:
                        continue
                    if txt.lower().startswith(("/order", "/status", "/cancel", "/snooze", "/kill", "/call", "/hangup", "/endcall", "yes ", "no ")):
                        res = telegram_orders.handle_message(chat_id, user_id, txt)
                        rep = (res.get("reply") or "").strip()
                        if rep:
                            assistant_tools._telegram(rep)
                        continue
                    resp = httpx.post(
                        f"{API}/v1/ultron/reply",
                        json={
                            "conversation_id": f"telegram:{chat_id}",
                            "messages": [{"role": "user", "content": txt}],
                            "spoken": False,
                        },
                        timeout=60,
                    )
                    if resp.is_success:
                        rep = (resp.json().get("text") or resp.json().get("reply") or "").strip()
                        if rep:
                            assistant_tools._telegram(rep)
            except Exception:
                time.sleep(5)

    def _vision_watcher(self) -> None:
        """Throttled 4s live screen watcher when Vision Mode is ON (hash-diffed, zero base64 bloat)."""
        import gc

        last_hash = ""
        game_names = ("valorant", "cs2", "robloxplayerbeta", "eldenring", "cyberpunk", "gta")
        while not getattr(self, "done", False):
            time.sleep(4)
            if not getattr(self, "vision_on", False):
                last_hash = ""
                continue
            img = None
            thumb = None
            try:
                from PIL import ImageGrab
                from ultron.server import app_tracker, assistant_tools

                fg = (app_tracker._current or "").lower()
                if any(g in fg for g in game_names):
                    continue
                img = ImageGrab.grab()
                thumb = img.convert("L").resize((8, 8))
                pixels = list(thumb.getdata())
                avg = sum(pixels) / 64.0
                ahash = "".join("1" if p > avg else "0" for p in pixels)
                if ahash == last_hash:
                    continue
                last_hash = ahash
                summary = assistant_tools._read_screen_uia("live watcher")[:200]
                if summary:
                    httpx.post(
                        f"{API}/v1/ultron/live_screen",
                        json={"summary": summary},
                        timeout=3,
                    )
            except Exception:
                pass
            finally:
                del img, thumb
                gc.collect()

    def _resource_guard(self) -> None:
        """Soft trim at 8.5 GB Ultron/Ollama or 75% RAM; emergency unload at 9.5 GB or >=80% RAM + Telegram alert."""
        import gc
        import psutil
        from ultron.server import assistant_tools

        last_soft = 0.0
        last_warn = 0.0
        last_kill = 0.0
        last_chat = time.time()
        local_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
        while not getattr(self, "done", False):
            time.sleep(25)
            try:
                vm = psutil.virtual_memory()
                ultron_gb = 0.0
                for p in psutil.process_iter(["name", "memory_info"]):
                    try:
                        pn = (p.info.get("name") or "").lower()
                        if "ollama" in pn or "ultron" in pn:
                            ultron_gb += p.info["memory_info"].rss / (1024**3)
                    except (psutil.Error, AttributeError):
                        pass

                if (ultron_gb >= 8.5 or 75 <= vm.percent < 80) and time.time() - last_soft > 240:
                    last_soft = time.time()
                    gc.collect()
                    if self.s.get("listening", True) and not self.mouth.speaking:
                        self.mouth.say(
                            f"Heads up, sir: RAM is at {round(vm.percent)} percent. Say free RAM if you want headroom."
                        )
                        last_chat = time.time()

                if (ultron_gb >= 9.5 or vm.percent >= 80) and time.time() - last_warn > 150:
                    last_warn = time.time()
                    gc.collect()
                    msg = f"Sir, RAM hit {round(vm.percent)}% ({ultron_gb:.1f} GB Ultron). Garbage collected buffers."
                    self.mouth.say(msg)
                    assistant_tools._telegram(f"⚠️ {msg}")
                    last_chat = time.time()

                vm = psutil.virtual_memory()
                auto_kill = os.environ.get("ULTRON_AUTO_KILL_RAM", "1").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                )
                if auto_kill and vm.percent >= 85 and time.time() - last_kill > 120:
                    procs, label = self._pick_ram_hog()
                    if procs:
                        last_kill = time.time()
                        for p in procs:
                            try:
                                p.terminate()
                            except psutil.Error:
                                pass
                        self.mouth.say(
                            f"I have terminated {label} to free up some RAM usage."
                        )
                        last_chat = time.time()
                elif (
                    self.s.get("listening", True)
                    and not self.mouth.speaking
                    and time.time() - self.mouth.last_spoke > 1200
                    and time.time() - last_chat > 1200
                ):
                    last_chat = time.time()
                    self.mouth.say(self._smart_checkin(vm))
            except Exception:
                pass

    def run(self) -> None:
        import pystray

        self.icon = pystray.Icon(
            "ultron",
            self._image(self.COLORS["starting"]),
            "Ultron: starting up",
            self.menu(),
        )
        threading.Thread(target=self._boot, daemon=True, name="ultron-boot").start()
        self.icon.run_detached()  # tray runs in the background; the widget needs the main thread
        Widget(self).run()


def watchdog() -> None:
    """Run the app in a child process and start it again if it crashes.

    The audio and tray libraries are native code; a crash there (Windows heap corruption)
    can't be caught in Python. Quit from the tray exits with 0 and ends this too.
    """
    args = [a for a in sys.argv[1:] if a != "--child"]
    clean_flag = HOME_DIR / "clean_exit.flag"
    crashes: list[float] = []
    while True:
        try:
            clean_flag.unlink(missing_ok=True)
        except OSError:
            pass
        rc = subprocess.call(
            [sys.executable, "-m", "ultron.ultron_desktop", "--child", *args]
        )
        if rc == 0 or clean_flag.exists():
            try:
                clean_flag.unlink(missing_ok=True)
            except OSError:
                pass
            return
        now = time.time()
        crashes = [t for t in crashes if now - t < 300] + [now]
        log.error("Ultron desktop exited with code %#x; restarting", rc & 0xFFFFFFFF)
        if len(crashes) > 5:  # crashing over and over: stop instead of looping forever
            log.error("Ultron desktop keeps crashing; giving up")
            return
        time.sleep(3)


def main() -> None:
    HOME_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        filename=HOME_DIR / "desktop.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # no line per 4-second poll
    if "--child" not in sys.argv:
        watchdog()
        return
    # One copy only (a second one would answer every question twice).
    ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\UltronDesktop")
    if ctypes.windll.kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
        if "--open" in sys.argv:  # already running: the shortcut just opens the window
            open_hud()
            time.sleep(3)
        return
    try:  # draw the orb at real pixels (sharp) instead of letting Windows stretch it
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    load_env()
    open_hud()  # always show the window with the orb, also after a restart
    try:
        UltronApp().run()
    except Exception:
        log.exception("Ultron desktop crashed")
        raise


if __name__ == "__main__":
    if "--check" in sys.argv:  # quick self-check, no mic or tray
        assert (
            _WAKE_PREFIX.sub("", "Hey Ultron, what's the time?").strip()
            == "what's the time?"
        )
        assert (
            _WAKE_PREFIX.match(" He Ultron")
            and _WAKE_PREFIX.match("Altron.")
            and not _WAKE_PREFIX.match("Ultraviolet light")
        )
        assert _HALLUCINATION.match("Thank you.") and not _HALLUCINATION.match(
            "thank you for the help"
        )
        assert _STOP.match("stop") and not _STOP.match("stop the music")
        print("mic:", pick_mic(""), list_mics())
        print("desktop checks ok")
    else:
        main()
