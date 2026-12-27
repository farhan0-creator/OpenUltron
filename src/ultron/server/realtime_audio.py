"""Low-latency decoupled audio pipeline with monotonic turn fencing & telemetry."""

from __future__ import annotations

import collections
import concurrent.futures
import logging
import os
import queue
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

logger = logging.getLogger("ultron.realtime_audio")

SR = 16000
FRAME_SAMPLES = 480  # 30 ms at 16 kHz


@dataclass
class TurnTelemetry:
    turn_id: int
    capture_end_ms: float = 0.0
    vad_end_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ms: float = 0.0
    llm_first_token_ms: float = 0.0
    tts_ms: float = 0.0
    tts_first_chunk_ms: float = 0.0
    total_ms: float = 0.0
    dropped_turns: int = 0
    finish_reason: str = "completed"
    turn_complete: bool = True
    transcript: str = ""
    barge_in: bool = False


class BoundedDropQueue:
    """Thread-safe bounded queue (maxsize=2) that drops the oldest item on overflow."""

    def __init__(self, maxsize: int = 2) -> None:
        self.maxsize = max(1, maxsize)
        self._q: queue.Queue[Any] = queue.Queue(maxsize=self.maxsize)
        self.dropped_items = 0
        self._lock = threading.Lock()

    def put_drop_oldest(self, item: Any) -> None:
        with self._lock:
            while self._q.full():
                try:
                    self._q.get_nowait()
                    self.dropped_items += 1
                except queue.Empty:
                    break
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def get(self, timeout: float = 0.2) -> Any:
        return self._q.get(timeout=timeout)

    def clear(self) -> int:
        cleared = 0
        with self._lock:
            while True:
                try:
                    self._q.get_nowait()
                    cleared += 1
                except queue.Empty:
                    break
        return cleared

    def qsize(self) -> int:
        return self._q.qsize()


class TurnFence:
    """Monotonic turn counter + in-flight future cancellation for instant barge-in."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_turn_id = 0
        self._last_bump_ms = time.monotonic() * 1000.0
        self._dropped_turns = 0
        self._inflight: list[concurrent.futures.Future[Any]] = []
        self._on_cancel: list[Callable[[], None]] = []

    @property
    def active_turn_id(self) -> int:
        with self._lock:
            return self._active_turn_id

    @property
    def dropped_turns(self) -> int:
        with self._lock:
            return self._dropped_turns

    def register_cancel_hook(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._on_cancel.append(fn)

    def register_future(self, fut: concurrent.futures.Future[Any]) -> None:
        with self._lock:
            self._inflight = [f for f in self._inflight if not f.done()]
            self._inflight.append(fut)

    def bump(self, *, barge_in: bool = False) -> tuple[int, float]:
        """Atomically advance turn_id, cancel in-flight futures, and flush callbacks."""
        with self._lock:
            if barge_in and any(not f.done() for f in self._inflight):
                self._dropped_turns += 1
            self._active_turn_id += 1
            tid = self._active_turn_id
            now_ms = time.monotonic() * 1000.0
            self._last_bump_ms = now_ms
            for fut in self._inflight:
                if not fut.done():
                    fut.cancel()
            self._inflight.clear()
            hooks = list(self._on_cancel)
        for h in hooks:
            try:
                h()
            except Exception:
                pass
        return tid, now_ms

    def is_current(self, turn_id: int) -> bool:
        with self._lock:
            return turn_id == self._active_turn_id


class EnergyVAD:
    """Lightweight energy + hangover VAD (350-500 ms silence hangover, optional webrtcvad)."""

    def __init__(self, hangover_ms: int = 400, energy_threshold: float = 0.015) -> None:
        self.hangover_frames = max(1, int(hangover_ms / 30))
        self.energy_threshold = energy_threshold
        self._vad = None
        try:
            import webrtcvad  # type: ignore

            self._vad = webrtcvad.Vad(2)
        except Exception:
            self._vad = None

    def is_speech(self, pcm_f32: np.ndarray) -> bool:
        if len(pcm_f32) == 0:
            return False
        rms = float(np.sqrt(np.mean(pcm_f32.astype(np.float32) ** 2)))
        if self._vad is not None and len(pcm_f32) == FRAME_SAMPLES:
            try:
                pcm16 = np.clip(pcm_f32 * 32768.0, -32768, 32767).astype(np.int16).tobytes()
                return bool(self._vad.is_speech(pcm16, SR)) and rms > (self.energy_threshold * 0.5)
            except Exception:
                pass
        return rms >= self.energy_threshold

    def segment_utterance(self, frames: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """Trim trailing silence beyond hangover_frames and return (audio, vad_end_ms)."""
        active: list[np.ndarray] = []
        silent_run = 0
        started = False
        for fr in frames:
            if self.is_speech(fr):
                started = True
                silent_run = 0
                active.append(fr)
            elif started:
                silent_run += 1
                active.append(fr)
                if silent_run >= self.hangover_frames:
                    break
        vad_end_ms = time.monotonic() * 1000.0
        if not active:
            return np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32), vad_end_ms
        return np.concatenate(active).astype(np.float32), vad_end_ms


class FastSTTWorker:
    """Thread-safe faster-whisper STT worker (beam_size=1, vad_filter=True)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or os.environ.get("ULTRON_DESKTOP_STT", "small.en")).strip()
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            device = "cpu"
            compute_type = "int8"
            try:
                import ctranslate2  # type: ignore

                if ctranslate2.get_cuda_device_count() > 0:
                    device = "cuda"
                    compute_type = "float16"
            except Exception:
                pass
            self._model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
            logger.info("FastSTTWorker loaded %s (%s/%s)", self.model_name, device, compute_type)
            return self._model

    def transcribe_pcm(self, audio: np.ndarray) -> tuple[str, float, float]:
        """Transcribe 16kHz float32 mono PCM. Returns (text, avg_logprob, stt_ms)."""
        t0 = time.monotonic()
        if len(audio) == 0:
            return "", -1.0, 0.0
        model = self._ensure_model()
        segs, _info = model.transcribe(
            audio.astype(np.float32),
            language="en",
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=True,
        )
        texts: list[str] = []
        probs: list[float] = []
        for s in segs:
            t = (s.text or "").strip()
            if t:
                texts.append(t)
                probs.append(float(getattr(s, "avg_logprob", -0.5)))
        stt_ms = (time.monotonic() - t0) * 1000.0
        avg_prob = sum(probs) / len(probs) if probs else -1.0
        return " ".join(texts).strip(), avg_prob, stt_ms

    def transcribe_file(self, path: str) -> tuple[str, float, float]:
        """Decode any audio file (e.g. Telegram OGG/Opus) via ffmpeg to 16kHz PCM and transcribe."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg binary not found in PATH")
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"],
            capture_output=True,
            timeout=20,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"ffmpeg decode failed ({proc.returncode})")
        pcm = np.frombuffer(proc.stdout, dtype=np.float32)
        return self.transcribe_pcm(pcm)


class RealtimeAudioPipeline:
    """Decoupled bounded-queue pipeline: Capture -> VAD -> STT -> LLM -> TTS."""

    def __init__(self) -> None:
        self.fence = TurnFence()
        self.vad = EnergyVAD(hangover_ms=400)
        self.stt = FastSTTWorker()
        self.capture_q = BoundedDropQueue(maxsize=2)
        self.stt_q = BoundedDropQueue(maxsize=2)
        self.tts_q = BoundedDropQueue(maxsize=2)
        self.telemetry_ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=100)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rt-audio")
        self.fence.register_cancel_hook(self.tts_q.clear)
        self.fence.register_cancel_hook(self.stt_q.clear)

    def process_utterance(
        self,
        frames: list[np.ndarray],
        llm_fn: Callable[[str], str],
        tts_fn: Callable[[str], float],
        *,
        barge_in: bool = False,
    ) -> TurnTelemetry | None:
        """Execute a fenced utterance turn end-to-end with stage telemetry."""
        t_start = time.monotonic() * 1000.0
        turn_id, capture_end_ms = self.fence.bump(barge_in=barge_in)
        self.capture_q.put_drop_oldest(frames)
        raw_frames = self.capture_q.get(timeout=0.5)
        audio, vad_end_ms = self.vad.segment_utterance(raw_frames)
        if not self.fence.is_current(turn_id):
            return None

        self.stt_q.put_drop_oldest((turn_id, audio))
        _tid, seg_audio = self.stt_q.get(timeout=0.5)
        fut_stt = self._pool.submit(self.stt.transcribe_pcm, seg_audio)
        self.fence.register_future(fut_stt)
        text, _prob, stt_ms = fut_stt.result(timeout=20)
        if not self.fence.is_current(turn_id) or not text:
            return None

        t_llm = time.monotonic() * 1000.0
        fut_llm = self._pool.submit(llm_fn, text)
        self.fence.register_future(fut_llm)
        reply = str(fut_llm.result(timeout=25))
        llm_ms = (time.monotonic() * 1000.0) - t_llm
        if not self.fence.is_current(turn_id):
            return None

        self.tts_q.put_drop_oldest((turn_id, reply))
        _tid2, tts_text = self.tts_q.get(timeout=0.5)
        t_tts = time.monotonic() * 1000.0
        fut_tts = self._pool.submit(tts_fn, tts_text)
        self.fence.register_future(fut_tts)
        _ = fut_tts.result(timeout=20)
        tts_ms = (time.monotonic() * 1000.0) - t_tts
        if not self.fence.is_current(turn_id):
            return None

        total_ms = (time.monotonic() * 1000.0) - t_start
        tel = TurnTelemetry(
            turn_id=turn_id,
            capture_end_ms=round(capture_end_ms, 2),
            vad_end_ms=round(vad_end_ms, 2),
            stt_ms=round(stt_ms, 2),
            llm_ms=round(llm_ms, 2),
            llm_first_token_ms=round(llm_ms, 2),
            tts_ms=round(tts_ms, 2),
            tts_first_chunk_ms=round(tts_ms, 2),
            total_ms=round(total_ms, 2),
            dropped_turns=self.fence.dropped_turns,
            finish_reason="completed",
            turn_complete=True,
            transcript=text,
            barge_in=barge_in,
        )
        self.telemetry_ring.append(asdict(tel))
        logger.info(
            "turn=%d stt_ms=%.1f llm_first_token_ms=%.1f tts_first_chunk_ms=%.1f total_ms=%.1f finish_reason=%s turn_complete=%s dropped=%d",
            tel.turn_id,
            tel.stt_ms,
            tel.llm_first_token_ms,
            tel.tts_first_chunk_ms,
            tel.total_ms,
            tel.finish_reason,
            tel.turn_complete,
            tel.dropped_turns,
        )
        return tel

    def snapshot(self) -> dict[str, Any]:
        return {
            "active_turn_id": self.fence.active_turn_id,
            "dropped_turns": self.fence.dropped_turns,
            "queue_drops": {
                "capture": self.capture_q.dropped_items,
                "stt": self.stt_q.dropped_items,
                "tts": self.tts_q.dropped_items,
            },
            "recent_turns": list(self.telemetry_ring)[-10:],
        }


_PIPELINE: RealtimeAudioPipeline | None = None


def get_pipeline() -> RealtimeAudioPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = RealtimeAudioPipeline()
    return _PIPELINE
