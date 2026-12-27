"""Multi-brain parallel dispatcher for OpenUltron (free-tier Gemini Flash lanes + timeouts)."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import time
from typing import Any, Callable

logger = logging.getLogger("ultron.multi_brain")

# Sequential-only GUI tools (never race mouse/keyboard actions)
_SEQUENTIAL_TOOLS = frozenset({"desktop_click", "desktop_type", "desktop_keys", "pilot_mode"})

# Specialized free-tier Gemini Flash lanes (zero local RAM residency)
BRAIN_LANES: dict[str, str] = {
    "fast": os.environ.get("ULTRON_FAST_BRAIN", "gemini-2.5-flash-lite"),
    "primary": os.environ.get("ULTRON_BRAIN_MODEL", "gemini-3-flash-preview"),
    "web": os.environ.get("ULTRON_WEB_BRAIN", "gemini-2.5-flash"),
}

DEFAULT_TOOL_TIMEOUT_S = float(os.environ.get("ULTRON_TOOL_TIMEOUT_S", "20"))


def run_with_timeout(fn: Callable[..., str], *args: Any, timeout_s: float = DEFAULT_TOOL_TIMEOUT_S) -> str:
    """Run a single tool call with a hard non-blocking timeout so nothing can hang."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn, *args)
    try:
        return str(fut.result(timeout=timeout_s))
    except concurrent.futures.TimeoutError:
        return f"Timed out after {int(timeout_s)}s; skipped to keep Ultron responsive."
    except Exception as exc:
        return f"Tool error: {exc}"
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_parallel_tools(
    calls: list[dict[str, Any]],
    exec_fn: Callable[[dict[str, Any]], str],
    timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
) -> list[str]:
    """Execute independent tool calls in parallel; keep GUI-mutating calls sequential."""
    if not calls:
        return []
    if len(calls) == 1:
        return [run_with_timeout(exec_fn, calls[0], timeout_s=timeout_s)]

    has_seq = any((c.get("function") or {}).get("name", "") in _SEQUENTIAL_TOOLS for c in calls)
    if has_seq:
        return [run_with_timeout(exec_fn, c, timeout_s=timeout_s) for c in calls]

    results: list[str] = [""] * len(calls)
    workers = min(4, len(calls))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    try:
        futs = {pool.submit(exec_fn, c): idx for idx, c in enumerate(calls)}
        done, not_done = concurrent.futures.wait(futs.keys(), timeout=timeout_s)
        for fut in done:
            idx = futs[fut]
            try:
                results[idx] = str(fut.result())
            except Exception as exc:
                results[idx] = f"Tool error: {exc}"
        for fut in not_done:
            idx = futs[fut]
            name = (calls[idx].get("function") or {}).get("name", "tool")
            results[idx] = f"{name} timed out after {int(timeout_s)}s."
        return results
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _run_subtask(task: str) -> dict[str, Any]:
    """Route one independent subtask to the fastest specialized lane."""
    t0 = time.time()
    q = (task or "").strip()
    low = q.lower()
    try:
        if any(k in low for k in ("weather", "news", "time", "timing", "jummah", "price", "score", "search", "dubai")):
            from ultron.server import web_intel

            ans = web_intel.search(q)
            return {"task": q, "lane": "web", "ms": int((time.time() - t0) * 1000), "result": ans}

        if any(k in low for k in ("ram", "cpu", "memory", "system", "disk", "health")):
            from ultron.server import pc_control

            res = pc_control.run("system_monitor", {}, q)
            return {"task": q, "lane": "pc", "ms": int((time.time() - t0) * 1000), "result": str(res)}

        if any(k in low for k in ("email", "gmail", "inbox", "unread")):
            from ultron.server import ultron_brain

            res = ultron_brain.check_email(5, "")
            return {"task": q, "lane": "comms", "ms": int((time.time() - t0) * 1000), "result": str(res)}

        # General fast-lane Gemini worker
        from google import genai
        from ultron.server.cloud_router import _load_keys

        keys = _load_keys()
        key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or keys.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return {"task": q, "lane": "fast", "ms": int((time.time() - t0) * 1000), "result": "GEMINI_API_KEY not configured."}
        client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
        resp = client.models.generate_content(
            model=BRAIN_LANES["fast"],
            contents=f"Answer in 1-2 crisp Ultron sentences (no filler): {q}",
        )
        txt = (getattr(resp, "text", None) or "").strip()
        return {"task": q, "lane": "fast", "ms": int((time.time() - t0) * 1000), "result": txt}
    except Exception as exc:
        return {"task": q, "lane": "error", "ms": int((time.time() - t0) * 1000), "result": f"Subtask error: {exc}"}


def run_parallel_tasks(tasks: list[str], timeout_s: float = 25.0) -> dict[str, Any]:
    """Fan out multiple independent tasks across concurrent brain lanes."""
    clean = [str(t).strip() for t in (tasks or []) if str(t).strip()][:4]
    if not clean:
        return {"tasks": [], "elapsed_ms": 0}
    t0 = time.time()
    out: list[dict[str, Any]] = [{} for _ in clean]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(clean))
    try:
        futs = {pool.submit(_run_subtask, task): i for i, task in enumerate(clean)}
        done, not_done = concurrent.futures.wait(futs.keys(), timeout=timeout_s)
        for fut in done:
            i = futs[fut]
            try:
                out[i] = fut.result()
            except Exception as exc:
                out[i] = {"task": clean[i], "lane": "error", "ms": 0, "result": str(exc)}
        for fut in not_done:
            i = futs[fut]
            out[i] = {"task": clean[i], "lane": "timeout", "ms": int(timeout_s * 1000), "result": f"Timed out after {int(timeout_s)}s."}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return {"tasks": out, "elapsed_ms": int((time.time() - t0) * 1000)}
