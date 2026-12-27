"""Direct 3-provider fused router (Gemini -> Groq -> OpenRouter :free).

Bypasses slow local proxies (FreeLLMAPI/OmniRoute) and generic error wrappers.
Reads API keys strictly from C:\\Users\\Administrator\\OpenUltron\\.env (never logs secrets),
uses persistent async HTTP connections with strict short timeouts (connect=2s, read=6s),
normalizes OpenAI Chat Completions history/tool calls, and enforces per-provider 30s cooldowns.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import queue
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger("ultron.router")

ENV_PATH = Path(__file__).resolve().parents[3] / ".env"

CONNECT_TIMEOUT_S = 2.0
READ_TIMEOUT_S = 6.0
COOLDOWN_SECONDS = 30.0


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    url: str
    key_env: str
    default_model: str
    display_prefix: str


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        key_env="GEMINI_API_KEY",
        default_model="gemini-3.1-flash-lite",
        display_prefix="",
    ),
    ProviderSpec(
        name="groq",
        url="https://api.groq.com/openai/v1/chat/completions",
        key_env="GROQ_API_KEY",
        default_model="openai/gpt-oss-20b",
        display_prefix="groq/",
    ),
    ProviderSpec(
        name="openrouter",
        url="https://openrouter.ai/api/v1/chat/completions",
        key_env="OPENROUTER_API_KEY",
        default_model="nvidia/nemotron-3.5-lightning:free",
        display_prefix="openrouter/",
    ),
)

_LOCK = threading.Lock()
_COOLDOWNS: dict[str, float] = {}
_CLIENTS: dict[int, httpx.AsyncClient] = {}
_BG_LOOP: asyncio.AbstractEventLoop | None = None
_BG_THREAD: threading.Thread | None = None

_LAST_ROUTE: dict[str, Any] = {"provider": "", "model": "", "ms": 0}
_ON_ROUTE_CALLBACK: Callable[[str, int], None] | None = None


def set_route_callback(cb: Callable[[str, int], None] | None) -> None:
    """Register a callback(display_model, elapsed_ms) invoked when a provider responds."""
    global _ON_ROUTE_CALLBACK
    _ON_ROUTE_CALLBACK = cb


def _record_route(provider: str, display_model: str, elapsed_ms: int) -> None:
    _LAST_ROUTE.update(provider=provider, model=display_model, ms=elapsed_ms)
    if _ON_ROUTE_CALLBACK is not None:
        try:
            _ON_ROUTE_CALLBACK(display_model, elapsed_ms)
        except Exception:
            pass


def last_route() -> dict[str, Any]:
    return dict(_LAST_ROUTE)


def load_env_keys(env_path: Path = ENV_PATH) -> dict[str, str]:
    """Read key=value pairs from OpenUltron/.env without mutating or logging secrets."""
    keys: dict[str, str] = {}
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                v = v[1:-1]
            if k:
                keys[k] = v
    return keys


def _get_key(key_name: str, env_path: Path = ENV_PATH) -> str:
    env_map = load_env_keys(env_path)
    val = (env_map.get(key_name) or os.environ.get(key_name) or "").strip()
    return val


def _display_model(spec: ProviderSpec, model_id: str) -> str:
    if not spec.display_prefix:
        return model_id
    if model_id.startswith(spec.display_prefix):
        return model_id
    return f"{spec.display_prefix}{model_id}"


def _model_for(spec: ProviderSpec) -> str:
    env_map = load_env_keys()
    override = ""
    if spec.name == "gemini":
        override = (env_map.get("ULTRON_GEMINI_MODEL") or os.environ.get("ULTRON_GEMINI_MODEL") or "").strip()
    elif spec.name == "groq":
        override = (env_map.get("ULTRON_GROQ_MODEL") or os.environ.get("ULTRON_GROQ_MODEL") or "").strip()
    elif spec.name == "openrouter":
        override = (env_map.get("ULTRON_OPENROUTER_MODEL") or os.environ.get("ULTRON_OPENROUTER_MODEL") or "").strip()
    return override or spec.default_model


def is_in_cooldown(provider: str) -> bool:
    now = time.monotonic()
    with _LOCK:
        until = _COOLDOWNS.get(provider, 0.0)
        if until > now:
            return True
        if provider in _COOLDOWNS:
            _COOLDOWNS.pop(provider, None)
        return False


def set_cooldown(provider: str, seconds: float = COOLDOWN_SECONDS) -> None:
    with _LOCK:
        _COOLDOWNS[provider] = time.monotonic() + max(0.0, seconds)


def clear_cooldowns() -> None:
    with _LOCK:
        _COOLDOWNS.clear()


def get_cooldowns() -> dict[str, float]:
    now = time.monotonic()
    with _LOCK:
        return {
            p: round(until - now, 2)
            for p, until in _COOLDOWNS.items()
            if until > now
        }


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize conversation history to strict OpenAI Chat Completions format."""
    out: list[dict[str, Any]] = []
    for m in messages or []:
        role = str(m.get("role") or "user").strip().lower()
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        content = m.get("content")
        if role in ("system", "user"):
            out.append({"role": role, "content": "" if content is None else str(content)})
        elif role == "assistant":
            raw_calls = m.get("tool_calls") or []
            norm_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(raw_calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                args = fn.get("arguments")
                if isinstance(args, dict):
                    args_str = json.dumps(args)
                elif args is None:
                    args_str = "{}"
                else:
                    args_str = str(args)
                norm_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    }
                )
            msg_out: dict[str, Any] = {"role": "assistant"}
            if norm_calls:
                msg_out["content"] = None if not content else str(content)
                msg_out["tool_calls"] = norm_calls
            else:
                msg_out["content"] = "" if content is None else str(content)
            out.append(msg_out)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(m.get("tool_call_id") or "call_0"),
                    "name": str(m.get("name") or "tool"),
                    "content": "" if content is None else str(content),
                }
            )
    return out


def normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") or {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(fn.get("description") or ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    return out or None


def _get_async_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    key = id(loop)
    with _LOCK:
        client = _CLIENTS.get(key)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    timeout=READ_TIMEOUT_S + CONNECT_TIMEOUT_S,
                    connect=CONNECT_TIMEOUT_S,
                    read=READ_TIMEOUT_S,
                    write=READ_TIMEOUT_S,
                    pool=CONNECT_TIMEOUT_S,
                ),
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
            _CLIENTS[key] = client
        return client


def _get_bg_loop() -> asyncio.AbstractEventLoop:
    global _BG_LOOP, _BG_THREAD
    with _LOCK:
        if _BG_LOOP is not None and _BG_LOOP.is_running():
            return _BG_LOOP
        ready = threading.Event()

        def _runner() -> None:
            global _BG_LOOP
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            _BG_LOOP = loop
            ready.set()
            loop.run_forever()

        _BG_THREAD = threading.Thread(target=_runner, name="ultron-router-loop", daemon=True)
        _BG_THREAD.start()
        ready.wait(timeout=2.0)
        assert _BG_LOOP is not None
        return _BG_LOOP


def _build_headers(spec: ProviderSpec, api_key: str) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if spec.name == "openrouter":
        headers["HTTP-Referer"] = "http://localhost:8000"
        headers["X-Title"] = "OpenUltron"
    return headers


def _build_payload(
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    stream: bool,
    temperature: float | None,
    max_tokens: int | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "stream": stream,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if tools:
        body["tools"] = tools
    return body


def _should_cooldown(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


async def chat_async(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = 0.2,
    max_tokens: int | None = 700,
    env_path: Path = ENV_PATH,
) -> dict[str, Any]:
    """Send a non-streamed chat completion across Gemini -> Groq -> OpenRouter."""
    norm_msgs = normalize_messages(messages)
    norm_tools = normalize_tools(tools)
    client = _get_async_client()
    errors: list[str] = []

    for spec in PROVIDERS:
        if is_in_cooldown(spec.name):
            errors.append(f"{spec.name}: cooldown")
            continue
        api_key = _get_key(spec.key_env, env_path=env_path)
        if not api_key:
            errors.append(f"{spec.name}: missing {spec.key_env}")
            continue
        model_id = _model_for(spec)
        disp = _display_model(spec, model_id)
        payload = _build_payload(
            model_id,
            norm_msgs,
            tools=norm_tools,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        t0 = time.monotonic()
        try:
            resp = await client.post(
                spec.url,
                json=payload,
                headers=_build_headers(spec, api_key),
            )
            if _should_cooldown(resp.status_code):
                set_cooldown(spec.name)
                logger.warning("Router %s HTTP %d -> 30s cooldown", spec.name, resp.status_code)
                errors.append(f"{spec.name}: HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            _record_route(spec.name, disp, elapsed_ms)
            choices = data.get("choices") or []
            msg = choices[0].get("message") if choices else {"role": "assistant", "content": ""}
            return {
                "provider": spec.name,
                "model": disp,
                "ms": elapsed_ms,
                "message": msg,
                "raw": data,
            }
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            set_cooldown(spec.name)
            logger.warning("Router %s network/timeout (%s) -> 30s cooldown", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            logger.warning("Router %s HTTP %d", spec.name, code)
            errors.append(f"{spec.name}: HTTP {code}")
        except Exception as exc:
            logger.warning("Router %s error (%s)", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")

    raise RuntimeError(f"All fused providers failed: {'; '.join(errors)}")


async def stream_async(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = 0.2,
    max_tokens: int | None = 700,
    env_path: Path = ENV_PATH,
) -> AsyncIterator[dict[str, Any]]:
    """Stream normalized events across Gemini -> Groq -> OpenRouter.

    Yields dicts:
      {"type": "delta", "content": str, "provider": str, "model": str, "ms": int}
      {"type": "done", "message": dict, "provider": str, "model": str, "ms": int}
    """
    norm_msgs = normalize_messages(messages)
    norm_tools = normalize_tools(tools)
    client = _get_async_client()
    errors: list[str] = []

    for spec in PROVIDERS:
        if is_in_cooldown(spec.name):
            errors.append(f"{spec.name}: cooldown")
            continue
        api_key = _get_key(spec.key_env, env_path=env_path)
        if not api_key:
            errors.append(f"{spec.name}: missing {spec.key_env}")
            continue

        model_id = _model_for(spec)
        disp = _display_model(spec, model_id)
        payload = _build_payload(
            model_id,
            norm_msgs,
            tools=norm_tools,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        t0 = time.monotonic()
        content = ""
        calls: dict[int, dict[str, Any]] = {}
        first_recorded = False

        try:
            async with client.stream(
                "POST",
                spec.url,
                json=payload,
                headers=_build_headers(spec, api_key),
            ) as resp:
                if _should_cooldown(resp.status_code):
                    set_cooldown(spec.name)
                    logger.warning("Router stream %s HTTP %d -> 30s cooldown", spec.name, resp.status_code)
                    errors.append(f"{spec.name}: HTTP {resp.status_code}")
                    continue
                resp.raise_for_status()

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        if data_str == "[DONE]":
                            break
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not first_recorded:
                        first_ms = int((time.monotonic() - t0) * 1000)
                        _record_route(spec.name, disp, first_ms)
                        first_recorded = True

                    choice = (chunk.get("choices") or [{}])[0]
                    delta = choice.get("delta") or choice.get("message") or {}
                    text_part = delta.get("content")
                    if text_part:
                        content += text_part
                        yield {
                            "type": "delta",
                            "content": text_part,
                            "provider": spec.name,
                            "model": disp,
                            "ms": int((time.monotonic() - t0) * 1000),
                        }
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(
                            tc.get("index", len(calls)),
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        fn = tc.get("function") or {}
                        slot["id"] = tc.get("id") or slot["id"] or f"call_{len(calls)}"
                        slot["function"]["name"] = slot["function"]["name"] or fn.get("name") or ""
                        slot["function"]["arguments"] += fn.get("arguments") or ""

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if not first_recorded:
                _record_route(spec.name, disp, elapsed_ms)
            yield {
                "type": "done",
                "provider": spec.name,
                "model": disp,
                "ms": elapsed_ms,
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [calls[k] for k in sorted(calls)] or None,
                },
            }
            return
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            if content or calls:
                raise
            set_cooldown(spec.name)
            logger.warning("Router stream %s network/timeout (%s) -> 30s cooldown", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")
        except httpx.HTTPStatusError as exc:
            if content or calls:
                raise
            code = exc.response.status_code
            logger.warning("Router stream %s HTTP %d", spec.name, code)
            errors.append(f"{spec.name}: HTTP {code}")
        except Exception as exc:
            if content or calls:
                raise
            logger.warning("Router stream %s error (%s)", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")

    raise RuntimeError(f"All fused providers failed: {'; '.join(errors)}")


def chat_sync(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = 0.2,
    max_tokens: int | None = 700,
) -> dict[str, Any]:
    """Synchronous bridge to chat_async on the persistent background event loop."""
    loop = _get_bg_loop()
    fut = asyncio.run_coroutine_threadsafe(
        chat_async(messages, tools=tools, temperature=temperature, max_tokens=max_tokens),
        loop,
    )
    return fut.result(timeout=(READ_TIMEOUT_S + CONNECT_TIMEOUT_S) * len(PROVIDERS) + 2.0)


def stream_sync(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = 0.2,
    max_tokens: int | None = 700,
) -> Iterator[str]:
    """Synchronous generator yielding text deltas and returning the final assistant message."""
    q: queue.Queue[tuple[str, Any]] = queue.Queue()
    loop = _get_bg_loop()

    async def _pump() -> None:
        try:
            async for ev in stream_async(
                messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                q.put(("ev", ev))
            q.put(("end", None))
        except Exception as exc:
            q.put(("err", exc))

    asyncio.run_coroutine_threadsafe(_pump(), loop)
    final_msg: dict[str, Any] = {"role": "assistant", "content": "", "tool_calls": None}
    while True:
        kind, payload = q.get()
        if kind == "err":
            raise payload
        if kind == "end":
            return final_msg
        if payload["type"] == "delta":
            yield payload["content"]
        elif payload["type"] == "done":
            final_msg = payload["message"]


VISION_PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        key_env="GEMINI_API_KEY",
        default_model="gemini-3.1-flash-lite",
        display_prefix="",
    ),
    ProviderSpec(
        name="groq",
        url="https://api.groq.com/openai/v1/chat/completions",
        key_env="GROQ_API_KEY",
        default_model="meta-llama/llama-4-scout-17b-16e-instruct",
        display_prefix="groq/",
    ),
    ProviderSpec(
        name="openrouter",
        url="https://openrouter.ai/api/v1/chat/completions",
        key_env="OPENROUTER_API_KEY",
        default_model="google/gemma-4-26b-a4b-it:free",
        display_prefix="openrouter/",
    ),
)


def _vision_model_for(spec: ProviderSpec) -> str:
    env_map = load_env_keys()
    if spec.name == "gemini":
        v = (env_map.get("ULTRON_GEMINI_VISION_MODEL") or os.environ.get("ULTRON_GEMINI_VISION_MODEL") or "").strip()
        return v or _model_for(spec)
    if spec.name == "groq":
        v = (env_map.get("ULTRON_GROQ_VISION_MODEL") or os.environ.get("ULTRON_GROQ_VISION_MODEL") or "").strip()
        return v or spec.default_model
    if spec.name == "openrouter":
        v = (env_map.get("ULTRON_OPENROUTER_VISION_MODEL") or os.environ.get("ULTRON_OPENROUTER_VISION_MODEL") or "").strip()
        return v or spec.default_model
    return spec.default_model


async def vision_async(
    prompt: str,
    image_bytes: bytes,
    *,
    temperature: float = 0.2,
    max_tokens: int = 300,
    env_path: Path = ENV_PATH,
) -> dict[str, Any]:
    """Route a vision query (Gemini -> Groq -> OpenRouter :free) with strict timeouts."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }
    ]
    client = _get_async_client()
    errors: list[str] = []

    for spec in VISION_PROVIDERS:
        if is_in_cooldown(spec.name):
            errors.append(f"{spec.name}: cooldown")
            continue
        api_key = _get_key(spec.key_env, env_path=env_path)
        if not api_key:
            errors.append(f"{spec.name}: missing {spec.key_env}")
            continue
        model_id = _vision_model_for(spec)
        disp = _display_model(spec, model_id)
        payload = {
            "model": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        t0 = time.monotonic()
        try:
            resp = await client.post(
                spec.url,
                json=payload,
                headers=_build_headers(spec, api_key),
            )
            if _should_cooldown(resp.status_code):
                set_cooldown(spec.name)
                logger.warning("Vision %s HTTP %d -> 30s cooldown", spec.name, resp.status_code)
                errors.append(f"{spec.name}: HTTP {resp.status_code}")
                continue
            if resp.status_code in (400, 404):
                logger.warning("Vision %s HTTP %d (model unsupported)", spec.name, resp.status_code)
                errors.append(f"{spec.name}: HTTP {resp.status_code}")
                continue
            resp.raise_for_status()
            data = resp.json()
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            _record_route(spec.name, disp, elapsed_ms)
            choices = data.get("choices") or []
            text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
            if text:
                return {"provider": spec.name, "model": disp, "ms": elapsed_ms, "text": text}
            errors.append(f"{spec.name}: empty response")
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            set_cooldown(spec.name)
            logger.warning("Vision %s network/timeout (%s) -> 30s cooldown", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")
        except Exception as exc:
            logger.warning("Vision %s error (%s)", spec.name, type(exc).__name__)
            errors.append(f"{spec.name}: {type(exc).__name__}")

    raise RuntimeError(f"All vision providers failed: {'; '.join(errors)}")


def vision_sync(
    prompt: str,
    image_bytes: bytes,
    *,
    temperature: float = 0.2,
    max_tokens: int = 300,
) -> dict[str, Any]:
    """Synchronous bridge to vision_async on the persistent background event loop."""
    loop = _get_bg_loop()
    fut = asyncio.run_coroutine_threadsafe(
        vision_async(prompt, image_bytes, temperature=temperature, max_tokens=max_tokens),
        loop,
    )
    return fut.result(timeout=(READ_TIMEOUT_S + CONNECT_TIMEOUT_S) * len(VISION_PROVIDERS) + 2.0)


# -- FastAPI single fused local API endpoint -------------------------------------

fused_api_router = APIRouter()


class _ChatReq(BaseModel):
    model: str = "ultron-fused"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    stream: bool = False
    temperature: float | None = 0.2
    max_tokens: int | None = 700


def _verify_router_key(request: Request) -> None:
    expected = _get_key("ULTRON_ROUTER_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="ULTRON_ROUTER_KEY not configured")
    auth = request.headers.get("Authorization", "")
    scheme, _, token = auth.partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid ULTRON_ROUTER_KEY")


@fused_api_router.get("/v1/router/status")
def router_status(request: Request) -> dict[str, Any]:
    _verify_router_key(request)
    return {
        "providers": [
            {
                "name": s.name,
                "model": _display_model(s, _model_for(s)),
                "key_configured": bool(_get_key(s.key_env)),
                "cooldown_s": get_cooldowns().get(s.name, 0.0),
            }
            for s in PROVIDERS
        ],
        "last_route": last_route(),
    }


@fused_api_router.post("/v1/chat/completions")
async def fused_chat_completions(req: _ChatReq, request: Request):
    _verify_router_key(request)
    if not req.stream:
        try:
            res = await chat_async(
                req.messages,
                tools=req.tools,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        raw = dict(res.get("raw") or {})
        raw["model"] = res["model"]
        if "choices" not in raw:
            raw["choices"] = [{"index": 0, "message": res["message"], "finish_reason": "stop"}]
        return JSONResponse(raw)

    async def _sse() -> AsyncIterator[str]:
        cid = f"chatcmpl-{int(time.time() * 1000)}"
        try:
            async for ev in stream_async(
                req.messages,
                tools=req.tools,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                if ev["type"] == "delta":
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": ev["model"],
                        "choices": [{"index": 0, "delta": {"content": ev["content"]}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                elif ev["type"] == "done":
                    tc = ev["message"].get("tool_calls")
                    delta_end: dict[str, Any] = {}
                    if tc:
                        delta_end["tool_calls"] = tc
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": ev["model"],
                        "choices": [{"index": 0, "delta": delta_end, "finish_reason": "tool_calls" if tc else "stop"}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            err_chunk = {"error": {"message": str(exc), "type": "router_error"}}
            yield f"data: {json.dumps(err_chunk)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_sse(), media_type="text/event-stream")


app = FastAPI(title="Ultron Fused 3-Provider Router", version="1.0.0")
app.include_router(fused_api_router)
