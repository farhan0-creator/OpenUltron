"""End-to-end verification test for ntfy_caller + ultron_call_server WebSocket."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ultron.server import ntfy_caller, ultron_call_server  # noqa: E402


def main() -> None:
    ntfy_caller.reset_caller_state()
    ntfy_hits: list[dict] = []
    tg_hits: list[str] = []

    res = asyncio.run(
        ntfy_caller.initiate_ultron_call(
            reason="Build finished with 1 warning",
            summary="OpenUltron compiled with 1 non-blocking warning in call_server.",
            urgent=True,
            dedupe_key="build_warn_1",
            ntfy_post_fn=lambda url, content, headers: ntfy_hits.append({"url": url, "content": content, "headers": headers}),
            tg_send_fn=lambda msg: (tg_hits.append(msg), True)[1],
        )
    )
    assert res["ok"] and res["token"], f"initiate_ultron_call failed: {res}"
    assert len(tg_hits) == 1 and res["token"] in tg_hits[0]
    token = res["token"]
    print("1. Call initiated -> token minted, Telegram backup sent:", tg_hits[0][:90])

    # Cooldown check
    dup = asyncio.run(
        ntfy_caller.initiate_ultron_call(
            reason="Build finished with 1 warning",
            summary="Duplicate check",
            urgent=True,
            dedupe_key="build_warn_1",
            tg_send_fn=lambda msg: True,
        )
    )
    assert not dup["ok"] and dup["skipped"] == "cooldown"
    print("2. Cooldown guard passed:", dup["skipped"])

    client = TestClient(ultron_call_server.app)

    # Health check
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["ok"] is True
    print("3. /health:", h.json()["system_ram_used_gb"], "GB / under_10gb =", h.json()["under_10gb"])

    # Invalid token -> 401
    bad = client.get("/call?token=invalid.token")
    assert bad.status_code == 401

    # Valid /call -> 200 HTML
    page = client.get(f"/call?token={token}")
    assert page.status_code == 200 and "Build finished with 1 warning" in page.text

    # WebSocket connect -> consumes token -> session handshake -> Ultron speaks first -> barge-in -> hangup
    with client.websocket_connect(f"/ws/call?token={token}") as ws:
        sess = ws.receive_json()
        assert sess["type"] == "session" and sess["session_id"] and sess["state"] == "connected", sess
        greet = ws.receive_json()
        assert greet["type"] == "ultron" and "Build finished with 1 warning" in greet["text"], greet
        print("4. WS session + Ultron greeting:", greet["text"])

        ws.send_json({"type": "user_text", "text": "/status"})
        barge = ws.receive_json()
        assert barge["type"] == "barge_in"
        rep = ws.receive_json()
        assert rep["type"] == "ultron"
        print("5. WS barge-in + order reply:", rep["text"])

        ws.send_json({"type": "hangup"})
        bye = ws.receive_json()
        assert bye["type"] == "bye"
        print("6. WS clean hangup:", bye)

    # Replay check -> 410
    replay = client.get(f"/call?token={token}")
    assert replay.status_code == 410
    print("7. Single-use token replay blocked with 410.")
    print("TEST_CALL PASSED")


if __name__ == "__main__":
    main()
