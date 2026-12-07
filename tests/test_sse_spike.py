"""R4 Phase 1: a feasibility SPIKE for Server-Sent Events over POST.

TEST CODE ONLY. The spike route below is added to a freshly built
app.create_api() inside this file and exists nowhere in app.py, so the
production API has no experimental endpoint. Every event is synthetic
(counters and fixed words): no question, model output, key or real data.

TestClient collects a whole response before returning it, so it can prove
the format, the guard checks and error handling, but NOT incremental
delivery. The timing tests therefore start a real uvicorn server on a
free loopback port and read it with httpx, stamping each chunk's arrival.
scratchpad/r4_spike_server.py reuses add_spike_route for the browser and
Vite-proxy checks.
"""
from __future__ import annotations

import json
import socket
import threading
import time

import httpx
import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

import app
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

CANARY = "AIzaSyCANARYcanary0123456789abcdefXYZ"
CLOSED = threading.Event()          # set when the response generator is closed
PRODUCED = {"n": 0}                # events the generator has yielded
_REAL_CREATE_CONNECTION = socket.create_connection     # before conftest blocks it


class Spike(BaseModel):
    events: int = Field(5, ge=1, le=50)
    delay_ms: int = Field(100, ge=0, le=2000)
    fail_at: int | None = None
    heartbeat_every: int | None = None


def frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def add_spike_route(api, state: dict | None = None):
    """POST /api/spike/stream  {"events": n, "delay_ms": d, "fail_at": k,
    "heartbeat_every": h}. n numbered events, d ms apart, then "done"."""
    @api.post("/api/spike/stream")
    def spike(body: Spike):
        def generate():
            CLOSED.clear()
            PRODUCED["n"] = 0
            try:
                t0 = time.perf_counter()
                for i in range(1, body.events + 1):
                    if body.fail_at == i:
                        raise RuntimeError(f"internal detail {CANARY}")
                    if body.heartbeat_every and i % body.heartbeat_every == 0:
                        yield ": ping\n\n"
                    PRODUCED["n"] = i
                    yield frame("tick", {"n": i, "server_ms": round((time.perf_counter() - t0) * 1000)})
                    time.sleep(body.delay_ms / 1000)
                yield frame("done", {"events": body.events})
            except Exception:  # noqa: BLE001 - a code only, never the text
                yield frame("stream_error", {"code": "internal_error"})
            finally:
                CLOSED.set()

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    return api


def parse(text: str):
    """(events, heartbeats) from raw SSE text."""
    events, beats = [], 0
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        if block.startswith(":"):
            beats += 1
            continue
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        events.append((name, data))
    return events, beats


@pytest.fixture
def api():
    return add_spike_route(app.create_api())


@pytest.fixture
def client(api):
    return TestClient(api, base_url=BASE)


def post(client, **body):
    return client.post("/api/spike/stream", json=body)


# ------------------------------------------------------------ format (TestClient)
def test_content_type_and_headers(client):
    reply = post(client, events=3, delay_ms=0)
    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/event-stream")
    assert reply.headers["cache-control"] == "no-store"          # the guard still applies
    assert reply.headers["x-content-type-options"] == "nosniff"


def test_events_parse_and_the_stream_ends_with_done(client):
    events, beats = parse(post(client, events=4, delay_ms=0, heartbeat_every=2).text)
    assert [n for n, _ in events] == ["tick"] * 4 + ["done"]
    assert [d["n"] for n, d in events[:4]] == [1, 2, 3, 4] and events[-1][1] == {"events": 4}
    assert beats == 2                                             # heartbeats are comments, not events


def test_an_error_mid_stream_is_a_code_with_no_traceback_or_secret(client):
    text = post(client, events=5, delay_ms=0, fail_at=3).text
    events, _ = parse(text)
    assert [n for n, _ in events] == ["tick", "tick", "stream_error"]
    assert events[-1][1] == {"code": "internal_error"}
    assert CANARY not in text and "Traceback" not in text and "RuntimeError" not in text


# ------------------------------------------------------------ the guard still protects it
def test_guard_checks_still_apply(client):
    ok = {"events": 1, "delay_ms": 0}
    assert client.post("/api/spike/stream", json=ok, headers={"host": "evil.example"}).status_code == 400
    assert client.post("/api/spike/stream", json=ok, headers={"origin": "http://evil.example"}).status_code == 403
    assert client.post("/api/spike/stream", content=json.dumps(ok),
                       headers={"content-type": "text/plain"}).status_code == 415
    big = {"events": 1, "delay_ms": 0, "pad": "x" * (app.MAX_BODY_BYTES + 1)}
    assert client.post("/api/spike/stream", json=big).status_code == 413
    assert client.get("/api/spike/stream").status_code == 405
    for bad in ({"events": 0}, {"events": 999}, {"delay_ms": -1}, {"events": "x"}):
        reply = client.post("/api/spike/stream", json=bad)
        assert reply.status_code == 422 and reply.json()["error"]["code"]


def test_existing_query_endpoint_is_unchanged_next_to_the_spike(client):
    reply = client.post("/api/query", json={"question": "What is 17 * 23 + 4?"})
    assert reply.status_code == 200
    body = reply.json()
    assert body["status"] == "RETURNED_UNVERIFIED" and body["graph"]["final_name"] == "NeuroRoute Tool"
    assert body["composition"]["mode"] == "dynamic" and "recomposition" in body
    assert reply.headers["content-type"].startswith("application/json")
    assert client.post("/api/query", json={"question": ""}).status_code == 422


def test_production_api_has_no_spike_route():
    plain = TestClient(app.create_api(), base_url=BASE)
    assert plain.post("/api/spike/stream", json={"events": 1}).status_code == 404
    assert "spike" not in open(app.__file__, encoding="utf-8").read().lower().replace("sse spike", "")


# ------------------------------------------------------------ real server: incremental delivery
@pytest.fixture
def server(api, monkeypatch):
    import uvicorn

    def loopback_only(address, *args, **kwargs):
        if address[0] not in ("127.0.0.1", "::1"):
            raise RuntimeError("Network access is blocked in tests.")
        return _REAL_CREATE_CONNECTION(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", loopback_only)

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config_ = uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning")
    srv = uvicorn.Server(config_)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=10)


def stamped_chunks(url, body, stop_after=None):
    """[(seconds since request, raw chunk)] read as they arrive."""
    out = []
    with httpx.Client(timeout=30) as http:
        t0 = time.perf_counter()
        with http.stream("POST", url + "/api/spike/stream", json=body) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            for chunk in r.iter_text():
                out.append((time.perf_counter() - t0, chunk))
                if stop_after and len(out) >= stop_after:
                    break
    return out


def test_real_server_delivers_events_incrementally(server):
    chunks = stamped_chunks(server, {"events": 6, "delay_ms": 200})
    text = "".join(c for _, c in chunks)
    events, _ = parse(text)
    assert [n for n, _ in events] == ["tick"] * 6 + ["done"]
    first, last = chunks[0][0], chunks[-1][0]
    assert last >= 1.0                      # the server really took about 1.2 s
    assert first < 0.5, f"first event came after {first:.2f}s: the stream was buffered"
    assert len(chunks) >= 6                 # separate chunks, not one body
    ticks = [t for t, c in chunks if c.startswith("event: tick")]
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert all(0.1 < g < 0.6 for g in gaps), gaps


def test_real_server_delivers_heartbeats_between_events(server):
    chunks = stamped_chunks(server, {"events": 4, "delay_ms": 150, "heartbeat_every": 2})
    text = "".join(c for _, c in chunks)
    assert text.count(": ping") == 2
    beat_times = [t for t, c in chunks if c.startswith(": ping")]
    assert beat_times and beat_times[0] < chunks[-1][0] - 0.2     # a beat arrived before the end


def test_real_server_error_has_no_leak(server):
    chunks = stamped_chunks(server, {"events": 5, "delay_ms": 50, "fail_at": 2})
    text = "".join(c for _, c in chunks)
    assert "stream_error" in text and CANARY not in text and "Traceback" not in text


def test_real_server_stops_producing_after_a_disconnect(server):
    """Starlette stops DRIVING the generator when the client leaves. Its
    finally block is not run at once (only when the generator is garbage
    collected), so cleanup must never depend on it: R4's worker thread, not
    the response generator, has to own the lock and the trace."""
    import gc

    stamped_chunks(server, {"events": 40, "delay_ms": 100}, stop_after=2)    # read two chunks, hang up
    time.sleep(1.0)
    after_leaving = PRODUCED["n"]
    time.sleep(1.5)
    assert PRODUCED["n"] == after_leaving < 40, "the server kept generating events for a client that left"
    gc.collect()
    for _ in range(30):
        if CLOSED.is_set():
            break
        time.sleep(0.1)
    assert CLOSED.is_set()                        # closed once collected, never at a fixed moment


def test_real_server_keeps_serving_after_a_disconnect(server):
    stamped_chunks(server, {"events": 40, "delay_ms": 100}, stop_after=1)
    with httpx.Client(timeout=30) as http:
        assert http.post(server + "/api/query", json={"question": "What is 17 * 23 + 4?"}).status_code == 200
