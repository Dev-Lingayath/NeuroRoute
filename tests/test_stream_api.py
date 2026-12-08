"""R4 phase 3: POST /api/query/stream.

TEST DOUBLES ONLY: scripted replies, the fake word embedder and the fake
verifier. Semantics are tested with TestClient; incremental delivery,
locking and disconnects with a real uvicorn server on a loopback port."""
from __future__ import annotations

import json
import socket
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

import app
import config
import executor
from test_api import BASE, _loopback  # noqa: F401  (autouse)
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

_REAL_CONNECT = socket.create_connection
ONE, TWO, THREE, FOUR = list(app.SCENARIOS)
CANARY = "AIzaSyCANARYcanary0123456789abcdefXYZ"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "none.db")


@pytest.fixture
def client():
    return TestClient(app.create_api(), base_url=BASE)


def body_for(name):
    return {"question": app.SCENARIOS[name].question, "scenario_id": name}


def parse(text):
    """(frames, comments): frames are (event name, data dict)."""
    frames, comments = [], []
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        if block.startswith(":"):
            comments.append(block)
            continue
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
        frames.append((name, data))
    return frames, comments


def stream(client, name=ONE):
    reply = client.post("/api/query/stream", json=body_for(name))
    assert reply.status_code == 200
    return parse(reply.text)


def slow_model(monkeypatch, seconds):
    original = app.ScriptedModel.call

    def slow(self, *a, **k):
        time.sleep(seconds)
        return original(self, *a, **k)

    monkeypatch.setattr(app.ScriptedModel, "call", slow)


def wait_idle(client, limit=15):
    for _ in range(int(limit / 0.05)):
        if not client.get("/api/status").json()["busy"]:
            return True
        time.sleep(0.05)
    return False


# ------------------------------------------------------------ protocol
def test_the_stream_ends_with_the_normal_response(client):
    frames, comments = stream(client, TWO)
    names = [n for n, _ in frames]
    assert comments[0] == ": open"
    assert set(names[:-1]) == {"event"}
    assert names[-1] == "final_result" and names.count("final_result") == 1
    plain = client.post("/api/query", json=body_for(TWO)).json()
    final = frames[-1][1]["result"]
    assert set(final) == set(plain)
    for key in ("status", "mode", "graph", "answer", "route", "checks",
                "escalations", "composition", "recomposition", "reason"):
        if key != "composition":
            assert final[key] == plain[key], key
    assert final["composition"]["mode"] == plain["composition"]["mode"]
    assert [n["id"] for n in final["composition"]["nodes"]] == [
        n["id"] for n in plain["composition"]["nodes"]]
    assert final["status"] == "RETURNED_UNVERIFIED"


def test_events_keep_the_executors_sequence_and_end_with_termination(client):
    frames, _ = stream(client, TWO)
    events = [d for n, d in frames if n == "event"]
    assert events[0]["type"] == "graph_composed"
    assert events[-1]["type"] == "execution_terminated"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    stamps = [e["t_ms"] for e in events]
    assert stamps == sorted(stamps)
    last = frames[-1][1]
    assert frames[-2][1]["type"] == "execution_terminated"   # before final
    assert last["last_seq"] == events[-1]["seq"]
    assert last["complete"] is True and last["events_dropped"] == 0
    assert any(e["type"] == "escalation_requested" for e in events)
    assert any(e["type"] == "graph_recomposed" for e in events)


def test_intermediate_events_hold_only_the_safe_metadata(client):
    frames, _ = stream(client, THREE)
    for name, data in frames:
        if name != "event":
            continue
        assert set(data) <= {"type", "seq", "t_ms"} | set(
            executor.EVENT_FIELDS[data["type"]])
    blob = json.dumps([d for n, d in frames if n == "event"])
    assert app.SCENARIOS[THREE].question not in blob
    assert "annual leave" not in blob.lower()


def test_the_answer_appears_only_in_final_result(client):
    frames, _ = stream(client, ONE)
    for name, data in frames[:-1]:
        assert "Paris" not in json.dumps(data)
    assert "Paris" in json.dumps(frames[-1][1])


def test_headers_and_guard(client):
    reply = client.post("/api/query/stream", json=body_for(ONE))
    assert reply.headers["content-type"].startswith("text/event-stream")
    assert reply.headers["cache-control"] == "no-store"
    assert reply.headers["x-content-type-options"] == "nosniff"
    ok = body_for(ONE)
    assert client.post("/api/query/stream", json=ok,
                       headers={"host": "evil.example"}).status_code == 400
    assert client.post("/api/query/stream", json=ok,
                       headers={"origin": "http://evil.example"}).status_code == 403
    assert client.post("/api/query/stream", content=json.dumps(ok),
                       headers={"content-type": "text/plain"}).status_code == 415
    big = dict(ok, question="x" * (app.MAX_BODY_BYTES + 1))
    assert client.post("/api/query/stream", json=big).status_code == 413
    assert client.get("/api/query/stream").status_code == 405


# ------------------------------------------------------------ before streaming
def test_validation_errors_are_plain_json_before_any_stream(client):
    for bad in ({"question": ""}, {"question": "   "}, {"question": "x" * 99999},
                {"question": "hi", "extra": 1},
                {"question": "hi", "scenario_id": "not a scenario"}, {}):
        reply = client.post("/api/query/stream", json=bad)
        assert reply.status_code in (413, 422)
        assert reply.headers["content-type"].startswith("application/json")
    assert wait_idle(client)                       # nothing kept the lock


def test_a_failed_validation_does_not_take_the_lock(client):
    client.post("/api/query/stream", json={"question": ""})
    assert client.post("/api/query", json=body_for(ONE)).status_code == 200


# ------------------------------------------------------------ failures
def test_an_executor_exception_is_a_code_with_no_text(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"internal detail {CANARY}")

    monkeypatch.setattr(app, "run_demo", boom)
    reply = client.post("/api/query/stream", json=body_for(ONE))
    assert reply.status_code == 200
    frames, _ = parse(reply.text)
    assert frames == [("stream_error", {"type": "stream_error",
                                        "code": "internal_error"})]
    assert CANARY not in reply.text and "Traceback" not in reply.text
    assert wait_idle(client)
    assert client.post("/api/query", json=body_for(ONE)).status_code in (200, 500)


def test_a_response_building_exception_is_a_code_and_frees_the_lock(client, monkeypatch):
    def boom(*a, **k):
        raise ValueError(f"build failed {CANARY}")

    monkeypatch.setattr(app, "build_response", boom)
    frames, _ = parse(client.post("/api/query/stream", json=body_for(ONE)).text)
    assert frames[-1] == ("stream_error", {"type": "stream_error",
                                           "code": "internal_error"})
    assert "final_result" not in [n for n, _ in frames]
    assert CANARY not in json.dumps(frames)
    assert wait_idle(client)


def test_an_observer_that_raises_does_not_change_the_result(client, monkeypatch):
    """The stream's own observer fails on every event (its queue refuses
    them). The run still finishes and the final result is the normal one;
    the stream reports that it is incomplete."""
    import queue as queue_module
    import types

    class Refusing(queue_module.Queue):
        def put_nowait(self, item):
            if item[0] == "event":
                raise RuntimeError(f"observer failure {CANARY}")
            return super().put_nowait(item)

    plain = client.post("/api/query", json=body_for(TWO)).json()
    monkeypatch.setattr(app, "queue", types.SimpleNamespace(
        Queue=Refusing, Empty=queue_module.Empty))
    reply = client.post("/api/query/stream", json=body_for(TWO))
    frames, _ = parse(reply.text)
    assert [n for n, _ in frames] == ["final_result"] and CANARY not in reply.text
    final = frames[0][1]
    assert final["result"]["status"] == plain["status"]
    assert final["result"]["escalations"] == plain["escalations"]
    assert final["complete"] is False and final["last_seq"] == 0


def test_a_full_queue_drops_events_and_says_so(client, monkeypatch):
    """The consumer is held back until the run is over, so the outgoing
    queue really fills (TestClient alone drains it as it goes)."""
    import queue as queue_module
    import types

    gate = threading.Event()

    class Held(queue_module.Queue):
        def get(self, *a, **k):
            gate.wait(20)
            return super().get(*a, **k)

    monkeypatch.setattr(app, "queue", types.SimpleNamespace(
        Queue=Held, Empty=queue_module.Empty))
    monkeypatch.setattr(config, "STREAM_EVENT_MAX", 2)
    threading.Timer(1.0, gate.set).start()
    frames, _ = stream(client, TWO)
    events = [d for n, d in frames if n == "event"]
    final = frames[-1]
    assert final[0] == "final_result" and len(events) == 2
    assert final[1]["events_dropped"] > 0 and final[1]["complete"] is False
    assert [e["seq"] for e in events] == [1, 2]       # FIFO: the oldest kept
    assert final[1]["last_seq"] == 2
    assert final[1]["result"]["status"] == "RETURNED_UNVERIFIED"
    assert wait_idle(client)


def test_heartbeats_arrive_between_events(client, monkeypatch):
    monkeypatch.setattr(config, "STREAM_HEARTBEAT_SECONDS", 0.05)
    slow_model(monkeypatch, 0.4)
    frames, comments = stream(client, ONE)
    assert sum(c == ": ping" for c in comments) >= 2
    assert frames[-1][0] == "final_result"


# ------------------------------------------------------------ /api/query itself
def test_query_still_passes_no_observer_and_keeps_its_contract(client, monkeypatch):
    seen = {}
    real = app.run_demo

    def spy(question, scenario, retriever, **kwargs):
        seen.update(kwargs)
        return real(question, scenario, retriever, **kwargs)

    monkeypatch.setattr(app, "run_demo", spy)
    reply = client.post("/api/query", json=body_for(ONE))
    assert reply.status_code == 200 and "observer" not in seen
    assert reply.headers["content-type"].startswith("application/json")
    assert reply.json()["status"] == "RETURNED_UNVERIFIED"
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    seen.clear()
    assert client.post("/api/query/stream", json=body_for(ONE)).status_code == 200
    assert callable(seen.get("observer"))              # only the stream asks


def test_stream_requests_are_remembered_like_normal_ones(client):
    stream(client, ONE)
    assert wait_idle(client)
    items = client.get("/api/traces").json()["records"]
    assert len(items) == 1 and items[0]["source"] == "this session"


# ------------------------------------------------------------ real server
@pytest.fixture
def server(monkeypatch):
    import uvicorn

    def loopback_only(address, *args, **kwargs):
        if address[0] not in ("127.0.0.1", "::1"):
            raise RuntimeError("Network access is blocked in tests.")
        return _REAL_CONNECT(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", loopback_only)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app.create_api(), host="127.0.0.1",
                                        port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(timeout=15)


def chunks(url, name, stop_after=None, started=None):
    out = []
    with httpx.Client(timeout=30) as http:
        t0 = time.perf_counter()
        with http.stream("POST", url + "/api/query/stream", json=body_for(name)) as r:
            assert r.status_code == 200
            for chunk in r.iter_text():
                out.append((time.perf_counter() - t0, chunk))
                if started is not None:
                    started.set()              # the lock is held by now
                if stop_after and len(out) >= stop_after:
                    break
    return out


def busy(url, http=None):
    return (http or httpx).get(url + "/api/status", timeout=10).json()["busy"]


def wait_not_busy(url, limit=30):
    with httpx.Client(timeout=10) as http:
        for _ in range(int(limit / 0.1)):
            if not busy(url, http):
                return True
            time.sleep(0.1)
    return False


def test_events_arrive_while_the_request_is_still_running(server, monkeypatch):
    slow_model(monkeypatch, 0.5)
    got = chunks(server, TWO)               # two model calls: about 1 s
    frames, _ = parse("".join(c for _, c in got))
    assert frames[-1][0] == "final_result"
    first_event = next(t for t, c in got if "graph_composed" in c)
    final_at = next(t for t, c in got if "final_result" in c)
    assert final_at >= 0.9
    assert first_event < final_at - 0.5, "events were held back until the end"
    assert len(got) >= 8


def test_a_second_request_gets_409_while_a_stream_runs(server, monkeypatch):
    slow_model(monkeypatch, 2.0)
    started = threading.Event()
    first = threading.Thread(target=chunks, args=(server, ONE, None, started))
    first.start()
    assert started.wait(20)
    post = lambda path: httpx.post(server + path, json=body_for(ONE),
                                   timeout=10).status_code
    assert post("/api/query") == 409
    assert post("/api/query/stream") == 409
    first.join(30)
    assert wait_not_busy(server)
    slow_model(monkeypatch, 0)
    assert post("/api/query") == 200


def test_a_stream_is_refused_while_a_normal_request_runs(server, monkeypatch):
    slow_model(monkeypatch, 2.0)
    first = threading.Thread(target=lambda: httpx.post(
        server + "/api/query", json=body_for(ONE), timeout=30))
    first.start()
    with httpx.Client(timeout=10) as http:
        for _ in range(100):
            if busy(server, http):
                break
            time.sleep(0.05)
        assert busy(server, http)
        assert http.post(server + "/api/query/stream", json=body_for(ONE)
                         ).status_code == 409
    first.join(30)
    assert wait_not_busy(server)


def test_leaving_does_not_stop_the_run_and_the_lock_is_freed(server, monkeypatch):
    slow_model(monkeypatch, 1.0)
    started = threading.Event()
    chunks(server, TWO, stop_after=3, started=started)   # read a little, hang up
    assert started.is_set()
    with httpx.Client(timeout=10) as http:
        assert busy(server, http)          # still running after we left
    assert wait_not_busy(server), "the worker never released the lock"
    records = httpx.get(server + "/api/traces", timeout=10).json()["records"]
    assert len(records) == 1               # the run finished and was kept
    assert records[0]["source"] == "this session"
    slow_model(monkeypatch, 0)
    assert httpx.post(server + "/api/query", json=body_for(ONE),
                      timeout=30).status_code == 200


def test_the_server_keeps_working_after_many_disconnects(server):
    for _ in range(3):
        chunks(server, ONE, stop_after=1)
        assert wait_not_busy(server)
    assert httpx.post(server + "/api/query", json=body_for(ONE),
                      timeout=30).status_code == 200


def test_defaults_are_unchanged():
    assert config.SIMILARITY_ENABLED is False
    assert len(config.RISK_CATEGORIES) == 6
    assert app.load_similarity().scorer is None


# =================================================================
# Reliability audit (R4 phase 3 review)
# =================================================================
def leftover_threads():
    """Our own worker and observer-delivery threads, by name."""
    return [t.name for t in threading.enumerate()
            if "(work)" in t.name or "(_deliver)" in t.name]


def wait_no_leftovers(limit=20):
    for _ in range(int(limit / 0.1)):
        if not leftover_threads():
            return True
        time.sleep(0.1)
    return False


def trace_summary(url, index):
    """What was kept for one request, minus ids and timings."""
    http = httpx.Client(timeout=10)
    records = http.get(url + "/api/traces").json()["records"]
    detail = http.get(url + "/api/traces/" + records[index]["id"]).json()
    http.close()
    runs = detail["composition"]["runs"]
    return {"status": detail["status"],
            "escalations": detail["escalation_list"],
            "recomposition": [(d["n"], d["trigger"], d["decision"], d["to_graph"])
                              for d in detail["recomposition"]],
            "runs": [(r["node"], r["status"], r["attempt"], r["source"])
                     for r in runs],
            "checks": detail["checks"], "graph": detail["graph_info"]["final_name"]}


# ------------------------------------------------------------ lock lifecycle
def test_a_setup_failure_cannot_leak_the_lock(client, monkeypatch):
    monkeypatch.setattr(config, "STREAM_EVENT_MAX", "not a number")
    assert client.post("/api/query/stream", json=body_for(ONE)).status_code == 500
    monkeypatch.undo()
    assert client.get("/api/status").json()["busy"] is False
    assert client.post("/api/query", json=body_for(ONE)).status_code == 200


def test_a_worker_that_cannot_start_releases_the_lock(client, monkeypatch):
    real = threading.Thread.start

    def refuse(self):
        if "work" in repr(self._target):
            raise RuntimeError("can't start new thread")
        return real(self)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    assert client.post("/api/query/stream", json=body_for(ONE)).status_code == 500
    monkeypatch.undo()
    assert client.get("/api/status").json()["busy"] is False


def test_every_path_leaves_the_lock_free_in_both_endpoints(client, monkeypatch):
    for path in ("/api/query", "/api/query/stream"):
        assert client.post(path, json={"question": ""}).status_code == 422
        assert client.get("/api/status").json()["busy"] is False
        assert client.post(path, json=body_for(ONE)).status_code == 200
        assert wait_idle(client)
        with monkeypatch.context() as m:
            m.setattr(app, "run_demo", lambda *a, **k: 1 / 0)
            reply = client.post(path, json=body_for(ONE))
            assert reply.status_code in (200, 500)       # 500, or a stream_error
            assert "ZeroDivision" not in reply.text and "Traceback" not in reply.text
        assert wait_idle(client)
        with monkeypatch.context() as m:
            m.setattr(app, "build_response", lambda *a, **k: 1 / 0)
            client.post(path, json=body_for(ONE))
        assert wait_idle(client)
        assert client.post("/api/query", json=body_for(ONE)).status_code == 200


def test_the_lock_is_free_before_the_final_result_reaches_the_client(server):
    """The run is over when its final frame is queued, so a client that
    has read that frame can ask again at once and must never get a 409."""
    for _ in range(5):
        with httpx.Client(timeout=30) as http:
            with http.stream("POST", server + "/api/query/stream",
                             json=body_for(ONE)) as r:
                for chunk in r.iter_text():
                    if "final_result" in chunk:
                        again = httpx.post(server + "/api/query",
                                           json=body_for(ONE), timeout=30)
                        assert again.status_code == 200
                        break


# ------------------------------------------------------------ completeness
def test_a_clean_run_reports_a_complete_history(client):
    frames, _ = stream(client, TWO)
    final = frames[-1][1]
    events = [d for n, d in frames if n == "event"]
    assert final["complete"] is True
    assert final["events_received"] == len(events) == final["last_seq"]
    assert final["events_dropped"] == 0 and final["executor_events_dropped"] == 0


def test_loss_inside_the_executor_stage_is_never_called_complete(client, monkeypatch):
    """Stage one: the executor's own queue drops events because the
    stream's observer is slow. The stream queue lost nothing, yet the
    history has gaps, so complete must be false."""
    import queue as queue_module
    import types

    class Slow(queue_module.Queue):
        def put_nowait(self, item):
            if item[0] == "event":
                time.sleep(0.03)
            return super().put_nowait(item)

    monkeypatch.setattr(app, "queue", types.SimpleNamespace(
        Queue=Slow, Empty=queue_module.Empty))
    monkeypatch.setattr(config, "OBSERVER_QUEUE_MAX", 1)
    frames, _ = stream(client, TWO)
    final = frames[-1][1]
    events = [d for n, d in frames if n == "event"]
    assert final["events_dropped"] == 0                  # the second stage lost none
    assert final["executor_events_dropped"] > 0          # the first stage did
    assert final["events_received"] == len(events) < final["last_seq"]
    assert final["complete"] is False
    assert [e["seq"] for e in events] != list(range(1, len(events) + 1))  # a visible gap
    assert events[-1]["type"] == "execution_terminated"
    assert final["result"]["status"] == "RETURNED_UNVERIFIED"


def test_a_missing_closing_event_is_never_called_complete(client, monkeypatch):
    real = executor.EventSink.emit

    def skip_terminal(self, event_type, /, **fields):
        if event_type != "execution_terminated":
            return real(self, event_type, **fields)

    monkeypatch.setattr(executor.EventSink, "emit", skip_terminal)
    final = stream(client, ONE)[0][-1][1]
    assert final["complete"] is False and final["executor_events_dropped"] is None


def test_closing_frames_always_fit_even_with_no_room_for_events(client, monkeypatch):
    monkeypatch.setattr(config, "STREAM_EVENT_MAX", 0)
    frames, _ = stream(client, TWO)
    assert [n for n, _ in frames] == ["final_result"]
    assert frames[0][1]["complete"] is False and frames[0][1]["events_dropped"] > 0
    monkeypatch.setattr(app.executor.EventSink, "emit", lambda *a, **k: 1 / 0)
    assert [n for n, _ in stream(client, ONE)[0]] in (["final_result"], ["stream_error"])
    assert wait_idle(client)


# ------------------------------------------------------------ real disconnects
def test_a_vanished_client_leaves_the_same_trace_a_connected_one_does(server, monkeypatch):
    slow_model(monkeypatch, 0.8)
    http = httpx.Client(timeout=30)
    # 1. a client that stays to the end
    chunks(server, TWO)
    assert wait_not_busy(server)
    # 2. a client that leaves after the first few chunks, mid-run
    started = threading.Event()
    chunks(server, TWO, stop_after=3, started=started)
    assert started.is_set() and busy(server, http)        # still running
    assert wait_not_busy(server), "the lock was never released"
    assert wait_no_leftovers(), leftover_threads()
    records = http.get(server + "/api/traces").json()["records"]
    assert len(records) == 2                              # both were kept
    connected, vanished = trace_summary(server, 1), trace_summary(server, 0)
    assert vanished == connected
    assert vanished["runs"] and any(r[2] == 2 for r in vanished["runs"])  # ran to the end
    # 3. the server serves both kinds of request straight away
    assert http.post(server + "/api/query", json=body_for(ONE)).status_code == 200
    assert chunks(server, ONE)[-1][1].startswith("event: final_result")
    http.close()


def test_disconnecting_right_after_the_stream_opens(server, monkeypatch):
    slow_model(monkeypatch, 0.5)
    chunks(server, TWO, stop_after=1)                     # only ": open"
    assert wait_not_busy(server)
    assert wait_no_leftovers()
    records = httpx.get(server + "/api/traces", timeout=10).json()["records"]
    assert len(records) == 1 and trace_summary(server, 0)["runs"]


def test_a_raw_socket_that_just_closes_is_handled(server, monkeypatch):
    slow_model(monkeypatch, 0.6)
    host, port = server.replace("http://", "").split(":")
    payload = json.dumps(body_for(TWO)).encode()
    request = (f"POST /api/query/stream HTTP/1.1\r\nHost: {host}:{port}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(payload)}"
               f"\r\nConnection: close\r\n\r\n").encode() + payload
    sock = socket.create_connection((host, int(port)), timeout=10)
    sock.sendall(request)
    sock.recv(200)                                        # headers, then drop
    sock.close()
    assert wait_not_busy(server)
    assert wait_no_leftovers()
    assert len(httpx.get(server + "/api/traces", timeout=10).json()["records"]) == 1
    assert httpx.post(server + "/api/query/stream", json=body_for(ONE),
                      timeout=30).status_code == 200


def test_no_thread_waits_forever_after_the_work_is_done(server):
    for _ in range(3):
        chunks(server, ONE)
    assert wait_not_busy(server) and wait_no_leftovers()
