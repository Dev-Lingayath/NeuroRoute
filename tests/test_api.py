"""The local API in app.py. The model is scripted (offline) or a FAKE
backend (live); the network is blocked by conftest.py, databases are
temporary and .env is never loaded."""
from __future__ import annotations

import threading

import dotenv
import pytest
from fastapi.testclient import TestClient

import app
import config
import llm_client
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

SIMPLE, SUMS, HANDBOOK, RISKY = (s.question for s in app.SCENARIOS.values())
ONE, TWO, THREE, FOUR = app.SCENARIOS
SMALL = "fake-small"
LEAVE = "ANSWER: 21 days\nSTATEMENT: Annual leave is 21 days a year."
BASE = "http://127.0.0.1:8000"


@pytest.fixture(autouse=True)
def _loopback(this_computer_only):     # noqa: F811
    """The test client needs a socket to this computer on Windows; every
    other address stays blocked."""


def client(live=False, **kwargs):
    return TestClient(app.create_api(live=live, **kwargs), base_url=BASE)


def ask(api, question, scenario=None, **headers):
    body = {"question": question}
    if scenario:
        body["scenario_id"] = scenario
    return api.post("/api/query", json=body, headers=headers or None)


@pytest.fixture
def no_model_client(monkeypatch):
    """Offline mode must not even create a model client or read .env."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("not allowed offline")

    monkeypatch.setattr(llm_client.LLMClient, "__init__", forbidden)
    monkeypatch.setattr(llm_client.GeminiBackend, "generate", forbidden)
    monkeypatch.setattr(dotenv, "load_dotenv", forbidden)


@pytest.fixture
def live_api(configure, sandbox, fake_backend, fake_clock, monkeypatch):
    """A live-mode API with a fake backend and a pretend .env loader."""
    for name in ("LIVE_CALLS_ENABLED", "APPROVED_LIVE_MODELS",
                 "DAILY_CALL_CAP"):
        monkeypatch.setattr(config, name, getattr(config, name))
    monkeypatch.setattr(config, "THINKING_LEVEL", None, raising=False)
    monkeypatch.delattr(config, "THINKING_LEVEL")
    configure(LIVE_DEMO_MODELS=frozenset({SMALL}))
    loads = []
    monkeypatch.setattr(dotenv, "load_dotenv",
                        lambda *a, **k: loads.append(a))
    monkeypatch.setattr(app, "ScriptedModel", None)     # never in live
    fake_backend.default = LEAVE
    api = client(live=True)
    api.env_loads = loads
    return api


# ------------------------------------------------------------ offline
def test_offline_status(no_model_client):
    reply = client().get("/api/status")
    body = reply.json()
    assert reply.status_code == 200
    assert (body["mode"], body["model"], body["limits"]) == (
        "offline", None, None)
    assert body["retrieval"] == {"available": True, "message": None}
    assert [e["question"] for e in body["examples"]] == [
        s.question for s in app.SCENARIOS.values()]
    assert body["busy"] is False
    assert reply.headers["cache-control"] == "no-store"
    assert config.LIVE_CALLS_ENABLED is False


@pytest.mark.parametrize("name,graph", [
    (ONE, "fast"), (TWO, "reason"), (THREE, "grounded"), (FOUR, "safe")])
def test_offline_examples_run_without_any_model(no_model_client, name,
                                                graph):
    body = ask(client(), app.SCENARIOS[name].question, name).json()
    assert (body["mode"], body["graph"]["id"]) == ("offline", graph)
    assert body["status"] != "ACCEPTED"
    assert body["usage"] is None                # nothing was called
    assert body["answer"]["source"] == "scripted"
    assert body["answer"]["label"] == "Scripted answer (not verified)"
    assert body["answer"]["served_model"] is None
    assert any("scripted" in w for w in body["warnings"])
    assert any("NOT verified" in w for w in body["warnings"])
    assert all(s["tokens_in"] is None for s in body["steps"])
    assert body["trace_saved"] is False
    assert config.LIVE_CALLS_ENABLED is False


def test_offline_result_has_route_checks_and_passages(no_model_client):
    body = ask(client(), HANDBOOK, THREE).json()
    assert body["route"]["risk"]["label"] == "low"
    assert body["route"]["reasoning"]["probability"] is None
    assert body["passages"] and set(body["passages"][0]) == {
        "id", "title", "text", "score", "distance"}
    assert "nli" in [c["name"] for c in body["checks"]]


def test_offline_own_question_gets_no_canned_answer(no_model_client):
    body = ask(client(), "What is the capital city of Japan?").json()
    assert "Paris" not in str(body["answer"])


def test_offline_high_risk_goes_to_a_person(no_model_client):
    body = ask(client(), RISKY, FOUR).json()
    assert (body["status"], body["high_risk_outcome"]) == (
        "HUMAN_REVIEW", "flagged")
    assert body["graph"]["id"] == "safe"
    assert body["route"]["risk"]["label"] == "high"
    assert app.STATUS_MEANING["HUMAN_REVIEW"] in body["warnings"]


def test_unavailable_search_is_reported_not_substituted(no_model_client):
    api = client(retriever=app.UnavailableRetriever("no index"))
    assert api.get("/api/status").json()["retrieval"] == {
        "available": False, "message": "no index"}
    body = ask(api, HANDBOOK, THREE).json()
    assert body["status"] == "ERROR" and body["passages"] == []
    assert body["stopped_early"] is True


# ------------------------------------------------------ invalid input
@pytest.mark.parametrize("body", [
    {}, {"question": ""}, {"question": "   \n "}, {"question": 7},
    {"question": "x" * 2001}, {"question": None},
    {"question": "hello", "live": True},
    {"question": "hello", "model": "SECRET-INPUT"},
    {"question": "hello", "scenario_id": "no such example"},
    ["SECRET-INPUT"],
])
def test_invalid_input_is_refused_without_echo(no_model_client, body):
    reply = client().post("/api/query", json=body)
    assert reply.status_code == 422
    assert reply.json()["error"]["code"] == "invalid_input"
    assert "SECRET-INPUT" not in reply.text


@pytest.mark.parametrize("content,headers,status", [
    (b"{not json", {"content-type": "application/json"}, 422),
    (b'{"question":"hi"}', {"content-type": "text/plain"}, 415),
    (b"question=hi",
     {"content-type": "application/x-www-form-urlencoded"}, 415),
    (b'{"question":"hi"}', {}, 415),
    (b'{"question":"' + b"x" * 20_000 + b'"}',
     {"content-type": "application/json"}, 413),
    (b'{"question":"hi"}', {"content-type": "application/json",
                            "origin": "http://evil.example"}, 403),
    (b'{"question":"hi"}', {"content-type": "application/json",
                            "origin": "null"}, 403),
])
def test_requests_a_web_page_could_forge_are_refused(
        no_model_client, content, headers, status):
    reply = client().post("/api/query", content=content, headers=headers)
    assert reply.status_code == status
    assert "access-control-allow-origin" not in reply.headers


def test_same_origin_is_accepted(no_model_client):
    reply = ask(client(), SIMPLE, ONE, origin=BASE)
    assert reply.status_code == 200


BAD_REQUEST = {"error": {"code": "bad_request",
                         "message": "The request was not accepted."}}


@pytest.mark.parametrize("host", [
    "evil.example:8000", "127.0.0.1.evil.example", "localhost.evil:8000",
    "127.0.0.1:8000.evil.example", "127.0.0.1:", "[::1]:8000", "0.0.0.0",
    "",
])
def test_other_host_names_are_refused_as_json(no_model_client, host):
    api = client()
    for reply in (api.get("/api/status", headers={"host": host}),
                  ask(api, SIMPLE, host=host)):
        assert reply.status_code == 400 and reply.json() == BAD_REQUEST
        assert reply.headers["content-type"] == "application/json"


@pytest.mark.parametrize("host", [
    "127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:5173"])
def test_local_host_names_are_accepted(no_model_client, host):
    reply = client().get("/api/status", headers={"host": host})
    assert reply.status_code == 200


def test_a_failure_outside_the_query_is_also_json(no_model_client,
                                                  monkeypatch):
    api = client()
    monkeypatch.setattr(app, "SCENARIOS", None)       # status will fail
    reply = api.get("/api/status")
    assert reply.status_code == 500
    assert reply.json()["error"]["code"] == "internal_error"
    assert "NoneType" not in reply.text


@pytest.mark.parametrize("method,path,status", [
    ("get", "/api/nothing", 404), ("get", "/api/query", 405),
    ("get", "/docs", 404), ("get", "/openapi.json", 404),
    ("get", "/.env", 404),
])
def test_nothing_else_is_served(no_model_client, method, path, status):
    reply = getattr(client(), method)(path)
    assert reply.status_code == status and "error" in reply.json()


def test_the_server_listens_on_this_computer_only(monkeypatch,
                                                  no_model_client):
    import uvicorn

    seen = {}
    monkeypatch.setattr(uvicorn, "run",
                        lambda api, **kwargs: seen.update(kwargs))
    app.serve(["--api"])
    assert seen == {"host": "127.0.0.1", "port": 8000}


# -------------------------------------------------------- concurrency
def test_a_second_request_is_refused_while_one_runs(no_model_client,
                                                    monkeypatch):
    started, release = threading.Event(), threading.Event()
    real_run, runs = app.run_demo, []

    def slow(*args, **kwargs):
        runs.append(1)
        started.set()
        assert release.wait(20)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(app, "run_demo", slow)
    first = []
    with client() as api:
        worker = threading.Thread(
            target=lambda: first.append(ask(api, SIMPLE, ONE)))
        worker.start()
        try:
            assert started.wait(20)
            assert api.get("/api/status").json()["busy"] is True
            second = ask(api, SIMPLE, ONE)
        finally:
            release.set()
            worker.join(20)
        assert second.status_code == 409
        assert second.json()["error"]["code"] == "busy"
        assert first[0].status_code == 200 and len(runs) == 1
        assert ask(api, SIMPLE, ONE).status_code == 200     # free again


def test_an_internal_error_hides_its_text_and_frees_the_server(
        no_model_client, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("SECRET-DETAIL C:/private/path")

    api = client()
    with monkeypatch.context() as patch:
        patch.setattr(app, "run_demo", broken)
        reply = ask(api, SIMPLE, ONE)
        assert reply.status_code == 500
        assert reply.json()["error"]["code"] == "internal_error"
        assert "SECRET" not in reply.text and "private" not in reply.text
    assert ask(api, SIMPLE, ONE).status_code == 200


# ------------------------------------------- live mode, fake backend
def test_live_start_and_status_make_no_call(live_api, fake_backend):
    body = live_api.get("/api/status").json()
    assert body["mode"] == "live" and body["model"] == SMALL
    assert body["limits"] == {"daily_cap": 10, "attempts_today": 0}
    assert all(e["shows"] is None for e in body["examples"])
    assert len(live_api.env_loads) == 1 and fake_backend.count == 0


def test_live_new_then_cached(live_api, fake_backend):
    first = ask(live_api, HANDBOOK).json()
    again = ask(live_api, HANDBOOK).json()
    assert fake_backend.count == 1
    assert (first["answer"]["source"], again["answer"]["source"]) == (
        "new", "cache")
    assert "new API reply" in first["answer"]["label"]
    assert "local cache" in again["answer"]["label"]
    assert first["usage"] == {"new_replies": 1, "cache_hits": 0,
                              "attempts": 1, "retries": 0,
                              "query_rewrites": 0}
    assert again["usage"]["attempts"] == 0
    assert first["status"] == "RETURNED_UNVERIFIED"
    assert first["trace_saved"] is True


def test_live_high_risk_is_blocked_before_any_call(live_api, fake_backend):
    body = ask(live_api, RISKY).json()
    assert (body["status"], body["answer"]) == ("HUMAN_REVIEW", None)
    assert body["graph"]["id"] == "safe"
    assert body["problem"] == "This step needs a model that is not approved."
    assert body["usage"]["attempts"] == 0 and fake_backend.count == 0
    assert any("Nothing scripted" in w for w in body["warnings"])


def test_live_scenario_id_never_brings_back_a_script(live_api,
                                                     fake_backend):
    body = ask(live_api, SIMPLE, ONE).json()
    assert body["answer"]["source"] == "new" and fake_backend.count == 1


def test_live_error_is_shown_without_raw_text(live_api, fake_backend):
    fake_backend.script = [llm_client.LLMError("Gemini HTTP 401")]
    reply = ask(live_api, HANDBOOK)
    body = reply.json()
    assert reply.status_code == 200
    assert (body["status"], body["answer"]) == ("ERROR", None)
    assert body["problem"] == "Google rejected the API key. (HTTP 401)"


def test_live_daily_cap_applies(live_api, fake_backend, configure):
    configure(DAILY_CALL_CAP=1)
    ask(live_api, HANDBOOK)
    body = ask(live_api, "What is the capital city of Japan?").json()
    assert body["problem"] == "The daily call cap is reached."
    assert fake_backend.count == 1


def test_the_api_key_is_never_in_a_response(live_api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "FAKE-KEY-must-not-appear-123456")
    texts = [live_api.get("/api/status").text,
             ask(live_api, HANDBOOK).text, ask(live_api, RISKY).text]
    assert not any("must-not-appear" in t for t in texts)
