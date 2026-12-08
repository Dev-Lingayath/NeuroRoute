"""Finding and inspecting stored traces: pages of older rows, request ids,
answer attempts, events and diagnostics, including rows saved by earlier
versions.

TEST DOUBLES ONLY: the fake model backend, a fake retriever, a fake
evidence scorer and temporary databases. Nothing here measures answer
quality."""
from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import config
import executor
import llm_client
from test_api import _loopback  # noqa: F401
from test_app import this_computer_only  # noqa: F401
from test_dashboard import SCHEMA, page, run
from test_executor import (GROUNDED, declared_scorer, nli,  # noqa: F401
                           setup, verdict)
from test_executor_run import (FAST_Q, GROUNDED_Q, PLAIN,  # noqa: F401
                               REASON_Q, RISK_Q, actions, go, nli_sequence,
                               reliable, small_profile)
from test_trace_checks import NO_ANSWER, slow_replies
from test_trace_persistence import fail_on

BASE = "http://127.0.0.1:8000"
SIMPLE, _SUMS, HANDBOOK, _RISKY = app.SCENARIOS


def add(path, request_id, data, at=1_800_000_000.0):
    """One row exactly as stored: data is a dict, or raw text."""
    text = data if isinstance(data, str) or data is None else json.dumps(data)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(SCHEMA.replace("TABLE traces", "TABLE IF NOT EXISTS traces")
                     if "IF NOT EXISTS" not in SCHEMA else SCHEMA)
        conn.execute("INSERT INTO traces (request_id, timestamp, trace_json) "
                     "VALUES (?, ?, ?)", (request_id, at, text))


def minimal(request_id, **extra):
    return {"request_id": request_id, "query": {"id": "q", "text": "t"},
            **extra}


def fill(path, count, start=0):
    for i in range(start, start + count):
        add(path, f"id{i:03}", minimal(f"id{i:03}"), 1_800_000_000.0 + i)


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "calls.db")
    return tmp_path / "calls.db"


def client():
    return TestClient(app.create_api(), base_url=BASE)


def ids(records):
    return [r["trace"].request_id for r in records]


def detail(request_id):
    found = client().get(f"/api/traces/{request_id}")
    assert found.status_code == 200, found.text
    return found.json()


def walk(path, limit):
    seen, before, pages = [], None, 0
    while True:
        records, _bad, note, before = app.load_trace_page(limit, before, path)
        assert note is None
        seen += ids(records)
        pages += 1
        if before is None:
            return seen, pages


# ---------------------------------------------------------- pagination
@pytest.mark.parametrize("count, limit, pages", [
    (60, 25, 3), (50, 25, 2), (25, 25, 1), (26, 25, 2), (1, 1, 1),
    (3, 1, 3)])
def test_pages_cover_every_row_once_newest_first(db, count, limit, pages):
    fill(db, count)
    seen, used = walk(db, limit)
    assert seen == [f"id{i:03}" for i in reversed(range(count))]
    assert used == pages


def test_rows_added_between_pages_cause_no_repeat_or_gap(db):
    fill(db, 30)
    first, _, _, before = app.load_trace_page(10, None, db)
    fill(db, 5, start=30)
    second, _, _, _ = app.load_trace_page(10, before, db)
    assert ids(first)[-1] == "id020" and ids(second)[0] == "id019"


def test_order_is_by_row_even_when_clocks_disagree(db):
    add(db, "a", minimal("a"), at=500.0)
    add(db, "b", minimal("b"), at=100.0)
    assert ids(app.load_trace_page(path=db)[0]) == ["b", "a"]


def test_a_damaged_row_does_not_end_or_stall_the_pages(db):
    fill(db, 2)
    add(db, "bad", "not json")
    add(db, "worse", None)
    records, bad, note, before = app.load_trace_page(2, None, db)
    assert records == [] and "2 stored trace" in note and before
    assert [r["key"] for r in bad] == ["row-4", "row-3"]
    records, bad, note, before = app.load_trace_page(2, before, db)
    assert ids(records) == ["id001", "id000"] and note is None
    assert bad == [] and before is None


@pytest.mark.parametrize("before", [0, -1, 2 ** 63, 10 ** 40])
def test_an_impossible_position_gives_nothing(db, before):
    fill(db, 3)
    records, bad, note, nxt = app.load_trace_page(10, before, db)
    assert records == [] and bad == [] and note and nxt is None


def test_the_page_size_is_bounded(db):
    fill(db, app.TRACE_PAGE_MAX + 3)
    assert len(app.load_trace_page(10 ** 9, None, db)[0]) \
        == app.TRACE_PAGE_MAX
    assert len(app.load_trace_page(-5, None, db)[0]) == 1


def test_no_database_is_an_empty_list_not_an_error(db):
    assert app.load_trace_page(path=db)[0::3] == ([], None)
    body = client().get("/api/traces").json()
    assert body["records"] == [] and body["page"]["next_before"] is None
    assert client().get("/api/traces/id000").status_code == 404
    assert not db.exists()


def test_the_api_reaches_rows_older_than_the_newest_25(db):
    fill(db, 60)
    api = client()
    first = api.get("/api/traces").json()          # as callers did before
    assert [r["request_id"] for r in first["records"]] == [
        f"id{i:03}" for i in range(59, 34, -1)]
    assert first["records"][0]["id"] == "stored-id059"
    seen, before = [], first["page"]["next_before"]
    while before:
        body = api.get(f"/api/traces?before={before}").json()
        seen += [r["request_id"] for r in body["records"]]
        before = body["page"]["next_before"]
    assert seen == [f"id{i:03}" for i in range(34, -1, -1)]
    assert len(api.get("/api/traces?limit=3").json()["records"]) == 3


@pytest.mark.parametrize("query", [
    "before=0", "before=-3", "before=abc", "before=1.5", "limit=0",
    "limit=101", "limit=x", "before=" + "9" * 30])
def test_the_api_refuses_a_bad_page_request(db, query):
    fill(db, 3)
    assert client().get(f"/api/traces?{query}").status_code == 422


# --------------------------------------------------------- request ids
def test_each_run_gets_its_own_id_which_is_stored(setup):
    one = go(setup("ANSWER: 4\nSTATEMENT: x."), FAST_Q)
    two = go(setup("ANSWER: 4\nSTATEMENT: x."), FAST_Q)
    assert re.fullmatch("[0-9a-f]{32}", one.request_id)
    assert one.request_id != two.request_id
    with closing(sqlite3.connect(config.CALLS_DB_PATH)) as conn:
        rows = conn.execute("SELECT id, request_id, trace_json FROM traces "
                            "ORDER BY id").fetchall()
    assert [r[1] for r in rows] == [one.request_id, two.request_id]
    assert [json.loads(r[2])["request_id"] for r in rows] == [
        one.request_id, two.request_id]
    assert [r[0] for r in rows] != [r[1] for r in rows]


def test_a_trace_is_found_by_id_after_a_restart(setup):
    trace = go(setup(NO_ANSWER, GROUNDED), GROUNDED_Q)
    # A fresh interpreter has nothing in memory: only the database.
    code = ("import sys, app, config\n"
            "from pathlib import Path\n"
            "r = app.find_stored_trace(sys.argv[2], Path(sys.argv[1]))\n"
            "print(r['trace'].request_id, len(r['trace'].events))\n")
    out = subprocess.run(
        [sys.executable, "-X", "utf8", "-B", "-c", code,
         str(config.CALLS_DB_PATH), trace.request_id],
        capture_output=True, text=True, timeout=120,
        cwd=Path(app.__file__).parent)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-2:] == [trace.request_id,
                                       str(len(trace.events))]


def test_both_forms_of_an_id_work_for_old_and_new_rows(db):
    fill(db, 40)                                   # id000 is far down
    for name in ("id000", "stored-id000"):
        assert detail(name)["request_id"] == "id000"


@pytest.mark.parametrize("trace_id", [
    "missing", "stored-", "stored-missing", "session-1", "row-999999",
    "row-x", "%3F", "%27%20OR%201=1--", "x" * 500])
def test_an_unknown_or_malformed_id_is_not_found(db, trace_id):
    fill(db, 3)
    add(db, None, {"query": {}})
    assert client().get(f"/api/traces/{trace_id}").status_code == 404


def test_a_row_without_an_id_is_listed_and_opened_by_row_number(db):
    add(db, None, {"query": {"text": "t"}})
    add(db, "", {"query": {"text": "t"}})
    listed = client().get("/api/traces").json()["records"]
    assert [r["id"] for r in listed] == ["row-2", "row-1"]
    assert [r["request_id"] for r in listed] == ["?", "?"]
    assert detail("row-1")["id"] == "row-1"


def test_an_id_kept_only_in_the_column_is_used(db):
    add(db, "colonly", {"query": {"text": "t"}})
    assert detail("colonly")["request_id"] == "colonly"


def test_this_server_s_own_request_is_found_by_its_request_id():
    api = client()
    made = api.post("/api/query", json={
        "question": app.SCENARIOS[SIMPLE].question,
        "scenario_id": SIMPLE}).json()
    found = api.get(f"/api/traces/{made['request_id']}")
    assert found.status_code == 200
    assert found.json()["source"] == "this session"
    assert found.json()["id"].startswith("session-")


# ------------------------------------------------------------ attempts
def test_two_attempts_are_told_apart(setup):
    trace = go(setup(NO_ANSWER, GROUNDED, verdict()), GROUNDED_Q)
    view = detail(trace.request_id)["answer_attempts"]
    assert view["recorded"]
    first, second = view["attempts"]
    assert (first["attempt"], second["attempt"]) == (1, 2)
    assert first["state"] == "completed_with_failure"
    assert first["graph"] == trace.graph.name
    assert first["started_by"] is None
    assert second["started_by"]["n"] == 1
    assert first["followed_by"] == [second["started_by"]]
    assert second["graph"] == next(
        d["to_graph"] for d in trace.totals["recomposition"]
        if d["decision"] != "stop")
    assert first["failures"] and not second["failures"]
    assert first["path"] and first["started_ms"] <= first["ended_ms"] \
        <= second["ended_ms"]
    states = {c["name"]: c["state"] for c in first["checks"]}
    assert states["format"] == "completed_with_failure"


def stopped(setup, error):
    components = setup("ANSWER: 4\nSTATEMENT: x.")

    def call(*args, **kwargs):
        raise error

    components.llm.call = call
    trace = go(components, FAST_Q)
    return detail(trace.request_id)["answer_attempts"]


@pytest.mark.parametrize("error", [
    llm_client.LLMBlockedError("DAILY_CAP", "synthetic"),
    llm_client.LLMError("synthetic"), RuntimeError("synthetic")])
def test_an_interrupted_attempt_is_not_completed(setup, error):
    view = stopped(setup, error)
    (only,) = view["attempts"]
    assert only["state"] == "not_completed"
    assert any(n["state"] == "not_completed" for n in only["nodes"])
    states = {c["name"]: c["state"] for c in only["checks"]}
    assert set(states.values()) == {"not_attempted"}
    assert "synthetic" not in json.dumps(view)


def test_a_clean_attempt_is_completed(setup):
    trace = go(setup("ANSWER: blue\nSTATEMENT: x.", retriever=None), FAST_Q)
    (only,) = detail(trace.request_id)["answer_attempts"]["attempts"]
    assert only["state"] == "completed" and only["failures"] == []
    states = {c["name"]: c["state"] for c in only["checks"]}
    assert states["format"] == "completed"
    assert states["nli"] == "not_attempted"


def test_a_time_limit_leaves_the_attempt_not_completed(setup):
    now = [0.0]
    components = setup(GROUNDED, clock=lambda: now[0])
    slow_replies(components, now, 1)
    trace = go(components, GROUNDED_Q)
    assert trace.totals["stop_kind"] == config.KIND_LIMIT
    view = detail(trace.request_id)["answer_attempts"]
    (only,) = view["attempts"]
    assert only["state"] == "not_completed"
    states = {c["name"]: c["state"] for c in only["checks"]}
    assert states["format"] == "completed"
    assert states["nli"] == "not_completed"
    assert states["verifier"] == "not_attempted"


def test_a_failure_without_a_kind_is_unknown(db):
    runs = [{"node": "format_check", "kind": "format_check",
             "status": "failed", "attempt": 1}]
    add(db, "old", minimal("old", node_runs=runs, totals={
        "failures": [{"check": "format", "reason": "r"}]}))
    view = detail("old")["answer_attempts"]
    (only,) = view["attempts"]
    assert only["state"] == "unknown"
    assert only["nodes"][0]["state"] == "unknown"
    assert only["graph"] is None and only["failures"] == []
    assert view["unassigned_failures"][0]["check"] == "format"


def test_a_node_record_with_bad_values_is_dropped_and_reported(db):
    runs = [{"node": "llm_small", "kind": "llm_small", "status": "ok",
             "attempt": 1},
            {"node": "y", "kind": "y", "status": "ok", "attempt": "two"}]
    add(db, "odd", minimal("odd", node_runs=runs, events=[{"seq": "a"}],
                           diagnostics={"model_calls": ["x"], "code": 5}))
    found = detail("odd")
    assert "node_runs" in found["damaged_parts"]
    (only,) = found["answer_attempts"]["attempts"]
    assert only["attempt"] == 1 and only["state"] == "unknown"


def test_a_sum_the_model_wrote_never_reaches_a_view(setup):
    bad = "<calc>4717*3</calc> = 99\nANSWER: 99"
    good = "<calc>4717*3</calc> = 14151\nANSWER: 14151"
    components = setup(bad, good, GROUNDED, verdict())
    trace = go(components, "What is 4717 times 3, step by step, and why?")
    assert any(f["check"] == "calculator"
               for f in trace.totals.get("failures", [])), trace.totals
    text = json.dumps(detail(trace.request_id))
    assert "4717" not in text and "14151" not in text
    assert app.WITHHELD_REASON in text


# ------------------------------------------------- events, diagnostics
def test_events_come_back_as_stored_and_in_order(setup):
    trace = go(setup(NO_ANSWER, GROUNDED), GROUNDED_Q)
    events = detail(trace.request_id)["events"]
    assert events["recorded"]
    assert events["items"] == json.loads(json.dumps(trace.events))
    assert [e["seq"] for e in events["items"]] == list(
        range(1, len(trace.events) + 1))


def test_events_are_sorted_by_sequence_and_not_renumbered(db):
    shuffled = [{"type": "node_started", "seq": 7, "t_ms": 2.0, "kind": "k",
                 "secret_text": "private text"},
                {"type": "graph_composed", "seq": 3, "t_ms": 1.0}]
    add(db, "e", minimal("e", events=shuffled, schema_version=2))
    items = detail("e")["events"]["items"]
    assert [e["seq"] for e in items] == [3, 7]
    assert [e["t_ms"] for e in items] == [1.0, 2.0]
    assert "private text" not in json.dumps(items)


def test_diagnostics_and_metadata_are_returned(setup):
    trace = go(setup("ANSWER: 4\nSTATEMENT: x."), FAST_Q)
    found = detail(trace.request_id)
    assert found["schema_version"] == config.TRACE_SCHEMA_VERSION
    assert found["started_at"] == trace.started_at
    assert found["diagnostics"]["code"] == trace.diagnostics["code"]
    assert found["diagnostics"]["knowledge_base"] \
        == trace.diagnostics["knowledge_base"]


def test_model_call_diagnostics_keep_only_defined_fields(db):
    call = {"model": "m", "attempts": 2, "sent": 1, "not_sent": 0,
            "reply_received": True, "outcome": "succeeded", "category": None,
            "reason": None, "prompt": "private text",
            "failures": [{"attempt": 1, "category": "http_429",
                          "reason": "HTTP 429", "retried": True,
                          "body": "private text"}]}
    add(db, "d", minimal("d", diagnostics={
        "model_calls": [call], "raw_response": "private text",
        "code": {"commit": "abc", "modified": None, "env": "private text"}}))
    found = detail("d")["diagnostics"]
    assert "private text" not in json.dumps(found)
    assert found["code"] == {"commit": "abc", "modified": None}
    assert "knowledge_base" not in found
    (only,) = found["model_calls"]
    assert only["failures"][0]["category"] == "http_429"
    assert only["outcome"] == "succeeded" and only["attempts"] == 2


# ---------------------------------------------------- older versions
def aged(version):
    """A real trace cut back to what that version saved."""
    data = json.loads(json.dumps(dataclasses.asdict(run(HANDBOOK)),
                                 default=str))
    dropped = {1: ("schema_version", "started_at", "events", "diagnostics"),
               2: ("diagnostics",), 3: ()}[version]
    for name in dropped:
        data.pop(name, None)
    data["request_id"] = f"v{version}"
    return data


@pytest.mark.parametrize("version", [1, 2, 3])
def test_rows_from_each_version_stay_readable(db, version):
    data = aged(version)
    if version == 2:
        data["schema_version"] = 2
    add(db, f"v{version}", data)
    found = detail(f"v{version}")
    assert found["schema_version"] == version
    assert found["status"] == data["status"]
    assert found["answer_attempts"]["recorded"]
    assert found["events"]["recorded"] == bool(data.get("events"))
    if version < 3:
        assert found["diagnostics"] is None
    if version == 1:
        assert found["started_at"] is None
        assert found["events"] == {"recorded": False, "items": []}


def test_a_row_from_before_node_records_invents_nothing(db):
    add(db, "ancient", minimal("ancient", status="VERIFIED"))
    found = detail("ancient")
    assert found["answer_attempts"] == {
        "recorded": False, "attempts": [], "not_reached": [],
        "between_attempts": [], "escalations": [],
        "ended": {"reason": None, "kind": None}, "unassigned_failures": []}
    assert found["events"] == {"recorded": False, "items": []}
    assert found["diagnostics"] is None and found["started_at"] is None


def test_reading_never_changes_the_database(db):
    fill(db, 30)
    before = db.read_bytes()
    api = client()
    api.get("/api/traces?before=5")
    api.get("/api/traces/id001")
    assert db.read_bytes() == before


# ------------------------------------------------------ Streamlit page
def labels(at):
    return [b.label for b in at.button]


def test_the_page_moves_to_older_traces_and_back(db):
    fill(db, 30)
    at = page("page_traces").run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 25
    at.button(key="tr_older").click().run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 5
    at.button(key="tr_newest").click().run()
    assert len(at.selectbox[0].options) == 25


def test_the_page_has_no_pager_when_one_page_is_enough(db):
    fill(db, 3)
    at = page("page_traces").run()
    assert not at.exception and "Older" not in labels(at)
    assert "Answer attempts" in [s.value for s in at.subheader]


# ----------------------------------- what the real executor records
def view_of(trace):
    found = detail(trace.request_id)
    assert found["damaged_parts"] == []
    return found["answer_attempts"]


def states(view):
    return [a["state"] for a in view["attempts"]]


def escalation_states(view):
    return [e["state"] for e in view["escalations"]]


# 1 and 4: a budget stops what would have come next
def test_a_call_budget_does_not_undo_a_finished_attempt(setup, configure):
    small_profile(configure, max_calls=1)
    trace = go(setup("ANSWER: blue\nSTATEMENT: x."), FAST_Q)
    assert trace.totals["stop_kind"] == config.KIND_LIMIT
    view = view_of(trace)
    assert states(view) == ["completed"]
    assert view["ended"] == {"reason": "budget_calls", "kind": "limit"}
    assert escalation_states(view) == ["not_run"]
    assert view["escalations"][0]["stop_reason"] == "budget_calls"
    assert view["attempts"][0]["started_by"] is None
    assert [e["state"] for e in view["attempts"][0]["followed_by"]] == [
        "not_run"]


def test_a_verifier_budget_does_not_undo_a_finished_attempt(
        setup, configure, tmp_path):
    configure(MAX_VERIFIER_CALLS=0)
    trace = go(setup(GROUNDED, reliability_path=tmp_path / "no.json"),
               GROUNDED_Q)
    assert trace.totals["reason"] == "budget_verifier"
    view = view_of(trace)
    assert states(view) == ["completed"]
    assert "verify" not in view["attempts"][0]["path"]
    assert escalation_states(view) == ["not_run"]


def test_a_verifier_cut_off_inside_an_attempt_is_not_completed(
        setup, configure, reliable):
    configure(MAX_VERIFIER_CALLS=0)
    trace = go(setup(GROUNDED, reliability_path=reliable()), RISK_Q)
    view = view_of(trace)
    assert states(view) == ["not_completed"]
    check = next(c for c in view["attempts"][0]["checks"]
                 if c["name"] == "verifier")
    assert check["state"] == "not_completed"


def test_a_limit_inside_an_attempt_still_leaves_it_not_completed(setup):
    now = [0.0]
    components = setup(GROUNDED, clock=lambda: now[0])
    slow_replies(components, now, 1)
    assert states(view_of(go(components, GROUNDED_Q))) == ["not_completed"]


# 2: the query rewrite
def rewriting(setup, reliable, second=(0.0, 0.9)):
    return setup(GROUNDED, "visitor badge rule", GROUNDED,
                 nli=nli_sequence((0.0, 0.1), second, (0.0, 0.9)),
                 reliability_path=reliable())


def test_a_rewrite_belongs_to_neither_attempt(setup, reliable):
    trace = go(rewriting(setup, reliable), GROUNDED_Q)
    assert actions(trace) == ["rewrite_query_and_retrieve_more"]
    view = view_of(trace)
    first, second = view["attempts"]
    assert "rewrite" not in first["path"] + second["path"]
    (step,) = view["between_attempts"]
    assert (step["kind"], step["state"], step["after_attempt"],
            step["escalation"]) == ("rewrite", "completed", 1, 1)
    assert first["state"] == "completed_with_failure"
    assert second["state"] == "completed"
    assert second["started_by"]["n"] == 1
    assert first["ended_ms"] <= step["started_ms"] <= second["started_ms"]
    assert escalation_states(view) == ["executed"]


def test_a_blocked_rewrite_leaves_the_first_attempt_alone(setup, reliable):
    components = rewriting(setup, reliable)
    fail_on(components, 2, llm_client.LLMBlockedError("DAILY_CAP", "x"))
    trace = go(components, GROUNDED_Q)
    assert trace.totals["stop_kind"] == config.KIND_BLOCKED
    view = view_of(trace)
    assert states(view) == ["completed_with_failure"]
    (step,) = view["between_attempts"]
    assert (step["kind"], step["state"]) == ("rewrite", "not_completed")
    assert escalation_states(view) == ["not_completed"]
    assert view["attempts"][0]["path"][-1] == "nli_check"


# 3: the call that would have repeated
def test_a_repeated_call_is_not_a_completed_attempt(setup, tmp_path):
    components = setup(PLAIN, GROUNDED, "same words", GROUNDED,
                       nli=nli(0.0, 0.1),
                       reliability_path=tmp_path / "no.json")
    trace = go(components, FAST_Q)
    assert trace.totals["reason"] == "no_new_step", trace.totals["reason"]
    view = view_of(trace)
    last = view["attempts"][-1]
    assert last["state"] == "not_completed"
    assert last["ended_by"] == app.REPEATED_CALL
    assert view["escalations"][-1]["state"] == "not_completed"
    assert all(a["ended_by"] is None for a in view["attempts"][:-1])


# 5: the verifier added to the same answer
def test_a_verifier_added_to_an_answer_changes_its_graph(setup, tmp_path):
    trace = go(setup(GROUNDED, verdict(),
                     reliability_path=tmp_path / "no.json"), GROUNDED_Q)
    assert actions(trace) == ["add_verifier"]
    view = view_of(trace)
    (only,) = view["attempts"]
    added = next(d for d in trace.totals["recomposition"]
                 if d["action"] == "add_verifier")
    assert "verify" in only["path"]
    assert only["first_graph"] == trace.graph.name
    assert only["graph"] == added["to_graph"] == trace.totals["final_graph"]
    assert only["added_by"] == [1]
    assert escalation_states(view) == ["executed"]


# 6: the calculator tool fails
def test_a_failed_calculator_tool_agrees_with_its_attempt(setup):
    trace = go(setup("ANSWER: 1\nSTATEMENT: x.", retriever=None),
               "What is 1 / 0?")
    assert actions(trace)[0] == "use_small_model", actions(trace)
    view = view_of(trace)
    first = view["attempts"][0]
    tool = next(n for n in first["nodes"] if n["kind"] == "calc_tool")
    assert tool["state"] == first["state"] == "not_completed"
    assert view["escalations"][0]["state"] == "executed"


# 7: a check that ran and said "n/a"
def test_a_not_applicable_check_is_not_called_not_attempted(setup, reliable):
    trace = go(setup(PLAIN, reliability_path=reliable()), REASON_Q)
    assert trace.checks["calculator"].status == "n/a"
    first = view_of(trace)["attempts"][0]
    calc = next(c for c in first["checks"] if c["name"] == "calculator")
    assert (calc["state"], calc["result"]) == ("not_applicable", "n/a")
    assert "calc_check" in first["path"]


# 8: damaged rows
def real_row():
    return json.loads(json.dumps(dataclasses.asdict(run(HANDBOOK)),
                                 default=str))


ODD = [5, "x", [5], {"a": 1}, None, [{"a": 1}]]


def places(data):
    for key in data:
        yield (key,)
    for key in data["totals"]:
        yield ("totals", key)
    for outer in ("graph", "decision", "reliability"):
        for key in data.get(outer) or {}:
            yield (outer, key)
    for outer in ("node_runs", "escalations", "events", "steps"):
        if data.get(outer):
            for key in data[outer][0]:
                yield (outer, 0, key)
    for name in data.get("checks") or {}:
        for key in data["checks"][name]:
            yield ("checks", name, key)


def damaged_copies():
    base = real_row()
    base["totals"].setdefault("failures", [{"check": "x", "attempt": 1}])
    base["diagnostics"] = {"model_calls": [{"failures": [{}]}], "code": {}}
    base["escalations"] = [{"n": 1, "reason": "r", "action": "a",
                            "checks_before": {}}]
    paths = list(places(base)) + [("diagnostics", "model_calls", 0,
                                   "failures")]
    for path in paths:
        for odd in ODD:
            data = json.loads(json.dumps(base))
            target = data
            for step in path[:-1]:
                target = target[step]
            if target is None:
                continue
            target[path[-1]] = odd
            yield path, odd, data


def test_no_damaged_value_breaks_a_view(db):
    count = 0
    for path, odd, data in damaged_copies():
        count += 1
        add(db, f"d{count}", data)
    api, broken = client(), []
    for number, (path, odd, _data) in enumerate(damaged_copies(), 1):
        reply = api.get(f"/api/traces/d{number}")
        if reply.status_code != 200:
            broken.append((path, odd, reply.status_code))
    assert broken == []
    before = None
    while True:
        query = "?limit=100" + (f"&before={before}" if before else "")
        reply = api.get(f"/api/traces{query}")
        assert reply.status_code == 200
        before = reply.json()["page"]["next_before"]
        if not before:
            break
    assert api.get("/api/overview").status_code == 200


@pytest.mark.parametrize("text", [
    '{"totals": {"ms": NaN}}', '{"totals": {"ms": 1e999}}',
    '{"status": "\\ud800"}', "[1, 2]", '"text"', "{", "[" * 100_000])
def test_a_row_json_cannot_carry_is_handled(db, text):
    add(db, "x", text)
    assert client().get("/api/traces").status_code == 200
    assert client().get("/api/traces/x").status_code == 200


def test_a_damaged_part_keeps_the_rest(db):
    data = real_row()
    data["totals"]["failures"] = 7
    add(db, data["request_id"], data)
    found = detail(data["request_id"])
    assert "totals.failures" in found["damaged_parts"]
    assert found["answer_attempts"]["recorded"]
    assert found["events"]["recorded"] == bool(data["events"])
    assert found["status"] == data["status"]


def test_a_dropped_escalation_does_not_shift_the_others(setup, tmp_path):
    trace = go(setup(PLAIN, GROUNDED, verdict(),
                     reliability_path=tmp_path / "no.json"), FAST_Q)
    data = json.loads(json.dumps(dataclasses.asdict(trace), default=str))
    data["escalations"][0] = 7
    add(config.CALLS_DB_PATH, "shift", data)
    found = detail("shift")
    assert "escalations" in found["damaged_parts"]
    first, second = found["answer_attempts"]["attempts"]
    assert second["started_by"] is None
    (only,) = found["answer_attempts"]["escalations"]
    assert only["n"] == 2 and only["action"] == "add_verifier"


@pytest.mark.parametrize("number", range(0, 400, 23))
def test_the_streamlit_page_survives_a_damaged_row(db, number):
    copies = list(damaged_copies())
    add(db, "d", copies[number % len(copies)][2])
    at = page("page_traces").run()
    assert not at.exception, copies[number % len(copies)][:2]


# 9 and 12: unreadable rows
def bad_bytes(path, column="trace_json"):
    add(path, "enc", "{}")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"UPDATE traces SET {column} = CAST(X'7bff7d' AS TEXT) "
                     "WHERE id = (SELECT MAX(id) FROM traces)")


def test_bad_text_spoils_only_its_own_row(db):
    fill(db, 3)
    bad_bytes(db)
    fill(db, 3, start=3)
    body = client().get("/api/traces").json()
    assert [r["request_id"] for r in body["records"]] == [
        "id005", "id004", "id003", "id002", "id001", "id000"]
    assert body["unreadable"] == [{"id": "row-4", "request_id": "enc",
                                   "at": body["unreadable"][0]["at"]}]
    found = detail("row-4")
    assert found["unreadable"] and found["message"]
    assert "status" not in found and detail("enc")["unreadable"]


def test_bad_text_in_the_id_column_keeps_the_trace(db):
    add(db, "x", minimal("inside"))
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE traces SET request_id = CAST(X'ff' AS TEXT)")
    body = client().get("/api/traces").json()
    assert [r["id"] for r in body["records"]] == ["row-1"]


def test_pages_move_past_unreadable_rows(db):
    fill(db, 2)
    for _ in range(3):
        bad_bytes(db)
    seen, bad, before = [], [], None
    for _ in range(10):
        records, unreadable, _note, before = app.load_trace_page(1, before,
                                                                 db)
        seen += ids(records)
        bad += [r["key"] for r in unreadable]
        if before is None:
            break
    assert seen == ["id001", "id000"] and bad == ["row-5", "row-4", "row-3"]


def test_an_unreadable_newest_page_is_not_called_an_empty_database(db):
    fill(db, 1)
    for _ in range(app.HISTORY_LIMIT):
        bad_bytes(db)
    body = client().get("/api/traces").json()
    assert body["records"] == []
    assert len(body["unreadable"]) == app.HISTORY_LIMIT
    assert body["page"]["next_before"]
    at = page("page_traces").run()
    assert not at.exception and "Older" in labels(at)
    shown = " ".join([w.value for w in at.warning]
                     + [i.value for i in at.info]
                     + [c.value for c in at.caption]
                     + [m.value for m in at.markdown])
    assert "database is empty" not in shown and "row-26" in shown
    at.button(key="tr_older").click().run()
    assert len(at.selectbox[0].options) == 1


# 10: a new request returns the page to the newest traces
def test_a_new_request_shows_the_newest_page_again(db):
    fill(db, 30)
    at = page("page_traces").run()
    at.button(key="tr_older").click().run()
    assert at.session_state["tr_before"]
    state = {"tr_before": 5, "other": 1}
    app.remember(state, run(SIMPLE), "label", False)
    assert "tr_before" not in state and state["other"] == 1


# ------------------------------------------- what a view must not carry
SUM_Q = "What is 4717 * 3?"


def summed(setup):
    trace = go(setup("ANSWER: 1", retriever=None), SUM_Q)
    assert any(r.kind == "calc_tool" and r.output for r in trace.node_runs)
    return trace


def record_of(trace):
    return {"key": "stored-x", "source": "stored", "label": "x", "at": 1.0,
            "trace": trace}


def on_screen(at):
    parts = [e.value for kind in (at.markdown, at.caption, at.warning,
                                  at.info, at.error) for e in kind]
    parts += [str(t.value.to_dict()) for t in at.dataframe]
    parts += [str(t.value.to_dict()) for t in at.table]
    parts += [j.value for j in at.get("json") if hasattr(j, "value")]
    return " ".join(map(str, parts))


def test_the_export_carries_nothing_taken_from_the_question(setup):
    text = app.trace_export(record_of(summed(setup)))
    assert "4717" not in text and "14151" not in text


def test_the_traces_page_carries_nothing_taken_from_the_question(setup):
    summed(setup)
    at = page("page_traces").run()
    assert not at.exception
    shown = on_screen(at)
    assert "calc_tool" in shown
    assert "4717" not in shown and "14151" not in shown


# ---------------------------------------------- a database that is busy
def locked(path):
    conn = sqlite3.connect(path, isolation_level=None)
    conn.execute("BEGIN EXCLUSIVE")
    return conn


def test_a_busy_database_is_not_called_empty_or_not_found(db):
    fill(db, 2)
    with closing(locked(db)):
        body = client().get("/api/traces").json()
        assert body["records"] == [] and body["persistence"]["read_failed"]
        assert client().get("/api/traces/id000").status_code == 503
        at = page("page_traces").run()
        shown = on_screen(at)
        assert not at.exception and "database is empty" not in shown
        assert "could not be read" in shown
    body = client().get("/api/traces").json()
    assert len(body["records"]) == 2
    assert body["persistence"]["read_failed"] is False


# ------------------------------------------------- the Streamlit pages
def test_a_saved_live_request_is_listed_once(db):
    trace = run(SIMPLE)
    add(db, trace.request_id,
        json.loads(json.dumps(dataclasses.asdict(trace), default=str)))
    at = page("page_traces",
              history=[{**record_of(trace), "source": "this session",
                        "key": "session-1", "mode": "live"}]).run()
    assert not at.exception and len(at.selectbox[0].options) == 1


@pytest.mark.parametrize("name", ["page_overview", "page_graph_explorer"])
@pytest.mark.parametrize("number", range(5, 400, 37))
def test_other_pages_survive_a_damaged_row(db, name, number):
    copies = list(damaged_copies())
    add(db, "d", copies[number % len(copies)][2])
    at = page(name).run()
    assert not at.exception, copies[number % len(copies)][:2]


@pytest.mark.parametrize("place, odd", [
    (("graph", "steps"), 5), (("graph", "composition"), 5),
    (("graph", "steps"), None), (("graph", "composition"), None),
    (("node_runs", 0, "source"), None),
    (("node_runs", 0, "needs"), [5]), (("node_runs", 0, "planned"), "x"),
    (("node_runs", 0, "error"), 5), (("node_runs", 0, "reason"), [5]),
    (("node_runs", 0, "source"), 5),
    (("node_runs", 0, "failure_kind"), {"a": 1}),
    (("totals", "final_nodes"), [{"a": 1}])])
def test_the_graph_explorer_survives_these_damaged_values(db, place, odd):
    data = real_row()
    target = data
    for step in place[:-1]:
        target = target[step]
    target[place[-1]] = odd
    add(db, data["request_id"], data)
    at = page("page_graph_explorer").run()
    assert not at.exception, at.exception[0].message
    assert detail(data["request_id"])["damaged_parts"]


# ------------------------------------- stops that fall between attempts
def test_time_running_out_between_attempts_leaves_the_first_alone(
        setup, reliable):
    now = [0.0]

    def late(premise, claim):
        now[0] = 10_000.0
        return (0.0, 0.1)

    scorer = declared_scorer(late)
    trace = go(setup(GROUNDED, nli=scorer, clock=lambda: now[0],
                     reliability_path=reliable()), GROUNDED_Q)
    assert trace.totals["reason"] == "budget_time", trace.totals["reason"]
    view = view_of(trace)
    assert states(view) == ["completed_with_failure"]
    assert escalation_states(view) == ["not_run"]


def test_a_search_made_to_choose_the_next_step_is_between_attempts(
        setup, configure, reliable):
    configure(RETRIEVAL_CUTOFF=0.0)
    trace = go(setup("ANSWER: NOT_FOUND", GROUNDED,
                     reliability_path=reliable()), FAST_Q)
    view = view_of(trace)
    assert actions(trace)[0] == "add_retrieval", actions(trace)
    searches = [b for b in view["between_attempts"] if b["kind"] == "retrieve"]
    assert len(searches) == 1 and searches[0]["escalation"] is None
    assert "retrieve" not in view["attempts"][0]["path"]
    assert view["attempts"][1]["path"][0] == "retrieve"
