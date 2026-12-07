"""R4 phase 2: the passive execution observer.

TEST DOUBLES ONLY: scripted replies (app.ScriptedModel), the fake word
embedder and the fake verifier. Nothing here says anything about a real
model. Every secret and passage below is synthetic."""
from __future__ import annotations

import json
import threading
import time

import pytest

import app
import config
import executor
import router
from test_app import fake_index, fake_search  # noqa: F401  (autouse)

ONE, TWO, THREE, FOUR = list(app.SCENARIOS)
CANARY = "AIzaSyCANARYcanary0123456789abcdefXYZ"
ANSWER_CANARY = "zebra-answer-canary-8841"
META = {"type", "seq", "t_ms"}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "none.db")


def demo(name_or_scenario, observer=None):
    """The offline demo run (as app.run_demo builds it) with an observer.
    Returns (trace, passages found)."""
    scenario = (app.SCENARIOS[name_or_scenario]
                if isinstance(name_or_scenario, str) else name_or_scenario)
    search = app.Recording(app.load_retriever())
    components = executor.Components(
        llm=app.ScriptedModel(scenario), retriever=search, nli=None,
        verifier=executor.FakeVerifier(),
        similarity=app.load_similarity().scorer)
    trace = executor.run(config.Query("demo", scenario.question), components,
                         observer=observer)
    return trace, search.found


def collect(name_or_scenario):
    events: list = []
    trace, found = demo(name_or_scenario, events.append)
    return trace, events, found


def shape(trace):
    """Everything about a run except timings and the random request id."""
    def runs():
        return [(r.node, r.kind, r.status, r.attempt, r.escalation,
                 tuple(r.needs), r.planned, r.error, r.reason, r.source,
                 json.dumps(r.input, sort_keys=True, default=str),
                 json.dumps(r.output, sort_keys=True, default=str))
                for r in trace.node_runs]

    totals = {k: v for k, v in trace.totals.items()
              if k not in ("ms", "estimate", "over_time")}
    recomposition = [{k: v for k, v in d.items() if k != "left"}
                     for d in trace.totals.get("recomposition", [])]
    totals["recomposition"] = recomposition
    return {
        "status": trace.status, "decision": repr(trace.decision),
        "graph": trace.graph and (trace.graph.name, trace.graph.steps,
                                  [(n.id, n.kind, tuple(n.needs))
                                   for n in trace.graph.nodes]),
        "runs": runs(), "escalations": trace.escalations,
        "checks": {k: (v.status, v.detail.get("code"))
                   for k, v in trace.checks.items()},
        "totals": json.dumps(totals, sort_keys=True, default=str),
        "steps": [(s.node, s.model, s.cached) for s in trace.steps]}


def baseline(name):
    trace, _ = demo(name)
    return shape(trace)


# =================================================================
# Isolation: the observer never changes the run
# =================================================================
@pytest.mark.parametrize("name", [ONE, TWO, THREE, FOUR])
def test_a_run_is_identical_with_and_without_an_observer(name):
    trace, events, _ = collect(name)
    assert events                                     # it did watch
    assert shape(trace) == baseline(name)


def test_the_four_scenarios_cover_escalation_recomposition_and_risk():
    trace, events, _ = collect(TWO)
    assert trace.escalations and trace.totals["recomposition"]
    assert collect(FOUR)[0].status == executor.REVIEW


def test_an_observer_that_raises_changes_nothing():
    calls = []

    def bad(event):
        calls.append(event["type"])
        raise RuntimeError(f"observer failure {CANARY}")

    trace, _ = demo(TWO, bad)
    assert len(calls) >= 5                            # kept being called
    assert shape(trace) == baseline(TWO)


def test_an_observer_that_edits_its_event_changes_nothing():
    def vandal(event):
        for node in event.get("nodes", []) or []:
            node["kind"] = "tampered"
            node["needs"].append("tampered")
        event.clear()

    trace, _ = demo(THREE, vandal)
    assert shape(trace) == baseline(THREE)
    assert all(n["kind"] != "tampered"
               for n in trace.totals["composition"]["nodes"])


def test_a_stuck_observer_cannot_block_the_run(monkeypatch):
    monkeypatch.setattr(config, "OBSERVER_QUEUE_MAX", 3)
    monkeypatch.setattr(config, "OBSERVER_FLUSH_SECONDS", 0.3)
    release = threading.Event()

    def stuck(event):
        release.wait(30)

    began = time.perf_counter()
    try:
        trace, _ = demo(TWO, stuck)
        elapsed = time.perf_counter() - began
    finally:
        release.set()
    assert elapsed < 10, f"the run waited {elapsed:.1f}s for a stuck observer"
    assert shape(trace) == baseline(TWO)


def test_a_slow_observer_still_gets_every_event_in_order():
    seen = []

    def slow(event):
        time.sleep(0.01)
        seen.append(event)

    trace, _ = demo(TWO, slow)
    assert [e["seq"] for e in seen] == list(range(1, len(seen) + 1))
    assert seen[-1]["type"] == "execution_terminated"
    assert seen[-1]["events_dropped"] == 0
    assert shape(trace) == baseline(TWO)


def test_no_observer_means_no_thread_and_no_events():
    before = threading.active_count()
    trace, _ = demo(ONE)
    assert threading.active_count() == before
    assert not executor._NO_EVENTS.enabled and executor._NO_EVENTS._thread is None
    assert trace.status


def test_the_observer_runs_on_its_own_thread():
    threads = set()
    demo(ONE, lambda e: threads.add(threading.get_ident()))
    assert threads and threading.get_ident() not in threads


# =================================================================
# What is emitted, and in what order
# =================================================================
def test_events_start_with_the_graph_and_end_once_with_termination():
    trace, events, _ = collect(TWO)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "graph_composed" and kinds[-1] == "execution_terminated"
    assert kinds.count("execution_terminated") == kinds.count("graph_composed") == 1
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    stamps = [e["t_ms"] for e in events]
    assert stamps == sorted(stamps) and stamps[0] >= 0


def test_graph_composed_describes_the_composition_that_ran():
    trace, events, _ = collect(THREE)
    first = events[0]
    comp = trace.totals["composition"]
    assert first["graph"] == trace.graph.name and first["mode"] == comp["mode"]
    assert first["nodes"] == comp["nodes"] and first["order"] == comp["order"]
    assert first["node_count"] == len(comp["nodes"])


@pytest.mark.parametrize("name", [ONE, TWO, THREE, FOUR])
def test_node_events_match_the_node_records_one_for_one(name):
    trace, events, _ = collect(name)
    names = {"succeeded": "node_completed", "failed": "node_failed",
             "skipped": "node_skipped"}
    done = [e for e in events if e["type"] in names.values()]
    recorded = [r for r in trace.node_runs if r.status in names]
    assert [(e["type"], e["node"], e["attempt"], e["status"], e["source"])
            for e in done] == [(names[r.status], r.node, r.attempt,
                                r.status, r.source) for r in recorded]
    assert [e["duration_ms"] for e in done] == [r.ms for r in recorded]
    # not_reached is derived after the fact, never streamed
    assert not any(r.status == "not_reached" for r in recorded)
    assert all(e["status"] != "not_reached" for e in done)


def test_every_started_node_is_followed_by_its_own_result():
    _, events, _ = collect(TWO)
    open_node = None
    for e in events:
        if e["type"] == "node_started":
            assert open_node is None
            open_node = (e["node"], e["attempt"])
        elif e["type"] in ("node_completed", "node_failed", "node_skipped"):
            if open_node is not None:           # skipped nodes never start
                assert open_node == (e["node"], e["attempt"])
                open_node = None
    assert open_node is None


def test_escalation_and_recomposition_events_match_the_trace():
    trace, events, _ = collect(TWO)
    esc = [e for e in events if e["type"] == "escalation_requested"]
    rec = [e for e in events if e["type"] == "graph_recomposed"]
    assert [(e["n"], e["reason"], e["action"]) for e in esc] == [
        (x["n"], x["reason"], x["action"]) for x in trace.escalations]
    assert [(e["n"], e["trigger"], e["decision"], e["to_graph"])
            for e in rec] == [
        (x["n"], x["trigger"], x["decision"], x["to_graph"])
        for x in trace.totals["recomposition"]]
    # the planner decides before the escalation is logged
    kinds = [e["type"] for e in events]
    assert kinds.index("graph_recomposed") < kinds.index("escalation_requested")
    # the second attempt's nodes come after the escalation
    later = [e for e in events[kinds.index("escalation_requested"):]
             if e["type"].startswith("node_")]
    assert later and all(e["attempt"] == 2 for e in later if "attempt" in e)


def test_the_final_event_matches_the_trace_and_is_the_last_thing_sent():
    trace, events, _ = collect(FOUR)
    end = events[-1]
    assert end["type"] == "execution_terminated"
    assert end["status"] == trace.status == executor.REVIEW
    assert end["final_graph"] == trace.totals["final_graph"]
    assert end["model_calls"] == trace.totals["model_calls"]
    assert end["escalations"] == len(trace.escalations)
    assert end["events_emitted"] == end["seq"] == len(events)
    assert end["events_dropped"] == 0


def test_nothing_is_emitted_after_termination():
    seen = []
    demo(TWO, seen.append)
    count = len(seen)
    time.sleep(0.3)
    assert len(seen) == count and seen[-1]["type"] == "execution_terminated"


def test_a_routing_error_still_ends_with_one_terminal_event(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError(f"boom {CANARY}")

    monkeypatch.setattr(router, "route_with_explanation", broken)
    trace, events, _ = collect(ONE)
    assert [e["type"] for e in events] == ["execution_terminated"]
    assert events[0]["status"] == trace.status == executor.ERROR
    assert CANARY not in json.dumps(events)


# =================================================================
# EventSink alone
# =================================================================
def sink_with(clock=None, observer=None):
    got: list = []
    return executor.EventSink(observer or got.append,
                              clock or time.perf_counter), got


def test_one_monotonic_clock_gives_the_elapsed_time():
    ticks = iter([100.0, 100.5, 101.25, 103.0])
    sink, got = sink_with(clock=lambda: next(ticks))
    sink.emit("node_started", node="a", kind="a", attempt=1)
    sink.emit("node_started", node="b", kind="b", attempt=1)
    sink.emit("execution_terminated", status="X")
    sink.close()
    assert [e["t_ms"] for e in got] == [500.0, 1250.0, 3000.0]
    assert [e["seq"] for e in got] == [1, 2, 3]


def test_nothing_is_accepted_after_the_terminal_event():
    sink, got = sink_with()
    sink.emit("execution_terminated", status="X")
    sink.emit("node_started", node="late", kind="late", attempt=1)
    sink.close()
    assert [e["type"] for e in got] == ["execution_terminated"]


def test_a_full_queue_drops_and_counts_but_never_blocks(monkeypatch):
    monkeypatch.setattr(config, "OBSERVER_QUEUE_MAX", 2)
    monkeypatch.setattr(config, "OBSERVER_FLUSH_SECONDS", 0.2)
    release = threading.Event()
    sink, got = sink_with(observer=lambda e: (release.wait(30), got.append(e)))
    began = time.perf_counter()
    for i in range(50):
        sink.emit("node_started", node=str(i), kind="x", attempt=1)
    assert time.perf_counter() - began < 1.0          # never waited
    assert sink.dropped >= 40
    sink.emit("execution_terminated", status="X")
    sink.close()
    release.set()


def test_unknown_event_types_and_fields_are_ignored_not_raised():
    sink, got = sink_with()
    sink.emit("not_an_event", node="x")
    sink.emit("node_started", node="a", kind="a", attempt=1,
              question="what is my password", output={"x": 1},
              passage="secret passage", api_key=CANARY)
    sink.close()
    assert len(got) == 1
    assert set(got[0]) == META | {"node", "kind", "attempt"}


def test_values_are_plain_redacted_and_bounded():
    class Thing:
        def __repr__(self):
            return CANARY

    sink, got = sink_with()
    sink.emit("graph_composed", graph=CANARY, mode=Thing(),
              nodes=[{"id": "a", "kind": "k", "needs": ["b"],
                      "obj": Thing()}] * 200, order="x" * 500, node_count=3)
    sink.close()
    event = got[0]
    assert CANARY not in json.dumps(event)
    assert event["mode"] is None
    assert len(event["nodes"]) == 50 and len(event["order"]) == 80


def test_events_never_hold_secrets_or_content_from_the_run():
    hostile = app.Scenario(
        f"What is the capital city of France? key {CANARY}",
        (f"ANSWER: Paris {ANSWER_CANARY}",), "x")
    trace, events, _ = collect(hostile)
    blob = json.dumps(events)
    assert CANARY not in blob and ANSWER_CANARY not in blob
    assert "capital city" not in blob and "Paris" not in blob
    for e in events:
        assert set(e) <= META | set(executor.EVENT_FIELDS[e["type"]])
        assert not {"input", "output", "question", "answer", "passages",
                    "text"} & set(e)


def test_retrieved_passage_text_is_never_in_an_event():
    trace, events, found = collect(THREE)
    assert found                                      # the search ran
    blob = json.dumps(events)
    for passage in found:
        assert len(passage.text) > 40 and passage.text[:40] not in blob
        assert passage.text[-40:] not in blob


# =================================================================
# Nothing else moved
# =================================================================
def test_the_api_contract_and_defaults_are_unchanged():
    import inspect

    assert inspect.signature(executor.run).parameters["observer"].default is None
    # (phase 3 added the stream route; /api/query passing no observer is
    # tested in test_stream_api.py)
    assert config.SIMILARITY_ENABLED is False
    assert app.load_similarity().scorer is None
    assert len(config.RISK_CATEGORIES) == 6


def test_nli_stays_off_without_the_flag():
    import sys
    assert "--nli" not in sys.argv
    assert collect(THREE)[0].totals["verifier_kind"] != "nli"
