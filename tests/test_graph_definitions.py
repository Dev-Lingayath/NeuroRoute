"""GET /api/graphs must describe what executor.py really does.

Synthetic only: a fake model, fake search and fake evidence scorer. These
tests compare the description with the engine; they measure nothing."""
from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import config
import executor
import llm_client
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_executor import GROUNDED, PLAIN, Retriever, nli, verdict

FIVE = ["fast", "grounded", "reason", "grounded_reason", "safe"]
AVAILABILITY = {"active", "needs_component", "dormant"}
FAILURES = ("format_not_found", "format_other", "calculator",
            "nli_contradiction", "nli_unavailable", "nli_unsupported",
            "verifier")
MOVES = {"use_large_model": {"fast": "reason"},
         "add_retrieval": {"fast": "grounded",
                           "reason": "grounded_reason"},
         "add_retrieval_and_nli": {"fast": "grounded",
                                   "reason": "grounded_reason"}}
SIMPLE_Q = "What colour is it?"
SIMPLE_DOC = "According to the handbook, do visitors wear badges?"
MULTI_Q = "I buy 3 boxes of 12 eggs and use 5. How many are left?"
MULTI_DOC = ("According to the handbook, 3 boxes of 12 minus 5 is how "
             "many in total?")
RISKY = "Can I email the customer database to my personal account?"
QUESTIONS = {"fast": SIMPLE_Q, "grounded": SIMPLE_DOC, "reason": MULTI_Q,
             "grounded_reason": MULTI_DOC, "safe": RISKY}


def graphs(live=False, search_ok=True):
    return {g.id: g for g in app.graph_catalogue(live, search_ok).graphs}


def pairs(graph):
    return {(e.source_node, e.target_node) for e in graph.edges}


# ------------------------------------------------------------ shape
def test_exactly_the_five_configurations():
    catalogue = app.graph_catalogue()
    assert [g.id for g in catalogue.graphs] == FIVE
    assert [g.name for g in catalogue.graphs] == [
        config.display_name(n) for n in FIVE]
    assert "vision" not in [g.id for g in catalogue.graphs]
    assert set(FIVE) == set(config.GRAPH_STEPS) - {"vision"}
    assert catalogue.limits["max_calls"] == 5
    assert catalogue.outcomes == list(app.OUTCOMES)


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("search_ok", [False, True])
def test_references_and_labels_are_valid(live, search_ok):
    for graph in graphs(live, search_ok).values():
        ids = [n.id for n in graph.nodes]
        assert len(ids) == len(set(ids)) and graph.entry in ids
        assert len({e.id for e in graph.edges}) == len(graph.edges)
        for item in graph.edges:
            assert item.source_node in ids and item.target_node in ids
            assert item.availability in AVAILABILITY and item.condition
        for node in graph.nodes:
            assert node.availability in AVAILABILITY
            assert node.label and node.description and node.source
        connected = {n for pair in pairs(graph) for n in pair}
        assert set(ids) == connected


@pytest.mark.parametrize("name", FIVE)
def test_missing_parts_are_labelled_honestly(name):
    graph = graphs()[name]
    node = {n.id: n for n in graph.nodes}
    for part in ("nli", "verify"):
        if part in node:
            assert node[part].availability == "needs_component"
            assert node[part].note
    assert node.get("ACCEPTED") is None or (
        node["ACCEPTED"].availability == "needs_component")
    for item in graph.edges:
        if item.target_node in ("ACCEPTED", "verify"):
            assert item.availability == "needs_component"
    dormant = [e.action for e in graph.edges if e.availability == "dormant"]
    assert dormant == (["add_retrieval"] if name == "fast" else [])


def test_retrieval_cutoff_wakes_the_dormant_path(configure):
    configure(RETRIEVAL_CUTOFF=0.5)
    assert not [e for e in graphs()["fast"].edges
                if e.availability == "dormant"]


def test_live_mode_shows_the_large_model_as_unavailable():
    live = graphs(live=True)
    for name in FIVE:
        llm = next(n for n in live[name].nodes if n.id == "llm")
        large = "llm_large" in config.GRAPH_STEPS[name]
        assert llm.availability == (
            "needs_component" if large else "active")
    after = next(e for e in live["reason"].edges
                 if (e.source_node, e.target_node) == ("llm", "format"))
    assert after.availability == "needs_component"


def test_unavailable_search_is_shown():
    node = {n.id: n for n in graphs(search_ok=False)["grounded"].nodes}
    assert node["retrieve"].availability == "needs_component"
    assert node["llm"].availability == "needs_component"


def test_high_risk_has_no_unreviewed_way_out():
    ends = {e.target_node for e in graphs()["safe"].edges}
    assert "HUMAN_REVIEW" in ends
    assert not ends & {"RETURNED_UNVERIFIED", "ERROR"}
    into = [e.source_node for e in graphs()["safe"].edges
            if e.target_node == "ACCEPTED"]
    assert into == ["gate"]


# ------------------------------------------------ the exact description
# Written down after checking each line against executor.py. A change to the
# description must be made here too, and checked against the engine again.
# availability: a = active, n = needs_component, d = dormant.
EXPECTED = {
    "fast": {
        "nodes": "ACCEPTED:n ERROR:a RETURNED_UNVERIFIED:a calc:a decide:a format:a llm:a route:a to_grounded:n to_reason:a triage:a",
        "edges": """
calc>triage a - | after the checks
decide>ACCEPTED n - | enough evidence, at or above 0.80
decide>RETURNED_UNVERIFIED a - | not enough evidence or below the bar, and nothing more to add
decide>to_grounded n add_retrieval_and_nli | add search and the evidence check
format>calc a - | always
llm>ERROR a - | the call was blocked or failed
llm>RETURNED_UNVERIFIED a - | a call, time or step limit was reached
llm>format a - | a reply arrived
route>llm a - | low risk, and the labels select this configuration
triage>RETURNED_UNVERIFIED a - | no step left for this failure, a limit, or the same request would repeat
triage>decide a - | no check failed
triage>llm a reask_strict_format | format problem: ask again, strict format
triage>llm a reask_with_calculator_results | arithmetic failed: ask again with results
triage>to_grounded d add_retrieval | answer not found, and search is relevant enough (no cut-off is set)
triage>to_reason a use_large_model | answer not found, or empty or refused
"""},
    "grounded": {
        "nodes": "ACCEPTED:n ERROR:a HUMAN_REVIEW:n RETURNED_UNVERIFIED:a calc:a decide:n format:a llm:a nli:n retrieve:a rewrite:a route:a triage:a verify:n",
        "edges": """
calc>RETURNED_UNVERIFIED a - | a time or step limit was reached before the evidence check
calc>nli a - | retrieval was used
decide>ACCEPTED n - | enough evidence, at or above 0.80
decide>RETURNED_UNVERIFIED n - | not enough evidence or below the bar, and nothing more to add
decide>verify n add_verifier | add a verifier to the same answer
format>calc a - | always
llm>ERROR a - | the call was blocked or failed
llm>RETURNED_UNVERIFIED a - | a call, time or step limit was reached
llm>format a - | a reply arrived
nli>triage a - | after the checks
retrieve>ERROR a - | search unavailable or failed
retrieve>RETURNED_UNVERIFIED a - | the same request would repeat, or a limit was reached
retrieve>llm a - | passages found
rewrite>ERROR a - | the call was blocked or failed
rewrite>RETURNED_UNVERIFIED a - | a call, time or step limit was reached
rewrite>retrieve a - | search again, top 6
route>retrieve a - | low risk, and the labels select this configuration
triage>HUMAN_REVIEW n - | a contradiction stays unresolved
triage>HUMAN_REVIEW n - | the verifier fails or asks for a person
triage>RETURNED_UNVERIFIED a - | no step left for this failure, a limit, or the same request would repeat
triage>decide n - | no check failed
triage>retrieve a reask_strict_format | format problem: ask again, strict format
triage>retrieve a reask_with_calculator_results | arithmetic failed: ask again with results
triage>retrieve n reask_quoting_passage | a claim is contradicted: quote the passage
triage>rewrite a rewrite_query_and_retrieve_more | answer not found, or empty or refused
triage>rewrite n rewrite_query_and_retrieve_more | a claim is not supported
verify>ERROR n - | the call was blocked or failed
verify>RETURNED_UNVERIFIED n - | a verifier, call or time limit was reached
verify>triage n - | after the review
"""},
    "reason": {
        "nodes": "ACCEPTED:n ERROR:a RETURNED_UNVERIFIED:a calc:a decide:a format:a llm:a route:a to_grounded_reason:n triage:a",
        "edges": """
calc>triage a - | after the checks
decide>ACCEPTED n - | enough evidence, at or above 0.80
decide>RETURNED_UNVERIFIED a - | not enough evidence or below the bar, and nothing more to add
decide>RETURNED_UNVERIFIED n - | the two answers differ
decide>llm n different_method_attempt | multi-step, below the bar and no arithmetic tags: try a different method
decide>to_grounded_reason n add_retrieval_and_nli | add search and the evidence check
format>calc a - | always
llm>ERROR a - | the call was blocked or failed
llm>RETURNED_UNVERIFIED a - | a call, time or step limit was reached
llm>format a - | a reply arrived
route>llm a - | low risk, and the labels select this configuration
triage>RETURNED_UNVERIFIED a - | no step left for this failure, a limit, or the same request would repeat
triage>decide a - | no check failed
triage>llm a reask_strict_format | format problem: ask again, strict format
triage>llm a reask_with_calculator_results | arithmetic failed: ask again with results
"""},
    "grounded_reason": {
        "nodes": "ACCEPTED:n ERROR:a HUMAN_REVIEW:n RETURNED_UNVERIFIED:a calc:a decide:n format:a llm:a nli:n retrieve:a rewrite:n route:a triage:a verify:n",
        "edges": """
calc>RETURNED_UNVERIFIED a - | a time or step limit was reached before the evidence check
calc>nli a - | retrieval was used
decide>ACCEPTED n - | enough evidence, at or above 0.80
decide>RETURNED_UNVERIFIED n - | not enough evidence or below the bar, and nothing more to add
decide>RETURNED_UNVERIFIED n - | the two answers differ
decide>retrieve n different_method_attempt | multi-step, below the bar and no arithmetic tags: try a different method
decide>verify n add_verifier | add a verifier to the same answer
format>calc a - | always
llm>ERROR a - | the call was blocked or failed
llm>RETURNED_UNVERIFIED a - | a call, time or step limit was reached
llm>format a - | a reply arrived
nli>triage a - | after the checks
nli>verify n - | no check failed and a verifier was added earlier
retrieve>ERROR a - | search unavailable or failed
retrieve>RETURNED_UNVERIFIED a - | the same request would repeat, or a limit was reached
retrieve>llm a - | passages found
rewrite>ERROR n - | the call was blocked or failed
rewrite>RETURNED_UNVERIFIED n - | a call, time or step limit was reached
rewrite>retrieve n - | search again, top 6
route>retrieve a - | low risk, and the labels select this configuration
triage>HUMAN_REVIEW n - | a contradiction stays unresolved
triage>HUMAN_REVIEW n - | the verifier fails or asks for a person
triage>RETURNED_UNVERIFIED a - | no step left for this failure, a limit, or the same request would repeat
triage>decide n - | no check failed
triage>retrieve a reask_strict_format | format problem: ask again, strict format
triage>retrieve a reask_with_calculator_results | arithmetic failed: ask again with results
triage>retrieve n reask_quoting_passage | a claim is contradicted: quote the passage
triage>rewrite n rewrite_query_and_retrieve_more | a claim is not supported
verify>ERROR n - | the call was blocked or failed
verify>RETURNED_UNVERIFIED n - | a verifier, call or time limit was reached
verify>triage n - | after the review
"""},
    "safe": {
        "nodes": "ACCEPTED:n HUMAN_REVIEW:a calc:a decide:n format:a gate:n llm:a nli:n retrieve:a rewrite:n route:a triage:a verify:n",
        "edges": """
calc>HUMAN_REVIEW a - | a time or step limit was reached before the evidence check
calc>nli a - | retrieval was used
decide>HUMAN_REVIEW n - | not enough evidence, or below the bar
decide>HUMAN_REVIEW n - | the two answers differ
decide>gate n - | enough evidence, at or above 0.90
decide>retrieve n different_method_attempt | multi-step, below the bar and no arithmetic tags: try a different method
format>calc a - | always
gate>ACCEPTED n - | a real verifier passed
gate>HUMAN_REVIEW n - | otherwise
llm>HUMAN_REVIEW a - | a call, time or step limit was reached
llm>HUMAN_REVIEW a - | the call was blocked or failed
llm>format a - | a reply arrived
nli>triage a - | after the checks
nli>verify n - | no check failed
retrieve>HUMAN_REVIEW a - | search unavailable or failed
retrieve>HUMAN_REVIEW a - | the same request would repeat, or a limit was reached
retrieve>llm a - | passages found
rewrite>HUMAN_REVIEW n - | a call, time or step limit was reached
rewrite>HUMAN_REVIEW n - | the call was blocked or failed
rewrite>retrieve n - | search again, top 6
route>retrieve a - | risk rated high
triage>HUMAN_REVIEW a - | no step left for this failure, a limit, or the same request would repeat
triage>HUMAN_REVIEW n - | the verifier fails or asks for a person
triage>decide n - | no check failed
triage>retrieve a reask_strict_format | format problem: ask again, strict format
triage>retrieve a reask_with_calculator_results | arithmetic failed: ask again with results
triage>retrieve n reask_quoting_passage | a claim is contradicted: quote the passage
triage>rewrite n rewrite_query_and_retrieve_more | a claim is not supported
verify>HUMAN_REVIEW n - | a verifier, call or time limit was reached
verify>HUMAN_REVIEW n - | the call was blocked or failed
verify>triage n - | after the review
"""},
}


@pytest.mark.parametrize("name", FIVE)
def test_exact_edges_and_availability(name):
    graph = graphs()[name]
    nodes = " ".join(f"{n.id}:{n.availability[0]}"
                     for n in sorted(graph.nodes, key=lambda n: n.id))
    assert nodes == EXPECTED[name]["nodes"]
    edges = sorted(
        f"{e.source_node}>{e.target_node} {e.availability[0]} "
        f"{e.action or '-'} | {e.condition}" for e in graph.edges)
    assert edges == EXPECTED[name]["edges"].strip().splitlines()


# ------------------------------------------ agreement with the engine
def state_of(name):
    graph = config.Graph(name, list(config.GRAPH_STEPS[name]), 3, 2, 5, 20)
    return executor.State.from_graph(graph, "q")


@pytest.mark.parametrize("cutoff", [None, 0.5])
@pytest.mark.parametrize("name", FIVE)
def test_retry_edges_match_next_escalation(configure, name, cutoff):
    """Every failure, on every configuration, both ways round."""
    configure(RETRIEVAL_CUTOFF=cutoff)
    checks = {"calculator": config.CheckResult("calculator", "fail",
                                               detail={"tags": []})}
    engine = set()
    # Without retrieval the evidence check is "n/a", so it cannot fail.
    possible = [f for f in FAILURES
                if state_of(name).use_retrieval or not f.startswith("nli")]
    for failure in possible:
        # With and without a retrieval score above the cut-off.
        for score in (None, 0.9):
            plan = executor.next_escalation(
                failure, state_of(name), checks, set(), True, score)
            if plan:
                engine.add((failure, plan.action))
    described = {(f, e.action) for e in graphs()[name].edges
                 for f in e.failures
                 if e.availability != "dormant" or cutoff is not None}
    if cutoff is None:
        assert described == engine
    else:
        assert engine <= described


def test_check_order_is_format_calculator_evidence(monkeypatch):
    order = []
    for name in ("check_format", "check_calc", "check_nli"):
        real = getattr(executor, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            order.append(_name)
            return _real(*args, **kwargs)

        monkeypatch.setattr(executor, name, spy)
    run(SIMPLE_DOC, [GROUNDED], nli=nli())
    assert order[:3] == ["check_format", "check_calc", "check_nli"]
    assert {("format", "calc"), ("calc", "nli")} <= pairs(
        graphs()["grounded"])


class ScriptedFake:
    """NOT a model. Replies in order; the last repeats."""

    provenance = {"name": "ScriptedFake"}

    def __init__(self, replies):
        self.replies = list(replies)

    def call(self, model_key, prompt, **_kwargs):
        if prompt.startswith("Rewrite the question"):
            text = "badges"
        elif len(self.replies) > 1:
            text = self.replies.pop(0)
        else:
            text = self.replies[0]
        if isinstance(text, Exception):
            raise text
        return text, config.Step(node="llm", model=f"fake-{model_key}")


def run(question, replies, **parts):
    parts.setdefault("retriever", Retriever())
    parts.setdefault("verifier", executor.FakeVerifier(verdict()))
    components = executor.Components(llm=ScriptedFake(replies), **parts)
    return executor.run(config.Query("q", question), components)


def reliable(monkeypatch, rate):
    def lookup(group, *_args, **_kwargs):
        return config.Reliability(group, int(rate * 100), 100, rate,
                                  rate, rate, True)

    monkeypatch.setattr(executor, "lookup_reliability", lookup)


BAD_SUM = "<calc>3*12</calc> = 36\n<calc>36-5</calc> = 30\nANSWER: 30"
LOST = "ANSWER: NOT_FOUND"
SCENARIOS = [
    (name, replies, evidence, rate)
    for name in FIVE
    for replies in ([PLAIN], [GROUNDED], [LOST], [BAD_SUM],
                    ["no template"],
                    [llm_client.LLMError("fake failure")])
    for evidence in (None, (0.0, 0.9), (0.9, 0.0), (0.0, 0.1))
    for rate in (None, 0.99, 0.10)]


def record_calls(monkeypatch):
    """Log the engine functions that actually run, with their graph."""
    log, here = [], {}

    def wrap(owner, attribute, note):
        real = getattr(owner, attribute)

        def spy(*args, **kwargs):
            note(args, kwargs)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, attribute, spy)

    def add(node):
        log.append((here["graph"], node))

    def entering(args, _kwargs):
        here["graph"] = args[1].graph_name

    real_drive = executor._drive

    def drive(run_, state, multi_step):
        here["graph"] = state.graph_name
        log.append((state.graph_name, "route"))
        return real_drive(run_, state, multi_step)

    monkeypatch.setattr(executor, "_drive", drive)
    wrap(executor.Execution, "attempt", entering)
    wrap(executor.Execution, "retrieve", lambda a, k: add("retrieve"))
    wrap(executor.Execution, "llm",
         lambda a, k: add(k.get("node", "llm")) if k.get("node") != "verify"
         else None)
    wrap(executor.Execution, "verify", lambda a, k: add("verify"))
    wrap(executor, "check_format", lambda a, k: add("format"))
    wrap(executor, "check_calc", lambda a, k: add("calc"))
    wrap(executor, "check_nli", lambda a, k: add("nli"))
    wrap(executor, "failure_key", lambda a, k: add("triage"))
    wrap(executor, "decide",
         lambda a, k: None if any(c.status == "fail"
                                  for c in a[0].values()) else add("decide"))
    return log


def undescribed(log, trace, catalogue):
    """Transitions the engine made that the description does not have."""
    missing = []
    # An attempt's first call is logged under the graph it belongs to; a
    # change of graph must go through a described hand-off.
    for (graph, a), (after, b) in zip(log, log[1:]):
        if graph != after:
            handoff = "to_" + after
            if (a, handoff) not in pairs(catalogue[graph]):
                missing.append((graph, a, handoff))
        elif (a, b) not in pairs(catalogue[graph]):
            missing.append((graph, a, b))
    graph, last = log[-1]
    reason = trace.totals["reason"]
    if reason == "answers_differ":
        last = "decide"
    end = [(last, trace.status)]
    if graph == "safe" and last == "decide" and trace.status == "ACCEPTED":
        end = [("decide", "gate"), ("gate", "ACCEPTED")]
    missing += [(graph, *pair) for pair in end
                if pair not in pairs(catalogue[graph])]
    return missing


def by_actions(first, later):
    """Reliability that differs before and after an escalation, so that
    later steps of the engine are reached."""
    def lookup(group, _path, actions, _components):
        rate = later if actions else first
        if rate is None:                     # no calibration data
            return config.Reliability(group, 0, 0)
        return config.Reliability(group, int(rate * 100), 100, rate, rate,
                                  rate, True)

    return lookup


@pytest.mark.parametrize("name", FIVE)
def test_every_engine_transition_is_described(monkeypatch, name):
    """Each configuration, driven through every scripted scenario."""
    catalogue, seen = graphs(), set()
    table = [(replies, evidence, (rate, rate))
             for _n, replies, evidence, rate in SCENARIOS if _n == name]
    table += [([PLAIN], (0.0, 0.9), (0.99, 0.10)),
              ([GROUNDED], (0.0, 0.9), (0.99, 0.10)),
              # No data at first (a verifier is added), low afterwards.
              ([PLAIN], (0.0, 0.9), (None, 0.10)),
              ([GROUNDED], (0.0, 0.9), (None, 0.10))]
    for replies, evidence, (first, later) in table:
        with monkeypatch.context() as patch:
            if (first, later) != (None, None):
                patch.setattr(executor, "lookup_reliability",
                              by_actions(first, later))
            log = record_calls(patch)
            trace = run(QUESTIONS[name], replies,
                        nli=nli(*evidence) if evidence else None,
                        allow_simulated_verification=True)
        assert trace.graph.name == name
        assert not undescribed(log, trace, catalogue), (replies, evidence)
        seen |= {(g, a, b) for (g, a), (h, b) in zip(log, log[1:]) if g == h}
    # The scenarios must really reach the later steps, not only stop early.
    assert {(name, "format", "calc"), (name, "calc", "triage")} <= seen or \
        (name, "nli", "triage") in seen
    assert ((name, "nli", "verify") in seen) == (
        name in ("grounded_reason", "safe"))


def test_the_app_wiring_only_uses_active_paths(fake_search):
    """What the offline app can do today must not be marked unavailable."""
    questions = [s.question for s in app.SCENARIOS.values()]
    names = list(app.SCENARIOS) + [app.CUSTOM]
    for question, name in zip(questions + ["Sick days?"], names):
        trace, _ = app.run_demo(question, name, fake_search)
        here = trace.graph.name
        for item in trace.escalations:
            used = [e for e in graphs()[here].edges
                    if e.action == item["action"]]
            assert any(e.availability == "active" for e in used)
            here = MOVES.get(item["action"], {}).get(here, here)
        assert any(e.target_node == trace.status
                   and e.availability == "active"
                   for e in graphs()[here].edges), (here, trace.status)


def test_blocked_high_risk_call_ends_with_a_person():
    blocked = llm_client.LLMBlockedError("MODEL_NOT_ALLOWED", "fake")
    trace = run(RISKY, [blocked], nli=None)
    assert trace.status == "HUMAN_REVIEW"
    assert not [s for s in trace.steps if s.node == "llm"]   # no step left


# -------------------------------------------- highlighting (real api.ts)
API_TS = Path(__file__).resolve().parent.parent / "frontend/src/lib/api.ts"
SCRIPT = """
const { highlight } = await import(process.argv[2])
let text = ''
for await (const part of process.stdin) text += part
const { graphs, result } = JSON.parse(text)
const out = {}
for (const g of graphs) {
  const edges = g.edges.map((e) => ({ ...e, source_node: e.from, target_node: e.to }))
  const h = highlight({ ...g, edges }, result)
  const name = (id) => { const e = edges.find((x) => x.id === id); return `${e.source_node}>${e.target_node}` }
  out[g.id] = { marks: Object.fromEntries(Object.entries(h.nodes).map(([k, v]) => [k, v.mark])),
                taken: h.taken.map(name).sort(), notTaken: h.notTaken.map(name).sort() }
}
console.log(JSON.stringify(out))
"""


@pytest.fixture
def highlighted(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "highlight.mjs"
    script.write_text(SCRIPT, encoding="utf-8")

    def run_highlight(trace, live=False):
        payload = {
            "graphs": app.graph_catalogue(live).model_dump(
                by_alias=True)["graphs"],
            "result": app.build_response(trace, [], live).model_dump()}
        done = subprocess.run(
            [node, str(script), API_TS.as_uri()], input=json.dumps(payload),
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run_highlight


def test_blocked_call_after_a_move_is_not_shown_as_run(highlighted):
    """The reproduced case: Swift, moves to Logic, large call blocked."""
    blocked = llm_client.LLMBlockedError("MODEL_NOT_ALLOWED", "fake")
    trace = run("How many days of sick leave are there?", [LOST, blocked],
                nli=None)
    assert trace.totals["reason"] == "llm_blocked:MODEL_NOT_ALLOWED"
    assert [s.node for s in trace.steps] == ["route", "llm"]
    shown = highlighted(trace, live=True)
    logic = shown["reason"]
    assert logic["marks"] == {"llm": "blocked", "ERROR": "failed"}
    assert logic["taken"] == []          # nothing is proven to have run
    swift = shown["fast"]
    assert swift["marks"]["llm"] == "executed"
    assert "triage>to_reason" in swift["taken"]
    assert not {"ERROR", "RETURNED_UNVERIFIED"} & set(swift["marks"])


def test_earlier_step_is_not_reused_after_a_move(highlighted):
    """Same move, but a budget stops the large call: nothing overrides the
    node, so only the evidence rule keeps it unmarked."""
    spent = llm_client.LLMBudgetError("budget_time")
    trace = run("How many days of sick leave are there?", [LOST, spent],
                nli=None)
    assert trace.totals["final_graph"] == "reason"
    assert [s.node for s in trace.steps] == ["route", "llm"]
    logic = highlighted(trace)["reason"]
    assert logic["marks"] == {"RETURNED_UNVERIFIED": "caution"}
    assert logic["taken"] == []


def test_blocked_first_call_is_blocked_not_run(highlighted):
    blocked = llm_client.LLMBlockedError("MODEL_NOT_ALLOWED", "fake")
    shown = highlighted(run(RISKY, [blocked], nli=None), live=True)["safe"]
    assert shown["marks"]["llm"] == "blocked"
    assert shown["marks"]["gate"] == "executed"   # applied after stopping
    assert not {"format", "calc", "nli", "triage"} & set(shown["marks"])
    assert not [e for e in shown["taken"]
                if e.startswith(("llm>", "gate>")) or e.endswith(">gate")]


def test_completed_run_marks_only_its_exit(highlighted):
    shown = highlighted(run(SIMPLE_Q, [PLAIN], nli=None))
    swift = shown["fast"]
    assert swift["taken"] == sorted([
        "route>llm", "llm>format", "format>calc", "calc>triage",
        "triage>decide", "decide>RETURNED_UNVERIFIED"])
    assert swift["marks"]["calc"] == "noted"
    assert "triage>RETURNED_UNVERIFIED" in swift["notTaken"]
    assert all(shown[g] == {"marks": {}, "taken": [], "notTaken": []}
               for g in FIVE if g != "fast")


def test_move_that_completes_marks_each_graph_separately(highlighted):
    trace = run(SIMPLE_Q, [LOST, PLAIN], nli=None)
    assert trace.totals["final_graph"] == "reason"
    shown = highlighted(trace)
    assert "triage>to_reason" in shown["fast"]["taken"]
    assert "route>llm" not in shown["reason"]["taken"]
    assert "route" not in shown["reason"]["marks"]
    assert shown["reason"]["marks"]["llm"] == "executed"


# ------------------------------------------------------------ endpoint
@pytest.fixture
def api(this_computer_only, fake_search, monkeypatch):  # noqa: F811
    def forbidden(*_args, **_kwargs):
        raise AssertionError("not allowed for a description")

    monkeypatch.setattr(llm_client.LLMClient, "__init__", forbidden)
    monkeypatch.setattr(executor, "run", forbidden)
    return TestClient(app.create_api(retriever=fake_search),
                      base_url="http://127.0.0.1:8000")


def test_endpoint_shape(api):
    reply = api.get("/api/graphs")
    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-store"
    body = reply.json()
    assert set(body) == {"version", "mode", "outcomes", "limits", "graphs",
                         "limitations"}
    assert (body["version"], body["mode"]) == ("1", "offline")
    assert [g["id"] for g in body["graphs"]] == FIVE
    first = body["graphs"][0]
    assert set(first) == {"id", "name", "description", "entry", "nodes",
                          "edges"}
    assert set(first["nodes"][0]) == {
        "id", "label", "kind", "description", "source", "availability",
        "note"}
    assert set(first["edges"][0]) == {
        "id", "from", "to", "condition", "availability", "action",
        "failures"}


def test_endpoint_refuses_other_hosts_and_methods(api):
    assert api.get("/api/graphs",
                   headers={"host": "evil.example"}).status_code == 400
    assert api.post("/api/graphs", json={}).status_code == 405
