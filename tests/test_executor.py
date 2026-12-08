"""Tests for the graph executor. Everything is synthetic: the fake LLM
backend from conftest.py, a fake retriever and a fake evidence scorer.
These show the control logic works. They say nothing about accuracy."""
from __future__ import annotations

import json

import pytest

import config
import executor

P1 = executor.Passage("hb-1", "Visitors wear a badge. Staff escort them.",
                      0.9)
PLAIN = "ANSWER: Blue"
GROUNDED = "ANSWER: A badge\nSTATEMENT: Visitors wear a badge."


def verdict(**changes):
    data = {"supported": True,
            "claims": [{"text": "c", "passage_id": "hb-1",
                        "status": "supported"}],
            "prohibited_action": False, "needs_owner": False,
            "issues": []}
    data.update(changes)
    return json.dumps(data)


class Retriever:
    provenance = {"name": "fake-retriever"}

    def __init__(self, score=0.9):
        self.calls = []
        self.passages = [executor.Passage("hb-1", P1.text, score)]

    def __call__(self, text, k):
        self.calls.append((text, k))
        return self.passages


def declared_scorer(function):
    function.provenance = {"name": "fake-nli"}
    return function


def nli(contradiction=0.0, entailment=0.9):
    return declared_scorer(
        lambda premise, claim: (contradiction, entailment))


def nli_sequence(*scores):
    replies = iter(scores)
    return declared_scorer(lambda premise, claim: next(replies))


@pytest.fixture
def setup(make_client, live, configure, fake_backend):
    """A real LLMClient wired to the FAKE backend. Live mode is switched
    on only for the two fake model names, inside this one test."""
    live(APPROVED_LIVE_MODELS=frozenset({"fake-small", "fake-large",
                                         "fake-verifier"}),
         DAILY_CALL_CAP=100)
    # The reviewer is a third model: a model may not review its own answer
    # (tests/test_verification.py covers the shared-model case).
    configure(MODELS={"small": "fake-small", "large": "fake-large",
                      "verifier": "fake-verifier"})
    configure(PRICES={**config.PRICES,
                      "fake-verifier": config.PRICES["fake-large"]})

    def _setup(*script, **components):
        fake_backend.script[:] = list(script)
        components.setdefault("retriever", Retriever())
        components.setdefault("nli", nli())
        return executor.Components(llm=make_client(), **components)

    return _setup


def execution(components, graph_name, text="Do visitors wear badges?"):
    graph = config.Graph(graph_name, list(config.GRAPH_STEPS[graph_name]),
                         3, 2, 5, 20)
    query = config.Query("q1", text)
    trace = config.Trace("req-1", query)
    run = executor.Execution(components, graph, query, trace,
                             executor.AnswerExpectation())
    return run, executor.State.from_graph(graph, text), trace


# ------------------------------------------------------ five graphs
@pytest.mark.parametrize("name,script,models,nodes,nli_status", [
    ("fast", [PLAIN], ["fake-small"], ["llm"], "n/a"),
    ("reason", [PLAIN], ["fake-large"], ["llm"], "n/a"),
    ("grounded", [GROUNDED], ["fake-small"],
     ["retrieve", "llm", "nli"], "pass"),
    ("grounded_reason", [GROUNDED], ["fake-large"],
     ["retrieve", "llm", "nli"], "pass"),
    ("safe", [GROUNDED, verdict()], ["fake-large", "fake-verifier"],
     ["retrieve", "llm", "nli", "verify"], "pass")])
def test_each_graph_runs_its_steps(setup, fake_backend, name, script,
                                   models, nodes, nli_status):
    run, state, trace = execution(setup(*script), name)
    assert state.graph_name == name
    answer, checks = run.attempt(state)
    assert [c["model_id"] for c in fake_backend.calls] == models
    assert [s.node for s in trace.steps] == nodes
    assert checks["format"].status == "pass"
    assert checks["nli"].status == nli_status
    assert checks["verifier"].status == (
        "pass" if name == "safe" else "n/a")


def test_verifier_skipped_when_a_local_check_fails(setup, fake_backend):
    run, state, _ = execution(setup("ANSWER: NOT_FOUND"), "safe")
    _, checks = run.attempt(state)
    assert checks["verifier"].status == "n/a" and fake_backend.count == 1


def test_identical_call_is_not_repeated(setup, fake_backend):
    run, state, _ = execution(setup(PLAIN), "fast")
    assert run.attempt(state) is not None
    assert run.attempt(state) is None
    assert fake_backend.count == 1


def test_question_braces_are_not_expanded(setup, fake_backend):
    run, state, _ = execution(setup(PLAIN), "fast",
                              "What is {passages} {answer}?")
    run.attempt(state)
    assert "What is {passages} {answer}?" in fake_backend.calls[0]["prompt"]


def test_missing_retriever_raises(setup):
    run, state, _ = execution(setup(GROUNDED, retriever=None), "grounded")
    with pytest.raises(executor.ComponentError):
        run.attempt(state)


# ------------------------------------------------------ evidence check
@pytest.mark.parametrize("scorer,statement,code", [
    (None, "A claim.", "unavailable"),
    (nli(0.5, 0.9), "A claim.", "contradiction"),
    (nli(0.1, 0.49), "A claim.", "unsupported"),
    (nli(0.1, float("nan")), "A claim.", "unavailable"),   # invalid output
    (nli(), None, "unsupported"),
    (nli(), "One. Two. Three. Four.", "unsupported")])
def test_nli_failures(monkeypatch, scorer, statement, code):
    monkeypatch.setattr(config, "NLI_RELEVANCE", False)   # score rules only
    result = executor.check_nli(statement, [P1], scorer)
    assert (result.status, result.detail["code"]) == ("fail", code)


# ------------------------------------------------------ JSON, verifier
@pytest.mark.parametrize("text", [
    '{"a": 1}', 'sure!\n```json\n{"a": 1}\n```\nthanks', 'x {"a": 1} {"b": 2}'])
def test_parse_json_accepts(text):
    assert executor.parse_json(text) == {"a": 1}


@pytest.mark.parametrize("text", [
    "", None, "no json", "[1, 2]", "{'a': 1}", '{"a": 1,}', '{"a": NaN}',
    '{"a": Infinity}', '{"a": 1, "a": 2}', '{"a": ', "{" * 5000,
    '{"a": "' + "x" * 30000 + '"}', "__import__('os')"])
def test_parse_json_rejects(text):
    assert executor.parse_json(text) is None


@pytest.mark.parametrize("raw,code", [
    ("not json", "unreadable"),
    (verdict(supported="true"), "unreadable"),
    (verdict(extra=1), "unreadable"),
    ('{"supported": true}', "unreadable"),
    (verdict(claims=["x"]), "unreadable"),
    (verdict(claims=[{"text": "c", "passage_id": "hb-1",
                      "status": "maybe"}]), "unreadable"),
    (verdict(issues=[1]), "unreadable"),
    (verdict(prohibited_action=True), "prohibited_action"),
    (verdict(supported=False), "unsupported"),
    (verdict(claims=[]), "unsupported"),
    (verdict(claims=[{"text": "c", "passage_id": "hb-1",
                      "status": "contradicted"}]), "unsupported"),
    (verdict(claims=[{"text": "c", "passage_id": "hb-9",
                      "status": "supported"}]), "bad_citation")])
def test_verifier_failures(raw, code):
    result = executor.check_verifier(raw, {"hb-1"})
    assert (result.status, result.detail["code"]) == ("fail", code)


@pytest.mark.parametrize("second,status", [(verdict(), "pass"),
                                           ("still bad", "fail")])
def test_unreadable_verifier_is_reasked_once(setup, fake_backend,
                                             second, status):
    run, state, trace = execution(
        setup(GROUNDED, "garbage", second), "safe")
    _, checks = run.attempt(state)
    assert checks["verifier"].status == status
    assert fake_backend.count == 3 and run.verifier_calls == 2


# ------------------------------------------------------ reliability
@pytest.mark.parametrize("k,n,low,high", [
    (27, 30, 0.7438, 0.9654), (0, 10, 0.0, 0.2775),
    (10, 10, 0.7225, 1.0), (5, 10, 0.2366, 0.7634),
    (30, 30, 0.8865, 1.0)])
def test_wilson_known_values(k, n, low, high):
    got = executor.wilson(k, n)
    assert got == pytest.approx((low, high), abs=5e-4)


@pytest.mark.parametrize("k,n", [(0, 0), (-1, 5), (6, 5)])
def test_wilson_rejects_bad_counts(k, n):
    with pytest.raises(ValueError):
        executor.wilson(k, n)


def table(records, tmp_path, content):
    path = tmp_path / "reliability.json"
    if isinstance(content, str):
        path.write_text(content, encoding="utf-8")
        return path
    return records(path, content)


def test_reliability_lookup(records, tmp_path):
    path = table(records, tmp_path, {"fast|all_pass": {"k": 27, "n": 30}})
    r = executor.lookup_reliability(
        "fast", path, components=records.parts())
    assert (r.k, r.n, r.rate, r.sufficient) == (27, 30, 0.9, True)
    text = executor.describe_reliability(r)
    assert "27 of 30" in text and "not this answer" in text


def test_small_group_shows_counts_but_no_rate(records, tmp_path):
    path = table(records, tmp_path, {"fast|all_pass": {"k": 19, "n": 19}})
    r = executor.lookup_reliability(
        "fast", path, components=records.parts())
    assert (r.k, r.n, r.rate, r.sufficient) == (19, 19, None, False)
    assert "Insufficient data" in executor.describe_reliability(r)


@pytest.mark.parametrize("content", [
    {}, "not json", "[]", '{"groups": []}',
    {"fast|all_pass": {"k": 31, "n": 30}},
    {"fast|all_pass": {"k": "27", "n": 30}},
    {"fast|all_pass": {"k": True, "n": 30}}, {"fast|all_pass": {"n": 30}}])
def test_missing_or_malformed_group_is_insufficient(records, tmp_path,
                                                    content):
    r = executor.lookup_reliability(
        "fast", table(records, tmp_path, content), components=records.parts())
    assert (r.n, r.sufficient, r.rate) == (0, False, None)


def test_missing_file_is_insufficient(tmp_path):
    r = executor.lookup_reliability("safe", tmp_path / "none.json")
    assert not r.sufficient and r.group == "safe|all_pass"


# ------------------------------------------------------ decide
def checks(**status):
    return {name: config.CheckResult(name, value)
            for name, value in status.items()}


def rel(k, n):
    return config.Reliability("g", k, n, sufficient=n >= 20)


@pytest.mark.parametrize("high,verifier,r,used,stronger,expected", [
    (False, "n/a", rel(24, 30), 0, True, "ACCEPTED"),
    (False, "n/a", rel(23, 30), 0, True, "ESCALATE_ADD_CHECK"),
    (False, "n/a", rel(23, 30), 2, True, "RETURNED_UNVERIFIED"),
    (False, "n/a", rel(0, 0), 0, True, "ESCALATE_ADD_CHECK"),
    (False, "n/a", rel(19, 19), 0, False, "RETURNED_UNVERIFIED"),
    (True, "pass", rel(27, 30), 0, False, "ACCEPTED"),
    (True, "pass", rel(26, 30), 0, False, "HUMAN_REVIEW"),
    (True, "n/a", rel(30, 30), 0, False, "HUMAN_REVIEW"),
    (True, "pass", rel(19, 19), 0, True, "HUMAN_REVIEW")])
def test_decide(high, verifier, r, used, stronger, expected):
    got = executor.decide(checks(format="pass", verifier=verifier), high,
                          r, used, 2, stronger)
    assert got == expected


def test_decide_never_accepts_a_failed_check():
    got = executor.decide(checks(format="fail", verifier="pass"), True,
                          rel(30, 30), 0, 2, False)
    assert got == "ESCALATE_OR_STOP"
