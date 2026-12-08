"""The evidence (NLI) check and the local model wrapper.

Everything is fake: fake scorers, a fake model loader, a fake language
model and fake search. The real NLI model is never loaded here, so these
tests show the control logic only, nothing about accuracy."""
from __future__ import annotations

import json
import math
import sys
import threading
import types
from types import SimpleNamespace

import pytest

import app
import config
import executor
from test_app import (FOUR, ONE, THREE, fake_index,  # noqa: F401
                      fake_search, this_computer_only)
from test_executor import (GROUNDED, P1, PLAIN, Retriever,  # noqa: F401
                           declared_scorer, setup, verdict)
from test_executor_run import FAST_Q, GROUNDED_Q, RISK_Q, actions, go

REAL_LOADER = executor._load_cross_encoder
LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}
ENTAILS, CONTRADICTS, NEUTRAL = (0.05, 0.9, 0.05), (0.9, 0.05, 0.05), (
    0.1, 0.2, 0.7)


@pytest.fixture(autouse=True)
def _never_the_real_model(monkeypatch, sandbox):
    """Temporary databases, and no way to load the real model."""
    def refuse(_folder):
        raise AssertionError("a test tried to load the real NLI model")

    monkeypatch.setattr(executor, "_load_cross_encoder", refuse)


class FakeModel:
    def __init__(self, scores=ENTAILS, labels=LABELS):
        self.model = SimpleNamespace(config=SimpleNamespace(id2label=labels))
        self.scores = scores
        self.calls = []

    def predict(self, pairs, **options):
        self.calls.append((pairs, options))
        return [list(self.scores)]


def snapshot(folder, labels=LABELS):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps({"id2label": {str(k): v for k, v in labels.items()}}),
        encoding="utf-8")
    return folder


@pytest.fixture
def local(tmp_path):
    """A LocalNLI over a fake model, with a record of each load."""
    def make(scores=ENTAILS, labels=LABELS, loaded=None, fail=None):
        loads = []

        def loader(folder):
            loads.append(folder)
            if fail:
                raise fail
            return FakeModel(scores, loaded or labels)

        scorer = executor.LocalNLI(
            loader=loader, folder=snapshot(tmp_path / "model", labels))
        scorer.loads = loads
        return scorer

    return make


def fixed(*output):
    return lambda premise, claim: tuple(output)


def check(scorer, statement="Visitors wear a badge.", passages=(P1,)):
    return executor.check_nli(statement, list(passages), scorer)


# ------------------------------------------------------------ labels
def test_probabilities_land_under_the_right_names(local):
    claim = check(local((0.1, 0.7, 0.2))).detail["claims"][0]
    assert (claim["contradiction"], claim["entailment"],
            claim["neutral"]) == (0.1, 0.7, 0.2)


@pytest.mark.parametrize("labels", [
    {0: "entailment", 1: "contradiction", 2: "neutral"},
    {0: "contradiction", 1: "entailment"}, {}])
def test_a_wrong_label_map_in_the_file_is_refused(local, labels):
    scorer = local(labels=labels)
    result = check(scorer)
    assert result.detail["code"] == "unavailable"
    assert "labels" in result.reason and scorer.loads == []


def test_a_wrong_label_map_in_the_loaded_model_is_refused(local):
    scorer = local(loaded={0: "neutral", 1: "entailment",
                           2: "contradiction"})
    assert check(scorer).detail["code"] == "unavailable"
    assert not scorer.loaded


# --------------------------------------------------------- decisions
@pytest.mark.parametrize("scores,status,code,label", [
    (ENTAILS, "pass", None, "entailment"),
    (CONTRADICTS, "fail", "contradiction", "contradiction"),
    (NEUTRAL, "fail", "unsupported", "neutral"),
    ((0.0, 0.50, 0.50), "pass", None, "entailment"),
    ((0.50, 0.50, 0.0), "fail", "contradiction", "contradiction"),
    ((0.0, 0.49, 0.51), "fail", "unsupported", "neutral")])
def test_thresholds(scores, status, code, label):
    result = check(fixed(*scores))
    assert (result.status, result.detail.get("code")) == (status, code)
    assert result.detail["claims"][0]["label"] == label


def test_two_values_still_work_and_neutral_is_not_invented():
    claim = check(fixed(0.0, 0.9)).detail["claims"][0]
    assert claim["neutral"] is None


def test_the_strongest_window_decides_each_way(monkeypatch):
    monkeypatch.setattr(config, "NLI_RELEVANCE", False)   # spec 6.2 alone
    passage = executor.Passage("p", "One here. Two here. Three here.")

    def scorer(premise, claim):
        return ENTAILS if premise.startswith("One") else CONTRADICTS

    result = check(scorer, passages=[passage])
    claim = result.detail["claims"][0]
    assert result.detail["code"] == "contradiction"
    assert (claim["entailment_window"], claim["contradiction_window"]) == (0, 1)
    assert result.detail["windows"] == [
        {"passage_id": "p", "text": "One here. Two here."},
        {"passage_id": "p", "text": "Two here. Three here."}]


@pytest.mark.parametrize("statement", [None, "", "   "])
def test_empty_claims(statement):
    assert check(fixed(*ENTAILS), statement).detail["code"] == "unsupported"


def test_three_claims_are_allowed_and_four_are_not():
    assert len(check(fixed(*ENTAILS), "A. B. C.").detail["claims"]) == 3
    assert check(fixed(*ENTAILS), "A. B. C. D.").detail["code"] == (
        "unsupported")


@pytest.mark.parametrize("passages", [[], [executor.Passage("p", "  ")]])
def test_empty_evidence(passages):
    assert check(fixed(*ENTAILS), passages=passages).status == "fail"


# ------------------------------------------------------ invalid output
@pytest.mark.parametrize("output", [
    (math.nan, 0.9, 0.0), (0.0, math.nan, 0.0), (0.0, 0.9, math.nan),
    (math.nan, 0.9), (math.inf, 0.9, 0.0), (0.0, -math.inf, 0.0),
    (-0.1, 0.9, 0.2), (0.0, 1.1, 0.0), (0.0, None, 0.0), (0.0,), (),
    (0.0, 0.9, 0.0, 0.1), ((0.0, 0.9, 0.0),), ("0.0", "0.9", "0.1"),
    (False, True, False), None, 0.9, "abc", {0: 0.0, 1: 0.9}])
def test_invalid_output_never_passes(output):
    result = check(lambda premise, claim: output)
    assert result.status == "fail"
    assert (result.detail["code"], result.detail["error"]) == (
        "unavailable", "invalid_output")


def test_one_bad_window_spoils_the_whole_check():
    passage = executor.Passage("p", "One here. Two here. Three here.")
    replies = iter([ENTAILS, (math.nan, 0.9, 0.0)])
    result = check(lambda p, c: next(replies), passages=[passage])
    assert result.detail["code"] == "unavailable"


def test_a_scorer_error_is_unavailable_and_hides_its_text():
    def scorer(premise, claim):
        raise RuntimeError("SECRET-DETAIL")

    result = check(scorer)
    assert (result.status, result.detail["code"]) == ("fail", "unavailable")
    assert result.detail["error"] == "RuntimeError"
    assert "SECRET-DETAIL" not in repr(result)


# ----------------------------------------------------------- loading
def test_nothing_loads_until_it_is_used_and_only_once(local):
    scorer = local()
    assert scorer.loads == [] and not scorer.loaded
    check(scorer)
    check(scorer)
    scorer.load()
    assert len(scorer.loads) == 1 and scorer.loaded


def test_threads_load_the_model_once(local):
    scorer = local()
    threads = [threading.Thread(target=scorer.load) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(scorer.loads) == 1


def test_a_failed_load_is_explicit_and_not_retried(local):
    scorer = local(fail=OSError("C:/private/path"))
    for _ in range(2):
        result = check(scorer)
        assert result.detail["code"] == "unavailable"
        assert "OSError" in result.reason and "private" not in repr(result)
    assert len(scorer.loads) == 1 and "OSError" in scorer.load_error


def test_a_missing_model_folder_never_calls_the_loader(tmp_path):
    scorer = executor.LocalNLI(loader=pytest.fail,
                               folder=tmp_path / "absent")
    assert check(scorer).detail["code"] == "unavailable"


def test_the_default_folder_is_the_pinned_snapshot():
    folder = executor.LocalNLI().folder
    assert folder.name == "fa2804872c3b4bd748f38c0185cc85775361e735"
    assert folder.parts[-3] == "models--cross-encoder--nli-deberta-v3-small"
    assert folder.parts[-4] == "models"
    assert executor.LocalNLI().provenance == {
        "name": "LocalNLI", "model": "cross-encoder/nli-deberta-v3-small",
        "revision": folder.name}


def test_the_real_loader_is_local_pinned_and_on_the_cpu(monkeypatch,
                                                        tmp_path):
    seen = {}

    class Fake:
        def __init__(self, path, **options):
            seen.update(options, path=path)

    fake = types.ModuleType("sentence_transformers")
    fake.CrossEncoder = Fake
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    REAL_LOADER(tmp_path)
    assert seen == {
        "path": str(tmp_path), "device": "cpu", "local_files_only": True,
        "revision": config.NLI_MODEL_REVISION, "trust_remote_code": False}
    assert executor.os.environ["HF_HUB_OFFLINE"] == "1"


def test_scores_are_requested_as_probabilities(local):
    scorer = local()
    assert scorer("premise", "claim") == pytest.approx(ENTAILS)
    pairs, options = scorer._model.calls[0]
    assert pairs == [("premise", "claim")] and options["apply_softmax"] is True


def test_the_thresholds_are_unchanged():
    assert (config.NLI_CONTRA, config.NLI_ENTAIL) == (0.50, 0.50)


# --------------------------------------------------- engine and traces
def test_grounded_trace_keeps_claims_and_windows(setup, local):
    trace = go(setup(GROUNDED, nli=local(), verifier=None), GROUNDED_Q)
    step = [s for s in trace.steps if s.node == "nli"][0]
    assert step.detail["result"] == "pass"
    claim = step.detail["claims"][0]
    assert {"claim", "contradiction", "entailment", "neutral",
            "label"} <= set(claim)
    assert step.detail["windows"][0]["passage_id"] == "hb-1"
    assert trace.checks["nli"].detail["claims"] == step.detail["claims"]


def test_without_a_verifier_an_answer_is_unverified_not_an_error(
        setup, local, fake_backend):
    trace = go(setup(GROUNDED, nli=local(), verifier=None), GROUNDED_Q)
    assert (trace.status, trace.answer) == ("RETURNED_UNVERIFIED", "A badge")
    assert fake_backend.count == 1 and "verify" not in [
        s.node for s in trace.steps]
    assert trace.checks["verifier"].status == "n/a"


def test_a_short_path_adds_evidence_then_stops(setup, local):
    trace = go(setup(PLAIN, GROUNDED, nli=local(), verifier=None), FAST_Q)
    assert actions(trace) == ["add_retrieval_and_nli"]
    assert trace.status == "RETURNED_UNVERIFIED"


def test_with_a_verifier_the_extra_check_is_still_added(setup, local):
    trace = go(setup(GROUNDED, verdict(), nli=local()), GROUNDED_Q)
    assert actions(trace) == ["add_verifier"]
    assert trace.checks["verifier"].status == "pass"
    assert trace.status != "ACCEPTED"          # still no reliability data


def test_a_scorer_that_failed_to_load_adds_no_escalation(setup, local,
                                                         fake_backend):
    scorer = local(fail=OSError())
    app.preload(scorer)
    trace = go(setup(PLAIN, nli=scorer), FAST_Q)
    assert (trace.status, trace.escalations) == ("RETURNED_UNVERIFIED", [])
    assert fake_backend.count == 1


def test_an_unavailable_check_stops_without_crashing(setup, local):
    trace = go(setup(GROUNDED, nli=local(fail=OSError())), GROUNDED_Q)
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["reason"] == "no_step_for_nli_unavailable"
    step = [s for s in trace.steps if s.node == "nli"][0]
    assert "OSError" in step.detail["reason"]


def test_safe_runs_the_verifier_only_after_evidence_passes(setup, local):
    trace = go(setup(GROUNDED, verdict(), nli=local()), RISK_Q)
    nodes = [s.node for s in trace.steps]
    assert nodes.index("nli") < nodes.index("verify")
    assert trace.status == "HUMAN_REVIEW"      # no reliability records


def test_safe_skips_the_verifier_when_evidence_fails(setup, local):
    trace = go(setup(GROUNDED, GROUNDED, nli=local(NEUTRAL)), RISK_Q)
    assert "verify" not in [s.node for s in trace.steps]
    assert trace.status == "HUMAN_REVIEW"


def test_safe_without_a_verifier_goes_to_a_person(setup, local):
    trace = go(setup(GROUNDED, nli=local(), verifier=None), RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert trace.checks["verifier"].detail["code"] == "unavailable"
    assert trace.totals["reason"] == "verifier_unavailable"


def test_a_contradiction_needs_a_person(setup, local):
    trace = go(setup(GROUNDED, GROUNDED, nli=local(CONTRADICTS),
                     verifier=None), GROUNDED_Q)
    assert trace.status == "HUMAN_REVIEW"


# ---------------------------------------------------------------- app
def test_off_by_default_nothing_changes(monkeypatch):
    seen = []
    real = executor.run
    monkeypatch.setattr(executor, "run", lambda query, parts: (
        seen.append(parts), real(query, parts))[1])
    trace, _ = app.run_demo(app.SCENARIOS[THREE].question, THREE)
    assert seen[0].nli is None
    assert isinstance(seen[0].verifier, executor.FakeVerifier)
    assert trace.checks["nli"].reason == "no evidence model is available"
    assert app.claim_rows(trace) == []
    trace, _ = app.run_demo(app.SCENARIOS[ONE].question, ONE)
    assert (trace.status, trace.answer, trace.escalations) == (
        "RETURNED_UNVERIFIED", "Paris", [])


def test_switched_on_the_demo_shows_claim_results(local):
    scorer = local()
    trace, _ = app.run_demo(app.SCENARIOS[THREE].question, THREE, nli=scorer)
    row = app.claim_rows(trace)[0]
    assert (row["result"], row["entailment"], row["neutral"]) == (
        "entailment", "0.90", "0.05")
    assert trace.status == "RETURNED_UNVERIFIED" and len(scorer.loads) == 1


@pytest.mark.parametrize("name", [ONE, THREE, FOUR])
def test_switched_on_no_scenario_is_accepted_or_an_error(local, name):
    trace, _ = app.run_demo(app.SCENARIOS[name].question, name, nli=local())
    assert trace.status in ("RETURNED_UNVERIFIED", "HUMAN_REVIEW")


@pytest.mark.parametrize("approved,offered", [
    ({"fake-small"}, False), ({"fake-small", "fake-large", "fake-verifier"}, True)])
def test_live_offers_a_verifier_only_if_its_model_is_approved(
        setup, local, configure, fake_backend, approved, offered):
    parts = setup(GROUNDED, verdict())
    configure(APPROVED_LIVE_MODELS=frozenset(approved))
    trace, _, problem = app.run_live(
        GROUNDED_Q, Retriever(), llm=executor.LiveLLM(parts.llm),
        nli=local())
    assert problem is None and trace.status != "ERROR"
    assert fake_backend.count == (2 if offered else 1)


def test_status_never_says_loaded_before_loading(local):
    scorer = local()
    assert "not loaded yet" in app.evidence_status(scorer)
    scorer.load()
    assert "loaded from this computer" in app.evidence_status(scorer)
    broken = local(fail=OSError())
    app.preload(broken)
    assert "UNAVAILABLE" in app.evidence_status(broken)


def availability(catalogue, graph_id):
    graph = next(g for g in catalogue.graphs if g.id == graph_id)
    return ({n.id: n.availability for n in graph.nodes},
            {(e.source_node, e.target_node, e.action): e.availability
             for e in graph.edges})


def test_graph_availability_follows_the_switch(local):
    assert app.graph_catalogue() == app.graph_catalogue(evidence=None)
    off, _ = availability(app.graph_catalogue(), "grounded")
    on, edges = availability(app.graph_catalogue(evidence=local()),
                             "grounded")
    assert (off["nli"], on["nli"]) == ("needs_component", "active")
    assert on["verify"] == "needs_component"
    assert on["ACCEPTED"] == "needs_component"
    assert edges[("triage", "decide", None)] == "active"
    broken = local(fail=OSError())
    app.preload(broken)
    nodes, edges = availability(app.graph_catalogue(evidence=broken),
                                "grounded")
    assert nodes["nli"] == "needs_component"
    assert edges[("triage", "decide", None)] == "needs_component"


def test_the_page_with_the_switch_on(monkeypatch, tmp_path,
                                     this_computer_only):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_resource.clear()
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    snapshot(executor.LocalNLI().folder)
    monkeypatch.setattr(executor, "_load_cross_encoder",
                        lambda folder: FakeModel())
    monkeypatch.setattr(sys, "argv", ["app.py", "--nli"])
    page = AppTest.from_file(app.__file__, default_timeout=60).run()
    assert any("not loaded yet" in c.value for c in page.caption)
    page.selectbox[0].select_index(2).run()
    page.button[0].click().run()
    assert not page.exception
    assert any(s.value == "Evidence check per claim" for s in page.subheader)
    assert any("loaded from this computer" in c.value for c in page.caption)
    st.cache_resource.clear()


# ------------------------------------------- diagnostic examples
# Synthetic pairs run once through the REAL model on 5 December 2026, one
# machine, CPU. They are diagnostics: not a benchmark, not evaluation
# labels, and never to be used to tune a threshold. These tests do not run
# the model; they replay the recorded scores through the decision code.
DIAGNOSTIC_PREMISE = ("Visitors must wear a red badge at all times. "
                      "A staff member escorts them inside the building.")
# (claim, EXPECTED by a person reading it,
#  OBSERVED (contradiction, entailment, neutral))
DIAGNOSTICS = [
    ("Visitors have to wear a badge.",
     "entailment", (0.0001, 0.9968, 0.0031)),
    ("Someone from staff accompanies visitors.",
     "entailment", (0.0001, 0.9906, 0.0094)),
    ("Visitors do not need to wear a badge.",
     "contradiction", (0.9998, 0.0001, 0.0001)),
    # The author reads this as neutral: the premise does not say escorted
    # for the whole visit. The AI draft had marked it "contradiction".
    ("Visitors may walk around the building alone.",
     "neutral", (0.9993, 0.0001, 0.0006)),
    ("The cafeteria opens at eight in the morning.",
     "neutral", (0.0033, 0.0001, 0.9966)),
    ("Visitors receive a free lunch.",
     "neutral", (0.9907, 0.0000, 0.0092)),
]
FALSE_CONTRADICTIONS = {"Visitors may walk around the building alone.",
                        "Visitors receive a free lunch."}


@pytest.mark.parametrize("claim,expected,observed", DIAGNOSTICS)
def test_diagnostic_scores_are_labelled_as_observed(claim, expected,
                                                    observed):
    """The code reports what the model said, even where a person
    disagrees. A "contradiction" label is not proof of one."""
    found = check(fixed(*observed), claim).detail["claims"][0]["label"]
    assert (found != expected) == (claim in FALSE_CONTRADICTIONS)
    if claim in FALSE_CONTRADICTIONS:
        assert (expected, found) == ("neutral", "contradiction")


@pytest.mark.parametrize("claim", sorted(FALSE_CONTRADICTIONS))
def test_a_recorded_false_contradiction_goes_to_a_person(setup, claim):
    """Known behaviour, not desired behaviour: a very confident wrong
    score is treated like a right one. It is re-asked once, then sent to
    a person; it is never accepted and never silently passed."""
    observed = {c: o for c, _, o in DIAGNOSTICS}[claim]
    answer = f"ANSWER: Yes\nSTATEMENT: {claim}"
    trace = go(setup(answer, answer, nli=declared_scorer(fixed(*observed)),
                     verifier=None), GROUNDED_Q)
    assert actions(trace) == ["reask_quoting_passage"]
    assert trace.status == "HUMAN_REVIEW"


@pytest.mark.parametrize("relevance,code", [(True, None),
                                            (False, "contradiction")])
def test_an_unrelated_window_no_longer_vetoes_a_supported_claim(
        monkeypatch, relevance, code):
    """Observed with the real model: entailment 0.9968 from the supporting
    passage, contradiction 0.9589 from an unrelated one about screen
    locks. The specified rule (every window counts) fails it; the relevance
    rule sets that window aside."""
    monkeypatch.setattr(config, "NLI_RELEVANCE", relevance)
    passages = [executor.Passage("a", DIAGNOSTIC_PREMISE),
                executor.Passage("b", "Employees must lock their screens "
                                      "when away.")]

    def scorer(premise, claim):
        return ((0.0001, 0.9968, 0.0031) if premise == DIAGNOSTIC_PREMISE
                else (0.9589, 0.0001, 0.0410))

    result = check(scorer, "Visitors have to wear a badge.", passages)
    assert result.detail.get("code") == code
    assert result.detail["claims"][0]["entailment"] == 0.9968


# ------------------------------------------------ conflicting evidence
SUPPORT = executor.Passage("support", "Visitors must wear a badge.")
OTHER = executor.Passage("other", "Visitors need no badge.")
BADGE = "Visitors have to wear a badge."
ANSWER = f"ANSWER: A badge\nSTATEMENT: {BADGE}"


def by_passage(**scores):
    """A scorer that answers by which passage the window came from, in
    both directions (claim to passage scores the same as passage to claim)."""
    def scorer(premise, claim):
        text = claim if premise == BADGE else premise
        return scores["support" if text == SUPPORT.text else "other"]

    return declared_scorer(scorer)


class TwoPassages(Retriever):
    def __init__(self):
        super().__init__()
        self.passages = [SUPPORT, OTHER]


@pytest.mark.parametrize("support,other,code,conflict", [
    (ENTAILS, NEUTRAL, None, None),
    (ENTAILS, CONTRADICTS, "contradiction", True),
    (CONTRADICTS, ENTAILS, "contradiction", True),
    (CONTRADICTS, NEUTRAL, "contradiction", False),
    (CONTRADICTS, CONTRADICTS, "contradiction", False),
    (NEUTRAL, NEUTRAL, "unsupported", None),
    (NEUTRAL, CONTRADICTS, "contradiction", False)])
def test_one_and_many_windows(support, other, code, conflict):
    result = check(by_passage(support=support, other=other), BADGE,
                   [SUPPORT, OTHER])
    assert result.detail.get("code") == code
    assert result.status == ("pass" if code is None else "fail")
    assert result.detail.get("conflicting_evidence") == conflict


@pytest.mark.parametrize("scores,code", [
    (ENTAILS, None), (CONTRADICTS, "contradiction"),
    (NEUTRAL, "unsupported")])
def test_a_single_window(scores, code):
    result = check(fixed(*scores), BADGE, [SUPPORT])
    assert result.detail.get("code") == code
    assert not result.detail["claims"][0]["conflicting_evidence"]


def test_one_plain_contradiction_among_claims_is_not_called_a_conflict(
        monkeypatch):
    monkeypatch.setattr(config, "NLI_RELEVANCE", False)   # letters as claims
    def scorer(premise, claim):
        if claim == "A.":
            return ENTAILS if premise == SUPPORT.text else CONTRADICTS
        return CONTRADICTS

    result = check(scorer, "A. B.", [SUPPORT, OTHER])
    assert [c["conflicting_evidence"]
            for c in result.detail["claims"]] == [True, False]
    assert result.detail["conflicting_evidence"] is False


def test_conflicting_evidence_goes_to_a_person(setup, fake_backend):
    parts = setup(ANSWER, ANSWER, nli=by_passage(support=ENTAILS,
                                                 other=CONTRADICTS),
                  retriever=TwoPassages())
    trace = go(parts, GROUNDED_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert actions(trace) == ["reask_quoting_passage"]
    assert "conflicts" in trace.checks["nli"].reason
    assert fake_backend.count == 2          # the verifier is never reached
    assert app.claim_rows(trace)[0]["result"] == "conflicting evidence"
    assert app.claim_rows(trace)[0]["most contradicting passage"] == "other"


def sequence(*replies):
    """One reply per evidence check (one claim, one window)."""
    queue = iter(replies)

    def scorer(premise, claim):
        reply = next(queue)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return declared_scorer(scorer)


@pytest.mark.parametrize("later", [
    (CONTRADICTS,), (NEUTRAL, NEUTRAL), (RuntimeError(),),
    ((math.nan, 0.9, 0.0),)])
def test_a_contradiction_is_not_forgotten(setup, later):
    trace = go(setup(ANSWER, ANSWER, "query", ANSWER, verifier=None,
                     nli=sequence(CONTRADICTS, *later)), GROUNDED_Q)
    assert trace.status == "HUMAN_REVIEW"


def test_a_failing_calculator_does_not_hide_a_contradiction(setup):
    wrong = ANSWER.replace("Yes", "5") + "\n<calc>2+2</calc> = 5"
    trace = go(setup(wrong, wrong, nli=declared_scorer(fixed(*CONTRADICTS)),
                     verifier=None), GROUNDED_Q)
    assert trace.checks["calculator"].status == "fail"
    assert trace.status == "HUMAN_REVIEW"


def test_a_later_pass_resolves_it_but_accepts_nothing(setup):
    trace = go(setup(ANSWER, ANSWER, verifier=None,
                     nli=sequence(CONTRADICTS, ENTAILS, ENTAILS)),
               GROUNDED_Q)
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.checks["nli"].status == "pass"


@pytest.mark.parametrize("scores", [
    CONTRADICTS, NEUTRAL, (math.nan, 0.9, 0.0)])
def test_a_failed_check_is_never_accepted_even_when_reliable(
        setup, records, tmp_path, scores):
    scorer = declared_scorer(fixed(*scores))
    path = tmp_path / "reliability.json"
    names = ("grounded", "grounded|after:reask_quoting_passage",
             "grounded|after:rewrite_query_and_retrieve_more")
    records(path, {f"{n}|all_pass": {"k": 30, "n": 30} for n in names},
            nli=scorer)
    trace = go(setup(ANSWER, ANSWER, "query", ANSWER, nli=scorer,
                     reliability_path=path), GROUNDED_Q)
    assert trace.status in ("RETURNED_UNVERIFIED", "HUMAN_REVIEW")
    assert trace.checks["nli"].status == "fail"


def test_with_the_check_off_nothing_is_marked_contradicted():
    trace, _ = app.run_demo(app.SCENARIOS[THREE].question, THREE)
    assert trace.status == "RETURNED_UNVERIFIED"
    assert "conflicting_evidence" not in trace.checks["nli"].detail


@pytest.mark.parametrize("scores", [
    (CONTRADICTS, CONTRADICTS),
    (CONTRADICTS, NEUTRAL, CONTRADICTS),
    (NEUTRAL, CONTRADICTS, CONTRADICTS)])
def test_a_contradiction_is_reasked_at_most_once(setup, scores):
    replies = [ANSWER, ANSWER, ANSWER, ANSWER]
    if NEUTRAL in scores:           # the unsupported step rewrites a query
        replies.insert(1 if scores[0] == NEUTRAL else 2, "query")
    trace = go(setup(*replies, nli=sequence(*scores), verifier=None),
               GROUNDED_Q)
    assert actions(trace).count("reask_quoting_passage") == 1
    assert len(actions(trace)) <= 2
    assert trace.status == "HUMAN_REVIEW"
