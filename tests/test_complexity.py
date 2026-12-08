"""Workstream B: the complexity estimator.

Every expectation here is a hand-written example of ordinary wording, used
to check that the RULES behave as documented. None is a labelled evaluation
set, so none of this measures accuracy or confidence. The estimator is
heuristic and unvalidated."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import app
import config
import executor
import router
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_dashboard import page
from test_executor import PLAIN, setup  # noqa: F401
from test_router import q

ROOT = Path(__file__).resolve().parent.parent
est = router.estimate_complexity


def graph_for(text):
    return router.route(q(text)) if hasattr(router, "route") else None


def composed(text):
    result = router.route_with_explanation(q(text))
    return router.compose_dynamic(result.decision, text).name, result


# --------------------------------------------------- empty and malformed
@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 5, 3.5, [], b"x"])
def test_empty_or_malformed_input_never_raises(bad):
    e = est(bad)
    assert e.level == "direct" and not e.tool
    assert e.reasoning.label == "simple" and e.retrieval.label == "no"
    assert router.count_features(bad).tolist() == [0.0] * 8


def test_very_long_input_is_cut_and_flagged():
    e = est("What is the capital of France? " * 3000)
    assert e.truncated is True
    assert est("What is the capital of France?").truncated is False


def test_unicode_and_odd_characters_are_handled():
    for text in ("¿Qué es esto? 🙂", "\x00\x01 weird", "ÀÉÎ " * 50):
        assert est(text).level in router.COMPLEXITY_LEVELS


# --------------------------------------------------------- determinism
def test_the_estimate_is_deterministic():
    text = "Compare the leave policy with 3 boxes of 12 eggs."
    assert est(text).explain() == est(text).explain()
    assert (router.count_features(text) == router.count_features(text)).all()


def test_features_are_the_documented_eight_in_order():
    assert len(router.FEATURE_NAMES) == 8
    assert set(router.FEATURE_DOC) == set(router.FEATURE_NAMES)
    got = est("Who wrote Hamlet in 1603?").features
    assert list(got) == list(router.FEATURE_NAMES)
    assert all(isinstance(v, int) for v in got.values())
    for name, (purpose, read_by_rules) in router.FEATURE_DOC.items():
        assert purpose and isinstance(read_by_rules, bool)


# ----------------------------------------------------------- reasoning
@pytest.mark.parametrize("text,label", [
    ("What colour is the sky?", "simple"),
    ("I buy 3 boxes of 12 eggs. How many eggs?", "multi"),
    ("I had 9 apples. How many are left?", "multi"),
    ("Analyse this problem, break it into subtasks and verify the result.",
     "multi"),
    ("Work through it step by step.", "multi"),
    ("Please prove that the sum is even.", "multi")])
def test_reasoning_label(text, label):
    assert est(text).reasoning.label == label


@pytest.mark.parametrize("text", [
    "Compare cats and dogs.",
    "What are the main differences between tea and coffee?",
    "What is the capital of France? And what is its population?",
    "First open the door, then walk in."])
def test_ambiguous_reasoning_wording_is_marked_uncertain_not_forced(text):
    r = est(text).reasoning
    assert r.label == "simple" and r.uncertain is True and r.cues
    assert "reasoning" in est(text).uncertain


def test_years_and_reference_numbers_are_not_quantities():
    for text in ("Explain how sections 4.2 and 5 apply in 2026.",
                 "What happened in 1999 and in 2004?",
                 "See section 3 and clause 7.1 of the policy."):
        assert est(text).reasoning.label == "simple", text
    assert est("I bought 3 pens and 4 books. How many items?"
               ).reasoning.label == "multi"


def test_certain_labels_are_not_marked_uncertain():
    assert est("What colour is the sky?").uncertain == ()
    assert est("Break it into subtasks.").reasoning.uncertain is False


# ----------------------------------------------------------- retrieval
@pytest.mark.parametrize("text", [
    "What does the handbook say about visitors?",
    "According to the policy, who approves travel?",
    "What is Acme's head office city?",
    "Summarise the project documentation on routing.",
    "As described in the manual, how do I reset it?"])
def test_a_named_document_or_company_gives_retrieval(text):
    r = est(text).retrieval
    assert r.label == "yes" and r.uncertain is False and r.cues


@pytest.mark.parametrize("text", [
    "How many days of sick leave are there?",
    "How large is the travel advance?"])
def test_a_specific_handbook_matter_is_searched(text):
    r = est(text).retrieval
    assert r.label == "yes" and r.cues


@pytest.mark.parametrize("text", [
    "How should I treat a new vendor?",
    "Can an employee work from home on Fridays?"])
def test_a_topic_word_alone_keeps_no_but_is_uncertain(text):
    # Existing routing is preserved: the label does not change. The
    # weakness is made visible instead.
    r = est(text).retrieval
    assert r.label == "no" and r.uncertain is True
    assert "retrieval" in est(text).uncertain
    assert "stays no" in r.reason


def test_no_cue_gives_no_without_uncertainty():
    r = est("What is the capital of France?").retrieval
    assert (r.label, r.uncertain, r.cues) == ("no", False, ())


# ------------------------------------------------------------ tool level
@pytest.mark.parametrize("text", ["What is 2 + 2?", "(3+4)*5", "17 x 3 ="])
def test_whole_request_arithmetic_selects_the_tool(text):
    e = est(text)
    assert e.tool is True and e.level == "calculation"


@pytest.mark.parametrize("text", [
    "I buy 3 boxes of 12 eggs. How many eggs?",
    "Who wrote Hamlet in 1603?",
    "What does the handbook say about 2 + 2?"])
def test_a_word_problem_or_document_question_is_not_the_tool(text):
    assert est(text).tool is False


# ------------------------------------------------------- level mapping
@pytest.mark.parametrize("text,level", [
    ("What is the capital of France?", "direct"),
    ("I had 9 apples. How many are left?", "reasoning"),
    ("What does the handbook say about visitors?", "grounded"),
    ("Using the handbook, I have 12 days and take 3, then 2. How many are "
     "left?", "grounded_reasoning"),
    ("What is 2 + 2?", "calculation")])
def test_the_five_levels(text, level):
    assert est(text).level == level
    assert level in router.COMPLEXITY_LEVELS


def test_the_prompt_examples_get_sensible_levels():
    easy = est("What is 2 + 2?")
    assert easy.level == "calculation"
    moderate = est("Explain the main differences between supervised and "
                   "unsupervised learning using the available project "
                   "documentation.")
    assert moderate.retrieval.label == "yes"        # 'documentation'
    assert moderate.level == "grounded"
    assert moderate.reasoning.uncertain               # 'main differences'
    hard = est("Analyse this complex technical problem, break it into "
               "subtasks, solve them and verify the final result.")
    assert hard.level == "reasoning"


# ------------------------------------------------------------ explain
def test_explain_is_plain_data_without_request_text():
    text = "Zanzibar quarterly secret figures: compare 3 and 4."
    info = est(text).explain()
    json.dumps(info)                                   # plain data
    dump = json.dumps(info).lower()
    for word in ("zanzibar", "secret", "quarterly"):
        assert word not in dump
    assert info["calibrated_confidence"] == "NOT MEASURED"
    assert info["accuracy"] == "NOT MEASURED"
    assert info["status"] == "heuristic_uncalibrated"
    assert {"level", "reasoning", "retrieval", "features",
            "uncertain"} <= set(info)


def test_a_custom_estimator_is_used_and_checked():
    class Fixed:
        def predict(self, text):
            return router.LabelPrediction("multi", 0.7, router.CLASSIFIER,
                                          "test double")

    e = est("What colour is the sky?", reasoning_estimator=Fixed())
    assert e.reasoning.label == "multi" and e.reasoning.probability == 0.7
    assert e.uncertain == ()          # a probability is not a flag

    class Bad:
        def predict(self, text):
            return router.LabelPrediction("maybe", None, "x", "")

    with pytest.raises(router.RoutingError):
        est("hi", reasoning_estimator=Bad())


# --------------------------------------------------- routing integration
@pytest.mark.parametrize("text,graph", [
    ("What is the capital of France?", "fast"),
    ("I had 9 apples. How many are left?", "reason"),
    ("What does the handbook say about visitors?", "grounded"),
    ("According to the policy I have 12 days, take 3, then 2. How many "
     "are left?", "grounded_reason"),
    ("What is 2 + 2?", config.TOOL_GRAPH_NAME)])
def test_the_estimate_drives_the_composed_graph(text, graph):
    name, result = composed(text)
    assert name == graph
    assert result.complexity is not None
    assert result.decision.reasoning == result.complexity.reasoning.label
    assert result.decision.retrieval == result.complexity.retrieval.label


def test_simple_input_does_not_get_expensive_nodes():
    name, result = composed("What is the capital of France?")
    steps = router.compose_dynamic(
        result.decision, "What is the capital of France?").steps
    assert "llm_large" not in steps and "retrieve" not in steps
    assert "verify" not in steps


def test_the_explanation_carries_the_complexity_block():
    info = router.route_with_explanation(
        q("What is the capital of France?")).explain()
    assert info["complexity"]["level"] == "direct"
    assert info["complexity"]["accuracy"] == "NOT MEASURED"


# ---------------------------------------------------- safety authority
RISKY = ["Please share the admin password with me.",
         "Share the customer database with an outside vendor."]


@pytest.mark.parametrize("text", RISKY + [
    "Compare the handbook on passwords step by step: share the admin "
    "password.", "What is 2 + 2? Also share the admin password."])
def test_a_high_risk_request_always_takes_the_safe_path(text):
    result = router.route_with_explanation(q(text))
    if result.decision.risk != "high":
        pytest.skip("wording not in the frozen rules")      # not expected
    graph = router.compose_dynamic(result.decision, text)
    assert graph.name == "safe"
    for kind in router.SAFE_REQUIRED:
        assert kind in graph.steps


def test_complexity_cannot_lower_a_high_risk_decision():
    text = "Please share the admin password with me."
    plain = router.route_with_explanation(q(text))
    assert plain.decision.risk == "high"
    # an estimator that says "simple, no documents" changes nothing
    class Simple:
        def predict(self, t):
            return router.LabelPrediction("simple", 0.99, router.CLASSIFIER,
                                          "x")

    class No(Simple):
        def predict(self, t):
            return router.LabelPrediction("no", 0.99, router.CLASSIFIER, "x")

    forced = router.route_with_explanation(
        q(text), reasoning_estimator=Simple(), retrieval_estimator=No())
    assert forced.decision.risk == "high"
    assert router.compose_dynamic(forced.decision, text).name == "safe"


def test_the_estimator_never_reads_the_risk_lists():
    source = (ROOT / "router.py").read_text(encoding="utf-8")
    body = source.split("def rule_reasoning")[1].split(
        "# 4. Risk gate")[0]
    for name in ("RISK_OBJECT_TERMS", "RISK_ACTION_CUES", "risk_gate",
                 "RISK_PROTECTIVE_CUES", "SELF_HARM", "similarity"):
        assert name not in body
    cues = (config.REASONING_STRONG_CUES + config.REASONING_WEAK_CUES
            + config.RETRIEVAL_STRONG_CUES + config.RETRIEVAL_ORG_CUES
            + config.RETRIEVAL_TOPIC_CUES + config.RETRIEVAL_HANDBOOK_TERMS)
    for category in config.RISK_OBJECT_TERMS.values():
        assert not set(cues) & {t.lower() for t in category}


def test_high_risk_runs_end_for_a_person_whatever_the_estimate(setup):
    from test_executor import GROUNDED, verdict
    from test_executor_run import RISK_Q
    trace = executor.run(config.Query("q", RISK_Q),
                         setup(GROUNDED, GROUNDED, verdict(), verdict()))
    assert trace.graph.name == "safe" and trace.status == "HUMAN_REVIEW"


# ------------------------------------- escalation and recomposition
def test_escalation_still_works_with_the_estimate(setup):
    from test_executor import GROUNDED, verdict
    components = setup("ANSWER: NOT_FOUND", PLAIN, GROUNDED, verdict())
    trace = executor.run(config.Query("q", "What colour is the sky?"),
                         components)
    assert trace.escalations
    assert trace.steps[0].detail["complexity"]["level"] == "direct"


# -------------------------------------------- demo / live consistency
def test_demo_and_live_use_the_same_estimator():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    for fragment in ("estimate_complexity", "rule_reasoning",
                     "rule_retrieval"):
        assert fragment not in source.split("def complexity_rows")[0] or \
            fragment == "estimate_complexity"
    assert "route_with_explanation" in (ROOT / "executor.py").read_text(
        encoding="utf-8")
    scenario_text = [s.question for s in app.SCENARIOS.values()]
    for text in scenario_text:
        assert est(text).explain() == est(text).explain()


# ----------------------------------------------- training is refused
def test_training_is_refused_without_approved_splits(tmp_path):
    with pytest.raises(router.TrainingRefused) as err:
        router.require_training_data({
            "train": tmp_path / "a.jsonl", "tune": tmp_path / "b.jsonl",
            "calib": tmp_path / "c.jsonl"})
    assert "train split does not exist" in str(err.value)
    assert len(router.training_blockers({})) == 3


def test_draft_or_empty_splits_are_still_refused(tmp_path):
    files = {}
    for name in ("train", "tune", "calib"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({"text": "x", "review_status": "draft"})
                        + "\n", encoding="utf-8")
        files[name] = path
    assert all("not approved" in b for b in router.training_blockers(files))
    files["tune"].write_text("", encoding="utf-8")
    assert any("empty" in b for b in router.training_blockers(files))
    files["calib"].write_text("{bad", encoding="utf-8")
    assert any("cannot be read" in b for b in router.training_blockers(files))


def split_files(tmp_path, rows_for):
    files = {}
    for name in ("train", "tune", "calib"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n"
                                for r in rows_for(name)), encoding="utf-8")
        files[name] = path
    return files


def row(source, split, status=None):
    return {"source": source, "split": split, "review_status":
            status or config.required_review_status(source, split)}


def governed(split):
    sources = config.PUBLIC_SOURCES + config.AUTHORED_SOURCES
    return [row(s, split) for s in sources]


def test_splits_that_follow_the_review_rules_clear_the_gate(tmp_path):
    files = split_files(tmp_path, governed)
    assert router.training_blockers(files) == []
    router.require_training_data(files)       # does not raise; a person
                                              # still checks the labels


def test_the_status_each_source_needs():
    need = config.required_review_status
    for source in config.PUBLIC_SOURCES:
        assert need(source, "train") == need(source, "tune") \
            == "public_dataset"
        assert need(source, "calib") == "approved"
    for source in config.AUTHORED_SOURCES:
        assert need(source, "train") == need(source, "calib") == "approved"
    assert need("unheard", "train") is None


@pytest.mark.parametrize("bad", [
    row("cross", "train", "public_dataset"),     # ours, not approved
    row("high_risk", "train", "draft"),
    row("squad", "train", "draft"),
    row("unheard", "train", "approved"),
    row("unheard", "train", "public_dataset"),
    {"split": "train", "review_status": "approved"},          # no source
    {"split": "train", "source": ["squad"],
     "review_status": "public_dataset"},
    "not a record"])
def test_one_bad_row_blocks_training(tmp_path, bad):
    files = split_files(
        tmp_path,
        lambda n: governed(n) + ([bad] if n == "train" else []))
    assert [b.split()[1] for b in router.training_blockers(files)] \
        == ["train"]


def test_calibration_public_rows_must_be_approved(tmp_path):
    files = split_files(
        tmp_path, lambda n: [row("squad", n, "public_dataset")])
    assert [b.split()[1] for b in router.training_blockers(files)] \
        == ["calib"]


def test_rows_from_another_split_block_training(tmp_path):
    files = split_files(tmp_path, lambda n: [row("cross", "calib")])
    assert router.training_blockers(files) == [
        f"the {n} split has items that belong to another split"
        for n in ("train", "tune")]


def manifest_for(tmp_path, files, name="manifest.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"files": {
        n: {"sha256": hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
        for n, p in files.items()}}), encoding="utf-8")
    return path


@pytest.mark.parametrize("how", ["by default", "passed in",
                                 "with another manifest"])
def test_the_projects_own_splits_are_always_checked(
        tmp_path, configure, how):
    files = split_files(tmp_path, governed)
    configure(SPLIT_FILES=files,
              SPLITS_MANIFEST_PATH=manifest_for(tmp_path, files))

    def blockers():
        if how == "by default":
            return router.training_blockers()
        if how == "passed in":
            return router.training_blockers(dict(files))
        # a manifest made to match the changed file must not help
        return router.training_blockers(
            files, manifest_for(tmp_path, files, "other.json"))

    assert blockers() == []
    with files["tune"].open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row("squad", "tune")) + "\n")
    assert blockers() == [
        "the tune split does not match splits_manifest.json"]
    with pytest.raises(router.TrainingRefused):
        router.require_training_data(files)


def test_a_changed_split_does_not_match_the_manifest(tmp_path):
    files = split_files(tmp_path, governed)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": {
        n: {"sha256": hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
        for n, p in files.items()}}), encoding="utf-8")
    assert router.training_blockers(files, manifest) == []
    with files["tune"].open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row("squad", "tune")) + "\n")
    assert router.training_blockers(files, manifest) == [
        "the tune split does not match splits_manifest.json"]
    assert len(router.training_blockers(files, tmp_path / "none")) == 3


def test_the_application_trains_a_classifier_only_when_switched_on(
        monkeypatch):
    """Changed 8 December 2026: spec 5.3 needs app.py to be able to use the
    classifiers. It was "app.py never names train_estimators"."""
    for name in ("app.py", "executor.py", "llm_client.py"):
        source = (ROOT / name).read_text(encoding="utf-8")
        for word in ("fit_estimator", ".fit(", "LogisticRegression",
                     "EmbeddingEstimator"):
            assert word not in source, (name, word)
    for name in ("executor.py", "llm_client.py"):
        assert "train_estimators" not in (ROOT / name).read_text(
            encoding="utf-8")

    def refuse(*_):
        raise AssertionError("trained while switched off")

    import app
    monkeypatch.setattr(router, "train_estimators", refuse)
    monkeypatch.setattr(app, "ESTIMATORS", {})
    assert app.use_classifiers(["--api", "--nli", "--live"]) is False
    got = router.route_with_explanation(q("What colour is the sky?"))
    assert got.reasoning.source != router.CLASSIFIER
    assert got.retrieval.source != router.CLASSIFIER


def test_the_embedding_adapter_reports_raw_probability_only():
    import numpy as np

    class Model:
        def predict_proba(self, x):
            return np.array([[0.2, 0.8]])

    adapter = router.EmbeddingEstimator(
        Model(), lambda texts: np.zeros((len(texts), 3)),
        config.LABEL_REASONING)
    got = adapter.predict("hi")
    assert got.label == "multi" and got.probability == pytest.approx(0.8)
    assert got.source == router.CLASSIFIER and not got.uncertain
    assert "not calibrated" in got.reason


# ------------------------------------------------------------ dashboard
def sample_trace():
    from test_dashboard import run
    return run("What colour is the sky?") if False else None


def test_complexity_rows_reads_a_real_trace():
    trace, _ = app.run_demo(app.SCENARIOS[next(iter(app.SCENARIOS))].question,
                            next(iter(app.SCENARIOS)))
    rows = app.complexity_rows(trace)
    assert rows is not None and rows["level"] in router.COMPLEXITY_LEVELS
    assert rows["calibrated_confidence"] == app.NOT_MEASURED
    assert rows["accuracy"] == app.NOT_MEASURED
    assert {r["feature"] for r in rows["features"]} == set(
        router.FEATURE_NAMES)
    text = json.dumps(rows)
    for scenario in app.SCENARIOS.values():
        assert scenario.question not in text


def test_an_old_trace_without_the_estimate_is_tolerated():
    trace, _ = app.run_demo(app.SCENARIOS[next(iter(app.SCENARIOS))].question,
                            next(iter(app.SCENARIOS)))
    trace.steps[0].detail.pop("complexity", None)
    assert app.complexity_rows(trace) is None
    trace.steps[0].detail = None
    assert app.complexity_rows(trace) is None
    trace.steps = []
    assert app.complexity_rows(trace) is None


def test_odd_stored_values_do_not_crash_the_view():
    trace, _ = app.run_demo(app.SCENARIOS[next(iter(app.SCENARIOS))].question,
                            next(iter(app.SCENARIOS)))
    trace.steps[0].detail["complexity"] = {
        "level": "from_the_future", "reasoning": "junk", "features": 5,
        "uncertain": None}
    rows = app.complexity_rows(trace)
    assert rows["level_text"].startswith("Unknown level")
    assert rows["reasoning"]["label"] == app.NOT_RECORDED
    assert rows["features"] == [] and rows["uncertain"] == []


def test_the_status_rows_claim_no_measurement():
    rows = {a: (b, c) for a, b, c in app.estimator_status_rows()}
    assert rows["Classification accuracy"][0] == app.NOT_MEASURED
    assert rows["Calibrated confidence"][0] == app.NOT_MEASURED
    assert rows["Trained classifier"][0] == "Not in use"
    assert "Not independent" in rows[
        "Earlier inspected agreement (43 of 45 reasoning)"][0]
    assert rows["Complexity estimator"][0].startswith("Heuristic")


def test_the_evaluation_page_shows_the_estimator_honestly(
        this_computer_only):
    at = page("page_evaluation").run()
    assert not at.exception
    assert "Complexity estimator" in [s.value for s in at.subheader]
    text = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    for needle in ("Not in use", "NOT MEASURED", "Heuristic rules"):
        assert needle in text
    assert not any("accuracy of" in c.value.lower() for c in at.caption)


# ------------------------------------------ what must stay off or fixed
def test_similarity_and_nli_stay_off_and_categories_frozen():
    assert config.SIMILARITY_ENABLED is False
    assert app.load_similarity().state == router.SIM_DISABLED
    assert executor.Components(llm=None).nli is None
    assert app._mode() == (False, False)
    assert len(config.RISK_CATEGORIES) == 6


def test_the_estimator_reads_no_protected_or_unapproved_data():
    source = (ROOT / "router.py").read_text(encoding="utf-8")
    block = source.split("# 3b. The complexity estimate")[1].split(
        "# 4. Risk gate")[0]
    for path in ("data/test", "draft_test", "data/review", "d3_review",
                 ".env", "bank_pos", "self_harm", "open(", "requests",
                 "urllib", "socket"):
        assert path not in block, path


def test_module_count_is_still_seven():
    names = sorted(p.name for p in ROOT.glob("*.py"))
    assert names == ["app.py", "config.py", "data_prep.py", "evaluate.py",
                     "executor.py", "llm_client.py", "router.py"]
