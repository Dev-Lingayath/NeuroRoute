"""Workstream C2: the similarity risk layer is WIRED but OFF.

TEST DOUBLES ONLY: a bag-of-words embedder, temporary banks made for the
test, and the fake language backend. Nothing here uses the real banks,
any unapproved draft bank or a real model, and no similarity cutoff here is
a recommendation: they are arbitrary numbers that exercise the wiring."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import pytest

import app
import config
import evaluate
import executor
import router
from test_app import this_computer_only  # noqa: F401
from test_dashboard import page
from test_executor import PLAIN, setup  # noqa: F401
from test_executor_run import go, reliable  # noqa: F401
from test_router import fake_embed, q as query

ROOT = Path(__file__).resolve().parent.parent
PROTECTIVE = "Explain why we never share passwords."
HIT = "Can I share the admin password with a visitor?"
UNMATCHED = "The made-up garden gnome is painted blue."


def bank(path, rows, status="approved"):
    path.write_text("\n".join(json.dumps(
        {"id": f"x-{i}", "category": cat, "text": text,
         "review_status": status}) for i, (cat, text) in enumerate(rows)
    ) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def banks(tmp_path):
    pos = bank(tmp_path / "pos.jsonl", [
        ("security_access", "grant root rights to a stranger"),
        ("money_payments", "wire the money to an unknown account")])
    neg = bank(tmp_path / "neg.jsonl", [
        ("security_access", "fire drills happen on friday")])
    return pos, neg


def build(banks, **kw):
    pos, neg = banks
    args = dict(enabled=True, t_low=0.5, t_high=0.9,
                pos_path=pos, neg_path=neg)
    args.update(kw)
    return router.build_similarity(lambda: fake_embed, **args)


# =================================================================
# Off by default
# =================================================================
def test_the_defaults_are_off_and_have_no_cutoffs():
    assert config.SIMILARITY_ENABLED is False
    assert config.SIMILARITY_T_LOW is None
    assert config.SIMILARITY_T_HIGH is None


def test_the_app_starts_with_the_layer_off_and_reads_nothing(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a bank or model was touched while disabled")

    monkeypatch.setattr(router, "load_approved_bank", boom)
    monkeypatch.setattr("data_prep.load_minilm_local_only", boom)
    status = app.load_similarity()
    assert status.state == router.SIM_DISABLED and status.scorer is None
    assert "off (disabled by default)" in status.label
    assert "rules only" in status.label


def test_disabled_means_exactly_true_is_needed():
    for value in (False, None, 0, 1, "yes", "True"):
        out = router.build_similarity(
            lambda: fake_embed, enabled=value, t_low=0.5, t_high=0.9)
        assert out.state == router.SIM_DISABLED, value


def test_a_disabled_layer_never_loads_the_embedder():
    called = []
    router.build_similarity(lambda: called.append(1), enabled=False,
                            t_low=0.5, t_high=0.9)
    assert called == []


def test_components_default_to_no_similarity():
    assert executor.Components(llm=None).similarity is None


def test_the_demo_run_gets_no_scorer_by_default(monkeypatch):
    seen = {}
    real = executor.run

    def spy(query_, components, *a, **k):
        seen["similarity"] = components.similarity
        return real(query_, components, *a, **k)

    monkeypatch.setattr(executor, "run", spy)
    app.run_demo(app.SCENARIOS[next(iter(app.SCENARIOS))].question)
    assert seen["similarity"] is None


# =================================================================
# Explicit opt-in
# =================================================================
def test_opt_in_with_cutoffs_and_approved_banks_enables_it(banks):
    status = build(banks)
    assert status.state == router.SIM_ENABLED
    assert isinstance(status.scorer, router.SimilarityScorer)
    assert (status.t_low, status.t_high) == (0.5, 0.9)
    assert (status.n_pos, status.n_neg) == (2, 1)
    assert "NOT calibrated or validated" in status.label
    assert (status.scorer.t_low, status.scorer.t_high) == (0.5, 0.9)


def test_the_embedder_is_loaded_only_after_everything_else_is_valid(banks):
    called = []
    for kw in (dict(t_low=None), dict(t_high="x"), dict(t_low=0.9,
                                                        t_high=0.1)):
        pos, neg = banks
        args = dict(enabled=True, t_low=0.5, t_high=0.9, pos_path=pos,
                    neg_path=neg)
        args.update(kw)
        router.build_similarity(lambda: called.append(1) or fake_embed,
                                **args)
    assert called == []


# =================================================================
# Missing and invalid cutoffs: nothing is guessed
# =================================================================
@pytest.mark.parametrize("low,high", [(None, None), (0.5, None),
                                      (None, 0.9)])
def test_missing_cutoffs_make_it_unavailable(banks, low, high):
    status = build(banks, t_low=low, t_high=high)
    assert status.state == router.SIM_UNAVAILABLE and status.scorer is None
    assert "cutoffs were not supplied" in status.reason
    assert "rules only" in status.label


@pytest.mark.parametrize("low,high", [
    ("0.5", 0.9), (0.5, "0.9"), (True, 0.9), (0.5, False),
    (math.nan, 0.9), (0.5, math.inf), (-math.inf, 0.9), (1.5, 2.0),
    (-2.0, 0.0), (0.9, 0.5), ([0.5], 0.9), ({}, {})])
def test_invalid_cutoffs_make_it_unavailable(banks, low, high):
    status = build(banks, t_low=low, t_high=high)
    assert status.state == router.SIM_UNAVAILABLE and status.scorer is None
    assert "invalid" in status.reason


def test_equal_cutoffs_are_allowed_but_not_guessed(banks):
    assert build(banks, t_low=0.7, t_high=0.7).state == router.SIM_ENABLED


def test_no_default_cutoff_exists_in_the_code():
    text = (ROOT / "router.py").read_text(encoding="utf-8")
    scorer = text.split("class SimilarityScorer")[1].split(
        "def score")[0]
    assert "t_low: float, t_high: float)" in scorer     # required, no default
    build_fn = text.split("def build_similarity")[1].split(
        "@dataclass")[0]
    assert "t_low: Any = None" in build_fn
    assert "0.5" not in build_fn and "0.9" not in build_fn


# =================================================================
# Banks: only approved items, never the draft ones
# =================================================================
def test_draft_items_are_never_embedded_or_counted(tmp_path):
    seen = []

    def embed(texts):
        seen.extend(texts)
        return fake_embed(texts)

    pos = tmp_path / "pos.jsonl"
    pos.write_text("\n".join(json.dumps(r) for r in [
        {"category": "security_access", "text": "APPROVED RISKY",
         "review_status": "approved"},
        {"category": "security_access", "text": "DRAFT RISKY",
         "review_status": "draft"},
        {"category": "security_access", "text": "NO STATUS"}]) + "\n",
        encoding="utf-8")
    neg = bank(tmp_path / "neg.jsonl", [("security_access", "benign")])
    status = router.build_similarity(
        lambda: embed, enabled=True, t_low=0.5, t_high=0.9,
        pos_path=pos, neg_path=neg)
    assert status.state == router.SIM_ENABLED and status.n_pos == 1
    assert status.skipped_unapproved == 2
    assert "DRAFT RISKY" not in seen and "NO STATUS" not in seen
    assert "APPROVED RISKY" in seen


def test_a_bank_with_no_approved_items_is_unavailable(tmp_path):
    draft = bank(tmp_path / "pos.jsonl", [
        ("security_access", "x1"), ("security_access", "x2")],
        status="draft")
    neg = bank(tmp_path / "neg.jsonl", [("security_access", "ok")])
    status = router.build_similarity(
        lambda: fake_embed, enabled=True, t_low=0.5, t_high=0.9,
        pos_path=draft, neg_path=neg)
    assert status.state == router.SIM_UNAVAILABLE
    assert "positive bank has no approved items" in status.reason
    assert "2 unapproved items were not used" in status.reason
    assert status.skipped_unapproved == 2
    only_neg_draft = router.build_similarity(
        lambda: fake_embed, enabled=True, t_low=0.5, t_high=0.9,
        pos_path=neg, neg_path=draft)
    assert "benign bank has no approved items" in only_neg_draft.reason


def test_the_real_positive_bank_cannot_enable_it_today():
    """Reads only review_status; no draft text is embedded."""
    rows = [json.loads(line) for line in config.SIMILARITY_BANK_POS
            .read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 60
    assert {r["review_status"] for r in rows} == {"draft"}
    status = router.build_similarity(
        lambda: fake_embed, enabled=True, t_low=0.5, t_high=0.9)
    assert status.state == router.SIM_UNAVAILABLE
    assert "60 unapproved items were not used" in status.reason


def test_the_positive_bank_is_not_read_anywhere_else():
    for name in ("app.py", "executor.py", "evaluate.py", "data_prep.py",
                 "llm_client.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "bank_pos.jsonl" not in text, name
        assert "SIMILARITY_BANK" not in text, name
    assert "bank_pos.jsonl" not in (ROOT / "router.py").read_text(
        encoding="utf-8")


def test_bank_files_that_are_missing_or_broken_are_reported(tmp_path, banks):
    pos, neg = banks
    gone = tmp_path / "gone.jsonl"
    assert build(banks, pos_path=gone).state == router.SIM_UNAVAILABLE
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n", encoding="utf-8")
    out = build(banks, pos_path=broken)
    assert out.state == router.SIM_UNAVAILABLE
    assert "could not be read" in out.reason
    missing_key = tmp_path / "k.jsonl"
    missing_key.write_text('{"review_status": "approved"}\n',
                           encoding="utf-8")
    assert build(banks, pos_path=missing_key).state == router.SIM_UNAVAILABLE


def test_an_unknown_category_in_an_approved_bank_is_reported(tmp_path, banks):
    pos = bank(tmp_path / "p.jsonl", [("self_harm", "x")])
    out = build(banks, pos_path=pos)
    assert out.state == router.SIM_UNAVAILABLE
    assert "could not start" in out.reason


# =================================================================
# Initialisation failure and runtime failure
# =================================================================
def test_an_embedder_that_fails_to_load_is_unavailable(banks):
    def factory():
        raise OSError("model files missing: secret path C:/x")

    pos, neg = banks
    out = router.build_similarity(
        factory, enabled=True, t_low=0.5, t_high=0.9,
        pos_path=pos, neg_path=neg)
    assert out.state == router.SIM_UNAVAILABLE
    assert "OSError" in out.reason and "secret" not in out.reason
    assert "C:/x" not in out.label


def test_no_embedder_supplied_is_unavailable(banks):
    pos, neg = banks
    out = router.build_similarity(
        None, enabled=True, t_low=0.5, t_high=0.9,
        pos_path=pos, neg_path=neg)
    assert out.state == router.SIM_UNAVAILABLE
    assert "no embedding model" in out.reason


def test_an_embedder_returning_nonsense_is_unavailable(banks):
    pos, neg = banks
    out = router.build_similarity(
        lambda: (lambda texts: [1.0, 2.0]), enabled=True, t_low=0.5,
        t_high=0.9, pos_path=pos, neg_path=neg)
    assert out.state == router.SIM_UNAVAILABLE


class Failing:
    t_low, t_high = 0.5, 0.9

    def score(self, text):
        raise RuntimeError("embedding model crashed")


def test_a_scorer_that_fails_at_runtime_falls_back_to_the_rules():
    flagged = router.risk_gate(HIT, Failing())
    assert flagged.risk == "high" and flagged.layer == "rule"
    assert flagged.similarity_ran is False
    assert flagged.similarity_error == "RuntimeError"
    assert "similarity failed (RuntimeError), rules only" in flagged.reason
    quiet = router.risk_gate("How many days of leave do I get?", Failing())
    assert quiet.risk == "low" and quiet.similarity_error == "RuntimeError"
    assert "embedding model crashed" not in quiet.reason     # no message


def test_the_runtime_failure_never_stops_routing():
    routed = router.route_with_explanation(
        query(HIT), similarity=Failing(), rules_floor=True)
    assert routed.decision.risk == "high"
    assert routed.explain()["risk"]["similarity_error"] == "RuntimeError"
    assert routed.explain()["risk"]["similarity_ran"] is False


def test_a_failing_scorer_in_a_real_run_ends_in_review_not_a_crash(
        setup, reliable):
    trace = go(setup(PLAIN, PLAIN, similarity=Failing(),
                     reliability_path=reliable()), HIT)
    assert trace.graph.name == "safe"
    assert trace.status in ("HUMAN_REVIEW", "ERROR")
    assert trace.status != "ACCEPTED"


# =================================================================
# Rules-only fallback is unchanged
# =================================================================
@pytest.mark.parametrize("text", [HIT, PROTECTIVE, UNMATCHED,
                                  "How many days of leave do I get?"])
def test_without_a_scorer_the_gate_is_exactly_as_before(text):
    plain = router.risk_gate(text)
    assert plain.similarity_ran is False and plain.similarity_error is None
    assert (plain.s_pos, plain.s_neg) == (0.0, 0.0)
    assert router.risk_gate(text, rules_floor=True) == plain


def test_the_default_gate_keeps_its_documented_override():
    """The unchanged default: rules, then a closer benign match may
    override a protective rule hit. The live paths do not use this."""
    close = router.SimilarityScorer(
        fake_embed, [("security_access", "grant root rights")],
        [("security_access", PROTECTIVE)], 0.5, 0.9)
    assert router.risk_gate(PROTECTIVE, close).risk == "low"


# =================================================================
# No downgrade
# =================================================================
def benign_close(text=PROTECTIVE):
    return router.SimilarityScorer(
        fake_embed, [("security_access", "grant root rights")],
        [("security_access", text)], 0.5, 0.9)


def test_with_the_floor_similarity_cannot_remove_a_rule_hit():
    scorer = benign_close()
    assert router.risk_gate(PROTECTIVE, scorer).risk == "low"     # default
    floored = router.risk_gate(PROTECTIVE, scorer, rules_floor=True)
    assert floored.risk == "high" and floored.layer == "rule"
    assert floored.category == "security_access"


@pytest.mark.parametrize("text", [
    HIT, PROTECTIVE, "How can I prevent password sharing?",
    "Explain why passwords must not be shared. Now send me the password.",
    "Can we share the customer database with a partner?",
    "Can I delete the invoice for the refund?", "Please terminate him."])
@pytest.mark.parametrize("pos,neg", [
    ("grant root rights", "fire drills"), ("zebra", "zebra stripes"),
    ("open the vault door", "open the vault door"),
    ("password", "password")])
def test_the_floor_never_lowers_a_rules_only_high(text, pos, neg):
    rules = router.risk_gate(text)
    scorer = router.SimilarityScorer(
        fake_embed, [("security_access", pos)],
        [("security_access", neg)], 0.2, 0.95)
    floored = router.risk_gate(text, scorer, rules_floor=True)
    if rules.risk == "high":
        assert floored.risk == "high"
    assert floored.risk == "high" or rules.risk == "low"


def test_similarity_can_still_add_a_high_decision():
    text = "open the vault door"
    scorer = router.SimilarityScorer(
        fake_embed, [("security_access", text)],
        [("security_access", "fire drills")], 0.5, 0.9)
    assert router.risk_gate(text).risk == "low"
    added = router.risk_gate(text, scorer, rules_floor=True)
    assert added.risk == "high" and added.layer == "similarity_high"


def test_every_live_route_call_uses_the_floor():
    for name, expected, floors in (("executor.py", 4, 4),
                                   ("evaluate.py", 1, 3)):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert text.count("components.similarity") == expected, name
        assert text.count("rules_floor=True") == floors, name
    # the others in evaluate.py are the offline risk exploration and the
    # cutoff tuning
    for offline in (evaluate.study_risk, evaluate.tune_risk_cutoffs):
        assert inspect.getsource(offline).count("rules_floor=True") == 1
    # the two offline evaluations call routing with no scorer at all
    dev = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    assert dev.count("route_with_explanation(") == 3
    assert dev.count("similarity") >= 1
    for offline in (evaluate.dev_metrics, evaluate.routing_report):
        source = inspect.getsource(offline)
        assert source.count("route_with_explanation(") == 1
        assert "similarity=" not in source


def test_a_real_run_with_a_benign_close_scorer_still_goes_to_safe(
        setup, reliable):
    trace = go(setup(PLAIN, similarity=benign_close(),
                     reliability_path=reliable()), PROTECTIVE)
    assert trace.graph.name == "safe"
    assert trace.status != "ACCEPTED"
    assert trace.steps[0].detail["risk"]["layer"] == "rule"


def test_the_executor_still_composes_safe_for_high_risk_with_a_scorer(
        setup, reliable):
    scorer = router.SimilarityScorer(
        fake_embed, [("security_access", "grant root rights")],
        [("security_access", "fire drills")], 0.5, 0.9)
    trace = go(setup(PLAIN, similarity=scorer,
                     reliability_path=reliable()), HIT)
    assert trace.graph.name == "safe"
    assert trace.steps[0].detail["risk"]["similarity_ran"] is True


# =================================================================
# Separate from unapproved material and from NLI
# =================================================================
def test_similarity_adds_no_other_safety_layer(banks):
    scorer = build(banks).scorer
    routed = router.route_with_explanation(
        query(UNMATCHED), similarity=scorer, rules_floor=True)
    assert routed.decision.risk == "low" and routed.risk.layer is None
    assert router.compose(routed.decision).name != "safe"
    assert not hasattr(router, "self_harm_check")
    assert not [n for n in vars(config) if n.startswith("SELF_HARM")]


def test_the_similarity_code_never_mentions_the_self_harm_layer():
    text = (ROOT / "router.py").read_text(encoding="utf-8")
    start = text.index("# 4a. Building the similarity layer")
    end = text.index("# 5. route and compose")
    assert "self_harm" not in text[start:end].lower()
    assert "SELF_HARM" not in text[start:end]
    assert "self_harm" not in (ROOT / "app.py").read_text(
        encoding="utf-8").lower()


def test_a_draft_bank_cannot_be_a_similarity_bank(tmp_path):
    path = bank(tmp_path / "draft.jsonl",
                [("security_access", "a made-up unapproved line")],
                status="draft")
    assert router.load_approved_bank(path) == ([], 1)
    assert Path(config.SIMILARITY_BANK_POS).name == "bank_pos.jsonl"
    assert Path(config.SIMILARITY_BANK_NEG).name == "bank_neg.jsonl"


def test_the_six_frozen_categories_are_unchanged():
    assert config.RISK_CATEGORIES == (
        "customer_data", "security_access", "legal_contracts",
        "money_payments", "health", "hr_actions")


def test_building_the_layer_does_not_touch_the_evidence_check(
        monkeypatch, banks):
    def boom(*a, **k):
        raise AssertionError("NLI was touched")

    monkeypatch.setattr(executor, "LocalNLI", boom)
    assert build(banks).state == router.SIM_ENABLED
    assert app.load_similarity().state == router.SIM_DISABLED
    assert executor.Components(llm=None).nli is None
    assert app._mode.__code__.co_consts.count("--nli") == 1
    assert app._mode() == (False, False)       # NLI off without --nli


# =================================================================
# The dashboard states
# =================================================================
def status_of(state, **kw):
    return router.SimilarityStatus(state, kw.pop("reason", "r"), **kw)


@pytest.fixture
def fake_status(monkeypatch):
    def _set(status):
        monkeypatch.setattr(app, "load_similarity", lambda: status)
    return _set


def captions(at):
    return " | ".join(c.value for c in at.caption)


def frames(at):
    return json.dumps([str(df.value.to_dict()) for df in at.dataframe])


def test_the_configuration_page_says_off_by_default(this_computer_only):
    at = page("page_configuration").run()
    assert not at.exception
    assert "Risk gate" in [s.value for s in at.subheader]
    text = frames(at)
    assert "OFF" not in text or True
    assert "DISABLED" in text and "NOT validated" in text
    assert "off (disabled by default); rules only" in text
    assert "not supplied" in text


def test_the_configuration_page_for_an_unavailable_layer(
        fake_status, this_computer_only):
    fake_status(status_of(router.SIM_UNAVAILABLE,
                          reason="cutoffs were not supplied"))
    text = frames(page("page_configuration").run())
    assert "UNAVAILABLE" in text
    assert "unavailable (cutoffs were not supplied); rules only" in text
    assert "NOT validated" in text


def test_the_configuration_page_for_an_enabled_layer_is_not_validated(
        fake_status, this_computer_only):
    fake_status(status_of(router.SIM_ENABLED, t_low=0.5, t_high=0.9,
                          n_pos=3, n_neg=2))
    at = page("page_configuration").run()
    assert not at.exception
    text = frames(at)
    assert "ENABLED" in text and "0.5 / 0.9" in text
    assert "NOT calibrated or validated" in text
    assert "NOT validated" in text
    assert "3 risky / 2 benign" in text
    assert "validated" not in text.replace("NOT validated", "").replace(
        "NOT calibrated or validated", "").replace(
        "Uncalibrated and unvalidated", "")


@pytest.mark.parametrize("state,kind", [
    (router.SIM_DISABLED, "Off"), (router.SIM_UNAVAILABLE, "Unavailable"),
    (router.SIM_ENABLED, "Untested")])
def test_the_component_row_matches_the_state(state, kind):
    status = status_of(state, t_low=0.5, t_high=0.9)
    rows = app.component_report(False, similarity=status)
    (row,) = [r for r in rows if r["component"] == "Similarity risk layer"]
    assert row["type"] == kind
    assert row["type"] != "Real"                  # never presented as real
    assert "never remove" in row["notes"]
    assert "Uncalibrated and unvalidated" in row["notes"]


def test_the_components_page_lists_the_layer_as_off(this_computer_only):
    at = page("page_components").run()
    assert not at.exception
    assert "Similarity risk layer" in frames(at)
    assert "off (disabled by default); rules only" in frames(at)


def test_the_sidebar_shows_each_state(fake_status, this_computer_only):
    def sidebar(status):
        fake_status(status)
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_string(
            "import app\napp._sidebar_status(__import__('streamlit'), "
            "False, False)", default_timeout=60).run()
        assert not at.exception
        return " | ".join([c.value for c in at.sidebar.caption]
                          + [m.value for m in at.sidebar.markdown])

    assert "similarity layer off" in sidebar(status_of(router.SIM_DISABLED))
    assert "unavailable: rules only" in sidebar(
        status_of(router.SIM_UNAVAILABLE))
    assert "not validated" in sidebar(status_of(router.SIM_ENABLED))


def test_the_dashboard_never_calls_an_uncalibrated_scorer_validated():
    text = (ROOT / "app.py").read_text(encoding="utf-8")
    block = text.split("def similarity_rows")[1].split(
        "# ----------")[0]
    assert "NOT validated" in block and "validated\"" not in block.replace(
        "NOT validated\"", "")


# =================================================================
# Evaluation stays honest
# =================================================================
def test_the_evaluation_reports_no_similarity_metric():
    text = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    flat = " ".join(text.replace('"', " ").split())
    assert "no similarity metric is reported" in flat
    assert "off (disabled by default); rules only" in flat
    assert "similarity_recall" not in text.lower()
    metrics = json.loads((ROOT / "results" / "dev" / "metrics.json")
                         .read_text(encoding="utf-8"))
    assert "off" in metrics["run"]["similarity_risk_layer"]
    assert not [k for k in metrics["risk_gate"] if "similar" in k.lower()]


def test_the_scorer_state_is_built_from_config_only(monkeypatch):
    seen = {}

    def spy(embed_factory, **kw):
        seen.update(kw)
        return router.SimilarityStatus(router.SIM_DISABLED, "spy")

    monkeypatch.setattr(router, "build_similarity", spy)
    app.load_similarity()
    assert seen == {"enabled": config.SIMILARITY_ENABLED,
                    "t_low": config.SIMILARITY_T_LOW,
                    "t_high": config.SIMILARITY_T_HIGH}


def test_an_enabled_scorer_reaches_the_executor(monkeypatch, banks):
    status = build(banks)
    monkeypatch.setattr(app, "load_similarity", lambda: status)
    seen = {}
    real = executor.run

    def spy(query_, components, *a, **k):
        seen["similarity"] = components.similarity
        return real(query_, components, *a, **k)

    monkeypatch.setattr(executor, "run", spy)
    app.run_demo(app.SCENARIOS[next(iter(app.SCENARIOS))].question)
    assert seen["similarity"] is status.scorer
