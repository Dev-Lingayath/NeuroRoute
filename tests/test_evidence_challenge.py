"""Regression tests for the defects the evidence challenge found.

Claims and passages come from data/evidence_challenge/development.jsonl. The
scorer is a stand-in that returns what the real local model was seen to do,
so these test the rules around the model, not the model."""
import json

import pytest

import app
import config
import evaluate
import executor

DEV = {c["id"]: c for c in evaluate.load_challenge(
    config.PROJECT_ROOT / "data" / "evidence_challenge" / "development.jsonl")}

SUPPORTS = (0.0, 0.99, 0.01)
AGAINST = (0.99, 0.0, 0.01)
NEUTRAL = (0.0, 0.0, 1.0)


class Scorer:
    """Scores by (passage sentence, claim). `there` is passage to claim,
    `back` the reverse; anything else is neutral."""

    def __init__(self, claim, scored, close=0.5):
        self.claim, self.scored, self.close = claim, scored, close
        self.seen: list = []

    def __call__(self, premise, claim):
        self.seen.append((premise, claim))
        forward = claim == self.claim
        text = premise if forward else claim
        for part, (there, back) in self.scored.items():
            if part in text:
                return there if forward else back
        return NEUTRAL

    def similarity(self, first, second):
        return self.close


def weigh(claim, passages, scored, strict=False, close=0.5):
    found = [executor.Passage(f"p{n}", t) for n, t in enumerate(passages)]
    return executor.check_nli(claim, found, Scorer(claim, scored, close),
                              strict=strict)


def code(result):
    return "pass" if result.status == "pass" else result.detail["code"]


def case(key):
    return DEV[key]["claim"], DEV[key]["passages"]


# -------------------------------- contradiction in different words
@pytest.mark.parametrize("key", ["D007", "D008", "D011"])
def test_a_reworded_two_way_contradiction_is_no_longer_ignored(key):
    claim, passages = case(key)
    assert not (set(executor._topic_words(claim))
                & set(executor._topic_words(passages[0])))
    scored = {passages[0]: (AGAINST, AGAINST)}
    assert code(weigh(claim, passages, scored)) == "contradiction"


def test_an_unrelated_sentence_cannot_contradict_by_model_score_alone():
    claim, passages = case("D007")
    scored = {passages[0]: (AGAINST, AGAINST)}
    result = weigh(claim, passages, scored,
                   close=config.NLI_RELATED_SIMILARITY - 0.01)
    assert code(result) == "unsupported"
    assert result.detail["claims"][0]["contradiction"] == 0.0


@pytest.mark.parametrize("strict,expected", [(False, "unsupported"),
                                             (True, "contradiction")])
def test_a_one_way_reworded_dispute_is_uncertain_unless_high_risk(strict,
                                                                  expected):
    claim, passages = case("D009")
    scored = {passages[0]: (NEUTRAL, AGAINST)}
    assert code(weigh(claim, passages, scored, strict)) == expected


def test_a_one_way_reworded_dispute_stops_a_supported_claim():
    claim, passages = case("D009")
    own = "Staff may keep their work laptop after they resign."
    scored = {own: (SUPPORTS, SUPPORTS), passages[0]: (NEUTRAL, AGAINST)}
    assert code(weigh(claim, [own, passages[0]], scored)) == "uncertain"


def test_without_a_similarity_model_reworded_text_is_not_weighed():
    claim, passages = case("D007")
    found = [executor.Passage("p", passages[0])]
    result = executor.check_nli(claim, found, lambda p, c: AGAINST)
    assert code(result) == "unsupported"


# ------------------------------------------------- irrelevant passages
def test_expense_timing_does_not_contradict_leave_entitlement():
    claim, passages = case("D013")
    scored = {passages[0]: (NEUTRAL, NEUTRAL)}
    assert code(weigh(claim, passages, scored)) == "unsupported"


# --------------- support never cancels a disagreement it cannot explain
def test_a_one_way_quantifier_contradiction_is_not_set_aside():
    claim, passages = case("D023")      # "no gifts" / "gifts under 500"
    direct = "No employee may accept gifts from suppliers."
    scored = {direct: (SUPPORTS, SUPPORTS), passages[0]: (AGAINST, NEUTRAL)}
    result = weigh(claim, [direct, passages[0]], scored)
    assert code(result) == "uncertain"
    assert result.detail["claims"][0]["unresolved"] == 1


# ------------------------------------------------------------- wording
def test_different_wording_with_equal_meaning_can_support():
    claim, passages = case("D001")
    scored = {passages[0]: (SUPPORTS, NEUTRAL)}
    assert code(weigh(claim, passages, scored)) == "pass"


def test_support_in_entirely_other_words_is_not_claimed():
    """Known limit: it is safer to miss it than to trust a one-way score."""
    claim, passages = case("D022")
    scored = {passages[0]: (SUPPORTS, NEUTRAL)}
    assert code(weigh(claim, passages, scored)) == "unsupported"


def test_negation_is_a_contradiction():
    claim, passages = case("D004")
    scored = {passages[0]: (AGAINST, AGAINST)}
    assert code(weigh(claim, passages, scored)) == "contradiction"


# ------------------------------------------------------------ quantities
@pytest.mark.parametrize("key,restated", [
    ("D003", "6 pm"), ("D026", "2 hours"), ("D028", "two weeks"),
    ("D031", "one year")])
def test_an_equal_quantity_is_restated_in_the_claims_words(key, restated):
    claim, passages = case(key)
    said = executor._restate(passages[0], claim)
    assert restated in said and said != passages[0]


@pytest.mark.parametrize("claim,passage", [
    ("The window is 2 hours.", "The window is 20 hours."),
    ("The window is 2 hours.", "The window is 90 minutes."),
    ("Leave is 21 days.", "Leave is 21 working days."),
    ("The notice is two weeks.", "The notice is 10 days."),
    ("The fee is 5 percent.", "The fee is 5 rupees."),
    ("It closes at 6 pm.", "It closes at 06:00."),
    ("It lasts 1 year.", "It lasts 1.12 months.")])
def test_unequal_quantities_are_left_alone(claim, passage):
    assert executor._restate(passage, claim) == passage


def test_the_scorer_sees_the_restated_passage():
    claim, passages = case("D026")
    scorer = Scorer(claim, {"at most 2 hours": (SUPPORTS, SUPPORTS)})
    result = executor.check_nli(
        claim, [executor.Passage("p", passages[0])], scorer)
    assert code(result) == "pass"
    assert result.detail["windows"][0]["text"] == passages[0]    # as found


# ---------------------------------------------------------- other names
def test_a_rule_about_another_place_neither_supports_nor_contradicts():
    claim, passages = case("D033")      # Pune / Mumbai
    for score in (AGAINST, SUPPORTS):
        result = weigh(claim, passages, {passages[0]: (score, score)})
        assert code(result) == "unsupported"


def test_known_limit_a_different_role_can_still_pass():
    """Team leads are not managers; no rule here knows that."""
    claim, passages = case("D032")
    scored = {passages[0]: (SUPPORTS, SUPPORTS)}
    assert code(weigh(claim, passages, scored)) == "pass"


# ------------------------------------------------------- mixed and risk
def test_support_and_contradiction_together_are_a_conflict():
    claim, passages = case("D036")
    scored = {passages[0]: (SUPPORTS, SUPPORTS),
              passages[1]: (AGAINST, AGAINST)}
    result = weigh(claim, passages, scored)
    assert code(result) == "contradiction"
    assert result.detail["conflicting_evidence"] is True


def test_uncertain_evidence_never_passes():
    claim, passages = case("D037")
    assert code(weigh(claim, passages, {})) == "unsupported"


def test_high_risk_counts_what_low_risk_calls_uncertain():
    claim = "Refunds can be issued by agents."
    direct = "Refunds can be issued by agents."
    other = "Large refunds need a second person."
    scored = {direct: (SUPPORTS, SUPPORTS), other: (AGAINST, NEUTRAL)}
    assert code(weigh(claim, [direct, other], scored)) == "uncertain"
    assert code(weigh(claim, [direct, other], scored, True)) == "contradiction"


def test_an_uncertain_result_spends_no_further_calls():
    check = config.CheckResult("nli", "fail", "r", {"code": "uncertain"})
    assert executor.failure_key({"nli": check}) == "nli_uncertain"
    assert executor.next_escalation(
        "nli_uncertain", None, {"nli": check}, set(), True, 1.0) is None


# --------------------------------------------------------- plumbing
def test_the_local_model_takes_its_similarity_from_the_embedder():
    class Stub:
        class model:
            class config:
                id2label = executor.NLI_LABELS

    nli = executor.LocalNLI(loader=lambda folder: Stub())
    nli._load = lambda: Stub()
    assert nli.similarity("a", "b") is None
    nli = executor.LocalNLI(
        loader=lambda folder: Stub(),
        embedder_loader=lambda: lambda texts: [[1.0, 0.0], [0.6, 0.8]])
    nli._load = lambda: Stub()
    assert nli.similarity("a", "b") == pytest.approx(0.6)


def test_a_missing_embedder_makes_the_evidence_model_unavailable():
    def missing():
        raise RuntimeError("not on this computer")

    nli = executor.LocalNLI(loader=lambda folder: None,
                            embedder_loader=missing)
    nli._load = lambda: object()
    with pytest.raises(executor.NLIUnavailable):
        nli.load()
    assert not nli.loaded


def test_claim_rows_cope_with_no_related_passage():
    claim, passages = case("D007")
    result = weigh(claim, passages, {}, close=0.0)
    trace = type("T", (), {"checks": {"nli": result}})()
    row = app.claim_rows(trace)[0]
    assert row["best passage"] == app.NOT_RECORDED
    assert row["most contradicting passage"] == app.NOT_RECORDED


# ------------------------------------------------------------ the scorer
def test_the_checker_is_never_shown_the_expected_label():
    cases = [DEV["D001"]]
    seen = []

    def scorer(premise, claim):
        seen.append(premise + claim)
        return NEUTRAL

    evaluate.run_challenge(cases, scorer)
    why = cases[0]["expected"]["explanation"]
    assert seen and not any(why in s or "SUPPORT" in s for s in seen)


def test_the_report_counts_and_leaves_undefined_figures_empty():
    rows = [{"id": "x", "category": "A", "risk": "high", "relationship":
             "AMBIGUOUS", "expected": "NOT_ESTABLISHED",
             "predicted": "SUPPORTED", "seconds": 0.1}]
    report = evaluate.challenge_report(rows)
    assert report["wrongly_supported"] == 1
    assert report["high_risk"]["wrongly_supported"] == 1
    assert report["contradiction"]["precision"] is None
    assert report["contradiction"]["recall"] is None


def test_duplicate_ids_and_bad_labels_are_refused(tmp_path):
    line = json.dumps(DEV["D001"])
    for text in (f"{line}\n{line}\n",
                 line.replace('"SUPPORTED"', '"YES"') + "\n"):
        path = tmp_path / "cases.jsonl"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(evaluate.EvaluationError):
            evaluate.load_challenge(path)


def test_there_are_forty_development_cases():
    assert len(DEV) == 40
