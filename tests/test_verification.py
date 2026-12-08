"""The ANSWER itself must be verified, not only its STATEMENT, and a model
may not review its own answer.

Everything is fake: the evidence model, the language model and the search.
These tests show the control logic only, nothing about accuracy."""
from __future__ import annotations

import json

import pytest

import config
import executor
from test_executor import (GROUNDED, Retriever,  # noqa: F401
                           declared_scorer, setup, verdict)
from test_executor_run import FAST_Q, GROUNDED_Q, RISK_Q, go

LEAVE_Q = "According to the handbook, how many days of annual leave?"
TRUE = "Annual leave is 21 days a year."
PASSAGE = executor.Passage("hb-1", TRUE + " Ask your manager first.", 0.9)

ENTAILS, CONTRADICTS, NEUTRAL = (0.05, 0.9, 0.05), (0.9, 0.05, 0.05), (
    0.1, 0.2, 0.7)


def judge(entailed=(TRUE,), contradicted=(), answer_verdict=NEUTRAL):
    """A fake evidence model. Passage claims are judged by the two lists;
    the composed "answer to the question" sentence gets answer_verdict."""
    def score(premise, claim):
        if claim.startswith("The answer to the question"):
            return answer_verdict
        if claim in contradicted:
            return CONTRADICTS
        return ENTAILS if claim in entailed else NEUTRAL

    return declared_scorer(score)


def check(answer, statement=TRUE, scorer=None, passages=(PASSAGE,),
          question=LEAVE_Q):
    return executor.check_nli(statement, list(passages), scorer or judge(),
                              answer, question)


def outcome(result):
    return result.status, result.detail.get("code")


# ------------------------------------------------ the answer itself
@pytest.mark.parametrize("answer", ["21 days", "21", "21 days a year."])
def test_a_correct_answer_with_a_supported_statement_passes(answer):
    assert outcome(check(answer)) == ("pass", None)


@pytest.mark.parametrize("answer", ["30 days", "12", "21 weeks",
                                    "unlimited", "21 days, or 30 if asked"])
def test_a_wrong_answer_with_a_supported_statement_fails(answer):
    """The bug: only the statement used to be checked."""
    assert outcome(check(answer)) == ("fail", "answer_mismatch")


def test_an_answer_the_model_finds_contradicting_its_statement_fails():
    result = check("21 days", scorer=judge(answer_verdict=CONTRADICTS))
    assert outcome(result) == ("fail", "contradiction")
    assert "own statement" in result.reason


@pytest.mark.parametrize("answer", ["Yes", "No", "No, never.", "B"])
def test_a_yes_no_or_unlisted_letter_answer_is_never_confirmed(answer):
    assert outcome(check(answer)) == ("fail", "answer_unverifiable")


def test_an_option_letter_is_checked_as_its_option_text():
    question = "How long is annual leave?\nA. 21 days\nB. 30 days"
    assert outcome(check("A", question=question)) == ("pass", None)
    assert outcome(check("B", question=question)) == (
        "fail", "answer_mismatch")


def test_an_empty_answer_never_passes():
    assert outcome(check("")) == ("fail", "answer_unverifiable")


def test_the_question_is_not_stored_with_the_result():
    result = check("21 days")
    assert LEAVE_Q not in str(result.detail)


# ------------------------------------------------ evidence
def test_an_unsupported_statement_fails_even_if_the_answer_matches_it():
    claim = "Annual leave is 40 days a year."
    assert outcome(check("40 days", claim)) == ("fail", "unsupported")


def test_contradicting_evidence_fails():
    claim = "Annual leave is 30 days a year."
    result = check("30 days", claim,
                   judge(entailed=(), contradicted=(claim,)))
    assert outcome(result) == ("fail", "contradiction")


@pytest.mark.parametrize("statement,passages", [
    (TRUE, ()), (None, (PASSAGE,)), ("", (PASSAGE,))])
def test_missing_evidence_or_statement_is_never_a_pass(statement, passages):
    assert check("21 days", statement, passages=passages).status == "fail"


def test_no_evidence_model_is_never_a_pass():
    result = executor.check_nli(TRUE, [PASSAGE], None, "21 days", LEAVE_Q)
    assert outcome(result) == ("fail", "unavailable")


def test_one_unsupported_claim_among_several_fails_the_check():
    statement = TRUE + " It doubles after one year."
    result = check("21 days", statement)
    assert outcome(result) == ("fail", "unsupported")
    assert [c["label"] for c in result.detail["claims"]] == [
        "entailment", "neutral"]


@pytest.mark.parametrize("bad", [None, (2.0, 0.1), "yes", (0.1,)])
def test_unusable_scores_for_the_answer_fail_closed(bad):
    assert outcome(check("21 days", scorer=judge(answer_verdict=bad))) == (
        "fail", "unavailable")


@pytest.mark.parametrize("reply", [
    "21 days", "ANSWER: 21 days", "ANSWER:\nSTATEMENT: " + TRUE,
    "ANSWER: 21 days\nANSWER: 30 days\nSTATEMENT: " + TRUE])
def test_malformed_model_output_is_never_returned_as_checked(setup, reply):
    retriever = Retriever()
    retriever.passages = [PASSAGE]
    trace = go(setup(*[reply] * 3, retriever=retriever, nli=judge(),
                     verifier=None), LEAVE_Q)
    assert trace.status in ("RETURNED_UNVERIFIED", "HUMAN_REVIEW")
    assert trace.checks["format"].status == "fail"
    assert trace.checks.get("nli") is None or (
        trace.checks["nli"].status != "pass")


def test_a_wrong_answer_is_rejected_by_the_whole_graph(setup):
    wrong = "ANSWER: 30 days\nSTATEMENT: " + TRUE
    retriever = Retriever()
    retriever.passages = [PASSAGE]
    trace = go(setup(wrong, "annual leave", wrong, retriever=retriever,
                     nli=judge(), verifier=None), LEAVE_Q)
    assert trace.status != "ACCEPTED"
    assert trace.checks["nli"].status == "fail"
    assert ("nli", "answer_mismatch") in [
        (f["check"], f["code"]) for f in trace.totals["failures"]]


def test_an_answer_without_search_gets_no_evidence_pass(setup):
    trace = go(setup("ANSWER: Blue", GROUNDED, retriever=None), FAST_Q)
    assert trace.status != "ACCEPTED"
    assert trace.checks.get("nli") is None or (
        trace.checks["nli"].status != "pass")


# ------------------------------------------------ no self-review
@pytest.fixture
def shared_model(configure):
    """The shape of config.py: the verifier is the large model."""
    def apply():
        configure(MODELS={"small": "fake-small", "large": "fake-large",
                          "verifier": "fake-large"})

    return apply


def test_the_large_model_never_reviews_its_own_answer(
        setup, shared_model, fake_backend):
    parts = setup(GROUNDED, verdict())
    shared_model()
    trace = go(parts, RISK_Q)               # high risk: large model, safe
    assert [c["model_id"] for c in fake_backend.calls] == ["fake-large"]
    assert (trace.status, trace.totals["reason"]) == (
        "HUMAN_REVIEW", "verifier_self_review")
    assert trace.checks["verifier"].status == "fail"


def test_a_small_model_answer_may_still_be_reviewed(
        setup, shared_model, fake_backend):
    parts = setup(GROUNDED, verdict())
    shared_model()
    trace = go(parts, GROUNDED_Q)
    assert [c["model_id"] for c in fake_backend.calls] == [
        "fake-small", "fake-large"]
    assert trace.checks["verifier"].status == "pass"


def test_a_verifier_with_no_passages_is_not_called(setup, fake_backend):
    parts = setup(verdict())
    run = executor.Execution(
        parts, config.Graph("safe", [], 3, 2, 5, 20),
        config.Query("q", "x"), config.Trace("r", config.Query("q", "x")),
        executor.AnswerExpectation())
    result = run.verify("ANSWER: 21 days")
    assert outcome(result) == ("fail", "no_evidence")
    assert fake_backend.count == 0


# ------------------------------------------------ people still decide
@pytest.mark.parametrize("reply", [
    GROUNDED, "ANSWER: No\nSTATEMENT: Visitors wear a badge.",
    "ANSWER: something else\nSTATEMENT: Visitors wear a badge."])
def test_high_risk_always_goes_to_a_person_without_calibration(setup, reply):
    trace = go(setup(reply, verdict(), reply, reply, verdict()), RISK_Q)
    assert trace.status == "HUMAN_REVIEW"


# ------------------------------------------------ evidence relevance
LEAVE = "Annual leave is 21 days a year."
OUTRIGHT = "- Annual leave: 21 days a year."
OTHER_LEAVE = "- Casual leave: 6 days a year."
SAME_SUBJECT = "Annual leave is 30 days a year."
UNRELATED = "Passwords must be rotated."


def by_text(scores, default=(0.02, 0.01, 0.97)):
    return lambda premise, claim: scores.get(premise, default)


def evidence(*texts, scores=None, claim=LEAVE, strict=False):
    passages = [executor.Passage(f"p{i}", t) for i, t in enumerate(texts)]
    return executor.check_nli(claim, passages, by_text(scores or {}),
                              strict=strict)


SUPPORTS = (0.0, 0.99, 0.01)
AGAINST = (0.99, 0.0, 0.01)


@pytest.mark.parametrize("window,claim,level", [
    (OUTRIGHT, LEAVE, "relevant"),
    (SAME_SUBJECT, LEAVE, "relevant"),
    (OTHER_LEAVE, LEAVE, "ambiguous"),
    (UNRELATED, LEAVE, "unrelated"),
    ("Anything at all.", "It is.", "ambiguous")])
def test_window_relevance(window, claim, level):
    assert executor.window_relevance(claim, window)[0] == level


def test_a_number_makes_the_difference_between_stated_and_same_subject():
    assert executor.window_relevance(LEAVE, OUTRIGHT) == ("relevant", True)
    assert executor.window_relevance(LEAVE, SAME_SUBJECT) == ("relevant",
                                                              False)


def test_supporting_evidence_passes():
    assert evidence(OUTRIGHT, scores={OUTRIGHT: SUPPORTS}).status == "pass"


def test_contradicting_evidence_on_the_same_subject_still_fails():
    result = evidence(OUTRIGHT, SAME_SUBJECT,
                      scores={OUTRIGHT: SUPPORTS, SAME_SUBJECT: AGAINST})
    assert result.detail["code"] == "contradiction"
    assert result.detail["conflicting_evidence"] is True
    alone = evidence(SAME_SUBJECT, scores={SAME_SUBJECT: AGAINST})
    assert alone.detail["code"] == "contradiction"


def test_an_unrelated_passage_neither_supports_nor_contradicts():
    assert evidence(UNRELATED, scores={UNRELATED: AGAINST}
                    ).detail["code"] == "unsupported"
    assert evidence(UNRELATED, scores={UNRELATED: SUPPORTS}
                    ).detail["code"] == "unsupported"
    mixed = evidence(OUTRIGHT, UNRELATED,
                     scores={OUTRIGHT: SUPPORTS, UNRELATED: AGAINST})
    assert mixed.status == "pass"
    assert mixed.detail["claims"][0]["windows_unrelated"] == 1


def test_a_partly_related_one_way_dispute_is_uncertain_not_ignored():
    """Changed 8 December 2026: it used to be set aside and PASS."""
    scores = {OUTRIGHT: SUPPORTS, OTHER_LEAVE: AGAINST}
    both = evidence(OUTRIGHT, OTHER_LEAVE, scores=scores)
    assert both.detail["code"] == "uncertain"
    assert both.detail["claims"][0]["unresolved"] == 1
    # Without an outright statement the doubt stays.
    assert evidence(OTHER_LEAVE, scores=scores).detail["code"] == "contradiction"


def test_high_risk_leaves_nothing_unresolved():
    result = evidence(OUTRIGHT, OTHER_LEAVE, strict=True,
                      scores={OUTRIGHT: SUPPORTS, OTHER_LEAVE: AGAINST})
    assert result.detail["code"] == "contradiction"
    assert result.detail["claims"][0]["unresolved"] == 0


def test_a_different_number_is_never_stated_outright():
    claim = "Annual leave is 30 days a year."
    result = evidence(OUTRIGHT, OTHER_LEAVE, claim=claim,
                      scores={OUTRIGHT: SUPPORTS, OTHER_LEAVE: AGAINST})
    assert result.detail["code"] == "contradiction"


def test_no_relevant_evidence_is_not_proof():
    assert evidence(UNRELATED).status == "fail"


# ------------------------------------------- answers in other words
PARIS = "Paris is the capital of France."


def reworded(scores):
    return lambda premise, claim: ((0.0, 0.99, 0.01) if premise == PARIS and
                                   claim == PARIS else scores)


def ask(answer, scores, statement=PARIS):
    return executor.check_nli(
        statement, [executor.Passage("p", PARIS)], reworded(scores),
        answer=answer, question="What is the capital of France?")


def test_an_equivalent_sentence_is_confirmed_by_meaning():
    result = ask("France's capital city is Paris.", (0.0, 0.97, 0.03))
    assert result.status == "pass"
    assert result.detail["answer_entailment"] == 0.97


def test_a_different_city_is_a_contradiction():
    result = ask("Lyon is the capital of France.", (0.99, 0.0, 0.01))
    assert result.detail["code"] == "contradiction"


def test_an_uncertain_sentence_answer_is_not_confirmed():
    result = ask("Lyon is the capital of France.", (0.1, 0.2, 0.7))
    assert result.detail["code"] in ("answer_mismatch", "answer_unverifiable")


def test_a_number_missing_from_the_statement_is_never_confirmed():
    result = ask("France has 18 regions today.", (0.0, 0.99, 0.01))
    assert result.status == "fail"


# ------------------------------------------------- acceptance policy
@pytest.mark.parametrize("k,n,policy,expected", [
    (30, 30, "wilson_lower", "HUMAN_REVIEW"),   # lower bound 0.886
    (40, 40, "wilson_lower", "ACCEPTED"),       # lower bound 0.912
    (27, 30, "point_estimate", "ACCEPTED"),
    (27, 30, "wilson_lower", "HUMAN_REVIEW"),
    (30, 30, "something_else", "HUMAN_REVIEW")])
def test_the_acceptance_policy_is_explicit(monkeypatch, k, n, policy,
                                           expected):
    monkeypatch.setattr(config, "ACCEPTANCE_POLICY", policy)
    checks = {"verifier": config.CheckResult("verifier", "pass")}
    record = config.Reliability("g", k, n, sufficient=True)
    assert executor.decide(checks, True, record, 0, 2, False) == expected


def test_the_default_policy_and_unchanged_bars():
    assert config.ACCEPTANCE_POLICY == "point_estimate"
    assert (config.BARS, config.MIN_GROUP_N) == ({"low": 0.80, "high": 0.90}, 20)


# ------------------------------------------ independent review, stated
def review(trace):
    return trace.totals["independent_review"]


def test_a_low_risk_answer_says_no_reviewer_is_planned(setup):
    parts = setup(GROUNDED, verifier=None)
    assert review(go(parts, GROUNDED_Q)) == "not_in_pathway"


def test_a_separate_model_review_is_named(setup):
    trace = go(setup(GROUNDED, verdict()), RISK_Q)
    assert review(trace) == "separate_model"


def test_a_self_review_is_reported_as_unavailable(setup, monkeypatch):
    monkeypatch.setitem(config.MODELS, "verifier", config.MODELS["large"])
    trace = go(setup(GROUNDED), RISK_Q)
    assert review(trace) == "self_review"
    assert trace.status == "HUMAN_REVIEW"


def test_no_reviewer_and_a_simulated_reviewer(setup):
    assert review(go(setup(GROUNDED, verifier=None), RISK_Q)) == "unavailable"
    fake = executor.FakeVerifier(verdict())
    assert review(go(setup(GROUNDED, verifier=fake), RISK_Q)) == "simulated"


def test_every_code_has_a_sentence(setup):
    assert set(executor.INDEPENDENT_REVIEW) == {
        "not_in_pathway", "unavailable", "self_review", "not_run",
        "simulated", "separate_model"}


def test_the_interval_and_sample_size_stay_visible():
    record = config.Reliability("g", 27, 30, rate=0.9, wilson_lo=0.744,
                                wilson_hi=0.965, sufficient=True)
    text = executor.describe_reliability(record)
    for part in ("27 of 30", "90%", "74%", "96%"):
        assert part in text


@pytest.mark.parametrize("risk", [FAST_Q, RISK_Q])
def test_nothing_is_accepted_without_approved_records(setup, tmp_path, risk):
    """A perfect-looking records file that was never approved is ignored."""
    path = tmp_path / "reliability.json"
    group = {"k": 100, "n": 100}
    path.write_text(json.dumps({"fast|all_pass": group,
                                "safe|all_pass": group}), encoding="utf-8")
    trace = go(setup(GROUNDED, verdict(), reliability_path=path), risk)
    assert trace.status != "ACCEPTED"
    assert config.APPROVED_RECORDS_SHA256 in (None, "")


# ---------------------------- contradictions in other words (decision 2)
# Scores are declared by (premise, hypothesis), so both directions are
# set separately, as the real model gives them.
def directed(table, default=(0.02, 0.01, 0.97)):
    return lambda premise, claim: table.get((premise, claim), default)


def weigh(claim, table, *texts, strict=False):
    passages = [executor.Passage(f"p{i}", t) for i, t in enumerate(texts)]
    return executor.check_nli(claim, passages, directed(table), strict=strict)


# (claim, outright statement, contradiction in other words, near miss)
SUBJECTS = [
    ("Annual leave is 21 days a year.",
     "Annual leave: 21 days a year.",
     "Employees receive 30 days of annual leave each year.",
     "At most 10 annual leave days carry forward."),
    ("Visitors must wear a badge.",
     "Visitors must wear a badge.",
     "People visiting may move around without a badge.",
     "Visitors must sign out at reception."),
    ("Passwords must be at least 14 characters long.",
     "Passwords must be at least 14 characters long.",
     "The minimum password length is 10 characters.",
     "Passwords of former staff are removed within 2 days."),
    ("Expense claims must be submitted within 30 days.",
     "Expense claims must be submitted within 30 days.",
     "Staff have 60 days to file an expense claim.",
     "Expense claims above 5000 need approval."),
]


def scores_for(claim, outright, other, near):
    """The pattern measured on the real model: a denial holds both ways, a
    near miss only from passage to claim."""
    return {(outright, claim): SUPPORTS,
            (other, claim): AGAINST, (claim, other): AGAINST,
            (near, claim): AGAINST}


@pytest.mark.parametrize("claim,outright,other,near", SUBJECTS)
def test_a_reworded_contradiction_beats_outright_support(claim, outright,
                                                         other, near):
    result = weigh(claim, scores_for(claim, outright, other, near),
                   outright, other)
    assert result.detail["code"] == "contradiction"
    assert result.detail["conflicting_evidence"] is True


@pytest.mark.parametrize("claim,outright,other,near", SUBJECTS)
def test_a_near_miss_is_unresolved_and_reported(claim, outright, other, near):
    result = weigh(claim, scores_for(claim, outright, other, near),
                   outright, near)
    assert result.detail["code"] == "uncertain"
    assert result.detail["claims"][0]["unresolved"] == 1
    assert "could not be resolved: 1" in result.reason


@pytest.mark.parametrize("claim,outright,other", [
    ("Annual leave is 21 days a year.", "Annual leave: 21 days a year.",
     "Up to 3 working days: approved by the line manager."),
    ("Passwords must be at least 14 characters long.",
     "Passwords must be at least 14 characters long.",
     "Usernames have up to 8 characters.")])
def test_sharing_only_a_unit_of_measure_is_not_sharing_a_subject(
        claim, outright, other):
    """Seen with the real model: it denies such a sentence BOTH ways."""
    table = {(outright, claim): SUPPORTS,
             (other, claim): AGAINST, (claim, other): AGAINST}
    result = weigh(claim, table, outright, other)
    assert result.detail["code"] == "uncertain"
    # Without an outright statement, or at high risk, it still counts.
    assert weigh(claim, table, other).detail["code"] == "contradiction"
    assert weigh(claim, table, outright, other,
                 strict=True).detail["code"] == "contradiction"


def test_the_unit_rule_looks_at_the_sentence_not_the_whole_window():
    claim = "Annual leave is 21 days a year."
    outright = "Annual leave: 21 days a year."
    first = "A leave balance cannot go below zero."
    second = "Up to 3 working days are approved by the manager."
    table = {(outright, claim): SUPPORTS,
             (f"{first} {second}", claim): AGAINST,
             (second, claim): AGAINST, (claim, second): AGAINST}
    result = weigh(claim, table, outright, f"{first} {second}")
    assert result.detail["code"] == "uncertain"


def test_a_period_word_is_a_second_shared_word():
    claim = "Annual leave is 21 days a year."
    outright = "Annual leave: 21 days a year."
    other = "Staff are entitled to thirty days of paid holiday annually."
    table = {(outright, claim): SUPPORTS,
             (other, claim): AGAINST, (claim, other): AGAINST}
    assert weigh(claim, table, outright, other
                 ).detail["code"] == "contradiction"


def test_a_modal_verb_alone_does_not_make_a_passage_related():
    assert executor.window_relevance(
        "Visitors must wear a badge.",
        "Employees must lock their screens.")[0] == "unrelated"


def test_known_limit_a_reworded_denial_sharing_only_a_unit_is_uncertain():
    claim = "Annual leave is 21 days a year."
    outright = "Annual leave: 21 days a year."
    other = "Employees get 30 days off."
    table = {(outright, claim): SUPPORTS,
             (other, claim): AGAINST, (claim, other): AGAINST}
    result = weigh(claim, table, outright, other)
    assert result.detail["code"] == "uncertain"


@pytest.mark.parametrize("claim,outright,other,near", SUBJECTS)
def test_mixed_support_near_miss_and_contradiction(claim, outright, other,
                                                   near):
    table = scores_for(claim, outright, other, near)
    for order in ((outright, near, other), (other, near, outright),
                  (near, other, outright)):
        assert weigh(claim, table, *order).detail["code"] == "contradiction"


@pytest.mark.parametrize("claim,outright,other,near", SUBJECTS)
def test_high_risk_counts_the_near_miss_too(claim, outright, other, near):
    result = weigh(claim, scores_for(claim, outright, other, near),
                   outright, near, strict=True)
    assert result.detail["code"] == "contradiction"


@pytest.mark.parametrize("claim,outright,other,near", SUBJECTS)
def test_without_support_a_one_way_dispute_counts(claim, outright, other, near):
    table = scores_for(claim, outright, other, near)
    assert weigh(claim, table, near).detail["code"] == "contradiction"


def test_support_in_other_words_counts_only_when_it_holds_both_ways():
    claim = "Visitors must wear a badge."
    paraphrase = "Every guest has to display a badge."
    near = "Visitors must sign out at reception."
    one_way = {(paraphrase, claim): SUPPORTS, (near, claim): AGAINST}
    assert weigh(claim, one_way, paraphrase).status == "pass"
    assert weigh(claim, one_way, paraphrase, near
                 ).detail["code"] == "contradiction"
    both = {**one_way, (claim, paraphrase): SUPPORTS}
    assert weigh(claim, both, paraphrase, near).detail["code"] == "uncertain"


def test_support_without_the_claimed_number_cannot_soften_a_dispute():
    claim = "Annual leave is 21 days a year."
    vague = "Annual leave is generous."
    near = "At most 10 annual leave days carry forward."
    table = {(vague, claim): SUPPORTS, (claim, vague): SUPPORTS,
             (near, claim): AGAINST}
    assert weigh(claim, table, vague, near).detail["code"] == "contradiction"


@pytest.mark.parametrize("code", ["unsupported", "uncertain"])
@pytest.mark.parametrize("high_risk", [False, True])
def test_neither_unsupported_nor_uncertain_can_be_accepted(code, high_risk):
    """Even with a perfect calibration record behind the path."""
    checks = {"nli": config.CheckResult("nli", "fail", "why", {"code": code}),
              "verifier": config.CheckResult("verifier", "pass", None, {})}
    perfect = config.Reliability("safe|all_pass", 100, 100, 1.0, 0.96, 1.0,
                                 sufficient=True)
    passing = {name: config.CheckResult(name, "pass", None, {})
               for name in checks}
    assert executor.decide(passing, high_risk, perfect, 0, 2, True) \
        == executor.ACCEPTED              # so the failure is what stops it
    status = executor.decide(checks, high_risk, perfect, 0, 2, True)
    assert status == executor.ESCALATE_OR_STOP != executor.ACCEPTED


def test_an_unrelated_passage_stays_neutral_even_if_scored_both_ways():
    claim = "Visitors must wear a badge."
    outright, unrelated = claim, "Employees lock their screens."
    table = {(outright, claim): SUPPORTS,
             (unrelated, claim): AGAINST, (claim, unrelated): AGAINST}
    result = weigh(claim, table, outright, unrelated)
    assert result.status == "pass"
    assert result.reason == executor.EVIDENCE_SCREEN_PASS


def test_known_limit_a_contradiction_sharing_no_word_is_not_seen():
    """The real model scores this like any unrelated sentence, and word
    matching cannot link them. Recorded, not claimed to work."""
    claim = "Visitors must wear a badge."
    synonym = "Guests need no identification."
    table = {(claim, claim): SUPPORTS,
             (synonym, claim): AGAINST, (claim, synonym): AGAINST}
    assert weigh(claim, table, claim, synonym).status == "pass"
    assert weigh(claim, table, synonym).detail["code"] == "unsupported"


def test_an_invalid_reverse_score_is_unavailable_not_a_pass():
    claim = "Visitors must wear a badge."
    near = "Visitors must sign out at reception."
    table = {(claim, claim): SUPPORTS, (near, claim): AGAINST,
             (claim, near): (float("nan"), 0.0, 0.0)}
    result = weigh(claim, table, claim, near)
    assert result.detail["code"] == "unavailable"
