"""Statistics: Wilson intervals, confusion matrices, majority baselines."""
from __future__ import annotations

import pytest

import config
import evaluate
import executor


def test_wilson_known_value():
    low, high = executor.wilson(27, 30)          # spec 10.4 example
    assert low == pytest.approx(0.7438, abs=1e-3)
    assert high == pytest.approx(0.9654, abs=1e-3)


def test_an_empty_denominator_is_not_zero():
    assert evaluate.proportion(0, 0) == {
        "k": 0, "n": 0, "value": None, "wilson_95": None}


def rows(pairs):
    return [(str(i), a, p) for i, (a, p) in enumerate(pairs)]


def test_confusion_matrix_baseline_and_over_and_under_routing():
    got = evaluate.label_metrics(rows(
        [("simple", "simple")] * 5 + [("simple", "multi")]
        + [("multi", "multi")] * 2 + [("multi", "simple")] * 2),
        config.LABEL_REASONING)
    assert got["confusion_matrix"] == {
        "simple": {"simple": 5, "multi": 1},
        "multi": {"simple": 2, "multi": 2}}
    assert (got["agreement"]["k"], got["agreement"]["n"]) == (7, 10)
    assert got["majority_baseline"]["label"] == "simple"
    assert got["majority_baseline"]["agreement"]["k"] == 6
    assert got["beats_majority_baseline"] is True
    assert (got["over_routed"]["k"], got["over_routed"]["n"]) == (1, 6)
    assert (got["under_routed"]["k"], got["under_routed"]["n"]) == (2, 4)
    assert got["per_class"]["multi"]["precision"]["k"] == 2
    assert got["per_class"]["multi"]["precision"]["n"] == 3
    assert got["balanced_agreement"] == pytest.approx((5 / 6 + 0.5) / 2,
                                                      abs=1e-4)
    assert got["disagreement_ids"] == ["5", "8", "9"]


def test_always_guessing_the_majority_does_not_beat_the_baseline():
    got = evaluate.label_metrics(rows(
        [("no", "no")] * 3 + [("yes", "no")]), config.LABEL_RETRIEVAL)
    assert got["beats_majority_baseline"] is False
    assert got["balanced_agreement"] == 0.5
    assert got["per_class"]["yes"]["precision"]["value"] is None


def test_no_rows_and_a_single_class_stay_unmeasured():
    empty = evaluate.label_metrics([], config.LABEL_RETRIEVAL)
    assert empty["agreement"]["value"] is None
    assert empty["beats_majority_baseline"] is None
    assert empty["majority_baseline"]["label"] is None
    one = evaluate.label_metrics(rows([("no", "no")]), config.LABEL_RETRIEVAL)
    assert one["balanced_agreement"] is None
    assert one["under_routed"]["value"] is None
