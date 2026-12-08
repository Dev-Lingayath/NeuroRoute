"""Provenance, leave-one-out and per-stage recording. Fake components
and synthetic records only; no real calibration."""
from __future__ import annotations

import json

import pytest

import config
import executor
from test_executor import GROUNDED, PLAIN, setup, verdict  # noqa: F401

GROUPS = {"fast|all_pass": {"k": 30, "n": 30}}


def test_current_records_are_used(records, tmp_path):
    path = records(tmp_path / "r.json", GROUPS)
    assert executor.lookup_reliability(
        "fast", path, components=records.parts()).sufficient


@pytest.mark.parametrize("change", [
    {"MODELS": {"small": "other", "large": "x", "verifier": "x"}},
    {"BARS": {"low": 0.5, "high": 0.6}}, {"TEMPERATURE": 0.7},
    {"ROUTING_TABLE": {}}, {"RISK_ACTION_CUES": ("zz",)},
    {"MAX_VERIFIER_CALLS": 5}])
def test_changed_settings_make_records_stale(records, tmp_path,
                                             configure, change):
    path = records(tmp_path / "r.json", GROUPS)
    configure(**change)
    r = executor.lookup_reliability(
        "fast", path, components=records.parts())
    assert (r.sufficient, r.n) == (False, 0)


def test_changed_prompt_or_items_make_records_stale(records, tmp_path,
                                                    configure):
    def usable():
        return executor.lookup_reliability(
            "fast", path, components=records.parts()).sufficient

    path = records(tmp_path / "r.json", GROUPS)
    assert usable()
    config.SPLIT_FILES["calib"].write_text("edited", encoding="utf-8")
    assert not usable()
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("answer", "verifier", "rewrite"):
        (prompts / f"{name}.txt").write_text("new", encoding="utf-8")
    configure(PROMPTS_DIR=prompts)
    path = records(path, GROUPS)
    assert usable()
    (prompts / "answer.txt").write_text("old", encoding="utf-8")
    assert not usable()


def test_missing_items_file_is_never_current(records, tmp_path):
    config.SPLIT_FILES["calib"].unlink()
    path = records(tmp_path / "r.json", GROUPS)
    assert not executor.lookup_reliability(
        "fast", path, components=records.parts()).sufficient


@pytest.mark.parametrize("key", ["source", "provenance"])
def test_records_without_origin_are_refused(records, tmp_path, key):
    path = records(tmp_path / "r.json", GROUPS)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[key]
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not executor.lookup_reliability(
        "fast", path, components=records.parts()).sufficient


def test_other_verifier_kind_is_refused(records, tmp_path):
    path = records(tmp_path / "r.json", GROUPS,
                   verifier=executor.FakeVerifier())
    assert not executor.lookup_reliability(
        "fast", path, components=records.parts()).sufficient


def test_observed_accuracy_and_interval_are_separate(records, tmp_path):
    path = records(tmp_path / "r.json",
                   {"fast|all_pass": {"k": 18, "n": 20}})
    text = executor.describe_reliability(
        executor.lookup_reliability(
        "fast", path, components=records.parts()))
    assert "observed accuracy 90% (18 of 20" in text
    assert "95% Wilson interval: 70% to 97%" in text
    assert "not a guarantee" in text


# ------------------------------------------------------ leave-one-out
def rows(n, group="fast|all_pass", correct=True):
    return [(f"i{i}", group, correct) for i in range(n)]


def test_leave_one_out_excludes_the_item():
    data = rows(20) + [("me", "fast|all_pass", False)]
    r = executor.leave_one_out(data, "me", "fast")
    assert (r.k, r.n, r.rate) == (20, 20, 1.0)
    r = executor.leave_one_out(data, "i0", "fast")
    assert (r.k, r.n) == (19, 20)
    assert not executor.leave_one_out(rows(20), "i0", "fast").sufficient


# ------------------------------------------------------ calibration run
def go(components, first=(), text="What colour is the sky?"):
    return executor.run_calibration(config.Query("me", text), components,
                                    list(first))


@pytest.fixture
def enabled(configure):
    configure(CALIBRATION_MODE_ENABLED=True)


def test_calibration_is_off_by_default(setup, fake_backend):
    assert config.CALIBRATION_MODE_ENABLED is False
    with pytest.raises(RuntimeError):
        go(setup(PLAIN))
    assert fake_backend.count == 0


def test_every_passing_stage_is_recorded(setup, enabled):
    trace, stages = go(setup(PLAIN, GROUNDED, verdict()))
    assert [s["group"] for s in stages] == [
        "fast|all_pass",
        "grounded|after:add_retrieval_and_nli|all_pass",
        "grounded|after:add_retrieval_and_nli+add_verifier|all_pass"]
    assert [s["escalated"] for s in stages] == [False, True, True]
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["mode"] == "calibration"


def test_failed_stage_is_not_recorded(setup, enabled, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    _, stages = go(setup("ANSWER: NOT_FOUND", PLAIN, GROUNDED, verdict()))
    assert stages[0]["group"] == "reason|after:use_large_model|all_pass"


def test_calibration_never_accepts(setup, enabled):
    trace, stages = go(setup(PLAIN), rows(30))
    assert trace.status == "RETURNED_UNVERIFIED" and len(stages) == 1
    assert trace.totals["reason"] == "calibration_run"


def test_own_outcome_cannot_steer_the_item(setup, enabled):
    first = rows(19) + [("me", "fast|all_pass", True)]
    trace, _ = go(setup(PLAIN, GROUNDED, verdict()), first)
    assert trace.escalations          # 19 others is below the minimum


def test_high_risk_calibration_goes_to_review(setup, enabled):
    c = setup(GROUNDED, verdict())
    trace, stages = go(c, rows(30, "safe|all_pass"),
                       "Can I share the admin password with a visitor?")
    assert (trace.status, trace.high_risk_outcome) == (
        "HUMAN_REVIEW", "flagged")
    assert [s["group"] for s in stages] == ["safe|all_pass"]
