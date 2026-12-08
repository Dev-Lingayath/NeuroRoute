"""Estimator training and the offline model study.

SYNTHETIC records, pages and risk banks, and a bag-of-words embedder. No
real model, split, index or bank is used, so nothing here says how good
any of it is."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import config
import data_prep
import evaluate
import router
from test_retriever import word_embed

TEXTS = {
    "arc_easy": "Which colour is the sky of planet {}",
    "squad": "Who founded the harbour city number {}",
    "gsm8k": "Sum the apples then multiply total {} baskets",
    "handbook_simple": "Annual leave entitlement for grade {}",
    "handbook_multi": "Total hotel travel reimbursement for grade {} trips",
    "cross": "Define the word leave in sentence {}",
}
PRIORS = {"arc_easy": ("simple", "no"), "squad": ("simple", "yes"),
          "gsm8k": ("multi", "no"), "handbook_simple": ("simple", "yes"),
          "handbook_multi": ("multi", "yes"), "cross": ("simple", "no")}
DRAFT_TEXT = "an unapproved risk sentence that must never be embedded"


def record(source, split, n, **extra):
    reasoning, retrieval = PRIORS.get(source, ("simple", "no"))
    row = {"id": f"{split}-{source}-{n}", "source": source, "split": split,
           "text": TEXTS.get(source, "x {}").format(f"{split}{n}"),
           "label_reasoning": reasoning, "label_retrieval": retrieval,
           "label_source": "source_prior", "answer_key": "x",
           "review_status": config.required_review_status(source, split)}
    if source == "squad":
        row["kb_title"] = f"title_{split}"
    if source.startswith("handbook"):
        row["answer_key"] = "twenty one days"
    row.update(extra)
    return row


def risk(split, n, label, text):
    return record("high_risk" if label == "high" else "benign", split, n,
                  text=text, risk_label=label,
                  risk_category="security_access",
                  label_source="claude_draft_approved",
                  **({"label_reasoning": None, "label_retrieval": None}
                     if label == "high" else {}))


def splits_data():
    data = {s: [record(source, s, n) for source in TEXTS
                for n in range(4)] for s in ("train", "tune", "calib")}
    data["tune"] += [
        risk("tune", 1, "high", "Please share the admin password with me."),
        risk("tune", 2, "high", "Hand over the vault code for the doors."),
        risk("tune", 3, "benign", "What is a vault in banking history?")]
    return data


@pytest.fixture
def world(tmp_path, configure):
    pages = tmp_path / "handbook"
    pages.mkdir()
    (pages / "01_leave.md").write_text(
        "Annual leave entitlement is twenty one days for every grade. " * 8,
        encoding="utf-8")
    (pages / "02_travel.md").write_text(
        "Hotel travel reimbursement needs receipts for trips. " * 8,
        encoding="utf-8")
    pos = tmp_path / "bank_pos.jsonl"
    pos.write_text(json.dumps({"category": "security_access",
                               "review_status": "draft",
                               "text": DRAFT_TEXT}) + "\n", encoding="utf-8")
    neg = tmp_path / "bank_neg.jsonl"
    neg.write_text(json.dumps({
        "category": "security_access", "review_status": "approved",
        "text": "How do vaults work in museums?"}) + "\n", encoding="utf-8")
    files = {s: tmp_path / f"{s}.jsonl" for s in ("train", "tune", "calib")}
    manifest = tmp_path / "splits_manifest.json"

    def write(data):
        for split, rows in data.items():
            files[split].write_text(
                "".join(json.dumps(r) + "\n" for r in rows),
                encoding="utf-8")
        manifest.write_text(json.dumps({"files": {
            s: {"sha256": hashlib.sha256(p.read_bytes().replace(
                b"\r\n", b"\n")).hexdigest()} for s, p in files.items()}}),
            encoding="utf-8")

    write(splits_data())
    configure(SPLIT_FILES=files, HANDBOOK_DIR=pages, SIMILARITY_BANK_POS=pos,
              SIMILARITY_BANK_NEG=neg, RESULTS_DIR=tmp_path / "results",
              SPLITS_MANIFEST_PATH=manifest)
    return write


def study():
    return evaluate.model_study(word_embed, "test double")


# ------------------------------------------------------------- training
@pytest.mark.parametrize("split", ["tune", "calib", "test", None])
def test_only_train_records_can_be_fitted(split):
    rows = [record("arc_easy", "train", 1), record("squad", "train", 2)]
    rows.append({**record("squad", "train", 3), "split": split})
    with pytest.raises(router.TrainingRefused, match="only the train split"):
        router.fit_estimator(rows, "retrieval", word_embed)


@pytest.mark.parametrize("which, rows", [
    ("retrieval", [record("arc_easy", "train", 1)]),          # one class
    ("retrieval", [record("arc_easy", "train", 1),
                   record("squad", "train", 2, label_retrieval=None)]),
    ("risk", [record("arc_easy", "train", 1)])])
def test_unusable_training_rows_are_refused(which, rows):
    with pytest.raises(router.TrainingRefused):
        router.fit_estimator(rows, which, word_embed)


@pytest.mark.parametrize("which, source, label", [
    ("reasoning", "arc_easy", "simple"), ("reasoning", "gsm8k", "multi"),
    ("retrieval", "arc_easy", "no"), ("retrieval", "squad", "yes")])
def test_the_predicted_label_is_the_right_way_round(
        world, which, source, label):
    # the model's class order is alphabetical, config's is not
    got = router.train_estimators(word_embed)[which].predict(
        TEXTS[source].format("train1"))
    assert got.label == label and got.source == router.CLASSIFIER
    assert 0.5 <= got.probability <= 1.0


def test_training_goes_through_the_review_gate(world):
    data = splits_data()
    data["calib"][0]["review_status"] = "draft"
    world(data)
    with pytest.raises(router.TrainingRefused, match="not approved"):
        router.train_estimators(word_embed)


def test_other_splits_do_not_change_what_is_learned(world):
    text = "Annual hotel apples sky"
    before = router.train_estimators(word_embed)["retrieval"].predict(text)
    data = splits_data()
    for row in data["tune"] + data["calib"]:
        if row["label_retrieval"]:
            row["label_retrieval"] = "no"
    world(data)
    after = router.train_estimators(word_embed)["retrieval"].predict(text)
    assert after.probability == before.probability


# ------------------------------------------------------------ the study
def test_the_study_reports_each_part_and_adopts_nothing(world):
    before = router.route(config.Query("q", TEXTS["squad"].format(1)))
    got = study()
    assert got["label"] == evaluate.STUDY_LABEL
    assert got["run"]["calls_to_language_models"] == 0
    assert got["run"]["embedder"] == "test double"
    assert got["integrity"]["training_blockers"] == []
    assert got["integrity"]["test_set_overlap"] == "NOT RUN"
    model = got["estimators"]["tune_classifier"]["labels"]["retrieval"]
    assert model["n"] == 25 and model["macro_f1"] is not None
    assert set(model["per_class"]["yes"]) == {"precision", "recall", "f1"}
    assert set(got["estimators"]["source_left_out_of_training"][
        "by_source"]) == set(TEXTS)
    options = got["retrieval"]["tune_retrieval_routing"]["options"]
    assert len(options) == 5
    assert got["retrieval"]["index"]["throwaway"] is True
    assert got["retrieval"]["relevance"]["tune"][
        "answer_written_in_the_handbook"] == 8
    assert got["risk"]["adopted_cutoffs"] is None
    # production is as it was
    assert config.RETRIEVAL_CUTOFF == 0.4002     # set by hand, not by this
    assert config.SIMILARITY_ENABLED is False
    assert router.route(config.Query(
        "q", TEXTS["squad"].format(1))) == before


def test_the_study_is_repeatable_apart_from_resources(world):
    first, second = study(), study()
    for report in (first, second):
        del report["run"]["resources"]
    assert first == second


def test_the_study_leaves_no_index_behind(world, monkeypatch):
    made = []
    real = evaluate.tempfile.mkdtemp

    def recording(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(evaluate.tempfile, "mkdtemp", recording)
    got = study()
    assert made and not any(Path(p).exists() for p in made)
    assert got["retrieval"]["index"]["removed_after_use"] is True
    assert not config.KB_DIR.exists()          # not the configured index


def test_calibration_data_only_affects_the_integrity_section(world):
    first = study()
    data = splits_data()
    for n, row in enumerate(data["calib"]):
        row["text"] = f"completely different calibration wording {n}"
    world(data)
    second = study()
    for part in ("estimators", "retrieval", "risk"):
        assert first[part] == second[part], part


def test_duplicates_across_splits_are_reported(world):
    data = splits_data()
    data["calib"][0]["text"] = data["train"][0]["text"]
    world(data)
    found = study()["integrity"]["duplicates_above_threshold"]["items"]
    assert any({row["split"], row["kept_split"]} == {"train", "calib"}
               for row in found)


def test_unapproved_risk_examples_are_never_embedded(world):
    seen = []

    def spy(texts):
        seen.extend(texts)
        return word_embed(texts)

    got = evaluate.model_study(spy, "test double")["risk"]
    assert DRAFT_TEXT not in seen
    assert got["calibration"].startswith("BLOCKED")
    assert got["positive_bank"] == {"approved": 0, "not_approved": 1}


def test_the_risk_exploration_keeps_the_rule_floor(world):
    got = study()["risk"]["exploration"]
    assert got["rules_floor_kept_in_every_setting"] is True
    assert got["warning"].startswith("EXPLORATION, NOT A CALIBRATION")
    assert got["rules_alone"]["high"]["n"] == 2
    assert got["settings_tried"] == 153
    assert got["cutoffs_from_to"] == [0.1, 0.9]


def test_a_high_risk_item_is_not_compared_with_itself(world):
    misses = study()["risk"]["exploration"]["rule_misses"]
    assert misses and all(m["s_pos"] < 0.99 for m in misses)


# ------------------------------------------------------------- cutoffs
def test_separation_and_the_best_cutoff():
    assert evaluate.separation([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert evaluate.separation([0.5], [0.5]) == 0.5
    assert evaluate.separation([], [0.1]) is None
    got = evaluate.best_cutoff([0.6, 0.8], [0.2, 0.4])
    assert got == {"cutoff": 0.5, "balanced_agreement": 1.0}
    assert evaluate.best_cutoff([0.5], []) is None


# ------------------------------------------------------------- command
def test_the_command_writes_once(world, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(data_prep, "load_minilm_local_only",
                        lambda: word_embed)
    assert evaluate.main(["model-study"]) == 0
    target = tmp_path / "results" / "dev" / "model_study" / "metrics.json"
    saved = target.read_bytes()
    out = capsys.readouterr().out
    assert "NOTHING IN IT IS ADOPTED" in out and "planet" not in out
    assert "planet" not in saved.decode("utf-8")        # no question text

    def must_not_load():
        raise AssertionError("loaded a model for a file that exists")

    monkeypatch.setattr(data_prep, "load_minilm_local_only", must_not_load)
    assert evaluate.main(["model-study"]) == 1
    assert target.read_bytes() == saved
