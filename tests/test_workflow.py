"""The Phase 3 helpers: applying your decisions to an example bank, with an
audit trail, and the status list. Examples and names are made up."""
from __future__ import annotations

import csv
import json

import pytest

import config
import data_prep
import evaluate
import router

ROWS = [{"id": f"x-{n}", "category": "health", "text": f"Example {n}.",
         "review_status": "draft"} for n in range(1, 5)]


@pytest.fixture
def files(tmp_path):
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps(r) + "\n" for r in ROWS),
                    encoding="utf-8")

    def sheet(*decisions, texts=None):
        path = tmp_path / "sheet.csv"
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "text", "final_decision", "new_wording"])
            for row, (choice, new) in zip(ROWS, decisions):
                writer.writerow([row["id"], (texts or {}).get(
                    row["id"], row["text"]), choice, new])
        return path

    return bank, sheet


FOUR = (("APPROVE", ""), ("REJECT", ""), ("REWORD", "Better."), ("", ""))


def test_a_preview_changes_nothing(files):
    bank, sheet = files
    before = bank.read_bytes()
    report = data_prep.apply_bank_decisions(bank, sheet(*FOUR))
    assert report["approve"] == ["x-1"] and report["undecided"] == 1
    assert report["written"] is False and bank.read_bytes() == before
    assert list(bank.parent.glob("*_decisions.jsonl")) == []


def test_only_approved_rows_become_usable_and_it_is_recorded(files):
    bank, sheet = files
    data_prep.apply_bank_decisions(bank, sheet(*FOUR), "A Reader", write=True)
    items, skipped = router.load_approved_bank(bank)
    assert items == [("health", "Example 1.")] and skipped == 3
    rows = {r["id"]: r for r in map(json.loads, bank.read_text(
        encoding="utf-8").splitlines())}
    assert rows["x-3"] == {**ROWS[2], "text": "Better."}      # still draft
    assert rows["x-4"] == ROWS[3]
    entry = json.loads((bank.parent / "bank_decisions.jsonl").read_text(
        encoding="utf-8"))
    assert entry["reviewer"] == "A Reader" and entry["reject"] == ["x-2"]
    assert entry["bank_before_sha256"] != entry["bank_after_sha256"]


@pytest.mark.parametrize("decisions, texts, who, why", [
    (FOUR, {"x-2": "Changed."}, "A", "differs from the bank"),
    ((("MAYBE", ""),), None, "A", "unknown decision"),
    ((("APPROVE", "New."),), None, "A", "goes with REWORD"),
    ((("REWORD", ""),), None, "A", "goes with REWORD"),
    ((("APPROVE", ""),), None, " ", "who reviewed")])
def test_anything_doubtful_stops_it(files, decisions, texts, who, why):
    bank, sheet = files
    before = bank.read_bytes()
    with pytest.raises(data_prep.DataPrepError, match=why):
        data_prep.apply_bank_decisions(
            bank, sheet(*decisions, texts=texts), who, write=True)
    assert bank.read_bytes() == before


def test_the_status_list_says_what_waits_for_you(monkeypatch, tmp_path):
    monkeypatch.setattr(router, "approved_banks",
                        lambda: ([], 60, [("health", "x")]))
    monkeypatch.setattr(config, "CALIBRATION_DIR", tmp_path / "calib")
    monkeypatch.setattr(config, "RELIABILITY_PATH", tmp_path / "none.json")
    monkeypatch.setattr(config, "AUDIT_DIR", tmp_path / "audit")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    rows = {r["step"]: r for r in evaluate.workflow_status()}
    assert rows["Risk example bank review"]["state"].startswith(
        "0 approved, 60 not approved")
    assert rows["Calibration pass 1"]["done"] is False
    assert rows["Records confirmed by you"]["done"] is False
    assert not any(r["done"] for r in rows.values())
