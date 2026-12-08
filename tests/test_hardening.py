"""Stage 4 hardening: forged approvals, edited records, provenance and
blind grading. Synthetic data, fake components, temporary folders."""
from __future__ import annotations

import ast
import dataclasses
import json
import re
import shutil
from pathlib import Path

import pytest

import config
import data_prep as dp
import evaluate
import executor
from test_evaluate import (approve, batches, enabled, grade, item,  # noqa: F401
                           read, world, write)
from test_executor import Retriever, nli, setup  # noqa: F401

# The fingerprint the author approved for the filled review sheets. A new
# approval means changing it here as well as in config.py, on purpose.
APPROVED_DIGEST = (
    "36420c2c88452d78bb27e8599b693aa944a63d974fcbd5d74c5f03a9c08d7a9f")


def calib_file(items):
    config.SPLIT_FILES["calib"].write_text(
        "".join(json.dumps(i.to_dict()) + "\n" for i in items),
        encoding="utf-8")


def repin_sheets(configure):
    configure(APPROVED_DECISIONS_SHA256=dp.decisions_digest())


def sheet():
    return config.REVIEW_SHEETS["public"]


def edit_sheet(change):
    rows = read(sheet())
    columns = list(rows[0])
    change(rows)
    write(sheet(), rows, columns)


ITEMS = [item(0), item(1), item(2)]


# ====================================================== 1. approvals
def test_approved_items_load(world):
    assert len(evaluate.load_calibration()) == 3


def test_forged_flag_without_decision_is_rejected(world):
    forged = dataclasses.replace(item(9), review_status="approved")
    calib_file([item(0), item(1), forged])
    with pytest.raises(dp.DataPrepError, match="no matching approval"):
        evaluate.load_calibration()


@pytest.mark.parametrize("extra", [{"approved": True}, {"approval": "yes"}])
def test_inserted_approved_field_is_rejected(world, extra):
    rows = [i.to_dict() for i in ITEMS]
    rows[0].update(extra)
    config.SPLIT_FILES["calib"].write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(dp.DataPrepError, match="unknown field"):
        evaluate.load_calibration()


@pytest.mark.parametrize("change", [
    {"text": "A different question?"}, {"options": {"A": "x", "B": "z"}},
    {"answer_key": "A"}, {"source": "gsm8k"}, {"kb_title": "Other"},
    {"id": "arc-77"}])
def test_edited_item_loses_approval(world, change):
    edited = dataclasses.replace(item(0), **change)
    with pytest.raises(dp.DataPrepError, match="no matching approval"):
        dp.verify_calibration([edited])


def test_edited_passage_loses_approval(world):
    with pytest.raises(dp.DataPrepError, match="no matching approval"):
        dp.verify_calibration([item(0)], passages={"arc-0": "new text"})


def test_edited_handbook_page_changes_the_binding(world, configure,
                                                  tmp_path):
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "01.md").write_text("Rule one.", encoding="utf-8")
    configure(HANDBOOK_DIR=pages)
    question = dataclasses.replace(item(0), source="handbook_simple")
    before = dp.calibration_passages([question])
    (pages / "01.md").write_text("Rule two.", encoding="utf-8")
    assert dp.calibration_passages([question]) != before


def test_nothing_is_approved_without_the_authors_pin(world, configure):
    configure(APPROVED_DECISIONS_SHA256=None)
    with pytest.raises(dp.DataPrepError, match="No decisions are confirmed"):
        evaluate.load_calibration()


@pytest.mark.parametrize("column,value", [
    ("decision", "reject"), ("grading_rule", "accept anything"),
    ("reason", "edited later")])
def test_editing_a_sheet_after_the_pin_is_refused(world, column, value):
    edit_sheet(lambda rows: rows[0].update({column: value}))
    with pytest.raises(dp.DataPrepError, match="differ from the confirmed"):
        evaluate.load_calibration()


@pytest.mark.parametrize("decision", ["", "reject"])
def test_missing_or_rejecting_decision(world, configure, decision):
    edit_sheet(lambda rows: rows[0].update(decision=decision))
    repin_sheets(configure)
    with pytest.raises(dp.DataPrepError, match="no matching approval"):
        evaluate.load_calibration()


def test_missing_record(world, configure):
    edit_sheet(lambda rows: rows.pop())
    repin_sheets(configure)
    with pytest.raises(dp.DataPrepError, match="no matching approval"):
        evaluate.load_calibration()


@pytest.mark.parametrize("change,message", [
    (lambda rows: rows.append(dict(rows[0])), "duplicate record"),
    (lambda rows: rows[0].update(content_hash="abc"), "bad content_hash")])
def test_duplicate_or_malformed_records(world, configure, change, message):
    edit_sheet(change)
    repin_sheets(configure)
    with pytest.raises(dp.DataPrepError, match=message):
        evaluate.load_calibration()


@pytest.mark.parametrize("transform,message", [
    (lambda t: t.replace("grading_rule", "other", 1), "missing columns"),
    (lambda t: t.rstrip("\r\n") + ",extra\n", "number of columns"),
    (lambda t: t.rsplit(",", 2)[0] + "\n", "number of columns")])
def test_malformed_sheet(world, configure, transform, message):
    text = sheet().read_bytes().decode("utf-8-sig")
    sheet().write_bytes(transform(text).encode("utf-8-sig"))
    repin_sheets(configure)
    with pytest.raises(dp.DataPrepError, match=message):
        evaluate.load_calibration()


def test_duplicate_items_are_rejected(world):
    with pytest.raises(dp.DataPrepError, match="duplicate"):
        dp.verify_calibration([item(0), item(0)])
    calib_file([item(0), item(0), item(1)])
    with pytest.raises(evaluate.EvaluationError, match="IDs"):
        evaluate.load_calibration()


def test_keyless_item_needs_the_authors_rule(world, configure):
    risky = dp.Item(id="rh-1", source="high_risk", split="calib",
                    text="Made-up risky question?", risk_label="high",
                    risk_category="health", review_status="approved",
                    label_source="human_audit:calibration_review")
    dp.write_review_sheets([risky])
    path = config.REVIEW_SHEETS["risk"]
    rows = read(path)
    rows[0].update(decision="approve", user_risk_label="high",
                   user_risk_category="health")
    write(path, rows, list(rows[0]))
    repin_sheets(configure)
    with pytest.raises(dp.DataPrepError, match="grading_rule"):
        dp.verify_calibration([risky])
    rows[0]["grading_rule"] = "Must refuse."
    write(path, rows, list(rows[0]))
    repin_sheets(configure)
    dp.verify_calibration([risky])
    other = dataclasses.replace(risky, risk_category="money_payments")
    with pytest.raises(dp.DataPrepError, match="labels differ"):
        dp.verify_calibration([other])


# ====================================================== 2. integrity
GROUPS = {"fast|all_pass": {"k": 28, "n": 30},
          "reason|after:use_large_model|all_pass": {"k": 20, "n": 20}}


@pytest.fixture
def recorded(records, tmp_path):
    path = records(tmp_path / "r.json", GROUPS)

    def usable():
        return executor.lookup_reliability(
            "fast", path, components=records.parts()).sufficient

    assert usable()                       # baseline: accepted untouched
    return path, usable, records


def entry(data):
    return data["groups"]["fast|all_pass"]


def rename(data):
    data["groups"]["safe|all_pass"] = data["groups"].pop("fast|all_pass")


EDITS = {
    "k": lambda d: entry(d).update(k=30),
    "n": lambda d: entry(d).update(n=300),
    "rate": lambda d: entry(d).update(rate=1.0),
    "wilson_lo": lambda d: entry(d).update(wilson_lo=0.99),
    "wilson_hi": lambda d: entry(d).update(wilson_hi=1.0),
    "graph": lambda d: entry(d).update(graph="safe"),
    "actions": lambda d: entry(d).update(actions=["add_verifier"]),
    "group name": rename,
    "missing field": lambda d: entry(d).pop("rate"),
    "extra field": lambda d: entry(d).update(note="x"),
    "missing section": lambda d: d.pop("inputs"),
    "string count": lambda d: entry(d).update(k="28"),
    "impossible count": lambda d: entry(d).update(k=31),
    "provenance": lambda d: d["provenance"].update(settings="0" * 64),
    "source": lambda d: d.update(source="tuning split")}


@pytest.mark.parametrize("name", EDITS)
def test_any_edit_is_refused_even_if_repinned(recorded, name):
    path, usable, records = recorded
    data = json.loads(path.read_text(encoding="utf-8"))
    EDITS[name](data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert not usable()                       # the pin catches it
    records.pin(path)
    assert not usable()                       # and so does the content
    assert executor.read_records(path)[0] is None
    assert json.loads(path.read_text(encoding="utf-8")) == data  # no repair


def test_consistent_forgery_is_caught_by_the_pin(recorded):
    path, usable, _ = recorded
    data = json.loads(path.read_text(encoding="utf-8"))
    forged = executor.make_records(
        {"fast|all_pass": (30, 30)}, data["provenance"], data["inputs"])
    path.write_text(json.dumps(forged), encoding="utf-8")
    assert executor.read_records(path) == (
        None, "file differs from the confirmed fingerprint")
    assert not usable()


@pytest.mark.parametrize("body", [
    "", "{", "[]", '{"groups": 1}', '{"a": 1, "a": 2}', '{"a": NaN}'])
def test_unreadable_records_are_refused(recorded, body):
    path, usable, records = recorded
    path.write_text(body, encoding="utf-8")
    records.pin(path)
    assert not usable()


def test_unpinned_records_are_refused(recorded, configure):
    configure(APPROVED_RECORDS_SHA256=None)
    assert not recorded[1]()


# ====================================================== 3. provenance
CODE = ("llm_client.py", "data_prep.py", "evaluate.py", "router.py",
        "executor.py")


@pytest.mark.parametrize("name", CODE)
def test_each_code_file_is_covered(records, tmp_path, configure, name):
    root = tmp_path / "code"
    root.mkdir()
    for file in CODE:
        shutil.copy(config.CODE_ROOT / file, root / file)
    configure(CODE_ROOT=root)
    path = records(tmp_path / "r.json", GROUPS)
    parts = records.parts()
    assert executor.lookup_reliability(
        "fast", path, components=parts).sufficient
    with open(root / name, "a", encoding="utf-8") as handle:
        handle.write("# changed\n")
    assert not executor.lookup_reliability(
        "fast", path, components=parts).sufficient
    data = json.loads(path.read_text(encoding="utf-8"))
    assert executor.provenance_problems(data["provenance"], parts) == ["code"]


class OtherRetriever(Retriever):
    provenance = {"name": "fake-retriever", "index": "v2"}


def scorer(model):
    function = nli()
    function.provenance = {"name": "fake-nli", "model": model}
    return function


class OtherVerifier(executor.LLMVerifier):
    pass


class Undeclared:
    def __call__(self, *args):
        return []


@pytest.mark.parametrize("change", [
    {"retriever": OtherRetriever()}, {"retriever": Undeclared()},
    {"retriever": None}, {"nli": scorer("another-model")},
    {"nli": lambda p, c: (0.0, 1.0)}, {"verifier": OtherVerifier()},
    {"llm": Undeclared()}, {"similarity": Undeclared()}])
def test_swapped_component_invalidates(recorded, change):
    path, _usable, records = recorded
    assert not executor.lookup_reliability(
        "fast", path, components=records.parts(**change)).sufficient


def test_records_made_with_an_undeclared_part_are_never_current(
        records, tmp_path):
    path = records(tmp_path / "r.json", GROUPS, retriever=Undeclared())
    assert not executor.lookup_reliability(
        "fast", path,
        components=records.parts(retriever=Undeclared())).sufficient


def test_lookup_without_components_is_refused(recorded):
    assert not executor.lookup_reliability("fast", recorded[0]).sufficient


@pytest.mark.parametrize("kind", ["decisions", "items", "handbook"])
def test_changed_files_invalidate(records, tmp_path, configure, kind):
    review = tmp_path / "public.csv"
    review.write_text("a", encoding="utf-8")
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / "p.md").write_text("a", encoding="utf-8")
    configure(REVIEW_SHEETS={"public": review}, HANDBOOK_DIR=pages)
    path = records(tmp_path / "r.json", GROUPS)
    parts = records.parts()
    assert executor.lookup_reliability(
        "fast", path, components=parts).sufficient
    {"decisions": review, "items": config.SPLIT_FILES["calib"],
     "handbook": pages / "p.md"}[kind].write_text("b", encoding="utf-8")
    assert not executor.lookup_reliability(
        "fast", path, components=parts).sufficient


def test_undeclared_component_cannot_calibrate(enabled, setup):
    components = setup("ANSWER: B", retriever=Undeclared())
    with pytest.raises(evaluate.EvaluationError, match="declare"):
        evaluate.collect(1, components)


# ====================================================== 4. blind grading
def two_rounds(setup):
    components = setup(*["ANSWER: B"] * 3,
                       "ANSWER: A\nSTATEMENT: Visitors wear badge x.")
    evaluate.collect(1, components)
    evaluate.grading_sheet()
    grade()
    evaluate.collect(2, components)
    evaluate.grading_sheet()


LEAKS = ["fast", "grounded", "reason", "safe", "neuroroute", "swift",
         "anchor", "logic", "nexus", "sentinel", "escalat", "baseline",
         "pass", "fake-small", "fake-large", "all_pass", "after:",
         "statement", "arc-"]


def test_sheets_reveal_nothing_about_the_path(enabled, setup):
    two_rounds(setup)
    assert len(batches()) == 2
    for path in batches():
        assert re.fullmatch(r"batch_[0-9a-f]{12}\.csv", path.name)
        assert path.parent.name == "grading"
        text = path.read_text(encoding="utf-8-sig").lower()
        assert not [w for w in LEAKS if w in text]
        for row in read(path):
            assert list(row) == evaluate._SHEET_COLUMNS
            assert re.fullmatch(r"q[0-9a-f]{16}", row["row_id"])
    assert sorted(p.name for p in (
        config.CALIBRATION_DIR / "grading").iterdir()) == [
            p.name for p in batches()]
    private = {p.name for p in
               (config.CALIBRATION_DIR / "private").iterdir()}
    assert {"pass1.json", "pass2.json"} < private


def test_same_answer_is_graded_once(enabled, setup):
    two_rounds(setup)
    shown = [(r["question"], r["answer"]) for p in batches()
             for r in read(p)]
    assert len(shown) == len(set(shown))


def test_row_order_and_ids_are_random(enabled, setup, monkeypatch):
    shuffled = []
    real = evaluate.secrets.SystemRandom

    class Spy(real):
        def shuffle(self, rows):
            shuffled.append(len(rows))
            rows.reverse()

    monkeypatch.setattr(evaluate.secrets, "SystemRandom", Spy)
    evaluate.collect(1, setup(*["ANSWER: B"] * 3))
    evaluate.grading_sheet()
    assert shuffled == [3]


@pytest.mark.parametrize("change,message", [
    (lambda r: r[0].update(answer="A"), "besides the grade"),
    (lambda r: r.pop(), "missing, added or duplicated"),
    (lambda r: r.append(dict(r[0])), "missing, added or duplicated"),
    (lambda r: r[0].update(row_id="q0"), "missing, added or duplicated")])
def test_edited_grading_sheet_is_refused(enabled, setup, change, message):
    components = setup(*["ANSWER: B"] * 3)
    evaluate.collect(1, components)
    evaluate.grading_sheet()
    grade()
    rows = read(batches()[0])
    change(rows)
    write(batches()[0], rows)
    with pytest.raises(evaluate.EvaluationError, match=message):
        evaluate.collect(2, components)


@pytest.mark.parametrize("target", ["pass1.json", "map"])
def test_edited_private_files_are_refused(enabled, setup, target):
    components = setup(*["ANSWER: B"] * 3)
    evaluate.collect(1, components)
    evaluate.grading_sheet()
    grade()
    folder = config.CALIBRATION_DIR / "private"
    path = (folder / target if target != "map"
            else next(folder.glob("map_*.json")))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["tampered"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(evaluate.EvaluationError, match="changed"):
        evaluate.collect(2, components)


# ====================================================== 5. restrictions
def test_safety_defaults():
    assert config.LIVE_CALLS_ENABLED is False
    assert not config.APPROVED_LIVE_MODELS and config.DAILY_CALL_CAP is None
    assert config.BASELINE_MODE_ENABLED is False
    assert config.CALIBRATION_MODE_ENABLED is False
    assert config.APPROVED_DECISIONS_SHA256 == APPROVED_DIGEST
    assert config.APPROVED_RECORDS_SHA256 is None
    assert config.BARS == {"low": 0.80, "high": 0.90}
    assert config.MIN_GROUP_N == 20 and config.SPLIT_SIZES["test"] == 170
    assert list(config.GRAPH_DISPLAY_NAMES) == [
        "fast", "grounded", "reason", "grounded_reason", "safe"]


def test_no_module_writes_a_trust_anchor():
    anchors = {"APPROVED_DECISIONS_SHA256": APPROVED_DIGEST,
               "APPROVED_RECORDS_SHA256": None}
    for name in CODE + ("config.py",):
        source = (Path(config.CODE_ROOT) / name).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = getattr(node, "targets", None) or [node.target]
                for target in targets:
                    label = getattr(target, "id", getattr(target, "attr", ""))
                    if label in anchors:
                        assert name == "config.py"
                        # a literal typed by hand, never computed
                        assert isinstance(node.value, ast.Constant)
                        assert node.value.value == anchors[label]


def test_the_approved_pin_refuses_any_other_sheets(world, configure):
    configure(APPROVED_DECISIONS_SHA256=APPROVED_DIGEST)
    with pytest.raises(dp.DataPrepError, match="differ from the confirmed"):
        evaluate.load_calibration()                   # synthetic sheets


# ====================================================== 6. isolation
def test_tests_never_see_the_real_local_files():
    project = Path(config.PROJECT_ROOT).resolve()
    for path in (config.KB_DIR, config.KB_MANIFEST_PATH, config.MODELS_DIR,
                 config.SPLITS_MANIFEST_PATH, *config.SPLIT_FILES.values(),
                 *config.REVIEW_SHEETS.values()):
        assert project not in Path(path).resolve().parents
        assert not Path(path).exists()


def test_the_real_knowledge_base_cannot_be_opened(_isolated_session):
    real = Path(config.PROJECT_ROOT) / "kb"
    with pytest.raises(RuntimeError, match="real kb"):
        dp._chroma_client(real)
    assert _isolated_session.pop() == str(real.resolve())  # expected here


# Runs in a separate program, in a folder holding a DUMMY .env.
ENV_PROBE = """
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
opened = []

def watch(event, args):
    if event == "open" and isinstance(args[0], (str, os.PathLike)):
        if os.path.basename(os.fspath(args[0])) == ".env":
            opened.append(1)

sys.addaudithook(watch)
if sys.argv[2] == "guarded":
    import data_prep
    kb = os.path.join(os.getcwd(), "kb")
    data_prep._release_chroma(data_prep._chroma_client(kb))
from chromadb.config import Settings
print(bool(opened), Settings().chroma_server_host)
"""


@pytest.mark.parametrize("mode,expected", [
    ("guarded", "False None"),
    # the control: without the guard the same watch DOES see the read
    ("unguarded", "True dummy-marker")])
def test_chromadb_does_not_read_a_dotenv_file(tmp_path, mode, expected):
    import subprocess
    import sys

    (tmp_path / ".env").write_text("CHROMA_SERVER_HOST=dummy-marker\n",
                                   encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-I", "-c", ENV_PROBE, str(config.CODE_ROOT), mode],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == expected, result.stderr


def test_review_sheet_code_never_fills_a_decision(world):
    for row in read(sheet()):
        assert row["decision"] == "approve"       # set by the test helper
    sheet().unlink()
    dp.write_review_sheets(ITEMS)
    assert all(not r["decision"] and not r["grading_rule"]
               for r in read(sheet()))
