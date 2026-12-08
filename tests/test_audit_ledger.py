"""The blind audit and its append-only ledger. SYNTHETIC records, sheets
and decisions only, in temporary folders. Nothing here says anything
about the real data or about how good any label is."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

import config
import data_prep as dp

CELLS = dp.AUDIT_CELLS
SOURCE = "zz_source_marker"
PER_CELL = {"train": 3, "tune": 2, "calib": 2}


def synthetic():
    splits, number = {}, 0
    for split, per_cell in PER_CELL.items():
        rows = []
        for reasoning, retrieval in CELLS:
            for _ in range(per_cell):
                number += 1
                rows.append(dp.Item(
                    id=f"hidden-id-{number}", source=SOURCE, split=split,
                    text=f"Made-up question number {number}?",
                    label_reasoning=reasoning, label_retrieval=retrieval,
                    label_source="source_prior"))
        splits[split] = rows
    return splits


def write_world(splits):
    """Split files plus a matching manifest, in the temporary places."""
    files = {}
    for name, items in splits.items():
        body = "".join(json.dumps(i.to_dict()) + "\n" for i in items)
        config.SPLIT_FILES[name].write_bytes(body.encode("utf-8"))
        files[name] = {"sha256": hashlib.sha256(
            body.encode("utf-8")).hexdigest()}
    config.SPLITS_MANIFEST_PATH.write_text(
        json.dumps({"files": files}), encoding="utf-8")


@pytest.fixture
def world(configure, tmp_path):
    configure(AUDIT_DIR=tmp_path / "audit", AUDIT_SIZE=8,
              TEST_DIR=tmp_path / "human_only_test")
    splits = synthetic()
    write_world(splits)
    return splits


def by_id(splits):
    return {i.id: i for rows in splits.values() for i in rows}


def unlabelled(item):
    return dataclasses.replace(item, label_reasoning=None,
                               label_retrieval=None, label_source=None)


def sheet():
    return Path(config.AUDIT_DIR) / "audit.csv"


def map_file():
    return Path(config.AUDIT_DIR) / "audit_map.json"


def ledger():
    return Path(config.AUDIT_DIR) / dp.AUDIT_LEDGER_NAME


def rows_of():
    with open(sheet(), encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(rows, columns=None):
    with open(sheet(), "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, columns or dp.AUDIT_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fill(reasoning="simple", retrieval="no", **special):
    """Play the human with made-up answers. special: A001=("x", "y")."""
    rows = rows_of()
    for row in rows:
        first, second = special.get(row["audit_id"], (reasoning, retrieval))
        row["human_reasoning"], row["human_retrieval"] = first, second
    save(rows)
    return rows


def sample(**special):
    mapping = dp.audit_sample(n=8)
    fill(**special)
    return mapping


def retire():
    """Clear the finished session so that a new one may be started."""
    sheet().unlink()
    map_file().unlink()


def applied(**special):
    mapping = sample(**special)
    dp.apply_audit(sheet())
    return mapping


def frozen():
    """Everything that must never change."""
    paths = [*config.SPLIT_FILES.values(), config.SPLITS_MANIFEST_PATH,
             Path(config.CODE_ROOT) / "config.py"]
    return ([p.read_bytes() for p in paths],
            config.APPROVED_DECISIONS_SHA256,
            config.APPROVED_RECORDS_SHA256)


def reseal(entries):
    """Rebuild the hash chain, as someone forging the file would."""
    previous = "0" * 64
    for number, entry in enumerate(entries, start=1):
        entry.update(seq=number, prev_hash=previous)
        previous = entry["entry_hash"] = dp._entry_hash(entry)
    ledger().write_text("".join(json.dumps(e, sort_keys=True) + "\n"
                                for e in entries), encoding="utf-8")


def refused(match, call=None):
    before = ledger().read_bytes() if ledger().exists() else None
    with pytest.raises(dp.DataPrepError, match=match):
        (call or (lambda: dp.apply_audit(sheet())))()
    after = ledger().read_bytes() if ledger().exists() else None
    assert after == before


# ------------------------------------------------------------ split safety
def test_only_train_and_tune_are_ever_sampled(world, tmp_path):
    records = by_id(world)
    seen = set()
    for seed in range(40):
        seen |= {records[v].split for v in dp.audit_sample(
            n=8, seed=seed, out_dir=tmp_path / f"seed{seed}").values()}
    assert seen == {"train", "tune"}
    assert {i.split for i in dp.load_audit_pool().items.values()} == seen


@pytest.mark.parametrize("claimed", ["test", "holdout", "calib", "", None])
def test_a_record_with_the_wrong_split_is_refused(world, claimed):
    world["train"][0] = dataclasses.replace(world["train"][0],
                                            split=claimed)
    write_world(world)
    refused("says split", lambda: dp.audit_sample(n=8))
    assert not sheet().exists()


def test_a_test_file_is_never_opened(world, configure):
    for target in (config.TEST_DIR / "x.jsonl",
                   config.SPLIT_FILES["train"].with_name("test.jsonl")):
        configure(SPLIT_FILES={**config.SPLIT_FILES, "train": target})
        with pytest.raises(dp.ForbiddenPathError):
            dp.audit_sample(n=8)


@pytest.mark.parametrize("copy_id", [True, False])
def test_a_calibration_record_cannot_hide_in_train(world, copy_id):
    """Relabelled as train, with a matching manifest."""
    intruder = dataclasses.replace(world["calib"][0], split="train")
    if not copy_id:
        intruder = dataclasses.replace(intruder, id="renamed")
    world["train"].append(intruder)
    write_world(world)
    refused("used twice|calibration record", lambda: dp.audit_sample(n=8))


def test_duplicate_record_ids_are_refused(world):
    world["tune"].append(dataclasses.replace(
        world["tune"][0], text="Another made-up question?"))
    write_world(world)
    refused("used twice", lambda: dp.audit_sample(n=8))


def test_a_shortfall_is_reported_and_not_filled_from_calibration(world):
    world["train"] = [i for i in world["train"]
                      if i.label_reasoning == "simple"]
    world["tune"] = [i for i in world["tune"]
                     if i.label_reasoning == "simple"]
    write_world(world)             # calibration still has every cell
    refused("too small", lambda: dp.audit_sample(n=8))
    assert not sheet().exists()


@pytest.mark.parametrize("n", [0, -4, 6, "8", None])
def test_a_bad_sample_size_is_refused(world, n):
    refused("divisible by 4", lambda: dp.audit_sample(n=n))


def test_sampling_is_balanced_and_deterministic(world, tmp_path):
    first = dp.audit_sample(n=8, seed=5)
    again = tmp_path / "again"
    assert dp.audit_sample(n=8, seed=5, out_dir=again) == first
    assert (again / "audit.csv").read_bytes() == sheet().read_bytes()
    records = by_id(world)
    cells = [(records[v].label_reasoning, records[v].label_retrieval)
             for v in first.values()]
    assert all(cells.count(c) == 2 for c in CELLS)
    assert dp.audit_sample(n=8, seed=6,
                           out_dir=tmp_path / "other") != first


def test_a_split_that_differs_from_the_manifest_is_refused(world):
    with open(config.SPLIT_FILES["train"], "ab") as handle:
        handle.write(b"\n")
    refused("does not match the manifest", lambda: dp.audit_sample(n=8))


def test_a_missing_manifest_is_refused(world):
    config.SPLITS_MANIFEST_PATH.unlink()
    refused("manifest", lambda: dp.audit_sample(n=8))


# --------------------------------------------------------------- blindness
def test_the_sheet_shows_no_labels_source_split_or_record_ids(world):
    mapping = dp.audit_sample(n=8)
    rows = rows_of()
    assert list(rows[0]) == ["audit_id", "question", "human_reasoning",
                             "human_retrieval", "notes"]
    records = by_id(world)
    for row in rows:
        assert row["question"] == records[mapping[row["audit_id"]]].text
        assert not (row["human_reasoning"] or row["human_retrieval"]
                    or row["notes"])
    text = sheet().read_text(encoding="utf-8-sig").lower()
    for leak in (SOURCE, "source_prior", "hidden-id", "train", "tune",
                 "simple", "multi"):
        assert leak not in text


def test_the_map_links_opaque_ids_to_records_and_hashes(world):
    mapping = dp.audit_sample(n=8)
    session = json.loads(map_file().read_text("utf-8"))
    records = by_id(world)
    assert set(session["items"]) == set(mapping)
    for aid, entry in session["items"].items():
        item = records[mapping[aid]]
        assert entry["record_id"] == item.id
        assert entry["split"] == item.split
        assert entry["record_sha256"] == dp.record_hash(item)
        assert session["files"][item.split] == hashlib.sha256(
            config.SPLIT_FILES[item.split].read_bytes()).hexdigest()


# ------------------------------------------------- sheet and map refusals
def test_an_unknown_review_id_is_refused(world):
    sample()
    rows = rows_of()
    rows[0]["audit_id"] = "A999"
    save(rows)
    refused("unknown audit_id")


@pytest.mark.parametrize("variant", [
    "conflict_after", "conflict_before", "identical", "replaces_another",
    "padded", "after_a_bad_row"])
def test_a_duplicated_review_id_is_refused_not_chosen_between(
        world, variant):
    """The old code silently kept whichever copy came last."""
    sample()
    rows = rows_of()
    extra = dict(rows[0], human_reasoning="multi", human_retrieval="yes")
    if variant == "conflict_after":
        rows.append(extra)
    elif variant == "conflict_before":
        rows.insert(0, extra)
    elif variant == "identical":
        rows.append(dict(rows[0]))
    elif variant == "replaces_another":
        rows[1] = extra
    elif variant == "padded":
        rows.append(dict(extra, audit_id=f" {extra['audit_id']} "))
    else:
        rows.append(extra)
        rows[0]["human_reasoning"] = "medium"
    save(rows)
    refused("appears twice")
    assert not ledger().exists()


def test_a_duplicated_column_is_refused(world):
    sample()
    text = sheet().read_text("utf-8-sig")
    sheet().write_text(text.replace("human_retrieval,notes",
                                    "human_reasoning,notes", 1),
                       encoding="utf-8")
    refused("columns must be")


def test_surplus_cells_are_refused(world):
    sample()
    text = sheet().read_text("utf-8-sig").split("\n")
    text[1] += ",multi"
    sheet().write_text("\n".join(text), encoding="utf-8")
    refused("too many cells")


def test_a_changed_question_is_refused(world):
    sample()
    rows = rows_of()
    rows[0]["question"] = "A different question?"
    save(rows)
    refused("question text was changed")


def test_a_missing_sheet_is_refused(world):
    sample()
    sheet().unlink()
    refused("cannot be read")


def test_a_sheet_that_is_not_utf8_is_refused(world):
    sample()
    sheet().write_bytes(sheet().read_bytes() + b"\xff\xfe\x00")
    refused("not UTF-8")


def test_a_repeated_key_in_the_map_is_refused(world):
    sample()
    text = map_file().read_text("utf-8")
    map_file().write_text(text.replace(
        '"A001": {', '"A001": {"record_id": "x"}, "A001": {', 1),
        encoding="utf-8")
    refused("missing or invalid")


@pytest.mark.parametrize("change, match", [
    ({"record_id": "no-such-record"}, "not a record"),
    ({"record_sha256": "0" * 64}, "record has changed"),
    ({"split": "calib"}, "not a record"),
])
def test_an_edited_map_is_refused(world, change, match):
    sample()
    session = json.loads(map_file().read_text("utf-8"))
    session["items"]["A001"].update(change)
    map_file().write_text(json.dumps(session), encoding="utf-8")
    refused(match)


def test_a_map_naming_a_calibration_record_is_refused(world):
    sample()
    target = world["calib"][0]
    session = json.loads(map_file().read_text("utf-8"))
    session["items"]["A001"].update(
        record_id=target.id, split="train",
        record_sha256=dp.record_hash(target))
    map_file().write_text(json.dumps(session), encoding="utf-8")
    refused("not a record")


@pytest.mark.parametrize("change", ["edited", "removed", "reformatted"])
def test_data_changed_after_sampling_is_refused(world, change):
    """Even with a matching manifest, the sheet is for the old files."""
    mapping = sample()
    rid = mapping["A001"]
    for name in ("train", "tune"):
        if change == "edited":
            world[name] = [dataclasses.replace(i, answer_key="x")
                           if i.id == rid else i for i in world[name]]
        elif change == "removed":
            world[name] = [i for i in world[name] if i.id != rid]
    if change == "reformatted":
        world["train"].reverse()
        world["tune"].reverse()
    write_world(world)
    refused("split files have changed")


# -------------------------------------------------------- hash integrity
def test_valid_hashes_are_accepted(world):
    applied()
    records = by_id(world)
    for entry in dp.read_ledger():
        assert entry["record_sha256"] == dp.record_hash(
            records[entry["record_id"]])
    assert len(dp.reviewed_view()) == 20


@pytest.mark.parametrize("change, match", [
    ("edit_record", "file has changed|record has changed"),
    ("edit_other_record", "file has changed"),
    ("remove_record", "not in the"),
])
def test_data_changed_after_the_audit_is_refused(world, change, match):
    mapping = applied()
    rid = mapping["A001"]
    split = by_id(world)[rid].split
    if change == "edit_record":
        world[split] = [dataclasses.replace(i, answer_key="x")
                        if i.id == rid else i for i in world[split]]
    elif change == "remove_record":
        world[split] = [i for i in world[split] if i.id != rid]
    else:
        spare = next(i for i in world[split] if i.id not in mapping.values())
        world[split] = [dataclasses.replace(i, answer_key="x")
                        if i is spare else i for i in world[split]]
    write_world(world)
    for call in (dp.reviewed_view, dp.audit_report):
        refused(match, call)


def test_a_wrong_record_hash_alone_is_refused(world):
    applied()
    entries = dp.read_ledger()
    entries[0]["record_sha256"] = "1" * 64
    reseal(entries)
    refused("record has changed", dp.reviewed_view)


@pytest.mark.parametrize("claimed, match", [
    ("train", "not in the train split"),
    ("tune", "not in the tune split"),
    ("calib", "not train or tune"),
    ("test", "not train or tune"),
])
def test_a_forged_entry_cannot_bring_in_calibration(world, claimed, match):
    applied()
    target = world["calib"][0]
    entries = dp.read_ledger()
    entries[0].update(record_id=target.id, split=claimed,
                      record_sha256=dp.record_hash(target))
    reseal(entries)
    for call in (dp.reviewed_view, dp.audit_report,
                 lambda: dp.correct_audit_decision(
                     target.id, "multi", "yes", "forged")):
        refused(match, call)


# ------------------------------------------------------ ledger behaviour
def test_no_ledger_and_an_empty_ledger_mean_no_decisions(world):
    assert dp.read_ledger() == []
    assert all(r.review == "unreviewed" for r in dp.reviewed_view())
    assert not ledger().exists()          # reading never creates it
    ledger().parent.mkdir(parents=True)
    ledger().write_bytes(b"")
    assert dp.read_ledger() == []
    report = dp.audit_report()
    assert report["n_audited"] == 0 and report["ledger_head"] is None


def test_the_first_decisions_are_appended_with_every_field(world):
    mapping = applied()
    entries = dp.read_ledger()
    assert [e["seq"] for e in entries] == list(range(1, 9))
    assert {e["record_id"] for e in entries} == set(mapping.values())
    first = entries[0]
    assert set(first) == dp._LEDGER_FIELDS
    assert first["schema_version"] == 1 and first["event"] == "decision"
    assert first["prev_hash"] == "0" * 64
    assert first["recorded_at"].endswith("+00:00")
    assert first["session_created_at"].endswith("+00:00")


def test_the_same_session_cannot_be_applied_twice(world):
    applied()
    refused("already in the ledger")
    fill("multi", "yes")                  # changed answers, same session
    refused("already in the ledger")


def test_a_second_session_appends_but_changes_nothing_earlier(world):
    applied()
    first = ledger().read_bytes()
    view, report = dp.reviewed_view(), dp.audit_report()
    retire()
    sample()
    fill("multi", "yes")
    dp.apply_audit(sheet())
    assert ledger().read_bytes().startswith(first)
    assert len(dp.read_ledger()) == 16
    assert dp.reviewed_view() == view     # the first decision stands
    later = dp.audit_report()
    assert later["n_sessions"] == 2
    assert later["confusion_prior_to_human"] \
        == report["confusion_prior_to_human"]


def test_a_correction_is_appended_and_the_original_stays(world):
    mapping = applied()
    rid = mapping["A001"]
    first = ledger().read_bytes()
    blind = dp.audit_report()
    one = dp.correct_audit_decision(rid, "multi", "yes", "misread it")
    two = dp.correct_audit_decision(rid, "unsure", "no", "second look")
    assert ledger().read_bytes().startswith(first)
    entries = dp.read_ledger()
    assert len(entries) == 10
    assert [e["event"] for e in entries[-2:]] == ["correction"] * 2
    assert two["supersedes"] == one["entry_hash"]
    found = {r.item.id: r for r in dp.reviewed_view()}[rid]
    assert (found.review, found.item.label_reasoning,
            found.item.label_retrieval) == ("unsure", None, "no")
    after = dp.audit_report()
    assert after["n_corrections"] == 2
    assert after["confusion_prior_to_human"] \
        == blind["confusion_prior_to_human"]      # first answers only


@pytest.mark.parametrize("args, match", [
    (("multi", "yes", " "), "needs a note"),
    (("medium", "yes", "why"), "must be one of"),
    (("multi", "", "why"), "must be one of"),
    (("skip", "yes", "why"), "must be one of"),
])
def test_a_bad_correction_is_refused(world, args, match):
    rid = applied()["A001"]
    refused(match, lambda: dp.correct_audit_decision(rid, *args))


def test_correcting_a_record_with_no_decision_is_refused(world):
    applied()
    refused("no decision", lambda: dp.correct_audit_decision(
        "never-reviewed", "multi", "yes", "why"))


@pytest.mark.parametrize("change, match", [
    ({"reasoning": "medium"}, "do not agree"),
    ({"retrieval": "maybe"}, "do not agree"),
    ({"status": "skipped"}, "do not agree"),
    ({"schema_version": 2}, "schema version"),
    ({"event": "delete"}, "unknown event"),
    ({"surplus": 1}, "missing or unknown"),
    ({"recorded_at": "2026-12-07T10:00:00"}, "timestamp"),
    ({"recorded_at": "2026-12-07T10:00:00+05:30"}, "timestamp"),
    ({"record_sha256": "abc"}, "not a SHA-256"),
    ({"record_id": ""}, "is empty"),
    ({"note": None}, "note is not text"),
    ({"supersedes": "0" * 64}, "cannot supersede"),
])
def test_an_invalid_entry_is_refused_even_with_a_good_chain(
        world, change, match):
    applied()
    entries = dp.read_ledger()
    entries[0].update(change)
    reseal(entries)
    refused(match, dp.read_ledger)


@pytest.mark.parametrize("field", sorted(dp._LEDGER_FIELDS))
def test_every_field_is_required(world, field):
    applied()
    entries = dp.read_ledger()
    reseal(entries)
    lines = ledger().read_text("utf-8").split("\n")
    entry = json.loads(lines[0])
    del entry[field]
    lines[0] = json.dumps(entry)
    ledger().write_text("\n".join(lines), encoding="utf-8")
    refused("missing or unknown", dp.read_ledger)


def test_two_decisions_for_one_record_in_one_session_are_refused(world):
    applied()
    entries = dp.read_ledger()
    entries.append(dict(entries[0]))
    reseal(entries)
    refused("two decisions", dp.read_ledger)


@pytest.mark.parametrize("damage, match", [
    (lambda t: t.replace('"simple"', '"multi"', 1), "hash chain"),
    (lambda t: "".join(t.splitlines(True)[1:]), "sequence number"),
    (lambda t: "".join(reversed(t.splitlines(True))), "sequence number"),
    (lambda t: t[:-5], "cut-off"),
    (lambda t: "not json\n" + t, "not JSON"),
    (lambda t: t + "\n", "not JSON"),
    (lambda t: t.replace('"seq": 1,', '"seq": 9, "seq": 1,', 1),
     "repeats a key"),
])
def test_a_damaged_ledger_is_detected(world, damage, match):
    applied()
    ledger().write_bytes(damage(ledger().read_text("utf-8"))
                         .encode("utf-8"))
    refused(match, dp.read_ledger)
    refused(match, dp.reviewed_view)
    retire()
    refused(match, lambda: (sample(), dp.apply_audit(sheet())))


def test_cutting_whole_lines_off_the_end_is_not_noticed(world):
    """A stated limit of the chain. Only a head hash kept elsewhere
    shows it."""
    applied()
    head = dp.audit_report()["ledger_head"]
    lines = ledger().read_bytes().splitlines(True)
    ledger().write_bytes(b"".join(lines[:-2]))
    report = dp.audit_report()
    assert report["ledger_entries"] == 6 and report["ledger_head"] != head


def test_a_lock_left_behind_blocks_writing(world):
    sample()
    lock = ledger().with_name(ledger().name + ".lock")
    lock.write_bytes(b"")
    refused("lock")
    assert lock.exists()                  # never removed automatically


def test_a_failed_write_leaves_the_old_ledger_and_no_lock(
        world, monkeypatch):
    applied()
    before = ledger().read_bytes()
    retire()
    sample()

    def fail(*_args):
        raise OSError("made-up disk failure")

    monkeypatch.setattr(dp.os, "replace", fail)
    with pytest.raises(OSError):
        dp.apply_audit(sheet())
    assert ledger().read_bytes() == before
    assert not ledger().with_name(ledger().name + ".lock").exists()


# ------------------------------------------- unsure, skip, reconstruction
def test_unsure_and_skipped_stay_distinct(world):
    mapping = applied(A001=("unsure", "unsure"), A002=("skip", "skip"),
                      A003=("multi", "unsure"), A004=("SKIP", " Skip "))
    status = {e["audit_id"]: e["status"] for e in dp.read_ledger()}
    assert [status[a] for a in ("A001", "A002", "A003", "A004", "A005")] \
        == ["unsure", "skipped", "unsure", "skipped", "labelled"]
    view = {r.item.id: r for r in dp.reviewed_view()}
    records = by_id(world)
    unsure, skipped = view[mapping["A001"]], view[mapping["A002"]]
    assert unsure.review == "unsure"
    assert unsure.item.label_reasoning is None
    assert unsure.item.label_retrieval is None
    assert skipped.review == "skipped"
    assert skipped.item == unlabelled(records[mapping["A002"]])
    assert view[mapping["A003"]].item.label_reasoning == "multi"
    report = dp.audit_report()
    assert report["n_skipped"] == 2
    assert report["n_unsure"] == {"reasoning": 1, "retrieval": 2}
    assert report["compared"] == {"reasoning": 5, "retrieval": 4}


@pytest.mark.parametrize("answers", [("skip", "no"), ("", ""),
                                     ("simple", "skip")])
def test_a_half_answered_row_is_not_accepted(world, answers):
    sample(A001=answers)
    refused("not finished")


def test_nothing_protected_changes_and_the_view_is_repeatable(world):
    before = frozen()
    rid = applied()["A001"]
    dp.correct_audit_decision(rid, "multi", "yes", "why")
    assert dp.reviewed_view() == dp.reviewed_view()
    dp.audit_report()
    assert frozen() == before


def test_the_view_depends_only_on_the_data_and_the_ledger(world, tmp_path):
    applied()
    view = dp.reviewed_view()
    copy = tmp_path / "copy_of_ledger.jsonl"
    copy.write_bytes(ledger().read_bytes())
    sheet().unlink()
    map_file().unlink()
    assert dp.reviewed_view(copy) == view
    originals = by_id(world)
    assert {r.item.split for r in view} == {"train", "tune"}
    for found in view:
        if found.review == "unreviewed":
            assert found.item == unlabelled(originals[found.item.id])
        else:
            assert found.item.label_source == "human_audit"
            assert found.item.text == originals[found.item.id].text


def test_review_sheets_are_not_touched(world, configure, tmp_path):
    sheets = {k: tmp_path / "review" / f"{k}.csv"
              for k in ("public", "handbook", "risk")}
    configure(REVIEW_SHEETS=sheets)
    sheets["risk"].parent.mkdir(parents=True)
    for name, path in sheets.items():
        path.write_text(f"synthetic {name}\n", encoding="utf-8")
    digest = dp.decisions_digest()
    applied()
    dp.reviewed_view()
    assert dp.decisions_digest() == digest


def test_the_command_line_uses_the_same_safe_path(world, capsys):
    before = frozen()
    assert dp.main(["audit-sample"]) == 0
    fill()
    assert dp.main(["apply-audit", str(sheet())]) == 0
    out = capsys.readouterr().out
    assert '"ledger_head"' in out and "Made-up question" not in out
    assert frozen() == before
    assert len(dp.read_ledger()) == 8


# ------------------------------------------- question-to-record binding
def edit_map(change):
    session = json.loads(map_file().read_text("utf-8"))
    change(session)
    map_file().write_text(json.dumps(session), encoding="utf-8")


def test_an_untouched_map_is_accepted(world):
    sample()
    assert dp.apply_audit(sheet())["n_audited"] == 8


@pytest.mark.parametrize("keys", [
    ("record_id", "split", "record_sha256"),   # records swapped
    ("question_sha256",),                      # questions swapped
])
def test_swapped_map_entries_are_refused(world, keys):
    """Without the check, an answer lands on the other record."""
    sample()

    def swap(session):
        first, second = session["items"]["A001"], session["items"]["A002"]
        for key in keys:
            first[key], second[key] = second[key], first[key]

    edit_map(swap)
    refused("different record|question text was changed")
    assert not ledger().exists()


def test_records_swapped_under_unchanged_questions_name_the_cause(world):
    sample()

    def swap(session):
        first, second = session["items"]["A001"], session["items"]["A002"]
        for key in ("record_id", "split", "record_sha256"):
            first[key], second[key] = second[key], first[key]

    edit_map(swap)
    refused("A001: .*different record")


def test_a_wrong_question_hash_is_refused_even_with_a_matching_sheet(world):
    """The sheet and the map agree with each other, but not with the
    record."""
    sample()
    rows = rows_of()
    for row in rows:
        if row["audit_id"] == "A001":
            row["question"] = "Some other question?"
    save(rows)
    edit_map(lambda s: s["items"]["A001"].update(
        question_sha256=dp._question_hash("Some other question?")))
    refused("different record")


@pytest.mark.parametrize("change", [
    lambda e: e.pop("question_sha256"),
    lambda e: e.update(question_sha256=None),
    lambda e: e.update(question_sha256=7),
    lambda e: e.update(record_id=["a list"]),
])
def test_a_missing_or_malformed_map_value_is_refused(world, change):
    sample()
    edit_map(lambda s: change(s["items"]["A001"]))
    refused("missing or invalid")


@pytest.mark.parametrize("value", ["", "abc", "0" * 64])
def test_a_question_hash_that_matches_nothing_is_refused(world, value):
    sample()
    edit_map(lambda s: s["items"]["A001"].update(question_sha256=value))
    refused("different record|question text was changed")


def test_a_question_starting_like_a_formula_still_binds(world):
    """The sheet shows such text with a leading apostrophe."""
    for name in ("train", "tune"):
        world[name] = [dataclasses.replace(i, text="=" + i.text)
                       for i in world[name]]
    write_world(world)
    sample()
    assert rows_of()[0]["question"].startswith("'=")
    assert dp.apply_audit(sheet())["n_audited"] == 8


def test_two_entries_for_one_record_are_refused(world):
    sample()
    edit_map(lambda s: s["items"].update(A002=dict(s["items"]["A001"])))
    refused("lists a record twice")


# ----------------------------------------------------------- sample size
def test_rows_cut_from_both_map_and_sheet_are_refused(world):
    sample()
    save(rows_of()[1:])
    first = json.loads(map_file().read_text("utf-8"))["items"]
    gone = sorted(set(first) - {r["audit_id"] for r in rows_of()})
    edit_map(lambda s: [s["items"].pop(aid) for aid in gone])
    refused("number of records")
    assert not ledger().exists()


@pytest.mark.parametrize("size", [7, 9, 0, "8", 8.0, None, True])
def test_a_wrong_sample_size_in_the_map_is_refused(world, size):
    sample()
    edit_map(lambda s: s.update(n=size))
    refused("number of records")


def test_a_map_without_a_sample_size_is_refused(world):
    sample()
    edit_map(lambda s: s.pop("n"))
    refused("missing or invalid")


# ----------------------------------------------------- overwrite guard
HEADER = "audit_id,question,human_reasoning,human_retrieval,notes"


@pytest.mark.parametrize("text", [
    HEADER.replace(",", ";") + "\nA001;Made up?;multi;yes;mine\n",
    HEADER.replace(",", "\t") + "\nA001\tMade up?\tmulti\tyes\t\n",
    "id,question,reasoning,retrieval,notes\nA001,Made up?,multi,yes,\n",
    "audit_id,question,notes\nA001,Made up?,mine\n",
    "audit_id,question,notes,human_reasoning,human_retrieval\n"
    "A001,Made up?,,multi,yes\n",
    HEADER + ",extra\nA001,Made up?,,,,mine\n",
    HEADER + '\nA001,"Made up?,multi,yes,\n',
    HEADER + "\nA001,Made up?\n",
    HEADER + "\nA001,Made up?,,,,mine\n",
    HEADER + "\nA001,Made up?,multi,,\n",
    HEADER + "\nA001,Made up?,,,only a note\n",
    "my own notes about the audit\n",
    "\x00\x00broken",
    HEADER + "\nA001,Made up? multi yes,,,\n",
    HEADER + "\nmulti,Made up?,,,\n",
    HEADER + '\nA001,"Made up?\nA002,Another?,multi,yes,",,,\n',
    HEADER + "\nA001,Made up?,,,\n",
    HEADER + "\n,,,,\n,,,,\nremember to check A003\n",
    HEADER + "\n,,,,,,multi\n",
    HEADER + '\n,,,,\n"half a quote\n',
], ids=["semicolons", "tabs", "renamed", "missing", "reordered",
        "extra-column", "open-quote", "short-row", "surplus-cell",
        "answer", "note", "not-a-sheet", "binary",
        "answer-in-question-cell", "answer-over-audit-id",
        "row-swallowed-by-quote", "sampled-sheet-without-map",
        "extra-row", "far-column", "late-open-quote"])
def test_a_sheet_that_may_hold_work_is_never_overwritten(world, text):
    sheet().parent.mkdir(parents=True)
    sheet().write_bytes(text.encode("utf-8"))
    for call in (lambda: dp.audit_sample(n=8), dp.write_audit_template):
        with pytest.raises(dp.AuditError, match="refusing to overwrite"):
            call()
    assert sheet().read_bytes() == text.encode("utf-8")
    assert not map_file().exists()


def test_a_utf16_sheet_is_never_overwritten(world):
    sheet().parent.mkdir(parents=True)
    body = (HEADER + "\nA001,Made up?,multi,yes,\n").encode("utf-16")
    sheet().write_bytes(body)
    refused("refusing to overwrite", lambda: dp.audit_sample(n=8))
    assert sheet().read_bytes() == body


@pytest.mark.parametrize("body", [
    b"", b"\n\n", b"\xef\xbb\xbf",
    HEADER.encode() + b"\n",
    b"\xef\xbb\xbf" + HEADER.encode() + b"\r\n,,,,\r\n,,,,\r\n",
    HEADER.encode() + b"\n ,  ,,,\n\n",
    HEADER.encode() + b"\n,,,,,,\n",
], ids=["empty", "blank-lines", "bom-only", "header-only", "excel-empty-rows",
        "spaces-only", "extra-empty-cells"])
def test_an_unused_sheet_may_be_replaced(world, body):
    sheet().parent.mkdir(parents=True)
    sheet().write_bytes(body)
    assert len(dp.audit_sample(n=8)) == 8
    assert len(rows_of()) == 8


# ------------------------------------------- the contract for training
def test_every_label_in_the_view_was_chosen_by_the_author(world):
    """Whatever trains on the view needs one rule: use a label only if
    it is not None. Old guesses must be unreachable through it."""
    mapping = applied(A001=("skip", "skip"), A002=("unsure", "unsure"),
                      A003=("unsure", "yes"), A004=("multi", "unsure"))
    answers = {mapping[e["audit_id"]]: e for e in dp.read_ledger()}
    view = dp.reviewed_view()
    assert {r.review for r in view} == {"reviewed", "unsure", "skipped",
                                        "unreviewed"}
    for found in view:
        entry = answers.get(found.item.id)
        for name in ("reasoning", "retrieval"):
            label = getattr(found.item, f"label_{name}")
            if label is not None:
                assert entry is not None and entry[name] == label
                assert found.item.label_source == "human_audit"
        if found.review in ("skipped", "unreviewed"):
            assert (found.item.label_reasoning,
                    found.item.label_retrieval,
                    found.item.label_source) == (None, None, None)
    originals = by_id(world)                 # the files keep the guesses
    pool = dp.load_audit_pool()
    assert all(pool.items[k] == originals[k] for k in pool.items)
    assert all(i.label_reasoning for i in pool.items.values())


# ------------------------------------------------- the map is never replaced
def session_files():
    return {p.name: p.read_bytes()
            for p in Path(config.AUDIT_DIR).iterdir()}


@pytest.mark.parametrize("state", ["blank", "filled", "renamed", "deleted"])
@pytest.mark.parametrize("again", [{}, {"seed": 6}, {"n": 4}],
                         ids=["same", "other-seed", "other-size"])
def test_sampling_again_never_replaces_a_session(world, state, again):
    dp.audit_sample(n=8)
    if state != "blank":
        fill()
    if state == "renamed":
        sheet().rename(sheet().with_name("my_answers.csv"))
    if state == "deleted":
        sheet().unlink()
    before = session_files()
    refused("audit_map.json already exists",
            lambda: dp.audit_sample(**{"n": 8, **again}))
    assert session_files() == before


@pytest.mark.parametrize("body", [b"", b"{", b"not a map"])
def test_even_a_damaged_map_is_preserved(world, body):
    map_file().parent.mkdir(parents=True)
    map_file().write_bytes(body)
    refused("audit_map.json already exists", lambda: dp.audit_sample(n=8))
    assert session_files() == {"audit_map.json": body}


def test_a_renamed_filled_sheet_still_matches_its_map(world):
    mapping = sample()
    kept = sheet().with_name("my_answers.csv")
    sheet().rename(kept)
    refused("already exists", lambda: dp.audit_sample(n=8, seed=6))
    dp.apply_audit(kept)
    assert {e["audit_id"]: e["record_id"]
            for e in dp.read_ledger()} == mapping


def move_session(folder):
    folder.mkdir()
    for path in (sheet(), map_file()):
        path.rename(folder / path.name)


def test_moving_both_files_allows_a_new_session(world, tmp_path):
    mapping = sample()
    old = tmp_path / "session_1"
    move_session(old)
    assert dp.audit_sample(n=8, seed=6) != mapping
    dp.apply_audit(old / "audit.csv")        # still tied to its own map
    assert {e["audit_id"]: e["record_id"]
            for e in dp.read_ledger()} == mapping


def test_an_old_sheet_is_refused_by_a_different_session(world, tmp_path):
    sample()
    old = tmp_path / "session_1"
    move_session(old)
    dp.audit_sample(n=8, seed=6)
    sheet().write_bytes((old / "audit.csv").read_bytes())
    refused("question text was changed|unknown audit_id")
    assert not ledger().exists()
