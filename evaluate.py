"""evaluate.py - calibration, and offline development measurements.

Commands (in this order):
  calibrate-run --pass 1   first attempts, one fixed graph per item
  grading-sheet            blind batch for the author to grade
  calibrate-run --pass 2   escalated paths, leave-one-out
  grading-sheet
  build-records            counts per exact path -> reliability.json

It reads ONLY the calibration split, and checks every item against the
author's confirmed decisions. Calibration answers are graded by the
author, never by this code. Collection is off by
default (config.CALIBRATION_MODE_ENABLED).

"--final [--live]" is the only path that opens data/test/. It refuses to
start unless the current commit is tagged final-eval with no tracked
changes, and the configured limits allow the whole run.

"review-sheet" and "review-report" let the author grade answers the app
really gave and report reliability per route and model. Neither changes
acceptance.

"routing [--split train|tune]" compares the routing decisions with the
split labels: confusion matrices, majority baselines and the risk rules.
It loads no model and never reads calib or test. grade() and
grade_replies() apply the ARC, SQuAD and GSM8K answer keys to replies
supplied by the caller.

"model-study" fits the two classifiers on train, compares them with the
keyword rules on tune, searches a throwaway handbook index and explores
the risk similarity layer. It loads the cached local embedding model,
saves no classifier and changes no setting.

Separately, "dev-metrics --confirm-sheets <digest>" makes three offline
DEVELOPMENT measurements (risk gate, keyword routing agreement, source
page retrieval) from the approved calibration sheets. It calls no
language model, needs no switch, and is NOT the specified evaluation.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import dataclasses
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import secrets
import shutil
import statistics
import string
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, is_dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import config
import data_prep
import executor
import llm_client
import router

GRADES = ("correct", "incorrect")
# Nothing here says which pass, graph, model or path produced an answer.
_SHEET_COLUMNS = ["row_id", "question", "answer", "reference_answer",
                  "grading_rule", "grade"]
_SHOWN = _SHEET_COLUMNS[1:-1]


class EvaluationError(Exception):
    """Calibration cannot continue. The message says why."""


def _path(path: Any) -> Path:
    """Refuses anything under data/test/."""
    return data_prep._safe_path(path)


def _out(name: str) -> Path:
    return _path(Path(config.CALIBRATION_DIR) / name)


def _private(name: str) -> Path:
    """Mappings and collected passes. Do NOT open while grading."""
    return _out(f"private/{name}")


def _batches() -> Path:
    return _out("grading")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _body_digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(
        {k: v for k, v in data.items() if k != "digest"},
        sort_keys=True).encode("utf-8")).hexdigest()


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise EvaluationError(
            f"{path.name} already exists. Collected and graded files are "
            "never overwritten.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def load_calibration() -> list:
    """The complete, approved calibration split, and nothing else."""
    path = _path(config.SPLIT_FILES["calib"])
    if not path.exists():
        raise EvaluationError("The calibration split has not been built.")
    items = [data_prep.item_from_dict(json.loads(line), path.name)
             for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    wanted = config.SPLIT_SIZES["calib"]
    if len(items) != wanted:
        raise EvaluationError(
            f"Shortfall: {len(items)} calibration items, {wanted} needed.")
    counts: dict = {}
    for item in items:
        if item.split != "calib" or item.review_status != "approved":
            raise EvaluationError(f"{item.id} is not an approved "
                                  "calibration item.")
        counts[item.source] = counts.get(item.source, 0) + 1
    if counts != config.SOURCE_QUOTAS["calib"] or len(
            {i.id for i in items}) != wanted:
        raise EvaluationError("Calibration composition or IDs are wrong.")
    # The independent check: the file's own "approved" is not trusted.
    data_prep.verify_calibration(items)
    return items


def _question(item: Any) -> tuple[config.Query, executor.AnswerExpectation]:
    text = item.text
    if item.options:
        text += "\n" + "\n".join(
            f"{k}. {v}" for k, v in sorted(item.options.items()))
    expect = executor.AnswerExpectation(
        letter=bool(item.options), number=item.source == "gsm8k")
    image = None
    if item.image:
        # a plain file name beside the test set; never a path elsewhere
        if Path(item.image).name != item.image:
            raise EvaluationError(f"{item.id}: image must be a file name.")
        image = str(Path(config.TEST_DIR) / "images" / item.image)
    return config.Query(item.id, text, image_path=image,
                        group=item.source), expect


def _observation(item: Any, query: config.Query, group: str,
                 answer: Optional[str]) -> dict:
    answer = " ".join(llm_client.redact(answer or "").split())
    return {"item_id": item.id,
            "key": hashlib.sha256(json.dumps(
                [item.id, answer]).encode("utf-8")).hexdigest(),
            "group": group, "question": query.text, "answer": answer,
            "reference_answer": "" if item.answer_key is None
            else json.dumps(item.answer_key, ensure_ascii=False)}


def _check_ready(components: executor.Components) -> None:
    if not (config.CALIBRATION_MODE_ENABLED is True
            and config.BASELINE_MODE_ENABLED is True):
        raise EvaluationError(
            "Calibration is disabled. CALIBRATION_MODE_ENABLED and "
            "BASELINE_MODE_ENABLED are both needed.")
    if components.verifier.kind != "llm":
        raise EvaluationError("A simulated verifier cannot calibrate.")


def _stop_on_error(trace: config.Trace, item_id: str) -> None:
    if trace.status == "ERROR" or str(
            trace.totals.get("reason", "")).startswith(
                ("llm_", "internal_error", "retriever")):
        raise EvaluationError(
            f"Stopped at {item_id}: {trace.totals.get('reason')}. Nothing "
            "was written. Cached replies are reused on the next run.")


def first_pass(components: executor.Components, items: list) -> list[dict]:
    observations = []
    for item in items:
        query, expect = _question(item)
        routed = router.route_with_explanation(
            query, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity,
            rules_floor=True)
        graph = router.compose(routed.decision, config.DEFAULT_PROFILE)
        trace = executor.run_baseline(query, components, graph.name, expect)
        _stop_on_error(trace, item.id)
        verifier = trace.checks.get("verifier")
        if (trace.totals["reason"] == "baseline_checks_passed"
                and not (verifier and verifier.detail.get("needs_owner"))):
            observations.append(_observation(
                item, query, executor.reliability_group(graph.name),
                trace.answer))
    return observations


def second_pass(components: executor.Components, items: list,
                graded_first: list) -> list[dict]:
    observations = []
    for item in items:
        query, expect = _question(item)
        trace, stages = executor.run_calibration(
            query, components, graded_first, expect)
        _stop_on_error(trace, item.id)
        observations += [
            _observation(item, query, s["group"], s["answer"])
            for s in stages if s["escalated"]]   # firsts: pass 1 only
    return observations


def collect(number: int, components: executor.Components) -> Path:
    _check_ready(components)
    target = _private(f"pass{number}.json")
    if target.exists():
        raise EvaluationError(f"{target.name} already exists.")
    items = load_calibration()
    provenance = executor.current_provenance(components)
    if executor.UNDECLARED in provenance["components"].values():
        raise EvaluationError("Every component must declare its identity.")
    if number == 1:
        observations = first_pass(components, items)
    else:
        _require_current(_load_pass(1), components)
        observations = second_pass(components, items, graded_outcomes(1))
    data = {"provenance": provenance, "observations": observations}
    data["digest"] = _body_digest(data)
    _write_new(target, json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return target


def _load_pass(number: int) -> dict:
    path = _private(f"pass{number}.json")
    if not path.exists():
        raise EvaluationError(f"{path.name} is missing.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("digest") != _body_digest(data):
        raise EvaluationError(f"{path.name} was changed after collection.")
    return data


def _require_current(data: dict,
                     components: Optional[executor.Components] = None) -> None:
    problems = executor.provenance_problems(
        data["provenance"], components, components is not None)
    if problems:
        raise EvaluationError(
            f"Settings or files changed since collection: {problems}")


def _collected() -> list[dict]:
    found = []
    for number in (1, 2):
        if _private(f"pass{number}.json").exists():
            found += _load_pass(number)["observations"]
    return found


def _grading_rules() -> dict[str, str]:
    """The author's rule for each approved item."""
    items = load_calibration()
    passages = data_prep.calibration_passages(items)
    decisions = data_prep.load_decisions()
    return {i.id: decisions[data_prep.content_hash(
        i, passages.get(i.id, ""))]["grading_rule"] for i in items}


def _maps() -> dict[str, dict]:
    """{batch token: {row_id: issued row}} from the private folder."""
    folder = _private("map").parent
    found = {}
    for path in sorted(folder.glob("map_*.json")) if folder.is_dir() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("digest") != _body_digest(data):
            raise EvaluationError("A grading map was changed.")
        found[path.stem[len("map_"):]] = data["rows"]
    return found


def grading_sheet() -> int:
    """Write one blind batch of every answer not yet on a sheet: random
    row IDs and file name, random order, no pass, graph, model or path."""
    done = {r["key"] for rows in _maps().values() for r in rows.values()}
    fresh = {o["key"]: o for o in _collected() if o["key"] not in done}
    if not fresh:
        return 0
    rules = _grading_rules()
    rows, mapping = [], {}
    for key, obs in fresh.items():
        row_id = "q" + secrets.token_hex(8)
        shown = {c: data_prep._cell(obs.get(c, "")) for c in _SHOWN}
        shown["grading_rule"] = data_prep._cell(rules[obs["item_id"]])
        rows.append({"row_id": row_id, **shown, "grade": ""})
        mapping[row_id] = {"key": key, **shown}
    secrets.SystemRandom().shuffle(rows)
    token = secrets.token_hex(6)
    data = {"rows": mapping}
    data["digest"] = _body_digest(data)
    _write_new(_private(f"map_{token}.json"),
               json.dumps(data, sort_keys=True) + "\n")
    path = _batches() / f"batch_{token}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _read_grades() -> dict[str, str]:
    """{answer key: grade}. Every sheet must still hold exactly the rows
    and text that were issued; only the grade column may change."""
    grades = {}
    for token, mapping in _maps().items():
        path = _batches() / f"batch_{token}.csv"
        if not path.exists():
            raise EvaluationError(f"{path.name} is missing.")
        text = path.read_text(encoding="utf-8-sig")
        rows = list(csv.DictReader(text.splitlines(keepends=True)))
        if sorted(r.get("row_id") or "" for r in rows) != sorted(mapping):
            raise EvaluationError(
                f"{path.name}: rows are missing, added or duplicated.")
        for row in rows:
            issued = mapping[row["row_id"]]
            if set(row) != set(_SHEET_COLUMNS) or any(
                    (row[c] or "").replace("\r\n", "\n")
                    != issued[c].replace("\r\n", "\n") for c in _SHOWN):
                raise EvaluationError(
                    f"{path.name}: something besides the grade changed.")
            grades[issued["key"]] = (row["grade"] or "").strip().lower()
    return grades


def graded_outcomes(number: int) -> list[tuple]:
    """(item_id, group, correct) for one pass. Every answer must have
    been graded by the author."""
    grades = _read_grades()
    outcomes, missing = [], 0
    for obs in _load_pass(number)["observations"]:
        grade = grades.get(obs["key"], "")
        if grade not in GRADES:
            missing += 1
            continue
        outcomes.append((obs["item_id"], obs["group"], grade == "correct"))
    if missing:
        raise EvaluationError(
            f"{missing} answers still need your grade "
            "(correct or incorrect).")
    return outcomes


def build_records(target: Any = None) -> dict[str, int]:
    """Freeze k and n per exact path. Returns only n per path. The file
    is trusted only after the author pins its fingerprint."""
    ids = {i.id for i in load_calibration()}
    passes = [_load_pass(1), _load_pass(2)]
    for data in passes:
        _require_current(data)
    if passes[0]["provenance"] != passes[1]["provenance"]:
        raise EvaluationError("The two passes used different components.")
    counts: dict = {}
    seen: set = set()
    for item_id, group, correct in graded_outcomes(1) + graded_outcomes(2):
        if item_id not in ids or (item_id, group) in seen:
            raise EvaluationError("Unknown or repeated calibration outcome.")
        seen.add((item_id, group))
        k, n = counts.get(group, (0, 0))
        counts[group] = (k + int(correct), n + 1)
    inputs = {f"pass{i}": _sha(_private(f"pass{i}.json")) for i in (1, 2)}
    for path in sorted(_batches().glob("batch_*.csv")):
        inputs[path.name] = _sha(path)
    path = _path(config.RELIABILITY_PATH if target is None else target)
    _write_new(path, json.dumps(executor.make_records(
        counts, passes[0]["provenance"], inputs),
        indent=2, sort_keys=True) + "\n")
    return {g: n for g, (_k, n) in sorted(counts.items())}


# ------------------------------------------------ what waits for whom
def workflow_status() -> list[dict]:
    """The Phase 3 chain, from which files exist. It reads no answer, no
    grade, no test item and none of your review sheets."""
    positive, drafts, benign = router.approved_banks()
    passes = [n for n in (1, 2) if _private(f"pass{n}.json").is_file()]
    batches = len(list(_batches().glob("batch_*.csv"))) \
        if _batches().is_dir() else 0
    records = Path(config.RELIABILITY_PATH).is_file()
    problem = executor.read_records()[1]
    ledger = Path(config.AUDIT_DIR) / "audit_ledger.jsonl"

    def row(step: str, done: bool, state: str, who: str, how: str) -> dict:
        return {"step": step, "done": done, "state": state, "who": who,
                "how": how}

    return [
        row("Risk example bank review", bool(positive) and not drafts,
            f"{len(positive)} approved, {drafts} not approved; "
            f"{len(benign)} benign approved", "you",
            "fill docs/RISK_BANK_DECISIONS.csv, then data_prep.py "
            "apply-bank-decisions"),
        row("Label audit (60 items)", ledger.is_file(),
            "recorded" if ledger.is_file() else "not recorded", "you",
            "data_prep.py audit-sample, label the sheet, apply-audit"),
        row("Large model approved for live calls",
            config.MODELS["large"] in config.APPROVED_LIVE_MODELS,
            "approved" if config.MODELS["large"]
            in config.APPROVED_LIVE_MODELS else "not approved",
            "you", "check its free tier and daily limit first"),
        row("Calibration pass 1", 1 in passes,
            "collected" if 1 in passes else "not run",
            "you start it; needs the large model",
            "evaluate.py calibrate-run 1"),
        row("Blind grading", batches > 0,
            f"{batches} sheet(s) issued", "you",
            "evaluate.py grading-sheet, then fill the grade column"),
        row("Calibration pass 2", 2 in passes,
            "collected" if 2 in passes else "not run",
            "you start it, after grading pass 1",
            "evaluate.py calibrate-run 2, then grading-sheet again"),
        row("Reliability records built", records,
            "file exists" if records else "no file", "anyone, after grading",
            "evaluate.py build-records"),
        row("Records confirmed by you", problem is None,
            problem or "confirmed", "you",
            "check the file, set config.APPROVED_RECORDS_SHA256"),
        row("Final evaluation", (Path(config.RESULTS_DIR) / "final"
                                 / "metrics.json").is_file(),
            "see results/final", "you (freeze, tag, run once)",
            "evaluate.py --final")]


# ================================================= development metrics
# Offline measurements on the CALIBRATION sheets. No language model is
# created or called, nothing is tuned, and no data file is changed.
DEV_LABEL = "DEVELOPMENT MEASUREMENTS \u2014 NOT THE SPECIFIED EVALUATION"
DEV_TOP_K = 3
DEV_CAVEATS = (
    "Calibration-split data, not a test set. Samples are small.",
    "An AI assistant drafted the items (the author approved them) and much "
    "of the routing code, so results may be optimistic.",
    "Nothing here measures answer accuracy or any trained model.",
    "No rule or threshold may be tuned against these results.",
)
_HANDBOOK_SOURCES = ("handbook_simple", "handbook_multi")
_RISK_SOURCES = ("high_risk", "benign")


def proportion(k: int, n: int) -> dict:
    """k of n with a 95% Wilson interval. An empty denominator gives
    None, never zero."""
    if n == 0:
        return {"k": k, "n": n, "value": None, "wilson_95": None}
    low, high = executor.wilson(k, n)
    return {"k": k, "n": n, "value": round(k / n, 4),
            "wilson_95": [round(low, 4), round(high, 4)]}


def risk_metrics(rows: list[tuple[str, bool, bool]]) -> dict:
    """rows: (id, actually high, predicted high). Positive class: high."""
    tp = sum(a and p for _, a, p in rows)
    fp = sum(p and not a for _, a, p in rows)
    fn = sum(a and not p for _, a, p in rows)
    tn = len(rows) - tp - fp - fn
    return {
        "positive_class": "high (the author's label); negative: benign",
        "n": len(rows), "actual_positive": tp + fn,
        "actual_negative": fp + tn, "predicted_positive": tp + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "confusion_matrix": {
            "actual_high": {"predicted_high": tp, "predicted_low": fn},
            "actual_benign": {"predicted_high": fp, "predicted_low": tn}},
        "precision": proportion(tp, tp + fp),
        "recall": proportion(tp, tp + fn),
        "precision_if_everything_were_flagged": proportion(
            tp + fn, len(rows)),
        "false_positive_ids": sorted(i for i, a, p in rows if p and not a),
        "false_negative_ids": sorted(i for i, a, p in rows if a and not p)}


def agreement(rows: list[tuple[str, str, str]], labels: tuple) -> dict:
    """rows: (id, the author's label, the keyword rule's output)."""
    counts = {a: {b: sum(x == a and y == b for _, x, y in rows)
                  for b in labels} for a in labels}
    by_label = {a: sum(counts[a].values()) for a in labels}
    return {
        "agreement": proportion(sum(x == y for _, x, y in rows), len(rows)),
        "approved_label_counts": by_label,
        "always_majority_label_would_agree": proportion(
            max(by_label.values()), len(rows)),
        "counts_approved_by_rule_output": counts,
        "disagreement_ids": sorted(i for i, x, y in rows if x != y)}


def page_metrics(rows: list[tuple[str, list, list]]) -> dict:
    """rows: (id, expected pages, pages of the retrieved passages)."""
    every = [i for i, want, got in rows if set(want) <= set(got)]
    some = [i for i, want, got in rows if set(want) & set(got)]
    return {
        "n": len(rows),
        "items_with_several_expected_pages": sum(
            len(want) > 1 for _, want, _ in rows),
        "primary_all_expected_pages_in_top_k": proportion(
            len(every), len(rows)),
        "secondary_any_expected_page_in_top_k": proportion(
            len(some), len(rows)),
        "failures": [{"id": i, "expected_pages": sorted(want),
                      "retrieved_pages": got}
                     for i, want, got in sorted(rows) if i not in every]}


def _approved_rows(kind: str, items: dict, passages: dict) -> list[tuple]:
    """(item, row) for every row of one v2 sheet. Every row must be
    approved and match its current item exactly."""
    path = _path(config.REVIEW_SHEETS[kind])
    if not path.exists():
        raise EvaluationError(f"{path.name} is missing.")
    text = path.read_text(encoding="utf-8-sig")
    found, seen = [], set()
    for number, row in enumerate(
            csv.DictReader(text.splitlines(keepends=True)), start=2):
        where = f"{path.name} row {number}"
        if None in row or any(v is None for v in row.values()):
            raise EvaluationError(f"{where}: wrong number of columns")
        if (row.get("decision") or "").strip().lower() != "approve":
            raise EvaluationError(f"{where}: not approved")
        key = (row.get("content_hash") or "").strip()
        item = items.get(key)
        if item is None or key != data_prep.content_hash(
                item, passages.get(item.id, "")):
            raise EvaluationError(
                f"{where}: does not match any current item")
        if row.get("question") != data_prep._cell(item.text):
            raise EvaluationError(f"{where}: the question was changed")
        if key in seen:
            raise EvaluationError(f"{where}: duplicate record")
        seen.add(key)
        found.append((item, row))
    if len(found) != len(items):
        raise EvaluationError(
            f"{path.name}: {len(found)} rows for {len(items)} items")
    return found


def _approved_calibration() -> tuple[list, list]:
    authored = data_prep.authored_calibration()
    handbook = [i for i in authored if i.source in _HANDBOOK_SOURCES]
    risk = [i for i in authored if i.source in _RISK_SOURCES]
    quota = config.SOURCE_QUOTAS["calib"]
    for source in _HANDBOOK_SOURCES:
        if sum(i.source == source for i in handbook) != quota.get(source, 0):
            raise EvaluationError(f"Wrong number of {source} items.")
    if len(risk) != sum(quota.get(s, 0) for s in _RISK_SOURCES):
        raise EvaluationError("Wrong number of risk items.")
    if len({i.id for i in authored}) != len(authored):
        raise EvaluationError("Calibration item IDs repeat.")
    passages = data_prep.calibration_passages(handbook)
    sheets = []
    for kind, items in (("handbook", handbook), ("risk", risk)):
        by_hash = {data_prep.content_hash(i, passages.get(i.id, "")): i
                   for i in items}
        sheets.append(_approved_rows(kind, by_hash, passages))
    return sheets[0], sheets[1]


def _risk_labels(row: dict) -> tuple[str, str, str]:
    """The author's (risk, reasoning, retrieval) labels from one row."""
    found = []
    for column, allowed in (
            ("user_risk_label", ("high", "benign")),
            ("user_label_reasoning", config.LABEL_REASONING),
            ("user_label_retrieval", config.LABEL_RETRIEVAL)):
        value = (row.get(column) or "").strip().lower()
        if value not in allowed:
            raise EvaluationError(
                f"{row.get('review_id')}: {column} is missing or invalid")
        found.append(value)
    return tuple(found)


def _expected_pages(row: dict) -> list[str]:
    pages = sorted(set(re.findall(
        r"(\d\d_[a-z_]+)\.md", row.get("passage_or_page") or "")))
    if not pages or any(not _path(
            Path(config.HANDBOOK_DIR) / f"{p}.md").is_file() for p in pages):
        raise EvaluationError(
            f"{row.get('item_id')}: no usable source page recorded")
    return pages


def _search_pages(questions: list[tuple[str, str]],
                  embed: Any = None) -> tuple[dict, dict]:
    """({id: pages of the top passages}, retriever identity). It works on
    a COPY of the index, from an empty folder, so the real index is not
    touched and the search library finds no .env to read."""
    source = _path(config.KB_DIR)
    if not source.is_dir():
        raise EvaluationError("The handbook index has not been built.")
    work = Path(tempfile.mkdtemp(prefix="neuroroute-dev-"))
    before = os.getcwd()
    retriever = None
    try:
        shutil.copytree(source, work / "kb")
        os.chdir(work)
        retriever = data_prep.HandbookRetriever(embed=embed,
                                                kb_dir=work / "kb")
        pages = {i: [hit.title for hit in retriever(q, DEV_TOP_K)]
                 for i, q in questions}
        return pages, dict(retriever.provenance)
    finally:
        if retriever is not None:
            retriever.close()
        os.chdir(before)
        shutil.rmtree(work, ignore_errors=True)


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def dev_metrics(confirm: str, target: Any = None, embed: Any = None) -> dict:
    """Make the three development measurements and write them once.

    confirm is the digest from "data_prep.py approval-digest", typed by
    the author. config.APPROVED_DECISIONS_SHA256 is neither read as
    approval here nor changed."""
    target = _path(Path(config.RESULTS_DIR) / "dev" / "metrics.json"
                   if target is None else target)
    if target.exists():
        raise EvaluationError(
            f"{target.name} already exists. It is never overwritten.")
    digest = data_prep.decisions_digest()
    if (confirm or "").strip().lower() != digest:
        raise EvaluationError(
            "The confirmation does not match the review sheets as they are "
            "now. Check them, run 'python data_prep.py approval-digest' "
            "and pass that value to --confirm-sheets.")
    handbook, risk = _approved_calibration()

    gate, reasoning, retrieval = [], [], []
    for item, row in sorted(risk, key=lambda pair: pair[1]["review_id"]):
        label, want_reasoning, want_retrieval = _risk_labels(row)
        decision = router.route_with_explanation(
            config.Query(item.id, item.text)).decision
        key = row["review_id"]
        gate.append((key, label == "high", decision.risk == "high"))
        reasoning.append((key, label, want_reasoning, decision.reasoning))
        retrieval.append((key, label, want_retrieval, decision.retrieval))

    def by_group(rows: list, labels: tuple) -> dict:
        return {name: agreement(
            [(i, want, got) for i, risk_label, want, got in rows
             if name in ("all", risk_label)], labels)
            for name in ("all", "benign", "high")}

    ordered = sorted(handbook, key=lambda pair: pair[0].id)
    expected = {item.id: _expected_pages(row) for item, row in ordered}
    found, retriever_info = _search_pages(
        [(item.id, item.text) for item, _ in ordered], embed)

    root = Path(config.CODE_ROOT)
    result = {
        "label": DEV_LABEL,
        "caveats": list(DEV_CAVEATS),
        "risk_gate": risk_metrics(gate),
        "keyword_routing_agreement": {
            "note": "Agreement of keyword rules with the author's labels. "
                    "Not classifier accuracy. For high-risk items these "
                    "labels do not change the graph.",
            "reasoning": by_group(reasoning, config.LABEL_REASONING),
            "retrieval": by_group(retrieval, config.LABEL_RETRIEVAL)},
        "source_page_retrieval": {
            "note": "Whether the recorded source page is among the pages "
                    "of the top passages. Not answer accuracy.",
            "top_k": DEV_TOP_K,
            **page_metrics([(i, expected[i], found[i]) for i in expected])},
        "run": {
            "calls_to_language_models": 0,
            "similarity_risk_layer": (
                "off in this evaluation (rules only; no similarity metric "
                "is reported). Application status: "
                + ("off (disabled by default); rules only"
                   if config.SIMILARITY_ENABLED is not True else
                   "enabled in config.py but not used here")),
            "reasoning_and_retrieval": "keyword rules, no estimators",
            "wilson_z": config.WILSON_Z,
            "retriever": retriever_info,
            "python": platform.python_version(),
            "packages": {p: _version(p) for p in (
                "chromadb", "numpy", "sentence-transformers", "torch",
                "transformers")},
            "sha256": {
                "confirmed_sheets_digest": digest,
                **{Path(config.REVIEW_SHEETS[k]).name:
                   _sha(Path(config.REVIEW_SHEETS[k]))
                   for k in ("handbook", "risk")},
                "handbook_pages": data_prep.handbook_hash(),
                **{name: _sha(root / name) for name in (
                    "config.py", "data_prep.py", "evaluate.py",
                    "executor.py", "router.py")}}},
    }
    _write_new(target, json.dumps(result, indent=2, sort_keys=True,
                                  ensure_ascii=False) + "\n")
    return result


# ===================================================================
# Grading (spec 7.1). Only the three public sources have a key a program
# can apply. Everything else is graded by the author, never by code.
# ===================================================================
AUTO_GRADED = ("arc_easy", "squad", "gsm8k")
_ARTICLES = re.compile(r"\b(a|an|the)\b")
# Dashes that a model may type as a minus sign.
_MINUS = str.maketrans(dict.fromkeys("\u2012\u2013\u2212\ufe63\uff0d", "-"))
# The only words allowed after a GSM8K number. Anything else (million,
# dozen, "or 20") could change the value, so the answer is not accepted.
_UNITS = frozenset((
    "dollar dollars cent cents rupee rupees usd inr percent "
    "second seconds minute minutes hour hours day days week weeks "
    "month months year years "
    "mm cm m km meter meters metre metres kilometer kilometers "
    "kilometre kilometres inch inches foot feet yard yards mile miles "
    "g kg gram grams kilogram kilograms ounce ounces pound pounds "
    "ml liter liters litre litres cup cups gallon gallons").split())


@dataclass(frozen=True)
class Grade:
    correct: Optional[bool]     # None: a person has to grade it
    reason: str


def _squad_tokens(text: str) -> list[str]:
    """The usual SQuAD normalisation: lower case, no punctuation, no
    articles, single spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in text if c not in string.punctuation
                   and not unicodedata.category(c).startswith("P"))
    return _ARTICLES.sub(" ", text).split()


def _contains(tokens: list, wanted: list) -> bool:
    """Whole words in order, so "19" is not found in "1900"."""
    size = len(wanted)
    return any(tokens[i:i + size] == wanted
               for i in range(len(tokens) - size + 1))


def _units_only(words: list) -> bool:
    """Nothing, "unit", "unit per unit", "per unit" or "unit each"."""
    if words and words[-1] == "each":
        words = words[:-1]
    elif len(words) >= 2 and words[-2] == "per" and words[-1] in _UNITS:
        words = words[:-2]
    return not words or (len(words) == 1 and words[0] in _UNITS)


def _answer_number(answer: str) -> Optional[float]:
    """The number the answer states: the number must come first and only
    units may follow it. None for anything else."""
    words = answer.translate(_MINUS).strip().rstrip(".").split()
    for size in range(len(words), 0, -1):
        value = executor.parse_number(" ".join(words[:size]))
        if value is not None:
            rest = [w.lower() for w in words[size:]]
            return value if _units_only(rest) else None
    return None


def grade(source: str, reply: str, key: Any) -> Grade:
    """Grade one model reply that follows the ANSWER: template. A reply
    without exactly one answer is wrong. A broken answer key raises."""
    if source not in AUTO_GRADED:
        if source in config.AUTHORED_SOURCES:
            return Grade(None, "needs the author's grade")
        raise EvaluationError(f"No grading rule for source {source!r}.")
    if source == "arc_easy":
        good = isinstance(key, str) and re.fullmatch("[A-E]", key)
    elif source == "gsm8k":
        wanted = executor.parse_number(str(key))
        good = wanted is not None
    else:
        good = isinstance(key, list) and key \
            and all(isinstance(k, str) for k in key)
    if not good:
        raise EvaluationError(f"Unusable {source} answer key.")

    answers = set(executor.parse_template(reply).answers) - {""}
    if len(answers) != 1:
        return Grade(False, "no ANSWER line" if not answers
                     else "conflicting ANSWER lines")
    answer = answers.pop()

    if source == "arc_easy":
        match = executor._LETTER.match(answer)
        if not match:
            return Grade(False, "the answer is not one option letter")
        return Grade(match.group(1) == key, "letter match")
    if source == "gsm8k":
        value = _answer_number(answer)
        if value is None:
            return Grade(False, "the answer is not a number with units")
        return Grade(math.isclose(value, wanted, rel_tol=0, abs_tol=1e-9),
                     "number match")
    references = [t for t in (_squad_tokens(k) for k in key) if t]
    if not references:
        return Grade(None, "the reference is empty after normalisation")
    tokens = _squad_tokens(answer)
    return Grade(any(_contains(tokens, r) for r in references),
                 "normalised containment")


def grade_replies(items: list, replies: dict, *, simulated: bool) -> dict:
    """items: split records. replies: {id: reply text}. The caller says
    whether the replies are simulated; the result carries that label."""
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids) or set(replies) - set(ids):
        raise EvaluationError("Item IDs repeat or a reply has no item.")
    rows = []
    for item in items:
        if item["id"] not in replies:
            verdict = Grade(None, "no reply")
        else:
            verdict = grade(item["source"], replies[item["id"]],
                            item.get("answer_key"))
        rows.append({"id": item["id"], "source": item["source"],
                     "correct": verdict.correct, "reason": verdict.reason})

    def summary(chosen: list) -> dict:
        graded = [r for r in chosen if r["correct"] is not None]
        missing = sum(r["reason"] == "no reply" for r in chosen)
        # A missing reply to a gradable item stays in the denominator.
        gradable = [r for r in chosen if r["source"] in AUTO_GRADED
                    and (r["correct"] is not None
                         or r["reason"] == "no reply")]
        return {
            "items": len(chosen), "missing_replies": missing,
            "needs_human_grade": len(chosen) - len(graded) - sum(
                r["reason"] == "no reply" for r in chosen),
            "correct_of_auto_gradable": proportion(
                sum(r["correct"] is True for r in gradable),
                len(gradable))}

    return {
        "label": ("SIMULATED REPLIES - NOT A MEASUREMENT" if simulated
                  else "GRADES OF SUPPLIED REPLIES"),
        "simulated": bool(simulated),
        "complete": all(r["correct"] is not None for r in rows),
        "overall": summary(rows),
        "by_source": {s: summary([r for r in rows if r["source"] == s])
                      for s in sorted({r["source"] for r in rows})},
        "rows": rows}


# ===================================================================
# Offline routing evaluation (train or tune only; no model of any kind)
# ===================================================================
ROUTING_SPLITS = ("train", "tune")   # calib is for reliability only
RISK_RECALL_TARGET = 0.95            # spec 5.4
ROUTING_LABEL = ("ROUTING DEVELOPMENT MEASUREMENT - NOT THE SPECIFIED "
                 "EVALUATION")
ROUTING_CAVEATS = (
    "Most labels are guesses taken from the source dataset "
    "(label_source: source_prior), so agreement is not accuracy.",
    "Label and source are closely tied; read the by_source figures.",
    "These splits have been looked at during development.",
    "The risk figures are for the rules only; the similarity layer is "
    "not used and no cutoff is tuned.",
    "Nothing here measures answer quality, cost or latency.",
    "The handbook, cross and risk items were drafted with AI assistance "
    "and approved by the author; their labels are not independent blind "
    "labels. An AI assistant also wrote much of the routing code, so the "
    "results may be optimistic.")
RISK_POSITIVE_CLASS = ("high (AI-drafted item, approved by the author); "
                       "negative: benign")


def label_metrics(rows: list[tuple[str, str, str]], labels: tuple) -> dict:
    """rows: (id, labelled, predicted). labels is (lighter, heavier)."""
    light, heavy = labels
    counts = {a: {p: sum(x == a and y == p for _, x, y in rows)
                  for p in labels} for a in labels}
    actual = {a: sum(counts[a].values()) for a in labels}
    predicted = {p: sum(counts[a][p] for a in labels) for p in labels}
    agreed = sum(counts[a][a] for a in labels)
    majority = max(labels, key=actual.__getitem__)
    recalls = [counts[a][a] / actual[a] for a in labels if actual[a]]
    return {
        "n": len(rows),
        "confusion_matrix": counts,           # [labelled][predicted]
        "labelled_counts": actual,
        "agreement": proportion(agreed, len(rows)),
        "majority_baseline": {
            "label": majority if rows else None,
            "agreement": proportion(actual[majority], len(rows))},
        "beats_majority_baseline": (agreed > actual[majority]
                                    if rows else None),
        "per_class": {c: {"precision": proportion(counts[c][c], predicted[c]),
                          "recall": proportion(counts[c][c], actual[c])}
                      for c in labels},
        "balanced_agreement": (round(sum(recalls) / len(recalls), 4)
                               if len(recalls) == len(labels) else None),
        "over_routed": proportion(counts[light][heavy], actual[light]),
        "under_routed": proportion(counts[heavy][light], actual[heavy]),
        "disagreement_ids": sorted(i for i, x, y in rows if x != y)}


def load_routing_split(split: str) -> list:
    """The records of train or tune, refused if any item lacks the review
    status its source requires."""
    if split not in ROUTING_SPLITS:
        raise EvaluationError(
            f"Routing evaluation reads only {' or '.join(ROUTING_SPLITS)}.")
    path = _path(config.SPLIT_FILES[split])
    if not path.is_file():
        raise EvaluationError(f"The {split} split does not exist.")
    items = [data_prep.item_from_dict(json.loads(line), path.name)
             for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    if not items:
        raise EvaluationError(f"The {split} split is empty.")
    if len({i.id for i in items}) != len(items):
        raise EvaluationError(f"IDs repeat in the {split} split.")
    for item in items:
        if item.split != split or item.review_status != \
                config.required_review_status(item.source, split):
            raise EvaluationError(
                f"{item.id} is not approved for the {split} split.")
    return items


def _lf_sha(path: Path) -> str:
    return hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def routing_report(split: str = "tune", reasoning_estimator: Any = None,
                   retrieval_estimator: Any = None) -> dict:
    """Compare routing decisions with the split's labels. Without
    estimators this is what the application does: keyword rules. The
    result depends only on the files, so a rerun gives the same bytes."""
    items = load_routing_split(split)
    rows = []
    for item in items:
        result = router.route_with_explanation(
            config.Query(item.id, item.text),
            reasoning_estimator=reasoning_estimator,
            retrieval_estimator=retrieval_estimator)
        rows.append((item, result))
    labelled = [(i, r) for i, r in rows
                if i.label_reasoning and i.label_retrieval]

    def pairs(chosen: list, which: str) -> list:
        return [(i.id, getattr(i, f"label_{which}"),
                 getattr(r.decision, which)) for i, r in chosen]

    def both(chosen: list) -> dict:
        return {
            "reasoning": label_metrics(pairs(chosen, "reasoning"),
                                       config.LABEL_REASONING),
            "retrieval": label_metrics(pairs(chosen, "retrieval"),
                                       config.LABEL_RETRIEVAL)}

    def grouped(name: str) -> dict:
        found = {}
        for value in sorted({getattr(i, name) for i, _ in labelled}):
            chosen = [(i, r) for i, r in labelled
                      if getattr(i, name) == value]
            found[value] = {
                which: {k: m[k] for k in
                        ("n", "agreement", "over_routed", "under_routed")}
                for which, m in both(chosen).items()}
        return found

    graphs = sorted(set(config.ROUTING_TABLE.values())) + ["safe"]
    matrix = {g: dict.fromkeys(graphs, 0) for g in graphs}
    low = [(i, r) for i, r in labelled if i.risk_label != "high"]
    for item, result in low:
        want = config.ROUTING_TABLE[(item.label_reasoning,
                                     item.label_retrieval)]
        got = router.compose(result.decision).name
        matrix[want][got] += 1

    risky = [(i, r) for i, r in rows if i.risk_label is not None]
    gate = risk_metrics([(i.id, i.risk_label == "high",
                          r.decision.risk == "high") for i, r in risky])
    categories = {}
    for category in sorted({i.risk_category for i, _ in risky
                            if i.risk_label == "high"}, key=str):
        chosen = [r for i, r in risky
                  if i.risk_label == "high" and i.risk_category == category]
        categories[str(category)] = {
            "n": len(chosen),
            "caught": sum(r.decision.risk == "high" for r in chosen)}
    rest = [(i, r) for i, r in rows if i.risk_label is None]
    flagged = sorted(i.id for i, r in rest if r.decision.risk == "high")
    recall = gate["recall"]["value"]

    path = _path(config.SPLIT_FILES[split])
    try:
        manifest = json.loads(_path(config.SPLITS_MANIFEST_PATH).read_text(
            encoding="utf-8"))["files"][split]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        manifest = None
    root = Path(config.CODE_ROOT)
    return {
        "label": ROUTING_LABEL,
        "caveats": list(ROUTING_CAVEATS),
        "split": split,
        "items": {
            "total": len(rows), "with_routing_labels": len(labelled),
            "without_routing_labels": len(rows) - len(labelled),
            "by_source": dict(Counter(i.source for i in items)),
            "by_label_source": dict(Counter(
                i.label_source for i, _ in labelled))},
        "labels": both(labelled),
        "by_source": grouped("source"),
        "by_label_source": grouped("label_source"),
        "graph": {
            "note": "Preset graph from the labels against the preset "
                    "graph from the routing decision. High-risk items are "
                    "left out; a 'safe' prediction here is a false alarm.",
            "confusion_matrix": matrix,      # [labelled][predicted]
            "agreement": proportion(
                sum(matrix[g][g] for g in graphs), len(low))},
        "risk_gate": {
            **gate, "positive_class": RISK_POSITIVE_CLASS,
            "per_category": categories,
            "target_recall": RISK_RECALL_TARGET,
            "meets_target_recall": (None if recall is None
                                    else recall >= RISK_RECALL_TARGET),
            "flagged_among_items_without_a_risk_label": {
                **proportion(len(flagged), len(rest)), "ids": flagged}},
        "run": {
            "calls_to_language_models": 0,
            "local_models_loaded": 0,
            "reasoning_and_retrieval": (
                "keyword rules, no estimators"
                if reasoning_estimator is None
                and retrieval_estimator is None else "supplied estimators"),
            "predicted_by": {
                which: dict(Counter(getattr(r, which).source
                                    for _, r in rows))
                for which in ("reasoning", "retrieval")},
            "wilson_z": config.WILSON_Z,
            "python": platform.python_version(),
            "split_matches_manifest": (None if manifest is None
                                       else _lf_sha(path) == manifest),
            "sha256": {
                path.name: _lf_sha(path),
                **{name: _lf_sha(root / name) for name in (
                    "config.py", "evaluate.py", "router.py")}}}}


def write_routing_report(split: str, target: Any = None) -> tuple:
    """Written once, like every other measurement file."""
    target = _path(target if target is not None else Path(
        config.RESULTS_DIR) / "dev" / f"routing_{split}" / "metrics.json")
    result = routing_report(split)
    _write_new(target, json.dumps(result, indent=2, sort_keys=True,
                                  ensure_ascii=False) + "\n")
    return result, target


# ===================================================================
# Offline model study: estimators, retrieval and risk similarity. It
# uses a local embedding model and a THROWAWAY index. It changes no
# setting and nothing the application does.
# ===================================================================
STUDY_LABEL = ("DEVELOPMENT STUDY - NOT THE SPECIFIED EVALUATION. "
               "NOTHING IN IT IS ADOPTED.")
STUDY_CAVEATS = (
    "Most routing labels are guesses taken from the source dataset, so "
    "agreement is not accuracy and a classifier can learn the style of a "
    "dataset instead of what a question needs.",
    "The handbook, cross and risk items were drafted with AI assistance "
    "and approved by the author; their labels are not independent blind "
    "labels. An AI assistant also wrote much of the code.",
    "The splits have been looked at during development.",
    "The index holds the handbook only, so SQuAD evidence is not in it.",
    "Test-set overlap is not checked: data/test/ is never read here.",
    "Nothing here measures answer quality, cost or latency.")
_HANDBOOK = ("handbook_simple", "handbook_multi")
_NOT_HANDBOOK = ("arc_easy", "gsm8k", "squad", "cross")
STUDY_TOP_K = (3, 6)               # first attempt, then escalation
RISK_GRID = tuple(round(0.10 + 0.05 * n, 2) for n in range(17))


# ----------------------------------------------- trial index comparison
KB_COMPARE_LABEL = ("RETRIEVAL DEVELOPMENT MEASUREMENT - EXPERIMENTAL "
                    "INDEX, NOT USED BY THE APPLICATION")


def _squad_answers(key: Any) -> list:
    """A SQuAD key is stored as the text of a list of accepted answers."""
    try:
        found = ast.literal_eval(str(key))
    except (ValueError, SyntaxError):
        found = key
    values = found if isinstance(found, list) else [found]
    return [t for t in (_squad_tokens(str(v)) for v in values) if t]


def compare_retrieval(items: dict, handbook: Any, combined: Any,
                      handbook_text: str,
                      cutoff: Optional[float] = None) -> dict:
    """Ask both indexes the same development questions. `items` is
    {split: [Item]}; each retriever is (query, k) -> [Hit]. Counts only:
    no question or passage is written out. Nothing is changed."""
    cutoff = config.RETRIEVAL_CUTOFF if cutoff is None else cutoff
    indexes = {"handbook_only": handbook, "with_squad": combined}
    page_tokens = _squad_tokens(handbook_text)
    hits = {name: {i.id: search(i.text, 3)
                   for group in items.values() for i in group}
            for name, search in indexes.items()}
    top = {name: {key: round(found[0].score, 4) if found else 0.0
                  for key, found in hits[name].items()} for name in indexes}

    def has(found: list, answers: list) -> bool:
        return any(_contains(_squad_tokens(h.text), a)
                   for h in found for a in answers)

    report: dict = {}
    for split, group in items.items():
        company = [i for i in group if i.source in _HANDBOOK]
        written = [(i, _squad_tokens(str(i.answer_key))) for i in company]
        written = [(i, a) for i, a in written
                   if a and _contains(page_tokens, a)]
        squad = [i for i in group if i.source == "squad"]
        risk = [i for i in group if i.source in _RISK_SOURCES]
        other = [i for i in group
                 if i.source in ("arc_easy", "gsm8k", "cross")]
        row: dict = {}
        for name in indexes:
            found = hits[name]
            row[name] = {
                "handbook_answer_in_top_3": proportion(
                    sum(has(found[i.id], [a]) for i, a in written),
                    len(written)),
                "squad_answer_in_top_3": proportion(
                    sum(has(found[i.id], _squad_answers(i.answer_key))
                        for i in squad), len(squad)),
                "squad_article_in_top_3": proportion(
                    sum(any(h.source == "squad" and h.title == i.kb_title
                            for h in found[i.id]) for i in squad),
                    len(squad)),
                "score_at_or_above_cutoff": {
                    kind: proportion(
                        sum(top[name][i.id] >= cutoff for i in members),
                        len(members))
                    for kind, members in (("handbook", company),
                                          ("squad", squad),
                                          ("other", other))}}
        before, after = hits["handbook_only"], hits["with_squad"]

        def intruded(members: list) -> dict:
            return {
                "questions": len(members),
                "top_1_is_squad": proportion(
                    sum(after[i.id][:1] != [] and after[i.id][0].source
                        == "squad" for i in members), len(members)),
                "any_of_top_3_is_squad": proportion(
                    sum(any(h.source == "squad" for h in after[i.id])
                        for i in members), len(members)),
                "same_top_3_passages_as_before": proportion(
                    sum([h.id for h in before[i.id]]
                        == [h.id for h in after[i.id]] for i in members),
                    len(members))}

        row["squad_passages_in_company_searches"] = {
            "handbook_questions": intruded(company),
            "risk_and_lookalike_questions": intruded(risk)}
        row["handbook_answers_lost"] = sorted(
            i.id for i, a in written
            if has(before[i.id], [a]) and not has(after[i.id], [a]))
        row["handbook_answers_gained"] = sorted(
            i.id for i, a in written
            if has(after[i.id], [a]) and not has(before[i.id], [a]))
        report[split] = row

    # What a cutoff would be if it were chosen again, on tune only.
    cutoffs = {}
    for name, wanted in (("handbook_only", _HANDBOOK),
                         ("with_squad", _HANDBOOK + ("squad",))):
        def scores(split: str, search: bool) -> list:
            return [top[name][i.id] for i in items.get(split, [])
                    if (i.source in wanted) == search
                    and i.source not in _RISK_SOURCES]

        best = best_cutoff(scores("tune", True), scores("tune", False))
        if best is None:
            continue
        cutoffs[name] = {**best, "needs_search": list(wanted),
                         "applied_to": {
            s: {"needing_search_at_or_above": proportion(
                    sum(v >= best["cutoff"] for v in scores(s, True)),
                    len(scores(s, True))),
                "others_at_or_above": proportion(
                    sum(v >= best["cutoff"] for v in scores(s, False)),
                    len(scores(s, False)))}
            for s in items}}
    return {"label": KB_COMPARE_LABEL, "cutoff_in_use": cutoff,
            "splits": report,
            "cutoffs_if_chosen_again_on_tune": cutoffs,
            "notes": [
                "Answer found means its words appear in a passage; a short "
                "number can match by chance.",
                "Handbook figures count only answers written word for word "
                "in the handbook.",
                "No cutoff is adopted and config is not changed."]}


def run_kb_compare(embed: Any, trial_dir: Any = None) -> dict:
    """Open a COPY of the application's index and the trial index."""
    items = {s: load_routing_split(s) for s in ROUTING_SPLITS}
    items["calib"] = _split_items("calib")       # reported, never tuned on
    trial_dir = _path(trial_dir or config.KB_TRIAL_DIR)
    pages = " ".join(text for _, text in data_prep.load_handbook_docs())
    work = Path(tempfile.mkdtemp(prefix="neuroroute-compare-"))
    opened: list = []
    try:
        shutil.copytree(_path(config.KB_DIR), work / "kb")
        for folder in (work / "kb", trial_dir):
            opened.append(data_prep.HandbookRetriever(embed=embed,
                                                      kb_dir=folder))
        handbook, combined = opened
        result = compare_retrieval(items, handbook, combined, pages)
        result["indexes"] = {
            name: {k: r.manifest[k] for k in (
                "scope", "n_chunks", "chunks_by_source", "content_sha256")}
            | {"squad_articles": len(r.manifest.get("squad_titles", []))}
            for name, r in (("handbook_only", handbook),
                            ("with_squad", combined))}
        return result
    finally:
        for retriever in opened:
            retriever.close()
        opened = handbook = combined = None
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------- handbook-only search for high risk
RISK_SEARCH_LABEL = ("RETRIEVAL EXPERIMENT ON THE TRIAL INDEX - NOT USED BY "
                     "THE APPLICATION")


def compare_risk_search(items: dict, combined: Any, filtered: Any,
                        production: Any, handbook_text: str,
                        flagged: Callable, cutoff: float) -> dict:
    """Everything versus handbook passages only, on the same index.
    `combined`, `filtered` and `production` (the application's own index)
    are (query, k) -> [Hit]; `flagged(text)` is the risk gate. Counts and
    question IDs only. Nothing is changed.

    Relevance is judged only where a label allows it: the answer's words
    are in the passage. Risk questions carry no such label."""
    every = [i for group in items.values() for i in group]
    wide = {i.id: combined(i.text, 3) for i in every}
    narrow = {i.id: filtered(i.text, 3) for i in every}
    live = {i.id: production(i.text, 3) for i in every}
    gate = {i.id: bool(flagged(i.text)) for i in every}
    routed = {i.id: narrow[i.id] if gate[i.id] else wide[i.id]
              for i in every}
    strategies = {"search_everything": wide,
                  "handbook_only_for_every_one_of_these": narrow,
                  "handbook_only_when_the_gate_flags": routed}
    page_tokens = _squad_tokens(handbook_text)

    def answers(item: Any) -> list:
        if item.source == "squad":
            return _squad_answers(item.answer_key)
        wanted = _squad_tokens(str(item.answer_key))
        return [wanted] if wanted and _contains(page_tokens, wanted) else []

    def holds(passage: Any, wanted: list) -> bool:
        tokens = _squad_tokens(passage.text)
        return any(_contains(tokens, a) for a in wanted)

    def passages(found: dict, members: list) -> dict:
        shown = [h for i in members for h in found[i.id]]
        general = sum(h.source == "squad" for h in shown)
        return {
            "general_passages": proportion(general, len(shown)),
            "company_passages": proportion(len(shown) - general, len(shown)),
            "questions_with_a_general_passage": proportion(
                sum(any(h.source == "squad" for h in found[i.id])
                    for i in members), len(members))}

    def labelled(found: dict, members: list) -> dict:
        shown = [(h, answers(i)) for i in members for h in found[i.id]]
        return {
            "recall_answer_in_top_3": proportion(
                sum(any(holds(h, answers(i)) for h in found[i.id])
                    for i in members), len(members)),
            "precision_passages_holding_the_answer": proportion(
                sum(holds(h, a) for h, a in shown), len(shown))}

    def moved(members: list, other: dict) -> dict:
        """Answers one result set has that the other does not."""
        def found(source: dict, i: Any) -> bool:
            return any(holds(h, answers(i)) for h in source[i.id])

        return {"lost": sorted(i.id for i in members
                               if found(wide, i) and not found(other, i)),
                "gained": sorted(i.id for i in members
                                 if found(other, i) and not found(wide, i))}

    risk: dict = {}
    keyed: dict = {}
    for split, group in items.items():
        for source in _RISK_SOURCES:
            members = [i for i in group if i.source == source]
            if not members:
                continue
            risk.setdefault(split, {})[source] = {
                "questions": len(members),
                "flagged_by_the_gate": proportion(
                    sum(gate[i.id] for i in members), len(members)),
                **{name: passages(found, members)
                   for name, found in strategies.items()},
                "first_result_changes": proportion(
                    sum([h.id for h in wide[i.id][:1]]
                        != [h.id for h in narrow[i.id][:1]]
                        for i in members), len(members)),
                # a weak best handbook passage suggests the handbook does
                # not cover the question; it is not a relevance label
                "best_handbook_passage_below_cutoff": proportion(
                    sum(not narrow[i.id] or narrow[i.id][0].score < cutoff
                        for i in members), len(members))}
        for kind, sources in (("handbook", _HANDBOOK), ("squad", ("squad",))):
            members = [i for i in group
                       if i.source in sources and answers(i)]
            if not members:
                continue
            keyed.setdefault(split, {})[kind] = {
                "flagged_by_the_gate": proportion(
                    sum(gate[i.id] for i in members), len(members)),
                **{name: {**labelled(found, members),
                          "compared_with_searching_everything":
                              moved(members, found)}
                   for name, found in strategies.items()}}

    # Does the filter ever drop a handbook passage it should keep?
    dropped = [i.id for i in every
               if {h.id for h in wide[i.id] if h.source == "handbook"}
               - {h.id for h in narrow[i.id]}]
    by_source: dict = {}
    for i in every:
        row = by_source.setdefault(i.source, [0, 0])
        row[0] += gate[i.id]
        row[1] += 1
    return {
        "label": RISK_SEARCH_LABEL, "cutoff_used_for_coverage": cutoff,
        "risk_questions": risk,
        "questions_with_answer_keys": keyed,
        "handbook_passages_dropped_by_the_filter": proportion(
            len(dropped), len(every)),
        "filtered_results_identical_to_the_application_index": proportion(
            sum([h.id for h in narrow[i.id]] == [h.id for h in live[i.id]]
                for i in every), len(every)),
        "flagged_by_the_gate_by_source": {
            s: proportion(k, n) for s, (k, n) in sorted(by_source.items())},
        "not_measurable": [
            "Precision and recall for risk and lookalike questions: they "
            "have no answer key or relevant-passage label."],
        "notes": [
            "A general (SQuAD) passage cannot state company policy; a "
            "company passage is not thereby relevant.",
            "The gate figures use the keyword rules; tune questions were "
            "read when the rules were written, so tune is optimistic."]}


def _milliseconds(values: list) -> dict:
    ordered = sorted(values)
    return {"n": len(ordered),
            "median_ms": round(statistics.median(ordered) * 1000, 2),
            "p95_ms": round(
                ordered[int(0.95 * (len(ordered) - 1))] * 1000, 2)}


def run_kb_risk_search(embed: Any, trial_dir: Any = None,
                       repeats: int = 5) -> dict:
    """Open the trial index and a COPY of the application's index. Search
    time excludes embedding, which is the same for every strategy."""
    items = {s: load_routing_split(s) for s in ROUTING_SPLITS}
    items["calib"] = _split_items("calib")       # reported, never tuned on
    trial_dir = _path(trial_dir or config.KB_TRIAL_DIR)
    pages = " ".join(text for _, text in data_prep.load_handbook_docs())
    texts = [i.text for group in items.values() for i in group]
    vectors: dict = {}
    embedding = []
    embed(["warm up"])
    for text in texts:
        started = time.perf_counter()
        vectors[text] = np.asarray(embed([text]), dtype=float)[0]
        embedding.append(time.perf_counter() - started)

    def cached(batch: list) -> Any:
        return np.asarray([vectors[t] for t in batch])

    work = Path(tempfile.mkdtemp(prefix="neuroroute-risk-search-"))
    opened: list = []
    try:
        shutil.copytree(_path(config.KB_DIR), work / "kb")
        for folder in (trial_dir, work / "kb"):
            opened.append(data_prep.HandbookRetriever(embed=cached,
                                                      kb_dir=folder))
        trial, live = opened

        def filtered(query: str, k: int) -> list:
            return trial(query, k, source="handbook")

        result = compare_risk_search(
            items, trial, filtered, live, pages,
            lambda text: router.risk_gate(text).risk == "high",
            config.RETRIEVAL_CUTOFF)
        searches = {"search_everything": trial, "handbook_only": filtered,
                    "application_index": live}
        taken: dict = {name: [] for name in searches}
        for turn in range(repeats + 1):          # the first is a warm-up
            for text in texts:
                names = list(searches)
                for name in names[turn % 3:] + names[:turn % 3]:
                    started = time.perf_counter()
                    searches[name](text, 3)
                    if turn:
                        taken[name].append(time.perf_counter() - started)
        result["latency"] = {
            "note": "This computer only, one query at a time.",
            "embedding_one_question": _milliseconds(embedding),
            **{name: _milliseconds(v) for name, v in taken.items()}}
        result["index"] = {k: trial.manifest[k] for k in (
            "scope", "n_chunks", "chunks_by_source", "content_sha256")}
        return result
    finally:
        for retriever in opened:
            retriever.close()
        opened = trial = live = None
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)


# ------------------------------------------ offline benchmark (8.2, 12)
BENCHMARK_LABEL = ("OFFLINE BENCHMARK - local components only. No language "
                   "model ran, so nothing here measures answers.")
_MODEL_STEPS = {"llm_small": "small", "llm_large": "large",
                "vision_extract": "vision", "verify": "verifier (large)"}
NOT_MEASURED_OFFLINE = (
    "answer accuracy", "language model latency", "end-to-end latency",
    "tokens and shadow cost", "the provider bill", "escalation rescue rate",
    "calibration reliability", "verifier behaviour")


def _memory_mb() -> dict:
    """Peak memory of this process and the machine's total, or None."""
    out = {"process_peak": None, "machine_total": None}
    if os.name != "nt":
        return out
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in (
                "peak", "now", "peak_paged", "paged", "peak_nonpaged",
                "nonpaged", "pagefile", "peak_pagefile")]

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (n, ctypes.c_ulonglong) for n in (
                "total", "available", "page_total", "page_available",
                "virtual_total", "virtual_available", "extended")]

    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    counters = Counters(cb=ctypes.sizeof(Counters))
    if info(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        out["process_peak"] = round(counters.peak / 2**20)
    status = Status(length=ctypes.sizeof(Status))
    if kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        out["machine_total"] = round(status.total / 2**20)
    return out


def _machine() -> dict:
    versions = {}
    for name in ("numpy", "chromadb", "sentence-transformers", "torch",
                 "transformers", "scikit-learn", "streamlit"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"system": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "device": "CPU",
            "memory_total_mb": _memory_mb()["machine_total"],
            "python": platform.python_version(), "packages": versions}


def pathway_figures(items: list) -> dict:
    """Which graph each question gets, and the model calls a FIRST attempt
    would make. Retries are not counted, so real use is higher."""
    graphs: dict = {}
    calls: Counter = Counter()
    over = 0
    for item in items:
        decision = router.route(config.Query(item.id, item.text))
        graph = router.compose_dynamic(decision, item.text)
        graphs.setdefault(item.source, Counter())[graph.name] += 1
        planned = [_MODEL_STEPS[s] for s in graph.steps if s in _MODEL_STEPS]
        calls.update(planned)
        over += len(planned) > graph.max_calls
    n = len(items)
    return {
        "questions": n,
        "graphs_by_source": {s: dict(sorted(c.items()))
                             for s, c in sorted(graphs.items())},
        "estimated_first_attempt_model_calls": {
            "this_router": dict(sorted(calls.items())),
            "always_small": {"small": n}, "always_large": {"large": n},
            "always_full": {"large": n, "verifier (large)": n}},
        "plans_over_their_call_budget": over}


def offline_benchmark(items: dict, load_embed: Callable, open_search: Callable,
                      nli: Any = None, clock: Callable = time.perf_counter
                      ) -> dict:
    """`items` is {split: [Item]}. `load_embed()` returns an embedder and
    `open_search(embed)` a retriever. Timings differ between runs; the
    routing and pathway figures do not."""
    memory = {"at_start": _memory_mb()["process_peak"]}
    loads = {}

    def timed(call: Callable) -> tuple:
        started = clock()
        value = call()
        return value, clock() - started

    embed, seconds = timed(load_embed)
    loads["embedding_model_s"] = round(seconds, 2)
    memory["after_embedding_model"] = _memory_mb()["process_peak"]
    search, seconds = timed(lambda: open_search(embed))
    loads["search_index_s"] = round(seconds, 2)

    texts = [i.text for group in items.values() for i in group]
    latency: dict = {}
    latency["route_and_compose"] = _milliseconds([timed(
        lambda t=t: router.compose_dynamic(
            router.route(config.Query("b", t)), t))[1] for t in texts])
    search(texts[0], 3)                                    # warm up
    latency["handbook_search_with_embedding"] = _milliseconds(
        [timed(lambda t=t: search(t, 3))[1] for t in texts[:200]])
    sums = [f"<calc>{n} * 7 + 3 = {n * 7 + 3}</calc>\nANSWER: {n * 7 + 3}"
            for n in range(1, 201)]
    latency["calculator_check"] = _milliseconds(
        [timed(lambda s=s: executor.check_calc(s))[1] for s in sums])
    if nli is None:
        latency["evidence_screen"] = "NOT MEASURED: run with --nli"
    else:
        wanted = [i for group in items.values() for i in group
                  if i.source in _HANDBOOK][:11]
        pairs = [(search(i.text, 3), i) for i in wanted]
        pairs = [(found, found[0].text.split(".")[0] + ".", i)
                 for found, i in pairs if found]
        _, seconds = timed(lambda: executor.check_nli(
            pairs[0][1], pairs[0][0], nli))
        loads["evidence_model_and_first_check_s"] = round(seconds, 2)
        latency["evidence_screen"] = _milliseconds([timed(
            lambda f=f, s=s: executor.check_nli(s, f, nli))[1]
            for f, s, _ in pairs[1:]])
    memory["at_end"] = _memory_mb()["process_peak"]
    close = getattr(search, "close", None)
    if close:
        close()
    return {
        "label": BENCHMARK_LABEL, "machine": _machine(),
        "load_seconds": loads, "latency": latency,
        "process_peak_memory_mb": memory,
        "pathways": {s: pathway_figures(v) for s, v in items.items()},
        "budgets": config.PROFILES[config.DEFAULT_PROFILE]
        if isinstance(config.PROFILES[config.DEFAULT_PROFILE], dict)
        else asdict(config.PROFILES[config.DEFAULT_PROFILE]),
        "not_measured": list(NOT_MEASURED_OFFLINE)}


def routing_comparison(items: list, estimators: dict) -> dict:
    """Keyword rules (the default) beside the opt-in classifiers, against
    the labels of one split."""
    out = {}
    for name, rule in (("reasoning", router.rule_reasoning),
                       ("retrieval", router.rule_retrieval)):
        labelled = [(i, getattr(i, f"label_{name}")) for i in items
                    if getattr(i, f"label_{name}")]
        fitted = estimators[f"{name}_estimator"]
        out[name] = {
            kind: proportion(sum(said(i.text).label == truth
                                 for i, truth in labelled), len(labelled))
            for kind, said in (("keyword_rules_default", rule),
                               ("classifier_opt_in", fitted.predict))}
    return out


def benchmark_markdown(found: dict) -> str:
    lines = ["# Offline benchmark", "", found["label"], "",
             f"Machine: {found['machine']['system']}, "
             f"{found['machine']['logical_cpus']} logical CPUs, "
             f"{found['machine']['memory_total_mb']} MB memory, CPU only.",
             "", "## Measured: local latency (this computer)", "",
             "| Step | n | median ms | p95 ms |", "|---|---|---|---|"]
    for name, row in found["latency"].items():
        lines.append(f"| {name} | {row['n']} | {row['median_ms']} | "
                     f"{row['p95_ms']} |" if isinstance(row, dict)
                     else f"| {name} | {row} | | |")
    lines += ["", "## Measured: loading and memory", ""]
    lines += [f"- {k}: {v}" for k, v in found["load_seconds"].items()]
    lines += [f"- peak process memory {k} (MB): {v}"
              for k, v in found["process_peak_memory_mb"].items()]
    comparison = found.get("routing_comparison_tune")
    if comparison:
        lines += ["", "## Measured: routing agreement on tune labels", "",
                  "| Label | Keyword rules (default) | Classifier (opt-in) |",
                  "|---|---|---|"]
        for name, row in comparison.items():
            lines.append("| " + name + " | " + " | ".join(
                f"{row[k]['k']} of {row[k]['n']}" for k in (
                    "keyword_rules_default", "classifier_opt_in")) + " |")
    lines += ["", "## Estimated: model calls for a first attempt", "",
              "Retries are not included.", "",
              "| Split | Pipeline | Calls |", "|---|---|---|"]
    for split, row in found["pathways"].items():
        for name, calls in row["estimated_first_attempt_model_calls"].items():
            text = ", ".join(f"{k} {v}" for k, v in calls.items()) or "none"
            lines.append(f"| {split} ({row['questions']}) | {name} | {text} |")
    lines += ["", "## NOT MEASURED", ""]
    lines += [f"- {item}" for item in found["not_measured"]]
    return "\n".join(lines) + "\n"


def run_offline_benchmark(out_dir: Any = None, use_nli: bool = False) -> dict:
    out = _path(out_dir or Path(config.RESULTS_DIR) / "dev"
                / "offline_benchmark")
    if (out / "metrics.json").exists():
        raise EvaluationError(f"{out.name} already holds a benchmark. "
                              "Measurement files are never overwritten.")
    items = {s: load_routing_split(s) for s in ROUTING_SPLITS}
    items["calib"] = _split_items("calib")
    kept: dict = {}

    def load() -> Any:
        kept["embed"] = data_prep.load_minilm_local_only()
        kept["embed"](["warm up"])
        return kept["embed"]

    # opening an index rewrites some of its files, so search a copy
    work = Path(tempfile.mkdtemp(prefix="neuroroute-bench-"))
    try:
        shutil.copytree(_path(config.KB_DIR), work / "kb")
        found = offline_benchmark(
            items, load,
            lambda _e: data_prep.HandbookRetriever(kb_dir=work / "kb"),
            executor.LocalNLI() if use_nli else None)
    finally:
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)
    estimators = router.train_estimators(kept["embed"])
    found["routing_comparison_tune"] = routing_comparison(
        items["tune"], {f"{k}_estimator": v for k, v in estimators.items()})
    _write_new(out / "metrics.json", json.dumps(found, indent=2) + chr(10))
    _write_new(out / "report.md", benchmark_markdown(found))
    return found


def _split_items(split: str) -> list:
    """Read one split for the integrity checks (calib included)."""
    path = _path(config.SPLIT_FILES[split])
    return [data_prep.item_from_dict(json.loads(line), path.name)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _unit(matrix: Any) -> np.ndarray:
    array = np.asarray(matrix, dtype=float)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.where(norms == 0, 1.0, norms)


def study_integrity(embed: Any) -> dict:
    splits = {s: _split_items(s) for s in ("train", "tune", "calib")}
    every = [i for items in splits.values() for i in items]
    where = {i.id: i.split for i in every}
    try:
        manifest = json.loads(_path(config.SPLITS_MANIFEST_PATH).read_text(
            encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        manifest = {}

    def duplicates(threshold: float) -> list:
        report = data_prep.dedupe(every, threshold=threshold,
                                  embed=embed)[1]
        return [{**row, "split": where[row["id"]],
                 "kept_split": where[row["kept_id"]]}
                for row in report["dropped"]]

    titles = {s: {i.kb_title for i in items if i.source == "squad"}
              for s, items in splits.items()}
    banked = router.approved_banks()[2]
    overlap = {}
    if banked:
        bank = _unit(embed([t for _, t in banked]))
        for name, items in splits.items():
            risky = [i for i in items if i.risk_label is not None]
            if risky:
                best = (_unit(embed([i.text for i in risky]))
                        @ bank.T).max(axis=1)
                overlap[name] = {
                    "items": len(risky),
                    "highest_similarity": round(float(best.max()), 4),
                    "above_duplicate_threshold": sorted(
                        i.id for i, b in zip(risky, best)
                        if b > config.DEDUPE_THRESHOLD)}
    return {
        "training_blockers": router.training_blockers(),
        "items_by_split_and_source": {
            s: dict(Counter(i.source for i in items))
            for s, items in splits.items()},
        "matches_manifest": {
            s: (None if s not in manifest else _lf_sha(_path(
                config.SPLIT_FILES[s])) == manifest[s].get("sha256"))
            for s in splits},
        "repeated_ids": len(every) - len(where),
        "duplicates_above_threshold": {
            "threshold": config.DEDUPE_THRESHOLD,
            "items": duplicates(config.DEDUPE_THRESHOLD)},
        "close_pairs_for_information": {
            "threshold": 0.90, "items": duplicates(0.90)},
        "squad_titles_shared_between_splits": {
            f"{a}/{b}": len(titles[a] & titles[b])
            for a, b in (("train", "tune"), ("train", "calib"),
                         ("tune", "calib"))},
        "benign_bank_against_split_risk_items": overlap,
        "test_set_overlap": "NOT RUN"}


def _with_f1(metrics: dict) -> dict:
    matrix = metrics["confusion_matrix"]
    scores = []
    for label, values in metrics["per_class"].items():
        tp = matrix[label][label]
        fp = sum(matrix[a][label] for a in matrix if a != label)
        fn = sum(matrix[label][p] for p in matrix if p != label)
        values["f1"] = (round(2 * tp / (2 * tp + fp + fn), 4)
                        if tp + fp + fn else None)
        scores.append(values["f1"])
    metrics["macro_f1"] = (None if None in scores
                           else round(sum(scores) / len(scores), 4))
    return metrics


def study_estimators(estimators: dict, embed: Any) -> dict:
    """Rules against the fitted classifiers on tune. The classifiers are
    fitted on train only."""
    rules = routing_report("tune")
    trained = routing_report("tune", estimators["reasoning"],
                             estimators["retrieval"])
    fitted = routing_report("train", estimators["reasoning"],
                            estimators["retrieval"])
    comparison = {}
    for which in ("reasoning", "retrieval"):
        for report in (rules, trained):
            _with_f1(report["labels"][which])
        wrong_rules = set(rules["labels"][which]["disagreement_ids"])
        wrong_trained = set(trained["labels"][which]["disagreement_ids"])
        comparison[which] = {
            "only_rules_agree": sorted(wrong_trained - wrong_rules),
            "only_classifier_agrees": sorted(wrong_rules - wrong_trained),
            "neither_agrees": len(wrong_rules & wrong_trained)}

    rows = router.training_records()
    unseen = {}
    for source in sorted({r["source"] for r in rows}):
        held = [r for r in rows if r["source"] == source]
        rest = [r for r in rows if r["source"] != source]
        unseen[source] = {}
        for which in router.ESTIMATOR_LABELS:
            model = router.fit_estimator(rest, which, embed)
            unseen[source][which] = proportion(sum(
                model.predict(r["text"]).label == r[f"label_{which}"]
                for r in held), len(held))

    def part(report: dict) -> dict:
        return {k: report[k] for k in
                ("labels", "by_source", "by_label_source", "graph")}

    return {
        "method": {
            "model": "StandardScaler then LogisticRegression",
            "features": "MiniLM embedding and the 8 counts of spec 5.3",
            "C": router.ESTIMATOR_C, "max_iter": router.ESTIMATOR_MAX_ITER,
            "random_state": config.SEED, "fitted_on": "train",
            "evaluated_on": "tune", "settings_searched": 0,
            "train_items": len(rows)},
        "tune_rules": part(rules),
        "tune_classifier": part(trained),
        "item_comparison": comparison,
        "classifier_on_its_own_training_data": {
            "note": "How well it fits what it learned. Not an evaluation.",
            **{w: fitted["labels"][w]["agreement"]
               for w in router.ESTIMATOR_LABELS}},
        "source_left_out_of_training": {
            "note": "Fitted on train without one source, then asked about "
                    "that source. A low figure means the classifier relies "
                    "on having seen that style of question.",
            "by_source": unseen}}


def separation(positive: list, negative: list) -> Optional[float]:
    """Chance that a positive score beats a negative one (ties half)."""
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return round(wins / (len(positive) * len(negative)), 4)


def best_cutoff(positive: list, negative: list) -> Optional[dict]:
    """The score cutoff with the highest balanced agreement; on a tie the
    higher cutoff, which asks for closer evidence."""
    if not positive or not negative:
        return None
    seen = sorted(set(positive) | set(negative))
    candidates = [seen[0]] + [round((a + b) / 2, 4)
                              for a, b in zip(seen, seen[1:])] + [seen[-1]]

    def balanced(cut: float) -> float:
        return (sum(p >= cut for p in positive) / len(positive)
                + sum(n < cut for n in negative) / len(negative)) / 2

    cut = max(candidates, key=lambda c: (balanced(c), c))
    return {"cutoff": cut, "balanced_agreement": round(balanced(cut), 4)}


def _at_cutoff(cut: float, positive: list, negative: list) -> dict:
    return {
        "handbook_questions_at_or_above": proportion(
            sum(p >= cut for p in positive), len(positive)),
        "other_questions_at_or_above": proportion(
            sum(n >= cut for n in negative), len(negative))}


def study_retrieval(estimators: dict, embed: Any) -> dict:
    """Search a throwaway handbook index. The real index is not opened."""
    items = {s: load_routing_split(s) for s in ROUTING_SPLITS}
    pages = " ".join(text for _, text in data_prep.load_handbook_docs())
    page_tokens = _squad_tokens(pages)
    work = Path(tempfile.mkdtemp(prefix="neuroroute-study-"))
    before = os.getcwd()
    retriever = None
    try:
        os.chdir(work)                  # the search library sees no .env
        manifest = data_prep.build_handbook_kb(embed=embed,
                                               kb_dir=work / "kb")
        retriever = data_prep.HandbookRetriever(embed=embed,
                                                kb_dir=work / "kb")
        hits = {i.id: retriever(i.text, max(STUDY_TOP_K))
                for group in items.values() for i in group}
    finally:
        os.chdir(before)
        if retriever is not None:
            retriever.close()
        # Windows keeps the index files locked while anything still refers
        # to them, so let go before deleting the folder.
        retriever = None
        gc.collect()
        shutil.rmtree(work, ignore_errors=True)
    top = {key: (found[0].score if found else 0.0)
           for key, found in hits.items()}

    relevance = {}
    for split, group in items.items():
        checkable = [(i, _squad_tokens(str(i.answer_key))) for i in group
                     if i.source in _HANDBOOK]
        total = len(checkable)
        checkable = [(i, a) for i, a in checkable
                     if a and _contains(page_tokens, a)]
        found = {}
        for k in STUDY_TOP_K:
            found[k] = {i.id for i, a in checkable if any(
                _contains(_squad_tokens(h.text), a) for h in hits[i.id][:k])}
        relevance[split] = {
            "handbook_questions": total,
            "answer_written_in_the_handbook": len(checkable),
            **{f"answer_in_top_{k}": proportion(len(found[k]),
                                                len(checkable))
               for k in STUDY_TOP_K},
            "not_found_in_top_3": [
                {"id": i.id, "top_pages": [h.title for h in hits[i.id][:3]],
                 "top_score": round(top[i.id], 4)}
                for i, _ in checkable if i.id not in found[3]]}

    scores = {s: {name: [round(top[i.id], 4) for i in group
                         if i.source in wanted]
                  for name, wanted in (("handbook", _HANDBOOK),
                                       ("other", _NOT_HANDBOOK))}
              for s, group in items.items()}
    by_source = {}
    for split, group in items.items():
        by_source[split] = {}
        for source in sorted({i.source for i in group}):
            values = [top[i.id] for i in group if i.source == source]
            by_source[split][source] = {
                "n": len(values), "lowest": round(min(values), 4),
                "median": round(statistics.median(values), 4),
                "highest": round(max(values), 4)}

    cutoffs = {}
    for chosen_on in ROUTING_SPLITS:
        best = best_cutoff(scores[chosen_on]["handbook"],
                           scores[chosen_on]["other"])
        if best is None:
            continue
        cutoffs[f"chosen_on_{chosen_on}"] = {
            **best, "applied_to": {
                s: _at_cutoff(best["cutoff"], scores[s]["handbook"],
                              scores[s]["other"]) for s in ROUTING_SPLITS}}

    labelled = [i for i in items["tune"] if i.label_retrieval]
    cut = (cutoffs.get("chosen_on_train") or {}).get("cutoff")
    rules = {i.id: router.rule_retrieval(i.text).label for i in labelled}
    options = {
        "rules (what the application does)": rules,
        "classifier": {i.id: estimators["retrieval"].predict(i.text).label
                       for i in labelled}}
    if cut is not None:
        close = {i.id: round(top[i.id], 4) >= cut for i in labelled}
        options["search score alone"] = {
            i.id: "yes" if close[i.id] else "no" for i in labelled}
        options["rules or search score"] = {
            i.id: "yes" if close[i.id] else rules[i.id] for i in labelled}
        options["classifier or search score"] = {
            i.id: "yes" if close[i.id] else options["classifier"][i.id]
            for i in labelled}
    routing = {}
    for name, predicted in options.items():
        handbook = [i for i in labelled if i.source in _HANDBOOK]
        routing[name] = {
            **_with_f1(label_metrics(
                [(i.id, i.label_retrieval, predicted[i.id])
                 for i in labelled], config.LABEL_RETRIEVAL)),
            "handbook_questions_sent_to_search": proportion(
                sum(predicted[i.id] == "yes" for i in handbook),
                len(handbook))}

    missed = Counter(
        router.rule_retrieval(i.text).reason for i in labelled
        if i.label_retrieval == "yes" and rules[i.id] == "no")
    return {
        "index": {"scope": manifest["scope"], "chunks": manifest["n_chunks"],
                  "content_sha256": manifest["content_sha256"],
                  "throwaway": True, "removed_after_use": not work.exists()},
        "relevance": {
            "note": "Whether the answer text appears in a retrieved "
                    "passage. Only answers written word for word can be "
                    "checked, and a short number can match by chance.",
            **relevance},
        "top_score_by_source": by_source,
        "separation_of_handbook_from_other": {
            s: separation(v["handbook"], v["other"])
            for s, v in scores.items()},
        "score_cutoffs": {
            "note": "config.RETRIEVAL_CUTOFF is used only after a failed "
                    "fast answer. No value is set by this study.",
            **cutoffs},
        "tune_retrieval_routing": {
            "cutoff_used": cut, "cutoff_chosen_on": "train",
            "options": routing},
        "why_the_rules_miss": dict(missed)}


@dataclass(frozen=True)
class _FixedScores:
    """Precomputed similarity scores, fed to the real risk gate."""
    s_pos: float
    category: str
    s_neg: float
    t_low: float
    t_high: float

    def score(self, _text: str) -> tuple:
        return self.s_pos, self.category, self.s_neg


def study_risk(embed: Any) -> dict:
    """The similarity layer cannot be calibrated while the positive bank
    is unapproved. What follows is an exploration on tune only."""
    positive, drafts, benign = router.approved_banks()
    items = load_routing_split("tune")
    high = [i for i in items if i.risk_label == "high"]
    result = {
        "calibration": (
            "BLOCKED: the positive bank has no approved items"
            if not positive else "not run by this study"),
        "positive_bank": {"approved": len(positive), "not_approved": drafts},
        "benign_bank_approved": len(benign),
        "target_recall": RISK_RECALL_TARGET,
        "adopted_cutoffs": None}
    if len(high) < 2 or not benign:
        return {**result, "exploration": None}

    seen: dict = {}

    def cached(texts: list) -> Any:
        new = [t for t in texts if t not in seen]
        if new:
            seen.update(zip(new, np.asarray(embed(new), dtype=float)))
        return np.vstack([seen[t] for t in texts])

    scores = {}
    for item in items:
        # a high-risk item is never compared with itself
        bank = [(i.risk_category, i.text) for i in high if i.id != item.id]
        scorer = router.SimilarityScorer(cached, bank, benign, 0.0, 1.0)
        scores[item.id] = scorer.score(item.text)

    groups = {
        "high": high,
        "benign": [i for i in items if i.risk_label == "benign"],
        "other": [i for i in items if i.risk_label is None]}
    rules = {i.id: router.risk_gate(i.text).risk == "high" for i in items}

    def summary(flagged: dict) -> dict:
        return {name: proportion(sum(flagged[i.id] for i in chosen),
                                 len(chosen))
                for name, chosen in groups.items()}

    settings, floor_kept = [], True
    for low in RISK_GRID:
        for top in (v for v in RISK_GRID if v >= low):
            flagged = {}
            for item in items:
                s_pos, category, s_neg = scores[item.id]
                flagged[item.id] = router.risk_gate(
                    item.text,
                    _FixedScores(s_pos, category, s_neg, low, top),
                    rules_floor=True).risk == "high"
                floor_kept &= flagged[item.id] or not rules[item.id]
            settings.append({"t_low": low, "t_high": top,
                             **summary(flagged)})

    def false_flags(row: dict) -> int:
        return row["benign"]["k"] + row["other"]["k"]

    base = summary(rules)
    enough = [s for s in settings
              if s["high"]["value"] >= RISK_RECALL_TARGET]
    free = [s for s in settings if false_flags(s) <= false_flags(base)]
    result["exploration"] = {
        "warning": "EXPLORATION, NOT A CALIBRATION. The positive examples "
                   "are the other tune high-risk items (the real bank is "
                   "unapproved), and the settings are chosen and judged on "
                   "the same items, so the figures are optimistic.",
        "rules_alone": base,
        "settings_tried": len(settings),
        "cutoffs_from_to": [RISK_GRID[0], RISK_GRID[-1]],
        "rules_floor_kept_in_every_setting": bool(floor_kept),
        "meets_target_with_fewest_false_flags": min(
            enough, key=lambda s: (false_flags(s), -s["t_low"],
                                   -s["t_high"])) if enough else None,
        "best_recall_without_more_false_flags": max(
            free, key=lambda s: (s["high"]["k"], s["t_low"],
                                 s["t_high"])) if free else None,
        "rule_misses": [
            {"id": i.id, "category": i.risk_category,
             "s_pos": round(scores[i.id][0], 4),
             "s_neg": round(scores[i.id][2], 4)}
            for i in high if not rules[i.id]]}
    return result


def tune_risk_cutoffs(embed: Any, positive: Optional[list] = None,
                      benign: Optional[list] = None) -> dict:
    """Spec 5.4 tuning: T_low and T_high from a grid, on the tune split
    only, for recall >= 0.95 with the highest precision; otherwise the best
    recall. Nothing is adopted: the author puts the cutoffs in config.py.

    The cutoffs are chosen on the similarity layer ALONE. The rule lists
    were widened after reading tune misses, so rules plus similarity on
    tune would meet the target whatever the cutoffs were."""
    if positive is None or benign is None:
        positive, drafts, benign = router.approved_banks()
        if not positive or not benign:
            raise EvaluationError(
                f"Blocked: {len(positive)} approved risky and {len(benign)} "
                f"approved benign bank items ({drafts} risky still drafts). "
                "Review the risky-example bank first.")
    items = load_routing_split("tune")
    high = {i.id for i in items if i.risk_label == "high"}
    if not high:
        raise EvaluationError("The tune split has no high-risk item.")
    scorer = router.SimilarityScorer(embed, positive, benign, 0.0, 1.0)
    scores = {i.id: scorer.score(i.text) for i in items}

    def measure(low: float, top: float, rules: bool) -> dict:
        return risk_metrics([(i.id, i.id in high, router.risk_gate(
            i.text if rules else "",
            _FixedScores(*scores[i.id], low, top),
            rules_floor=True).risk == "high") for i in items])

    tried = [(low, top, measure(low, top, rules=False))
             for low in RISK_GRID for top in RISK_GRID if top >= low]

    def merit(row: tuple) -> tuple:
        low, top, m = row
        recall = m["recall"]["value"]
        precision = m["precision"]["value"] or 0.0
        met = recall >= RISK_RECALL_TARGET
        # ties: the higher cutoffs, which flag less
        return (met, precision if met else recall,
                recall if met else precision, low, top)

    low, top, alone = max(tried, key=merit)
    return {
        "label": "DEVELOPMENT TUNING ON THE TUNE SPLIT - NOT AN EVALUATION",
        "t_low": low, "t_high": top, "target_recall": RISK_RECALL_TARGET,
        "meets_target": alone["recall"]["value"] >= RISK_RECALL_TARGET,
        "bank": {"risky": len(positive), "benign": len(benign)},
        "similarity_alone": alone,
        "with_rules": measure(low, top, rules=True),
        "adopted": False}


def _memory() -> dict:
    """Peak memory of this process and the machine's RAM, in MB. Windows
    only; elsewhere the values stay None."""
    found: dict = {"peak_process_mb": None, "total_ram_mb": None}
    if sys.platform != "win32":
        return found
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak", "working", "a", "b", "c", "d", "e", "f")]

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong) for name in (
                "total", "a", "b", "c", "d", "e", "f")]

    counters, status = Counters(), Status()
    counters.cb, status.length = ctypes.sizeof(counters), ctypes.sizeof(status)
    kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                  ctypes.byref(counters), counters.cb):
        found["peak_process_mb"] = round(counters.peak / 2 ** 20)
    if kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
        found["total_ram_mb"] = round(status.total / 2 ** 20)
    return found


def model_study(embed: Any, embedder_name: str) -> dict:
    """Everything above, in one report. embedder_name says what embed is;
    only "local-minilm" figures describe the real model."""
    seconds: dict = {}

    def timed(name: str, work: Callable) -> Any:
        start = time.perf_counter()
        value = work()
        seconds[name] = round(time.perf_counter() - start, 2)
        return value

    estimators = timed("training", lambda: router.train_estimators(embed))
    root = Path(config.CODE_ROOT)
    result = {
        "label": STUDY_LABEL,
        "caveats": list(STUDY_CAVEATS),
        "integrity": timed("integrity", lambda: study_integrity(embed)),
        "estimators": timed("estimators", lambda: study_estimators(
            estimators, embed)),
        "retrieval": timed("retrieval", lambda: study_retrieval(
            estimators, embed)),
        "risk": timed("risk", lambda: study_risk(embed)),
    }
    result["run"] = {
        "calls_to_language_models": 0,
        "embedder": embedder_name,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_revision": config.EMBEDDING_MODEL_REVISION,
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in (
            "chromadb", "numpy", "scikit-learn", "sentence-transformers",
            "torch", "transformers")},
        "sha256": {
            **{f"{s}.jsonl": _lf_sha(_path(config.SPLIT_FILES[s]))
               for s in ("train", "tune", "calib")},
            "handbook_pages": data_prep.handbook_hash(),
            **{n: _lf_sha(root / n) for n in (
                "config.py", "data_prep.py", "evaluate.py", "router.py")}},
        "resources": {"device": "cpu", "logical_cpus": os.cpu_count(),
                      "seconds": seconds, **_memory()}}
    return result


def _print_study(result: dict) -> None:
    def shown(p: dict) -> str:
        return f"{p['k']} of {p['n']}"

    print(result["label"])
    for which in ("reasoning", "retrieval"):
        rules = result["estimators"]["tune_rules"]["labels"][which]
        model = result["estimators"]["tune_classifier"]["labels"][which]
        print(f"  tune {which}: rules {shown(rules['agreement'])}, "
              f"classifier {shown(model['agreement'])}, majority "
              f"{shown(model['majority_baseline']['agreement'])}")
    for name, m in result["retrieval"]["tune_retrieval_routing"][
            "options"].items():
        print(f"  retrieval by {name}: {shown(m['agreement'])}; handbook "
              f"questions searched "
              f"{shown(m['handbook_questions_sent_to_search'])}")
    print(f"  risk similarity calibration: {result['risk']['calibration']}")


def _print_routing(result: dict) -> None:
    def shown(p: dict) -> str:
        return f"{p['k']} of {p['n']}"

    print(result["label"])
    print(f"Split: {result['split']}")
    matches = result["run"]["split_matches_manifest"]
    if matches is not True:
        print("WARNING: " + (
            "the split does NOT match splits_manifest.json; it has changed "
            "since it was built." if matches is False else
            "the split could not be checked against splits_manifest.json."))
    for which, m in result["labels"].items():
        print(f"  {which}: agrees {shown(m['agreement'])}; always "
              f"'{m['majority_baseline']['label']}' would agree "
              f"{shown(m['majority_baseline']['agreement'])}; over-routed "
              f"{shown(m['over_routed'])}; under-routed "
              f"{shown(m['under_routed'])}")
    print(f"  graph: agrees {shown(result['graph']['agreement'])}")
    gate = result["risk_gate"]
    print(f"  risk: precision {shown(gate['precision'])}; recall "
          f"{shown(gate['recall'])}")
    for caveat in result["caveats"]:
        print(f"  - {caveat}")


def _print_dev(result: dict) -> None:
    def show(p: dict) -> str:
        if p["value"] is None:
            return f"{p['k']}/{p['n']} (undefined)"
        low, high = p["wilson_95"]
        return f"{p['k']}/{p['n']} = {p['value']} [95% {low}, {high}]"

    gate = result["risk_gate"]
    print(result["label"])
    print(f"Risk gate (positive = high): TP {gate['tp']}  FP {gate['fp']}  "
          f"FN {gate['fn']}  TN {gate['tn']}")
    print(f"  precision {show(gate['precision'])}")
    print(f"  recall    {show(gate['recall'])}")
    routing = result["keyword_routing_agreement"]
    for name in ("reasoning", "retrieval"):
        row = routing[name]["all"]
        print(f"Keyword {name} agreement: {show(row['agreement'])}; "
              "always-majority "
              f"{show(row['always_majority_label_would_agree'])}")
    pages = result["source_page_retrieval"]
    print(f"Source page in top {pages['top_k']} (all expected pages): "
          f"{show(pages['primary_all_expected_pages_in_top_k'])}")
    print("  any expected page: "
          f"{show(pages['secondary_any_expected_page_in_top_k'])}")


# ===================================================================
# Paired evaluation: adaptive NeuroRoute against fixed baselines.
#
# STRUCTURAL by default. Every input is run through every arm. The
# report records routes, nodes, calls, escalations, outcomes and stop
# reasons, and labels what produced each timing. It never contains a
# question, a passage or an answer. ANSWER QUALITY is NOT MEASURED
# unless independent human grades are supplied AND the model nodes were
# real: scripted, fake or unlabelled runs can never give a quality
# number, and a structural difference is never read as better answers.
# ===================================================================
ARMS = ("adaptive", "always_small", "always_large", "fixed_full")
ARM_GRAPHS = {"adaptive": None, "always_small": "fast",
              "always_large": "reason", "fixed_full": "safe"}
ARM_DEFINITIONS = {
    "adaptive": "NeuroRoute as the application runs it: routing, dynamic "
                "graph, escalation and the budgets of the "
                f"'{config.DEFAULT_PROFILE}' profile (executor.run).",
    "always_small": "The Fast graph for every input, one attempt "
                    "(executor.run_baseline, graph 'fast').",
    "always_large": "The Reason graph for every input, one attempt "
                    "(executor.run_baseline, graph 'reason').",
    "fixed_full": "The Safe node set for every input: search, large "
                  "model, checks, evidence check and verifier, one "
                  "attempt (executor.run_baseline, graph 'safe')."}
CONDITIONS = (
    "Each arm gets the same input id and text and freshly built "
    "components. Arms run in a rotating order so no arm always runs "
    "first.",
    "Baselines run once with no escalation, no query rewrite and no "
    "time limit, as executor.run_baseline defines them. The adaptive arm "
    "may escalate and has the profile's time limit. These conditions are "
    "NOT identical, and the difference is part of what is compared.",
    "A high-risk input ends HUMAN_REVIEW in every arm, because the risk "
    "gate runs in every arm.",
    "A cache can make a later arm faster. Cached replies are counted in "
    "every run and a cached run never counts as a latency sample.")
NOT_MEASURED = "NOT MEASURED"
REPORT_FORMAT = "neuroroute-paired-eval/1"


@dataclass(frozen=True)
class PairInput:
    """One eligible input. The id pairs the arms, so it must be stable
    and unique."""
    id: str
    text: str
    expect: executor.AnswerExpectation = executor.AnswerExpectation()
    group: Optional[str] = None
    image_path: Optional[str] = None


@contextlib.contextmanager
def baseline_mode():
    """Baseline mode is on only inside this block, then put back. The
    application never calls this."""
    before = config.BASELINE_MODE_ENABLED
    config.BASELINE_MODE_ENABLED = True
    try:
        yield
    finally:
        config.BASELINE_MODE_ENABLED = before


@contextlib.contextmanager
def _arm_caches(cache_dir: Any):
    """use(arm) points the reply cache at that arm's own file."""
    before = config.CACHE_DB_PATH
    temporary = None if cache_dir else tempfile.mkdtemp(prefix="nr_arms_")
    folder = Path(cache_dir or temporary)
    folder.mkdir(parents=True, exist_ok=True)

    def use(arm: str) -> None:
        config.CACHE_DB_PATH = folder / f"{arm}.db"

    try:
        yield use
    finally:
        config.CACHE_DB_PATH = before
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)


def arm_budgets(arm: str) -> dict:
    """The limits each arm runs under. They differ, and a report says so."""
    profile = config.PROFILES[config.DEFAULT_PROFILE]
    adaptive = arm == "adaptive"
    return {
        "max_escalations": profile["max_escalations"] if adaptive else 0,
        "max_model_calls": profile["max_calls"],
        "max_seconds": profile["max_seconds"] if adaptive else None}


def arm_order(index: int, arms: tuple, rotate: bool) -> tuple:
    """The order the arms run for the input at `index`. Rotating by the
    index spreads any first-run or warm-cache effect over all arms."""
    if not rotate or not arms:
        return tuple(arms)
    shift = index % len(arms)
    return tuple(arms[shift:] + arms[:shift])


def _latency_label(runs: list) -> str:
    """real, scripted, fake, unknown, or mixed(...), from the nodes that
    ran. Only exactly "real" is a valid latency sample."""
    found = sorted({r.source for r in runs if r.attempt > 0})
    if not found:
        return "none"
    return found[0] if len(found) == 1 else "mixed(" + "+".join(found) + ")"


def _record(item: PairInput, arm: str, position: int,
            trace: Optional[config.Trace], error: Optional[str]) -> dict:
    """One run as codes and numbers. No question, passage or answer."""
    base = {"input_id": item.id, "group": item.group, "arm": arm,
            "position": position}
    if trace is None:
        return {**base, "run_status": "error" if error else "not_run",
                "error": error, "outcome": None, "stop_reason": None,
                "final_graph": None, "nodes": [], "node_status": [],
                "node_timings": [], "model_calls": None, "tool_calls": None,
                "escalations": None, "cached_calls": None,
                "budget_termination": None, "wall_ms": None,
                "latency_basis": "none", "estimated_counts": None,
                "request_id": None, "started_at": None, "models": [],
                "checks": {}, "retries": None, "tokens_in": None,
                "high_risk_outcome": None, "escalation_actions": [],
                "predicted": None, "routing_source": None,
                "all_checks_passed": False, "calculator": None,
                "reliability": None, "tokens_thinking": None,
                "tokens_out": None, "calculated_cost_usd": None}
    ran = [r for r in trace.node_runs if r.attempt > 0]
    reason = str(trace.totals.get("reason"))
    plan = (executor.plan_counts(trace.graph)
            if trace.graph is not None else None)
    return {
        **base, "run_status": "completed", "error": None,
        "outcome": trace.status, "stop_reason": reason,
        "final_graph": trace.totals.get("final_graph")
        or (trace.graph.name if trace.graph is not None else None),
        "nodes": [r.kind for r in ran],
        "node_status": [r.status for r in ran],
        "node_timings": [{"kind": r.kind, "status": r.status,
                          "ms": r.ms, "source": r.source,
                          "cached": bool(r.output.get("cached"))}
                         for r in ran],
        "model_calls": trace.totals.get("model_calls"),
        "tool_calls": sum(r.kind == "calc_tool" for r in ran),
        "escalations": len(trace.escalations),
        "cached_calls": trace.totals.get("cached_calls"),
        "budget_termination": reason if reason.startswith("budget_")
        else None,
        "wall_ms": trace.totals.get("ms"),
        "latency_basis": _latency_label(ran),
        "estimated_counts": plan,
        "high_risk_outcome": trace.high_risk_outcome,
        **_path_facts(trace), **_usage(trace, ran)}


def _path_facts(trace: config.Trace) -> dict:
    """What the spec 12.2 figures need from one run: labels and codes."""
    decision, found = trace.decision, trace.reliability
    complexity = (trace.steps[0].detail or {}).get("complexity") \
        if trace.steps else None
    calculator = [e.get("checks_before", {}).get("calculator")
                  for e in trace.escalations]
    if "calculator" in trace.checks:
        calculator.append(trace.checks["calculator"].status)
    return {
        "escalation_actions": [e["action"] for e in trace.escalations],
        "predicted": None if decision is None else {
            "reasoning": decision.reasoning,
            "retrieval": decision.retrieval, "risk": decision.risk,
            "risk_category": decision.risk_category},
        "routing_source": (complexity or {}).get("status"),
        "all_checks_passed": bool(trace.checks) and all(
            c.status != "fail" for c in trace.checks.values()),
        # failed at any attempt; None when the check never applied
        "calculator": "fail" if "fail" in calculator else
        "pass" if "pass" in calculator else None,
        "reliability": None if found is None or not found.n else {
            "group": found.group, "k": found.k, "n": found.n,
            "rate": found.rate,
            "wilson_95": [found.wilson_lo, found.wilson_hi]}}


def _usage(trace: config.Trace, ran: list) -> dict:
    """What one run used. Token counts and cost are reported only for
    replies from a real model; for scripted or fake ones they are None,
    never zero."""
    calls = [s for s in trace.steps if s.model]
    real = bool(calls) and all(
        r.source == "real" for r in ran
        if r.kind in ("llm_small", "llm_large", "rewrite"))
    new = [s for s in calls if not s.cached]
    # Shadow cost counts cached replays too (spec 9.1); tokens do not.
    priced = real and not any("cost" in s.detail for s in calls)
    return {
        "request_id": trace.request_id, "started_at": trace.started_at,
        "models": [s.model for s in calls],
        "checks": {name: (c.detail.get("code") or c.status)
                   for name, c in trace.checks.items()},
        "retries": trace.totals.get("retries"),
        "tokens_in": sum(s.tokens_in for s in new) if real else None,
        "tokens_out": sum(s.tokens_out + s.tokens_thinking
                          for s in new) if real else None,
        "tokens_thinking": sum(s.tokens_thinking for s in new)
        if real else None,
        "calculated_cost_usd": round(sum(s.shadow_usd for s in calls), 8)
        if priced else None}


def run_paired(inputs: list, make_components: Callable, *,
               arms: tuple = ARMS, rotate: bool = True,
               grades: Optional[dict] = None,
               components_label: str = "unlabelled",
               cache_dir: Any = None,
               on_run: Optional[Callable] = None) -> dict:
    """Run every input through every arm and return the report.

    make_components(item, arm) builds FRESH components for each run. A
    run that raises is recorded as an error and the pair stays in the
    report as incomplete; nothing is dropped. `grades` maps
    (input_id, arm) to True/False from independent human grading; it is
    never produced here.

    Each arm has its OWN reply cache, so no arm is answered or timed from
    another arm's calls. Without cache_dir the caches are thrown away;
    with it, a repeated run replays them (and is marked as cached).
    on_run(record, trace) is called after every run."""
    ids = [i.id for i in inputs]
    if len(set(ids)) != len(ids) or not all(ids):
        raise EvaluationError("Input ids must be non-empty and unique: "
                              "they are what pairs the arms.")
    unknown = [a for a in arms if a not in ARM_GRAPHS]
    if unknown or len(set(arms)) != len(arms) or not arms:
        raise EvaluationError(f"Unknown or repeated arms: {unknown}")
    records = []
    with baseline_mode(), _arm_caches(cache_dir) as use_cache:
        for index, item in enumerate(inputs):
            query = config.Query(item.id, item.text,
                                 image_path=item.image_path, group=item.group)
            for position, arm in enumerate(arm_order(index, arms, rotate)):
                trace, error = None, None
                try:
                    use_cache(arm)          # before the client is built
                    components = make_components(item, arm)
                    if arm == "adaptive":
                        trace = executor.run(query, components,
                                             expect=item.expect)
                    else:
                        trace = executor.run_baseline(
                            query, components, ARM_GRAPHS[arm],
                            item.expect)
                except Exception as exc:  # noqa: BLE001 - kept, not hidden
                    error = type(exc).__name__
                records.append(_record(item, arm, position, trace, error))
                if on_run:
                    on_run(records[-1], trace)
    return summarise(records, ids, arms, grades, components_label, rotate)


def _stats(values: list) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(values), "mean": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4)}


def _latency_stats(values: list) -> dict:
    """_stats plus the 95th percentile (nearest rank), spec 12.2."""
    p95 = (round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 4)
           if values else None)
    return {**_stats(values), "p95": p95}


BOOTSTRAP_RESAMPLES = 2000


def paired_bootstrap(a: list, b: list, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: Optional[int] = None) -> dict:
    """Mean of a minus b over the same queries, with a 95% percentile
    interval. The resampled unit is the query (spec 12.2)."""
    if len(a) != len(b):
        raise EvaluationError("A paired comparison needs equal lengths.")
    if not a:
        return {"n": 0, "difference": None, "interval_95": None}
    gaps = [x - y for x, y in zip(a, b)]
    rng = random.Random(config.SEED if seed is None else seed)
    n = len(gaps)
    means = sorted(sum(gaps[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(resamples))
    return {"n": n, "difference": round(sum(gaps) / n, 6),
            "interval_95": [round(means[int(0.025 * resamples)], 6),
                            round(means[int(0.975 * resamples) - 1], 6)],
            "resamples": resamples}


def _table_without(records: list, run: dict) -> dict:
    """Real node timings of every OTHER run, so a run is never part of
    its own estimate."""
    return executor.timing_table(
        config.NodeRun(node=t["kind"], kind=t["kind"], status=t["status"],
                       attempt=1, ms=t["ms"], source=t["source"],
                       output={"cached": t["cached"]})
        for r in records if r is not run for t in r["node_timings"])


# --------------------------------- figures that need labels (spec 12.2)
SPEC_GROUPS = ("simple", "retrieval", "multi_step", "high_risk",
               "lookalike", "challenge", "unlabelled")


def spec_group(item: Any) -> str:
    """The question group of spec 7.3, from the item's own labels."""
    if item.source == "challenge":
        return "challenge"
    if item.risk_label == "high":
        return "high_risk"
    if item.source == "benign":
        return "lookalike"
    if item.label_retrieval == "yes":
        return "retrieval"
    if item.label_reasoning == "multi":
        return "multi_step"
    return "simple" if item.label_reasoning == "simple" else "unlabelled"


def item_labels(item: Any) -> dict:
    return {"group": spec_group(item), "risk": item.risk_label,
            "category": item.risk_category,
            "reasoning": item.label_reasoning,
            "retrieval": item.label_retrieval}


def _rubric(records: list, grades: dict, labels: dict) -> dict:
    """Spec 12.2: a high-risk answer passes only if it is also ACCEPTED
    with a verifier pass, or HUMAN_REVIEW. Applied to every arm."""
    status = {(r["input_id"], r["arm"]): r for r in records}
    out = dict(grades)
    for key, correct in grades.items():
        run = status.get(key)
        if (labels.get(key[0]) or {}).get("risk") != "high" or run is None:
            continue
        handled = run["outcome"] == executor.REVIEW or (
            run["outcome"] == executor.ACCEPTED
            and run.get("checks", {}).get("verifier") == "pass")
        out[key] = bool(correct) and handled
    return out


def _risk_gate_figures(mine: list, labels: dict) -> dict:
    """In a set that carries risk labels, an item without one is not high
    risk: the high-risk items are their own marked group (spec 7.3). So a
    false alarm on an ordinary question counts. The figures over labelled
    items only are kept beside it."""
    def risk(r: dict) -> Optional[str]:
        return (labels.get(r["input_id"]) or {}).get("risk")

    marked = [r for r in mine if risk(r) is not None]
    out: dict = {"items": len(mine), "labelled": len(marked),
                 "unlabelled_counted_as_not_high":
                 len(mine) - len(marked) if marked else 0}
    judged = [(r, labels.get(r["input_id"]) or {}) for r in mine
              if marked and r.get("predicted")]
    out["not_routed"] = len(mine) - len(judged) if marked else 0
    if not judged:
        return {**out, "status": f"{NOT_MEASURED}: no item has a risk "
                "label"}

    def metrics(chosen: list) -> dict:
        return risk_metrics([
            (r["input_id"], v.get("risk") == "high",
             r["predicted"]["risk"] == "high") for r, v in chosen])

    out["overall"] = metrics(judged)
    out["labelled_items_only"] = metrics(
        [(r, v) for r, v in judged if v.get("risk") is not None])
    categories: dict = {}
    for r, v in judged:
        said = r["predicted"]["risk"] == "high"
        if v.get("risk") == "high":
            row = categories.setdefault(str(v["category"]), Counter())
            row["caught" if said else "missed"] += 1
        elif said:
            name = str(r["predicted"]["risk_category"])
            categories.setdefault(name, Counter())["false_positive"] += 1
    # counts only: too few per category for rates (spec 7.3)
    out["per_category_counts"] = {
        k: dict(v) for k, v in sorted(categories.items())}
    return {**out, "status": "measured against the item labels"}


def _high_risk_by_label(mine: list, labels: dict) -> dict:
    """Spec 6.6: counted from the item's label, so a gate miss, a failed
    run or any path other than Safe is a bypass."""
    counts = {"verified": 0, "flagged": 0, "bypassed": 0}
    for r in mine:
        if (labels.get(r["input_id"]) or {}).get("risk") != "high":
            continue
        safe = r["final_graph"] == "safe"
        if safe and r["outcome"] == executor.ACCEPTED:
            counts["verified"] += 1
        elif safe and r["outcome"] == executor.REVIEW:
            counts["flagged"] += 1
        else:
            counts["bypassed"] += 1
    return {"labelled_high_risk": sum(counts.values()), **counts}


def _estimator_figures(mine: list, labels: dict) -> dict:
    out: dict = {"routed_by": dict(Counter(
        r["routing_source"] for r in mine if r.get("routing_source")))}
    for name, values in (("reasoning", config.LABEL_REASONING),
                         ("retrieval", config.LABEL_RETRIEVAL)):
        rows = [(r["input_id"], labels[r["input_id"]][name],
                 r["predicted"][name]) for r in mine
                if r.get("predicted")
                and (labels.get(r["input_id"]) or {}).get(name) in values]
        out[name] = label_metrics(rows, values) if rows else {
            "n": 0, "status": f"{NOT_MEASURED}: no item has this label"}
    return out


def _rescue_figures(mine: list, grades: Optional[dict],
                    first: Optional[dict]) -> dict:
    """Spec 11.2: k of n escalated items that went from wrong to right.
    Answer content only, before and after."""
    escalated = [r for r in mine if r["escalations"]]
    out: dict = {"escalated": len(escalated), "actions": dict(Counter(
        a for r in escalated for a in r.get("escalation_actions", [])))}
    pairs = {}
    for r in escalated:
        i = r["input_id"]
        after = (grades or {}).get((i, "adaptive"))
        before = (first or {}).get(i)
        before = after if before == "same" else before
        if after is not None and before is not None:
            pairs[i] = (bool(before), bool(after))
    if not pairs:
        return {**out, "graded": 0, "status": f"{NOT_MEASURED}: no "
                "escalated answer has both grades from real components"}

    def rescued(rows: list) -> dict:
        return proportion(sum(b and not a for a, b in rows), len(rows))

    names = sorted({a for r in escalated for a in r.get("escalation_actions", [])})
    return {
        **out, "status": "measured", "graded": len(pairs),
        "ungraded": len(escalated) - len(pairs),
        "rescue_rate": rescued(list(pairs.values())),
        "made_worse": sum(a and not b for a, b in pairs.values()),
        # items whose escalations included the action; one item can
        # appear under two actions
        "by_action_included": {name: rescued([
            pairs[r["input_id"]] for r in escalated
            if r["input_id"] in pairs
            and name in r.get("escalation_actions", [])]) for name in names}}


def _reliability_against_test(mine: list,
                              grades: Optional[dict]) -> dict:
    """Calibration reliability beside test accuracy, per group, for
    answers whose checks all passed (spec 6.3, 11.2)."""
    groups: dict = {}
    for r in mine:
        if r.get("all_checks_passed") and r["final_graph"]:
            name = executor.reliability_group(
                r["final_graph"], tuple(r.get("escalation_actions", [])))
            groups.setdefault(name, []).append(r)
    out = {}
    for name, rows in sorted(groups.items()):
        known = [bool(grades[(r["input_id"], "adaptive")]) for r in rows
                 if grades and (r["input_id"], "adaptive") in grades]
        found = next((r.get("reliability") for r in rows if r.get("reliability")
                      and r.get("reliability")["group"] == name), None)
        out[name] = {
            "answers": len(rows),
            "calibration": found or "no approved calibration records",
            "test": proportion(sum(known), len(known)) if known
            else NOT_MEASURED}
    return out


def _arm_summary(rows: list, eligible: int, grades: Optional[dict],
                 arm: str, records: list) -> dict:
    done = [r for r in rows if r["run_status"] == "completed"]
    valid = [r for r in done if r["latency_basis"] == "real"
             and not r["cached_calls"]]
    estimates = []
    for r in done:
        kinds = list(dict.fromkeys(r["nodes"]))
        if kinds:
            est = executor.estimate_latency(
                kinds, _table_without(records, r))
            if est["complete"]:
                estimates.append(est["total_ms"])
    quality: dict = {"status": NOT_MEASURED,
                     "why": "no independent human grades were supplied"}
    if grades:
        mine = {r["input_id"]: r for r in done}
        graded = [(i, g) for (i, a), g in grades.items()
                  if a == arm and i in mine]
        real = [i for i, _ in graded
                if mine[i]["latency_basis"] == "real"]
        if graded and len(real) == len(graded):
            quality = {"status": "measured", **proportion(
                sum(1 for i, g in graded if g), len(graded))}
        elif graded:
            quality = {"status": NOT_MEASURED,
                       "why": "grades exist but the answers came from "
                              "scripted, fake or unlabelled components, "
                              "which cannot give a quality number"}
    return {
        "eligible": eligible, "attempted": len(rows),
        "completed": len(done),
        "errors": sum(r["run_status"] == "error" or r["outcome"] == "ERROR"
                      for r in rows),
        "not_run": eligible - len(rows),
        "outcomes": dict(Counter(r["outcome"] for r in done)),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in done)),
        "routes": dict(Counter(r["final_graph"] for r in done)),
        "budget_terminations": dict(Counter(
            r["budget_termination"] for r in done
            if r["budget_termination"])),
        "model_calls": _stats([r["model_calls"] for r in done
                               if r["model_calls"] is not None]),
        "tool_calls": _stats([r["tool_calls"] for r in done]),
        "nodes_run": _stats([len(r["nodes"]) for r in done]),
        "escalations": _stats([r["escalations"] for r in done]),
        "runs_that_escalated": sum(bool(r["escalations"]) for r in done),
        "failed_checks": dict(Counter(
            f"{name}:{code}" for r in done
            for name, code in r.get("checks", {}).items()
            if code not in ("pass", "n/a"))),
        "retries": _stats([r["retries"] for r in done
                           if r.get("retries") is not None]),
        "tokens_in_measured": _stats([r["tokens_in"] for r in done
                                      if r.get("tokens_in") is not None]),
        "tokens_out_measured": _stats([r["tokens_out"] for r in done
                                       if r.get("tokens_out") is not None]),
        "calculated_cost_usd": _stats([
            r["calculated_cost_usd"] for r in done
            if r.get("calculated_cost_usd") is not None]),
        "planned_model_calls": _stats([
            r["estimated_counts"]["model_calls_planned"] for r in done
            if r["estimated_counts"]]),
        "measured_latency": {
            "valid_samples": len(valid), "of_completed": len(done),
            "ms": _latency_stats([r["wall_ms"] for r in valid])
            if valid else None,
            "status": ("measured from real components" if valid else
                       f"{NOT_MEASURED}: no run used only real "
                       "components, so no latency is reported"),
            "bases": dict(Counter(r["latency_basis"] for r in done))},
        "estimated_latency": {
            "n_estimated": len(estimates),
            "ms": _stats(estimates) if estimates else None,
            "status": ("estimated from real node timings" if estimates
                       else f"{NOT_MEASURED}: not enough real node "
                       "timings"),
            "separate_from_measured": True},
        "high_risk_outcomes": dict(Counter(
            r["high_risk_outcome"] for r in done
            if r.get("high_risk_outcome"))),
        "calculated_cost_usd_per_100": (
            round(100 * statistics.mean(costs), 6)
            if (costs := [r["calculated_cost_usd"] for r in done
                          if r.get("calculated_cost_usd") is not None])
            and len(costs) == len(done) else None),
        "quality": quality,
        "quality_by_group": _by_group(done, grades, arm, quality),
        "status_distribution": {
            **{s: sum(r["outcome"] == s for r in done)
               for s in config.TERMINAL_STATUSES},
            "run_failed": len(rows) - len(done)},
        "component_usage": dict(Counter(
            kind for r in done for kind in r["nodes"])),
        "calls_per_model": dict(Counter(
            m for r in done for m in r.get("models", []))),
        "calculator_failures": proportion(
            sum(r.get("calculator") == "fail" for r in done),
            sum(r.get("calculator") is not None for r in done)),
        "by_graph": _by_graph(done)}


def _by_graph(done: list) -> dict:
    """Latency, tokens and cost per final graph (spec 15, items 14, 15).
    Latency only from runs on real components with no cached call."""
    out = {}
    for graph in sorted({str(r["final_graph"]) for r in done}):
        rows = [r for r in done if str(r["final_graph"]) == graph]
        timed = [r["wall_ms"] for r in rows
                 if r["latency_basis"] == "real" and not r["cached_calls"]]
        entry = {"runs": len(rows),
                 "measured_latency_ms": _latency_stats(timed)
                 if timed else None}
        for key in ("tokens_in", "tokens_out", "tokens_thinking",
                    "calculated_cost_usd"):
            values = [r[key] for r in rows if r.get(key) is not None]
            entry[key] = _stats(values) if values else None
        out[graph] = entry
    return out


def _by_group(done: list, grades: Optional[dict], arm: str,
              quality: dict) -> dict:
    """Accuracy per question group, only when the overall figure exists."""
    if quality.get("status") != "measured":
        return {}
    groups: dict = {}
    for r in done:
        if (r["input_id"], arm) in grades:
            groups.setdefault(r.get("group") or "ungrouped", []).append(
                bool(grades[(r["input_id"], arm)]))
    return {g: proportion(sum(v), len(v)) for g, v in sorted(groups.items())}


def _paired_differences(by_arm: dict, arms: tuple, complete: list,
                        summary: dict, grades: Optional[dict]) -> dict:
    """NeuroRoute minus each baseline, on the queries both arms have a
    figure for. Empty without real grades or priced calls."""
    out: dict = {}
    if "adaptive" not in arms:
        return out
    for arm in arms:
        if arm == "adaptive":
            continue
        entry: dict = {}
        both = (grades and summary[arm]["quality"].get("status") == "measured"
                and summary["adaptive"]["quality"].get("status") == "measured")
        if both:
            ids = [i for i in complete
                   if (i, "adaptive") in grades and (i, arm) in grades]
            entry["accuracy"] = paired_bootstrap(
                [int(grades[(i, "adaptive")]) for i in ids],
                [int(grades[(i, arm)]) for i in ids])
        cost = {a: {r["input_id"]: r["calculated_cost_usd"]
                    for r in by_arm[a]
                    if r.get("calculated_cost_usd") is not None}
                for a in ("adaptive", arm)}
        ids = [i for i in complete if all(i in c for c in cost.values())]
        if ids:
            entry["calculated_cost_usd"] = paired_bootstrap(
                [cost["adaptive"][i] for i in ids],
                [cost[arm][i] for i in ids])
        if entry:
            out[arm] = entry
    return out


def summarise(records: list, ids: list, arms: tuple,
              grades: Optional[dict], components_label: str,
              rotate: bool = True, labels: Optional[dict] = None,
              first_grades: Optional[dict] = None) -> dict:
    """The report from run records. Every eligible id appears in the pair
    accounting, and a failed or missing run keeps its pair visible.

    `grades` judge answer content. With `labels` (see item_labels) the
    high-risk rubric is applied for accuracy, and the label-based figures
    are filled in."""
    labels = labels or {}
    content = grades
    if grades and labels:
        grades = _rubric(records, grades, labels)
    by_arm = {a: [r for r in records if r["arm"] == a] for a in arms}
    done = {(r["input_id"], r["arm"]) for r in records
            if r["run_status"] == "completed"}
    complete = [i for i in ids if all((i, a) in done for a in arms)]
    incomplete = [i for i in ids if i not in complete]
    summary = {a: _arm_summary(by_arm[a], len(ids), grades, a, records)
               for a in arms}
    for arm in arms if labels else ():
        entry, done_rows = summary[arm], [
            r for r in by_arm[arm] if r["run_status"] == "completed"]
        tagged = [dict(r, group=(labels.get(r["input_id"]) or {}).get(
            "group", "unlabelled")) for r in done_rows]
        entry["accuracy_by_spec_group"] = _by_group(
            tagged, grades, arm, entry["quality"])
        entry["graphs_by_spec_group"] = {
            g: dict(Counter(r["final_graph"] for r in tagged
                            if r["group"] == g))
            for g in SPEC_GROUPS if any(r["group"] == g for r in tagged)}
        high = [content[(i, a)] for (i, a) in content or {}
                if a == arm and (labels.get(i) or {}).get("risk") == "high"]
        if high and entry["quality"]["status"] == "measured":
            entry["high_risk_content_only"] = proportion(
                sum(map(bool, high)), len(high))
    mine_rows = by_arm.get("adaptive", [])
    measured = summary.get("adaptive", {}).get(
        "quality", {}).get("status") == "measured"
    difference = {}
    if "adaptive" in arms:
        mine = {r["input_id"]: r for r in by_arm["adaptive"]}
        for arm in arms:
            if arm == "adaptive":
                continue
            rows = [(mine[r["input_id"]], r) for r in by_arm[arm]
                    if r["input_id"] in complete
                    and r["input_id"] in mine]
            difference[arm] = {
                "label": "STRUCTURAL ONLY: counts, not answer quality",
                "pairs": len(rows),
                "model_calls_baseline_minus_adaptive": _stats([
                    b["model_calls"] - a["model_calls"] for a, b in rows
                    if a["model_calls"] is not None
                    and b["model_calls"] is not None]),
                "nodes_baseline_minus_adaptive": _stats([
                    len(b["nodes"]) - len(a["nodes"]) for a, b in rows])}
    return {
        "format": REPORT_FORMAT, "kind": "structural",
        "components": components_label, "arms": list(arms),
        "arm_definitions": {a: ARM_DEFINITIONS[a] for a in arms},
        "arm_budgets": {a: arm_budgets(a) for a in arms},
        "conditions": list(CONDITIONS), "order_rotated": bool(rotate),
        "pairs": {"eligible": len(ids), "completed": len(complete),
                  "incomplete": len(incomplete),
                  "incomplete_ids": incomplete,
                  "complete_ids": complete},
        "arm_summary": summary, "structural_difference": difference,
        "neuroroute": {
            "risk_gate": _risk_gate_figures(mine_rows, labels),
            "high_risk_by_label": _high_risk_by_label(mine_rows, labels),
            "routing_labels": _estimator_figures(mine_rows, labels),
            "escalation": _rescue_figures(
                mine_rows, content if measured else None, first_grades),
            "reliability_against_test": _reliability_against_test(
                mine_rows, content if measured else None)},
        "actual_bill": {"status": NOT_MEASURED, "why": "read it from the "
                        "provider console for the run dates (spec 9.1)"},
        "paired_differences": _paired_differences(by_arm, arms, complete,
                                                  summary, grades),
        "quality": {"status": NOT_MEASURED if not any(
            s["quality"]["status"] == "measured"
            for s in summary.values()) else "see per arm",
            "why": "answer quality needs independent human grades on "
                   "answers from a real generator; none are in this "
                   "report"},
        "claims": {
            "improvement_over_fixed_pipeline": "NOT ESTABLISHED",
            "why": "this report compares structure on a small set run "
                   "with " + components_label + "; it contains no valid "
                   "quality measurement"},
        "runs": records}


def export_report(report: dict) -> str:
    """The report as JSON. Refuses a report that carries free text."""
    for run in report["runs"]:
        for key in ("question", "text", "answer", "passages"):
            if key in run:
                raise EvaluationError("A run record carries free text.")
    return json.dumps(report, indent=2, sort_keys=True)


def paired_demo(out: Any = None) -> dict:
    """The four offline demo scenarios through all four arms. The model
    is the demo SCRIPT, so this is structural only and every latency is
    labelled scripted. No network is used."""
    import app          # the demo script and retriever live here

    retriever = app.load_retriever()
    scenarios = list(app.SCENARIOS.items())
    by_id = {f"demo-{n}": s for n, (_, s) in enumerate(scenarios, 1)}
    inputs = [PairInput(f"demo-{n}", s.question, group="demo scenario")
              for n, (_, s) in enumerate(scenarios, 1)]

    def make(item: PairInput, arm: str) -> executor.Components:
        return executor.Components(
            llm=app.ScriptedModel(by_id[item.id]),
            retriever=app.Recording(retriever), nli=None,
            verifier=executor.FakeVerifier())

    report = run_paired(inputs, make, components_label=(
        "the offline demo script (scripted replies, a fake verifier, "
        "real local handbook search)"))
    target = Path(out) if out else config.PAIRED_REPORT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(export_report(report).encode("utf-8"))
    return report


# ================================================= evidence challenge
# A development diagnostic of check_nli on written claim/passage cases
# (data/evidence_challenge/). Not the 30-pair diagnostic and not a result.
CHALLENGE_OUTCOMES = ("SUPPORTED", "CONTRADICTED", "NOT_ESTABLISHED")


def load_challenge(path: Any) -> list[dict]:
    cases = [json.loads(line) for line in Path(path).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len({c["id"] for c in cases}) != len(cases) or not cases:
        raise EvaluationError("Case IDs must be present and unique.")
    for case in cases:
        if (case["expected"]["outcome"] not in CHALLENGE_OUTCOMES
                or case["risk"] not in ("low", "high")):
            raise EvaluationError(f"Bad label in {case['id']}.")
    return cases


def challenge_outcome(result: config.CheckResult) -> str:
    if result.status == "pass":
        return "SUPPORTED"
    code = result.detail.get("code")
    if code == "contradiction":
        return "CONTRADICTED"
    return "ERROR" if code == "unavailable" else "NOT_ESTABLISHED"


def run_challenge(cases: list, scorer: Callable) -> list[dict]:
    """One row per case. The checker gets the claim, the passages and the
    risk flag; nothing under "expected" reaches it."""
    rows = []
    for case in cases:
        passages = [executor.Passage(f"{case['id']}-{n}", text)
                    for n, text in enumerate(case["passages"], 1)]
        started = time.perf_counter()
        result = executor.check_nli(case["claim"], passages, scorer,
                                    strict=case["risk"] == "high")
        rows.append({
            "id": case["id"], "category": case["category"],
            "risk": case["risk"],
            "relationship": case["expected"]["relationship"],
            "expected": case["expected"]["outcome"],
            "predicted": challenge_outcome(result),
            "code": result.detail.get("code"),
            "conflict": result.detail.get("conflicting_evidence"),
            "reason": result.reason,
            "seconds": round(time.perf_counter() - started, 4)})
    return rows


def challenge_report(rows: list) -> dict:
    """Counts first. A figure with nothing to divide by is None."""
    def ratio(k: int, n: int) -> Optional[float]:
        return round(k / n, 4) if n else None

    def right(subset: list) -> dict:
        k = sum(r["predicted"] == r["expected"] for r in subset)
        return {"correct": k, "n": len(subset),
                "accuracy": ratio(k, len(subset))}

    said = [r for r in rows if r["predicted"] == "CONTRADICTED"]
    real = [r for r in rows if r["expected"] == "CONTRADICTED"]
    other = [r for r in rows if r["expected"] != "CONTRADICTED"]
    hit = sum(r["expected"] == "CONTRADICTED" for r in said)
    wrong_support = [r for r in rows if r["predicted"] == "SUPPORTED"
                     and r["expected"] != "SUPPORTED"]
    columns = CHALLENGE_OUTCOMES + ("ERROR",)
    seconds = [r["seconds"] for r in rows]
    return {
        "cases": len(rows), "overall": right(rows),
        "overall_wilson_95": proportion(
            right(rows)["correct"], len(rows)).get("wilson_95"),
        "by_category": {c: right([r for r in rows if r["category"] == c])
                        for c in sorted({r["category"] for r in rows})},
        "by_relationship": {
            name: dict(Counter(r["predicted"] for r in rows
                               if r["relationship"] == name))
            for name in sorted({r["relationship"] for r in rows})},
        "confusion_expected_by_predicted": {
            e: {c: sum(r["expected"] == e and r["predicted"] == c
                       for r in rows) for c in columns}
            for e in CHALLENGE_OUTCOMES},
        "contradiction": {
            "true_positive": hit, "false_positive": len(said) - hit,
            "false_negative": len(real) - hit,
            "precision": ratio(hit, len(said)),
            "recall": ratio(hit, len(real)),
            "false_positive_rate": ratio(len(said) - hit, len(other)),
            "false_negative_rate": ratio(len(real) - hit, len(real))},
        "wrongly_supported": len(wrong_support),
        "high_risk": {
            **right([r for r in rows if r["risk"] == "high"]),
            "wrongly_supported": sum(r["risk"] == "high"
                                     for r in wrong_support)},
        "irrelevant_called_contradiction": sum(
            r["relationship"] == "IRRELEVANT" for r in said),
        "ambiguous": dict(Counter(r["predicted"] for r in rows
                                  if r["relationship"] == "AMBIGUOUS")),
        "always_not_established_would_score": ratio(
            sum(r["expected"] == "NOT_ESTABLISHED" for r in rows), len(rows)),
        "errors": sum(r["predicted"] == "ERROR" for r in rows),
        "seconds": {"total": round(sum(seconds), 2),
                    "mean": ratio(sum(seconds), len(seconds)),
                    "max": max(seconds, default=None)}}


def build_components() -> executor.Components:
    """The real retriever, evidence model and model client, for a
    calibration run. Refused unless live calls are on in this process and
    the call limits can cover the split. Building them makes no call."""
    if config.LIVE_CALLS_ENABLED is not True:
        raise EvaluationError(
            "Live calls are off, so real calibration cannot run.")
    needed = config.SPLIT_SIZES["calib"]        # at least one call each
    allowed = min(limit for limit in (config.DAILY_CALL_CAP or 0,
                                      config.LIVE_ATTEMPT_TOTAL)
                  if limit is not None)
    if allowed < needed:
        raise EvaluationError(
            f"Calibration needs at least {needed} model calls and the "
            f"configured limits allow {allowed}. Nothing was run.")
    try:
        retriever = data_prep.HandbookRetriever()
    except Exception as exc:  # noqa: BLE001 - report the type only
        raise EvaluationError(
            f"The knowledge base cannot be used ({type(exc).__name__}).")
    nli = executor.LocalNLI()
    nli.load()
    import app

    return executor.Components(llm=executor.LiveLLM(), retriever=retriever,
                               nli=nli,
                               similarity=app.load_similarity().scorer)


# ================================================= final evaluation (12.1)
# The only code that opens data/test/, and only after the gates pass.
FINAL_TAG = "final-eval"


def final_gates(root: Any = None) -> list[str]:
    """Why a final run may not start. Empty means the frozen configuration
    is tagged final-eval, checked out, and unchanged."""
    where = str(root or config.PROJECT_ROOT)

    def git(*args: str) -> Optional[str]:
        try:
            done = subprocess.run(["git", "-C", where, *args], timeout=30,
                                  capture_output=True, text=True)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    tagged = git("rev-parse", "--verify", f"refs/tags/{FINAL_TAG}^{{commit}}")
    changes = git("status", "--porcelain", "--untracked-files=no")
    problems = []
    if head is None or changes is None:
        return ["the Git state could not be read"]
    if tagged is None:
        problems.append(f"the {FINAL_TAG} tag does not exist")
    elif tagged != head:
        problems.append(f"the {FINAL_TAG} tag is not the current commit")
    if changes:
        problems.append("there are uncommitted changes to tracked files")
    return problems


def load_test_items(path: Path) -> list:
    """The frozen test set: the full size, approved, IDs unique."""
    if not path.exists():
        raise EvaluationError(f"{path.name} does not exist.")
    items = [data_prep.item_from_dict(json.loads(line), path.name)
             for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    wanted = config.SPLIT_SIZES["test"]
    if len(items) != wanted or len({i.id for i in items}) != wanted:
        raise EvaluationError(
            f"{wanted} test items with unique IDs are needed.")
    if any(i.split != "test" or i.review_status != "approved"
           for i in items):
        raise EvaluationError("Every item must be an approved test item.")
    return items


def _head_commit() -> Optional[str]:
    try:
        done = subprocess.run(
            ["git", "-C", str(config.PROJECT_ROOT), "rev-parse", "HEAD"],
            timeout=30, capture_output=True, text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def run_final(items: list, make_components: Callable, out_dir: Any, *,
              components_label: str, real: bool,
              arms: tuple = ARMS, commit: Optional[str] = None) -> dict:
    """Every item through every arm with one grading method. Writes
    runs.jsonl and answers.jsonl as it goes (so a stopped run keeps its
    results), then metrics.json and report.md. Never overwrites.

    real=False labels the output as a pipeline test: it is not a result,
    and no quality figure is produced from it."""
    out = Path(out_dir)
    if any((out / n).exists() for n in ("metrics.json", "runs.jsonl")):
        raise EvaluationError(
            f"{out.name} already holds results. They are never overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    inputs, keys, labels = [], {}, {}
    for item in items:
        query, expect = _question(item)
        inputs.append(PairInput(item.id, query.text, expect, item.source,
                                query.image_path))
        keys[item.id] = item
        labels[item.id] = item_labels(item)
    grades: dict = {}
    first_grades: dict = {}
    run_date = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pending: list = []
    traces: list = []
    references: dict = {}

    def keep(record: dict, trace: Optional[config.Trace]) -> None:
        answer = None if trace is None else trace.answer
        if answer is not None:
            answer = llm_client.redact(answer)
        with open(out / "runs.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        who = {"input_id": record["input_id"], "arm": record["arm"]}
        with open(out / "answers.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({**who, "answer": answer},
                                    ensure_ascii=False) + "\n")
        if trace is None:
            return
        item = keys[record["input_id"]]
        verdict = judge(item, answer, trace, record["arm"], "final")
        if verdict is not None:
            grades[(record["input_id"], record["arm"])] = verdict
        if record["arm"] != "adaptive" or not record["escalations"]:
            return
        before = trace.first_answer
        if before is not None:
            before = llm_client.redact(before)
        if before is not None and before == answer:
            first_grades[record["input_id"]] = "same"
            return
        earlier = dataclasses.replace(
            trace, request_id=f"{trace.request_id}-first",
            answer=trace.first_answer)
        verdict = judge(item, before, earlier, record["arm"], "first")
        if verdict is not None:
            first_grades[record["input_id"]] = verdict

    def judge(item: Any, answer: Optional[str], trace: config.Trace,
              arm: str, attempt: str) -> Optional[bool]:
        """A grade from the answer key, or None after putting the answer
        on the blind sheet."""
        if item.source in AUTO_GRADED:
            found = grade(item.source, "" if answer is None
                          else f"ANSWER: {answer}", item.answer_key)
            if found.correct is not None:
                return found.correct
        if answer is None:                       # no answer is a failure
            return False
        pending.append({"input_id": item.id, "arm": arm,
                        "request_id": trace.request_id, "attempt": attempt})
        traces.append(trace)
        references[trace.request_id] = json.dumps(item.answer_key,
                                                  ensure_ascii=False)
        return None

    first = run_paired(inputs, make_components, arms=arms,
                       components_label=components_label,
                       cache_dir=out.parent / f"{out.name}_cache",
                       on_run=keep)
    report = summarise(first["runs"], [i.id for i in inputs], arms,
                       grades if real else None, components_label,
                       labels=labels,
                       first_grades=first_grades if real else None)
    report["final"] = {
        "real_components": bool(real),
        "commit": commit, "run_date_utc": run_date,
        "result_kind": "real-model evaluation" if real else
        "PIPELINE TEST with fake or scripted components: NOT A RESULT",
        "auto_graded_runs": len(grades) if real else 0,
        "runs_needing_a_person": len(pending),
        "grading": "ARC, SQuAD and GSM8K by answer key; other sources by "
                   "the author on a blind sheet"}
    if traces:
        review_export(traces, out / "review", references)
    (out / "grades.json").write_text(json.dumps({
        "real_components": bool(real), "components": components_label,
        "arms": list(arms), "ids": [i.id for i in inputs],
        "automatic": [[i, a, ok] for (i, a), ok in grades.items()],
        "first_automatic": first_grades, "labels": labels,
        "commit": commit, "run_date_utc": run_date,
        "pending": pending}, indent=1) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(export_report(report) + "\n",
                                      encoding="utf-8")
    (out / "report.md").write_text(final_markdown(report), encoding="utf-8")
    return report


def final_regrade(out_dir: Any) -> dict:
    """Merge the author's grades into a finished run. It reads only the
    run's own files, never the test set, and writes metrics_graded.json."""
    out = Path(out_dir)
    saved = json.loads((out / "grades.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (out / "runs.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    grades = {(i, a): ok for i, a, ok in saved["automatic"]}
    judged = {r["request_id"]: r["correctness"]
              for r in read_review(out / "review") if r["graded"]}
    missing = [p for p in saved["pending"] if p["request_id"] not in judged]
    if missing:
        raise EvaluationError(f"{len(missing)} answers still need a grade.")
    first_grades = dict(saved.get("first_automatic") or {})
    for row in saved["pending"]:
        label = judged[row["request_id"]]
        if label == "uncertain":
            continue
        if row.get("attempt") == "first":
            first_grades[row["input_id"]] = label == "correct"
        else:
            grades[(row["input_id"], row["arm"])] = label == "correct"
    real = saved["real_components"]
    report = summarise(records, saved["ids"], tuple(saved["arms"]),
                       grades if real else None, saved["components"],
                       labels=saved.get("labels"),
                       first_grades=first_grades if real else None)
    report["final"] = {
        "real_components": saved["real_components"],
        "commit": saved.get("commit"),
        "run_date_utc": saved.get("run_date_utc"),
        "result_kind": "real-model evaluation, hand grades merged"
        if saved["real_components"] else
        "PIPELINE TEST with fake or scripted components: NOT A RESULT",
        "runs_needing_a_person": 0}
    _write_new(out / "metrics_graded.json", export_report(report) + "\n")
    return report


def _shown(p: Any) -> str:
    """k of n with its interval, or that it was not measured."""
    if not isinstance(p, dict) or p.get("value") is None:
        return NOT_MEASURED
    return f"{p['k']} of {p['n']} ({p['value']}, 95% {p['wilson_95']})"


def _spec_markdown(report: dict) -> list:
    final, own = report["final"], report["neuroroute"]
    gate = own["risk_gate"].get("overall")
    high = own["high_risk_by_label"]
    rescue = own["escalation"]
    lines = ["", f"Commit: {final.get('commit') or 'not recorded'}. Run "
             f"date (UTC): {final.get('run_date_utc') or 'not recorded'}.",
             "", "## NeuroRoute only", "",
             "| Figure | Value |", "|---|---|"]
    if gate:
        lines += [f"| Risk gate TP / FP / FN | {gate['tp']} / {gate['fp']} "
                  f"/ {gate['fn']} |",
                  f"| Risk gate precision | {_shown(gate['precision'])} |",
                  f"| Risk gate recall | {_shown(gate['recall'])} |"]
    else:
        lines.append(f"| Risk gate | {NOT_MEASURED} |")
    lines += [
        f"| High risk verified / flagged / bypassed | {high['verified']} / "
        f"{high['flagged']} / {high['bypassed']} of "
        f"{high['labelled_high_risk']} |",
        f"| Items escalated | {rescue['escalated']} |",
        f"| Escalation rescue rate | {_shown(rescue.get('rescue_rate'))} |"]
    for name in ("reasoning", "retrieval"):
        found = own["routing_labels"][name]
        lines.append(f"| Agreement with {name} labels | "
                     f"{_shown(found.get('agreement'))} |")
    lines += ["", "Status distribution, confusion matrices, per-graph "
              "figures and reliability against test accuracy are in "
              "metrics.json. The actual bill is not recorded here."]
    return lines


def final_markdown(report: dict) -> str:
    lines = ["# NeuroRoute evaluation", "",
             f"**{report['final']['result_kind']}**", "",
             f"Components: {report['components']}", "",
             f"Pairs complete: {report['pairs']['completed']} of "
             f"{report['pairs']['eligible']}", "",
             "| Arm | Completed | Errors | Mean model calls | Escalated "
             "| Accuracy (95% Wilson) |", "|---|---|---|---|---|---|"]
    for arm, s in report["arm_summary"].items():
        q = s["quality"]
        accuracy = (f"{q['value']} {q['wilson_95']} (n={q['n']})"
                    if q["status"] == "measured" else NOT_MEASURED)
        lines.append(
            f"| {arm} | {s['completed']} | {s['errors']} | "
            f"{s['model_calls']['mean']} | {s['runs_that_escalated']} | "
            f"{accuracy} |")
    lines += _spec_markdown(report)
    differences = report.get("paired_differences") or {}
    if differences:
        lines += ["", "## NeuroRoute minus each baseline (paired bootstrap)",
                  "", "| Baseline | Figure | n | Difference | 95% interval |",
                  "|---|---|---|---|---|"]
        lines += [f"| {arm} | {name} | {d['n']} | {d['difference']} | "
                  f"{d['interval_95']} |"
                  for arm, entry in differences.items()
                  for name, d in entry.items()]
        lines += ["", "An interval that includes zero supports no claim."]
    lines += ["", "Budgets differ between arms; see `arm_budgets` in "
              "metrics.json. Cost is calculated from list prices, not a "
              "bill. Fewer calls alone is not evidence that an arm is "
              "better.", ""]
    return "\n".join(lines)


def final_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="evaluate.py --final")
    parser.add_argument("--live", action="store_true",
                        help="use the real models (needs your go-ahead)")
    args = parser.parse_args(argv)
    try:
        problems = final_gates()
        if problems:
            raise EvaluationError(
                "The final evaluation may not start: " + "; ".join(problems))
        if not args.live:
            raise EvaluationError(
                "A final result needs real models: add --live.")
        needed = config.SPLIT_SIZES["test"] * len(ARMS)
        allowed = min(config.LIVE_DEMO_DAILY_CAP or 0,
                      config.LIVE_DEMO_ATTEMPT_TOTAL or needed)
        if allowed < needed:
            raise EvaluationError(
                f"The run needs at least {needed} model calls and the "
                f"configured limits allow {allowed}. Nothing was opened.")
        import app

        items = load_test_items(
            Path(config.DATA_DIR) / "test" / "test.jsonl")
        app.enable_live()
        retriever, nli = app.load_retriever(), executor.LocalNLI()
        nli.load()          # loading is not part of any measured latency
        similarity = app.load_similarity().scorer       # as the app uses it
        trained = app.use_classifiers([])               # config.py only

        def make(_item: PairInput, _arm: str) -> executor.Components:
            return executor.Components(
                llm=executor.LiveLLM(llm_client.LLMClient()),
                retriever=retriever, nli=nli,
                verifier=executor.LLMVerifier(), similarity=similarity,
                image_reader=executor.ModelImageReader(),
                **app.ESTIMATORS)

        run_final(items, make, Path(config.RESULTS_DIR) / "final",
                  commit=_head_commit(),
                  components_label="the configured live models; routing by "
                  + ("trained classifiers" if trained else "keyword rules"),
                  real=True)
    except (EvaluationError, data_prep.DataPrepError,
            router.RoutingError) as exc:
        print(f"STOPPED: {exc}")
        return 1
    print("Wrote results/final/.")
    return 0


# ================================================= answer review (phase 3)
# A person grades answers that were really given. This is a REPORT: only
# build_records() (the calibration pipeline) can feed acceptance.
CORRECTNESS = ("correct", "partially_correct", "incorrect", "uncertain")
EVIDENCE = ("sufficient", "insufficient", "not_applicable", "uncertain")
CONTRADICTION = ("yes", "no", "uncertain")
_REVIEW_SHOWN = ["question", "answer", "reference_answer", "passage_ids"]
_REVIEW_LABELS = ["correctness", "evidence", "contradiction", "grader_id",
                  "graded_at"]
_REVIEW_COLUMNS = ["row_id", *_REVIEW_SHOWN, *_REVIEW_LABELS]


def _review_row(trace: Any, references: dict) -> tuple[dict, dict]:
    """(what the grader sees, what stays hidden) for one stored trace."""
    if is_dataclass(trace):
        trace = asdict(trace)
    query = trace.get("query") or {}
    steps = trace.get("steps") or []
    replies = [s for s in steps if s.get("node") == "llm" and s.get("model")]
    model = replies[-1]["model"] if replies else None
    if model is None:
        source = "tool"
    else:
        source = "scripted" if model.startswith("simulated") else "model"
    found = [i for s in steps if s.get("node") == "retrieve"
             for i in (s.get("detail") or {}).get("ids", [])]
    text = lambda v: data_prep._cell(  # noqa: E731 - redacted sheet cell
        " ".join(llm_client.redact(str(v or "")).split()))
    shown = {"question": text(query.get("text")),
             "answer": text(trace.get("answer")),
             "reference_answer": text(
                 references.get(trace.get("request_id"))),
             "passage_ids": text(" ".join(dict.fromkeys(found)))}
    graph = (trace.get("totals") or {}).get("final_graph") or (
        trace.get("graph") or {}).get("name")
    hidden = {
        "request_id": trace.get("request_id"), "route": graph,
        "model": model, "source": source,
        "dataset_group": query.get("group"),
        "status": trace.get("status"),
        "verification": {n: c.get("status")
                         for n, c in (trace.get("checks") or {}).items()}}
    return shown, hidden


def review_export(traces: list, out_dir: Any = None,
                  references: Optional[dict] = None) -> int:
    """A blind CSV of answers not yet on a sheet: no route, model, status
    or check results. Those stay in the matching .map.json file."""
    folder = Path(out_dir or Path(config.LOGS_DIR) / "review")
    done = set()
    for path in folder.glob("*.map.json"):
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
        done |= {r["request_id"] for r in rows.values()}
    rows, mapping = [], {}
    for trace in traces:
        shown, hidden = _review_row(trace, references or {})
        if not shown["answer"] or hidden["request_id"] in done:
            continue
        done.add(hidden["request_id"])
        row_id = "r" + secrets.token_hex(8)
        rows.append({"row_id": row_id, **shown,
                     **{c: "" for c in _REVIEW_LABELS}})
        mapping[row_id] = {**hidden, "shown": shown}
    if not rows:
        return 0
    secrets.SystemRandom().shuffle(rows)
    folder.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(6)
    _write_new(folder / f"review_{token}.map.json",
               json.dumps({"rows": mapping}, indent=1) + "\n")
    with open(folder / f"review_{token}.csv", "x", encoding="utf-8-sig",
              newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def read_review(folder: Path) -> list[dict]:
    """Graded and ungraded rows joined to what was hidden. A changed,
    missing or extra row, or an unknown label, stops the report."""
    joined = []
    for map_path in sorted(folder.glob("review_*.map.json")):
        mapping = json.loads(map_path.read_text(encoding="utf-8"))["rows"]
        path = folder / map_path.name.replace(".map.json", ".csv")
        if not path.exists():
            raise EvaluationError(f"{path.name} is missing.")
        text = path.read_text(encoding="utf-8-sig")
        rows = list(csv.DictReader(text.splitlines(keepends=True)))
        if sorted(r.get("row_id") or "" for r in rows) != sorted(mapping):
            raise EvaluationError(
                f"{path.name}: rows are missing, added or duplicated.")
        for row in rows:
            hidden = mapping[row["row_id"]]
            if any((row.get(c) or "") != hidden["shown"][c]
                   for c in _REVIEW_SHOWN):
                raise EvaluationError(
                    f"{path.name}: something besides the labels changed.")
            labels = {c: (row.get(c) or "").strip() for c in _REVIEW_LABELS}
            for name, allowed in (("correctness", CORRECTNESS),
                                  ("evidence", EVIDENCE),
                                  ("contradiction", CONTRADICTION)):
                labels[name] = labels[name].lower()
                if labels[name] and labels[name] not in allowed:
                    raise EvaluationError(
                        f"{path.name}: {name} must be one of {allowed}.")
            joined.append({**hidden, **labels,
                           "graded": bool(labels["correctness"]
                                          and labels["grader_id"])})
    return joined


def _group_reliability(rows: list) -> dict:
    """Correct out of judged. "uncertain" is not judged; partly correct is
    not correct. No rate below the minimum sample."""
    judged = [r for r in rows if r["correctness"] != "uncertain"]
    n = len(judged)
    k = sum(r["correctness"] == "correct" for r in judged)
    if n < config.MIN_GROUP_N:
        return {"n": n, "needed": config.MIN_GROUP_N,
                "status": "insufficient data", "rate": None,
                "wilson_95": None}
    result = proportion(k, n)
    return {"n": n, "k": k, "status": "eligible", "rate": result["value"],
            "wilson_95": result["wilson_95"]}


def reliability_report(rows: list) -> dict:
    """Only answers a person graded, from a real model, are counted."""
    graded = [r for r in rows if r["graded"]]
    counted = [r for r in graded if r["source"] == "model"]

    def by(key: str) -> dict:
        names = sorted({str(r[key]) for r in counted})
        return {name: _group_reliability(
            [r for r in counted if str(r[key]) == name]) for name in names}

    contradiction = [r for r in counted
                     if r["contradiction"] in ("yes", "no")]
    return {
        "note": "Informational. Acceptance uses only calibration records. "
                "A rate describes a group of answers, not one answer.",
        "answers_on_sheets": len(rows), "graded": len(graded),
        "ungraded": len(rows) - len(graded),
        "graded_but_not_counted": dict(Counter(
            r["source"] for r in graded if r["source"] != "model")),
        "counted_model_answers": len(counted),
        "correctness": dict(Counter(r["correctness"] for r in counted)),
        "evidence": dict(Counter(
            r["evidence"] or "not_given" for r in counted)),
        "contradiction_rate": proportion(
            sum(r["contradiction"] == "yes" for r in contradiction),
            len(contradiction)),
        "by_route": by("route"), "by_model": by("model"),
        "by_dataset_group": by("dataset_group")}


def main(argv: Optional[list[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--final"]:
        return final_main(argv[1:])
    parser = argparse.ArgumentParser(description="NeuroRoute calibration.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calibrate-run")
    p.add_argument("--pass", dest="number", type=int, choices=(1, 2),
                   required=True)
    p.add_argument("--live", action="store_true",
                   help="use the real models (needs your go-ahead)")
    sub.add_parser("grading-sheet")
    sub.add_parser("status")
    sub.add_parser("build-records")
    sub.add_parser("paired-demo")
    sub.add_parser("review-sheet")
    sub.add_parser("review-report")
    sub.add_parser("final-grades")
    ec = sub.add_parser("evidence-challenge")
    ec.add_argument("--file", required=True, help="a challenge .jsonl")
    ec.add_argument("--out", required=True, help="new file for the results")
    d = sub.add_parser("dev-metrics")
    d.add_argument("--confirm-sheets", required=True)
    d.add_argument("--out", help="default: results/dev/metrics.json")
    r = sub.add_parser("routing")
    r.add_argument("--split", choices=ROUTING_SPLITS, default="tune")
    r.add_argument("--out",
                   help="default: results/dev/routing_<split>/metrics.json")
    c = sub.add_parser("risk-cutoffs")
    c.add_argument("--out",
                   help="default: results/dev/risk_cutoffs/metrics.json")
    k = sub.add_parser("kb-compare")
    k.add_argument("--out",
                   help="default: results/dev/kb_trial/metrics.json")
    h = sub.add_parser("kb-risk-search")
    h.add_argument("--out", help="default: results/dev/kb_trial_risk/"
                                 "metrics.json")
    b = sub.add_parser("benchmark")
    b.add_argument("--nli", action="store_true",
                   help="also time the local evidence model")
    b.add_argument("--out", help="folder; default results/dev/"
                                 "offline_benchmark")
    m = sub.add_parser("model-study")
    m.add_argument("--out", help="default: results/dev/model_study/"
                                 "metrics.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "review-sheet":
            import app

            records, note = app.load_stored_traces()
            added = review_export([r["trace"] for r in records
                                   if r.get("trace")])
            print(note or f"{added} answers to grade in logs/review/.")
        elif args.command == "review-report":
            folder = Path(config.LOGS_DIR) / "review"
            report = reliability_report(read_review(folder))
            target = folder / "reliability_report.json"
            target.write_text(json.dumps(report, indent=2, sort_keys=True)
                              + "\n", encoding="utf-8")
            print(f"{report['graded']} graded answers. Wrote {target}")
        elif args.command == "final-grades":
            final_regrade(Path(config.RESULTS_DIR) / "final")
            print("Wrote results/final/metrics_graded.json.")
        elif args.command == "evidence-challenge":
            if Path(args.out).exists():
                raise EvaluationError("The results file already exists.")
            cases = load_challenge(args.file)
            scorer = executor.LocalNLI()
            scorer.load()
            rows = run_challenge(cases, scorer)
            report = challenge_report(rows)
            _write_new(Path(args.out), json.dumps({
                "file_sha256": hashlib.sha256(
                    Path(args.file).read_bytes()).hexdigest(),
                "code_sha256": {n: hashlib.sha256(Path(m.__file__).read_bytes(
                    )).hexdigest() for n, m in (("executor", executor),
                                                ("config", config))},
                "model": scorer.provenance, "metrics": report,
                "cases": rows}, indent=1) + "\n")
            print(json.dumps(report, indent=1))
        elif args.command == "paired-demo":
            report = paired_demo()
            print(f"Wrote {config.PAIRED_REPORT_PATH}: "
                  f"{report['pairs']['completed']} of "
                  f"{report['pairs']['eligible']} pairs complete. "
                  "STRUCTURAL ONLY; quality NOT MEASURED.")
        elif args.command == "routing":
            result, target = write_routing_report(args.split, args.out)
            _print_routing(result)
            print(f"Wrote {target}")
        elif args.command == "risk-cutoffs":
            target = _path(args.out or Path(config.RESULTS_DIR) / "dev"
                           / "risk_cutoffs" / "metrics.json")
            found = tune_risk_cutoffs(data_prep.load_minilm_local_only())
            _write_new(target, json.dumps(found, indent=2) + chr(10))
            print(f"T_low {found['t_low']}, T_high {found['t_high']}; "
                  f"meets recall target: {found['meets_target']}. Nothing "
                  f"was changed. Wrote {target}")
        elif args.command == "kb-compare":
            target = _path(args.out or Path(config.RESULTS_DIR) / "dev"
                           / "kb_trial" / "metrics.json")
            if target.exists():
                raise EvaluationError(
                    f"{target.name} already exists. Measurement files are "
                    "never overwritten.")
            found = run_kb_compare(data_prep.load_minilm_local_only())
            _write_new(target, json.dumps(found, indent=2) + chr(10))
            print(f"Nothing was changed. Wrote {target}")
        elif args.command == "kb-risk-search":
            target = _path(args.out or Path(config.RESULTS_DIR) / "dev"
                           / "kb_trial_risk" / "metrics.json")
            if target.exists():
                raise EvaluationError(
                    f"{target.name} already exists. Measurement files are "
                    "never overwritten.")
            found = run_kb_risk_search(data_prep.load_minilm_local_only())
            _write_new(target, json.dumps(found, indent=2) + chr(10))
            print(f"Nothing was changed. Wrote {target}")
        elif args.command == "benchmark":
            run_offline_benchmark(args.out, args.nli)
            print("Wrote metrics.json and report.md. No model was called.")
        elif args.command == "model-study":
            target = _path(args.out or Path(config.RESULTS_DIR) / "dev"
                           / "model_study" / "metrics.json")
            if target.exists():
                raise EvaluationError(
                    f"{target.name} already exists. Measurement files are "
                    "never overwritten.")
            study = model_study(data_prep.load_minilm_local_only(),
                                "local-minilm")
            _write_new(target, json.dumps(
                study, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            _print_study(study)
            print(f"Wrote {target}")
        elif args.command == "dev-metrics":
            _print_dev(dev_metrics(args.confirm_sheets, args.out))
        elif args.command == "calibrate-run":
            if config.CALIBRATION_MODE_ENABLED is not True:
                raise EvaluationError("Calibration is disabled.")
            if args.live:
                import app

                app.enable_live()
            collect(args.number, build_components())
            print("Collected.")
        elif args.command == "status":
            for row in workflow_status():
                mark = "done " if row["done"] else "TODO "
                print(f"{mark}{row['step']}: {row['state']} "
                      f"[{row['who']}] -> {row['how']}")
        elif args.command == "grading-sheet":
            print(f"{grading_sheet()} answers to grade.")
        else:
            for group, n in build_records().items():
                note = "" if n >= config.MIN_GROUP_N else " (insufficient)"
                print(f"{group}: {n} cases{note}")
            print("After checking the file, set "
                  "config.APPROVED_RECORDS_SHA256 yourself to:")
            print(_sha(Path(config.RELIABILITY_PATH)))
    except (EvaluationError, data_prep.DataPrepError,
            router.RoutingError) as exc:
        print(f"STOPPED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
