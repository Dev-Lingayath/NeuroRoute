"""evaluate.py - calibration, and offline development measurements.

Commands (in this order):
  calibrate-run --pass 1   first attempts, one fixed graph per item
  grading-sheet            blind batch for the author to grade
  calibrate-run --pass 2   escalated paths, leave-one-out
  grading-sheet
  build-records            counts per exact path -> reliability.json

It reads ONLY the calibration split, and checks every item against the
author's confirmed decisions. Calibration answers are graded by the
author, never by this code. There is no --final command yet. Collection is off by
default (config.CALIBRATION_MODE_ENABLED).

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
import contextlib
import csv
import gc
import hashlib
import json
import math
import os
import platform
import re
import secrets
import shutil
import statistics
import string
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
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
    return config.Query(item.id, text, group=item.source), expect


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
                "latency_basis": "none", "estimated_counts": None}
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
        "estimated_counts": plan}


def run_paired(inputs: list, make_components: Callable, *,
               arms: tuple = ARMS, rotate: bool = True,
               grades: Optional[dict] = None,
               components_label: str = "unlabelled") -> dict:
    """Run every input through every arm and return the report.

    make_components(item, arm) builds FRESH components for each run. A
    run that raises is recorded as an error and the pair stays in the
    report as incomplete; nothing is dropped. `grades` maps
    (input_id, arm) to True/False from independent human grading; it is
    never produced here."""
    ids = [i.id for i in inputs]
    if len(set(ids)) != len(ids) or not all(ids):
        raise EvaluationError("Input ids must be non-empty and unique: "
                              "they are what pairs the arms.")
    unknown = [a for a in arms if a not in ARM_GRAPHS]
    if unknown or len(set(arms)) != len(arms) or not arms:
        raise EvaluationError(f"Unknown or repeated arms: {unknown}")
    records = []
    with baseline_mode():
        for index, item in enumerate(inputs):
            query = config.Query(item.id, item.text, group=item.group)
            for position, arm in enumerate(arm_order(index, arms, rotate)):
                trace, error = None, None
                try:
                    components = make_components(item, arm)
                    if arm == "adaptive":
                        trace = executor.run(query, components)
                    else:
                        trace = executor.run_baseline(
                            query, components, ARM_GRAPHS[arm],
                            item.expect)
                except Exception as exc:  # noqa: BLE001 - kept, not hidden
                    error = type(exc).__name__
                records.append(_record(item, arm, position, trace, error))
    return summarise(records, ids, arms, grades, components_label, rotate)


def _stats(values: list) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(values), "mean": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4)}


def _table_without(records: list, run: dict) -> dict:
    """Real node timings of every OTHER run, so a run is never part of
    its own estimate."""
    return executor.timing_table(
        config.NodeRun(node=t["kind"], kind=t["kind"], status=t["status"],
                       attempt=1, ms=t["ms"], source=t["source"],
                       output={"cached": t["cached"]})
        for r in records if r is not run for t in r["node_timings"])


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
        "planned_model_calls": _stats([
            r["estimated_counts"]["model_calls_planned"] for r in done
            if r["estimated_counts"]]),
        "measured_latency": {
            "valid_samples": len(valid), "of_completed": len(done),
            "ms": _stats([r["wall_ms"] for r in valid]) if valid else None,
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
        "quality": quality}


def summarise(records: list, ids: list, arms: tuple,
              grades: Optional[dict], components_label: str,
              rotate: bool = True) -> dict:
    """The report from run records. Every eligible id appears in the pair
    accounting, and a failed or missing run keeps its pair visible."""
    by_arm = {a: [r for r in records if r["arm"] == a] for a in arms}
    done = {(r["input_id"], r["arm"]) for r in records
            if r["run_status"] == "completed"}
    complete = [i for i in ids if all((i, a) in done for a in arms)]
    incomplete = [i for i in ids if i not in complete]
    summary = {a: _arm_summary(by_arm[a], len(ids), grades, a, records)
               for a in arms}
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
        "conditions": list(CONDITIONS), "order_rotated": bool(rotate),
        "pairs": {"eligible": len(ids), "completed": len(complete),
                  "incomplete": len(incomplete),
                  "incomplete_ids": incomplete,
                  "complete_ids": complete},
        "arm_summary": summary, "structural_difference": difference,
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


def build_components() -> executor.Components:
    raise EvaluationError(
        "The retriever, evidence model and live backend are not built, "
        "so real calibration cannot run.")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroRoute calibration.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("calibrate-run")
    p.add_argument("--pass", dest="number", type=int, choices=(1, 2),
                   required=True)
    sub.add_parser("grading-sheet")
    sub.add_parser("build-records")
    sub.add_parser("paired-demo")
    d = sub.add_parser("dev-metrics")
    d.add_argument("--confirm-sheets", required=True)
    d.add_argument("--out", help="default: results/dev/metrics.json")
    r = sub.add_parser("routing")
    r.add_argument("--split", choices=ROUTING_SPLITS, default="tune")
    r.add_argument("--out",
                   help="default: results/dev/routing_<split>/metrics.json")
    m = sub.add_parser("model-study")
    m.add_argument("--out", help="default: results/dev/model_study/"
                                 "metrics.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "paired-demo":
            report = paired_demo()
            print(f"Wrote {config.PAIRED_REPORT_PATH}: "
                  f"{report['pairs']['completed']} of "
                  f"{report['pairs']['eligible']} pairs complete. "
                  "STRUCTURAL ONLY; quality NOT MEASURED.")
        elif args.command == "routing":
            result, target = write_routing_report(args.split, args.out)
            _print_routing(result)
            print(f"Wrote {target}")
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
            collect(args.number, build_components())
            print("Collected.")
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
