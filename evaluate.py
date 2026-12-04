"""evaluate.py - calibration, and offline development measurements.

Commands (in this order):
  calibrate-run --pass 1   first attempts, one fixed graph per item
  grading-sheet            blind batch for the author to grade
  calibrate-run --pass 2   escalated paths, leave-one-out
  grading-sheet
  build-records            counts per exact path -> reliability.json

It reads ONLY the calibration split, and checks every item against the
author's confirmed decisions. It never grades an answer, never
reports accuracy, and has no --final command yet. Collection is off by
default (config.CALIBRATION_MODE_ENABLED).

Separately, "dev-metrics --confirm-sheets <digest>" makes three offline
DEVELOPMENT measurements (risk gate, keyword routing agreement, source
page retrieval) from the approved calibration sheets. It calls no
language model, needs no switch, and is NOT the specified evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import sys
import tempfile
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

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
            components.retrieval_estimator, components.similarity)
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
            "similarity_risk_layer": "off, as in the application",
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
    d = sub.add_parser("dev-metrics")
    d.add_argument("--confirm-sheets", required=True)
    d.add_argument("--out", help="default: results/dev/metrics.json")
    args = parser.parse_args(argv)
    try:
        if args.command == "dev-metrics":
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
    except (EvaluationError, data_prep.DataPrepError) as exc:
        print(f"STOPPED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
