"""evaluate.py - calibration only, for now (Stage 4 preparation).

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
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import secrets
import sys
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
    args = parser.parse_args(argv)
    try:
        if args.command == "calibrate-run":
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
