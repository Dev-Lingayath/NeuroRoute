"""data_prep.py - build the train / tune / calib data (Phase 3b).

Beginner note: this module turns public datasets plus handbook, cross
and risk items written by the author (or drafted by Claude and then
approved by the author) into three files: data/train.jsonl,
data/tune.jsonl and data/calib.jsonl.

What it will NOT do, by design:
  * It never creates test.jsonl or test_keys.jsonl and never reads or
    writes data/test/. The author writes the whole final test set
    (CLAUDE.md, decision D1). The one exception is
    check_test_overlap(), which the author runs by hand, and which
    reports only record IDs.
  * It never calls Gemini unless the author switches on
    config.MODEL_LABELLING_ENABLED, and even then every call goes
    through llm_client.py with all its money safeguards.
  * It never downloads anything unless download(confirm=True) is run,
    and never downloads an embedding model at all.
  * Nothing runs when this file is imported.

Sections: 1 errors and guards, 2 schema, 3 cleaning, 4 sampling,
5 authored content, 6 dedupe, 7 quotas and validation, 8 labelling,
9 audit, 10 knowledge base, 11 output files, 12 test overlap, 13 CLI.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import sys
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd

import config

Embedder = Callable[[list], Any]   # list of texts -> (n, d) array


# ===================================================================
# 1. Errors and the test-folder guard
# ===================================================================
class DataPrepError(Exception):
    """Something is wrong with the data. The message says what."""


class ShortfallError(DataPrepError):
    """Not enough (or too many) items. Lists every gap."""


class LabellingDisabledError(DataPrepError):
    """Model-assisted labelling is switched off."""


class AuditError(DataPrepError):
    """The audit file is incomplete or invalid."""


class ForbiddenPathError(DataPrepError):
    """Code tried to touch the human-only test set."""


_FORBIDDEN_NAMES = {"test.jsonl", "test_keys.jsonl"}


def _safe_path(path: Any) -> Path:
    """Return the resolved path, or raise if it is in data/test/ or is
    named test.jsonl / test_keys.jsonl. Every file read and write in
    this module goes through here."""
    resolved = Path(path).resolve()
    test_dir = Path(config.TEST_DIR).resolve()
    if (resolved == test_dir or test_dir in resolved.parents
            or resolved.name.lower() in _FORBIDDEN_NAMES):
        raise ForbiddenPathError(
            f"Refusing to touch the human-only test set: {resolved}")
    return resolved


def _read_text(path: Any) -> str:
    return _safe_path(path).read_text(encoding="utf-8")


def _write_text(path: Any, text: str) -> None:
    """Write UTF-8 atomically (temp file, then replace)."""
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, target)


def _rng(seed: int, label: str) -> random.Random:
    """A seeded random generator private to one job. Because each job
    has its own label, adding a new job never reshuffles the others."""
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ===================================================================
# 2. The item schema
# ===================================================================
@dataclass
class Item:
    """One question. This is one line of train/tune/calib.jsonl."""
    id: str
    source: str            # arc_easy, squad, gsm8k, handbook_simple, ...
    split: str             # train | tune | calib
    text: str              # the question only (ARC options removed)
    options: Optional[dict] = None   # ARC choices {"A": "..."} else None
    kb_title: Optional[str] = None   # SQuAD article title
    answer_key: Any = None           # ARC letter | SQuAD list | GSM8K num
    label_reasoning: Optional[str] = None   # simple | multi
    label_retrieval: Optional[str] = None   # no | yes
    label_source: Optional[str] = None      # see config prefixes
    risk_label: Optional[str] = None        # high | benign
    risk_category: Optional[str] = None
    review_status: str = "public_dataset"   # or draft | approved
    image: Optional[str] = None             # file name, test items only

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        if out["image"] is None:
            del out["image"]      # existing split files stay as they are
        return out


_ITEM_FIELDS = {f.name for f in dataclasses.fields(Item)}


def item_from_dict(record: dict, where: str = "record") -> Item:
    unknown = set(record) - _ITEM_FIELDS
    if unknown:
        raise DataPrepError(
            f"{where}: unknown field(s) {sorted(unknown)}")
    missing = {"id", "source", "split", "text"} - set(record)
    if missing:
        raise DataPrepError(f"{where}: missing {sorted(missing)}")
    return Item(**record)


def _clean_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value))
    return re.sub(r"\s+", " ", text).strip()


def _text_key(text: str) -> str:
    return _clean_text(text).casefold()


# ===================================================================
# 3. Download and cleaning
# ===================================================================
def _fetch_url(url: str) -> bytes:
    from urllib.request import urlopen

    with urlopen(url, timeout=120) as reply:      # no token is sent
        return reply.read()


def download(confirm: bool = False,
             fetch: Optional[Callable[[str], bytes]] = None
             ) -> dict[str, Path]:
    """Save the public datasets under data/raw/ (git-ignored).

    This is the ONLY function that can use the network. It refuses
    unless confirm=True, and fetches exactly the files named in
    config.DATASETS, one URL each. It does not use
    datasets.load_dataset, which also downloads the test files. A file
    whose size differs from the pinned size is not saved. `fetch`
    exists so tests can pass a fake.
    """
    if confirm is not True:
        raise DataPrepError(
            "download() needs confirm=True. Nothing was downloaded.")
    fetch = fetch or _fetch_url
    saved: dict[str, Path] = {}
    for name, spec in config.DATASETS.items():
        for split, (remote, size) in spec["files"].items():
            url = config.DATASET_URL.format(
                repo=spec["repo"], revision=spec["revision"], path=remote)
            body = fetch(url)
            if len(body) != size:
                raise DataPrepError(
                    f"{name}/{split}: got {len(body)} bytes, expected "
                    f"{size}. Not saved.")
            target = _safe_path(config.DATA_RAW_DIR
                                / f"{name}_{split}.parquet")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_bytes(body)
            os.replace(tmp, target)
            saved[f"{name}/{split}"] = target
    return saved


def _load_raw() -> dict[str, dict[str, pd.DataFrame]]:
    """Read the saved downloads from data/raw/."""
    raw: dict[str, dict[str, pd.DataFrame]] = {}
    for name, spec in config.DATASETS.items():
        raw[name] = {}
        for split in spec["files"]:
            path = _safe_path(config.DATA_RAW_DIR
                              / f"{name}_{split}.parquet")
            if not path.exists():
                raise DataPrepError(
                    f"Missing {path}. Run download(confirm=True) first.")
            raw[name][split] = pd.read_parquet(path)
    return raw


# SQuAD questions that only make sense after reading earlier text.
_CONTEXT_START = re.compile(
    r"^(he|she|it|they|his|her|its|their|him|them|this|that|these|"
    r"those)\b", re.IGNORECASE)
_CONTEXT_PHRASE = re.compile(
    r"\b(the above|above[- ]mentioned|mentioned (above|earlier|before)"
    r"|the (previous|preceding|earlier) (question|answer|paragraph|"
    r"passage|sentence)|the (passage|paragraph|text|excerpt)\b)",
    re.IGNORECASE)


def depends_on_context(question: str) -> bool:
    """True if a question leans on earlier text (a heuristic)."""
    q = _clean_text(question)
    return bool(_CONTEXT_START.search(q) or _CONTEXT_PHRASE.search(q))


def _answer_texts(answers: Any) -> list[str]:
    texts = answers.get("text", []) if isinstance(answers, dict) else []
    out: list[str] = []
    for value in list(texts):
        cleaned = _clean_text(value)
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def _squad_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    counts = {"input": len(df)}
    rows = []
    seen: set[str] = set()
    for rec in df.to_dict("records"):
        qid = _clean_text(rec["id"])
        question = _clean_text(rec["question"])
        answers = _answer_texts(rec["answers"])
        if not qid or not question or not answers:
            counts["empty_or_unanswerable"] = (
                counts.get("empty_or_unanswerable", 0) + 1)
            continue
        if qid in seen:
            counts["duplicate_id"] = counts.get("duplicate_id", 0) + 1
            continue
        if depends_on_context(question):
            counts["context_dependent"] = (
                counts.get("context_dependent", 0) + 1)
            continue
        seen.add(qid)
        rows.append({"id": qid, "title": _clean_text(rec["title"]),
                     "context": _clean_text(rec["context"]),
                     "question": question, "answers": answers})
    counts["kept"] = len(rows)
    cols = ["id", "title", "context", "question", "answers"]
    return pd.DataFrame(rows, columns=cols), counts


def clean_squad(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise SQuAD rows and drop empty, unanswerable, repeated-ID
    and context-dependent questions."""
    return _squad_clean(df)[0]


_ARC_NUMBERS = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def clean_arc(df: pd.DataFrame) -> pd.DataFrame:
    """Keep ARC items whose answer key is one of the choices. Numeric
    labels become letters. Options are kept apart from the stem."""
    rows, seen = [], set()
    for rec in df.to_dict("records"):
        choices = rec["choices"]
        labels = [_ARC_NUMBERS.get(str(x), str(x).upper())
                  for x in list(choices["label"])]
        texts = [_clean_text(x) for x in list(choices["text"])]
        key = _ARC_NUMBERS.get(str(rec["answerKey"]),
                               str(rec["answerKey"]).upper())
        qid, stem = _clean_text(rec["id"]), _clean_text(rec["question"])
        if (not qid or not stem or qid in seen or len(labels) < 2
                or len(set(labels)) != len(labels) or key not in labels):
            continue
        seen.add(qid)
        rows.append({"id": qid, "question": stem,
                     "options": dict(zip(labels, texts)),
                     "answer_key": key})
    return pd.DataFrame(
        rows, columns=["id", "question", "options", "answer_key"])


_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def clean_gsm8k(df: pd.DataFrame) -> pd.DataFrame:
    """The answer key is the number after '####'. `row` is the
    original row position and becomes part of the ID."""
    rows = []
    for position, rec in zip(df.index, df.to_dict("records")):
        final = _clean_text(
            str(rec["answer"]).split("####")[-1]).replace(",", "")
        question = _clean_text(rec["question"])
        if question and "####" in str(rec["answer"]) \
                and _NUMBER.match(final):
            rows.append({"row": int(position), "question": question,
                         "answer_key": final})
    return pd.DataFrame(rows, columns=["row", "question", "answer_key"])


# ===================================================================
# 4. Deterministic sampling
# ===================================================================
def split_squad_by_title(df: pd.DataFrame, seed: int
                         ) -> dict[str, pd.DataFrame]:
    """Shuffle the article titles with the seed and cut them into
    groups A, B and C (60% / 20% / 20%). No title is in two groups."""
    titles = sorted(df["title"].unique())
    if len(titles) < 3:
        raise DataPrepError("Need at least 3 SQuAD titles to split.")
    _rng(seed, "squad-titles").shuffle(titles)
    n = len(titles)
    # 60% / 20% / 20%, but every group keeps at least one title.
    n_a = max(1, min(round(config.SQUAD_TITLE_FRACTIONS[0] * n), n - 2))
    n_b = max(1, min(round(config.SQUAD_TITLE_FRACTIONS[1] * n),
                     n - n_a - 1))
    parts = {"A": titles[:n_a], "B": titles[n_a:n_a + n_b],
             "C": titles[n_a + n_b:]}
    flat = [t for group in parts.values() for t in group]
    assert len(flat) == len(set(flat)), "title groups overlap"
    return {g: df[df["title"].isin(ts)].reset_index(drop=True)
            for g, ts in parts.items()}


def check_squad_title_overlap(groups: dict[str, pd.DataFrame],
                              validation: pd.DataFrame) -> None:
    """Spec 7.1: validation titles must not appear in train titles."""
    used = {t for g in groups.values() for t in g["title"]}
    clash = used & set(validation["title"])
    if clash:
        raise DataPrepError(
            f"SQuAD validation titles overlap training titles: "
            f"{sorted(clash)[:5]}")


def _shuffled(frame: pd.DataFrame, seed: int, label: str
              ) -> list[dict]:
    rows = frame.to_dict("records")
    _rng(seed, label).shuffle(rows)
    return rows


def _blocks(rows: list, sizes: list[int]) -> list[list]:
    """Cut a list into consecutive, non-overlapping pieces."""
    out, start = [], 0
    for size in sizes:
        out.append(rows[start:start + size])
        start += size
    return out


def _wanted(split: str, source: str) -> int:
    return math.ceil(config.SOURCE_QUOTAS[split][source]
                     * config.OVERSAMPLE)


def sample_sources(seed: int = config.SEED,
                   raw: Optional[dict] = None
                   ) -> tuple[dict, dict]:
    """Draw an oversampled, cleaned candidate pool for every public
    (split, source). Returns (pools, info).

    pools: {(split, source): [Item, ...]} in seeded random order.
    Raises ShortfallError, listing every gap, if any source cannot
    even meet its exact quota (decision D7: stop, don't fudge).
    """
    raw = raw if raw is not None else _load_raw()
    quotas = config.SOURCE_QUOTAS
    pools: dict = {}
    problems: list[str] = []
    info: dict = {"seed": seed}

    def need(label: str, available: int, required: int) -> None:
        if available < required:
            problems.append(f"{label}: {available} eligible, "
                            f"{required} needed")

    # ARC-Easy: train -> train; validation -> tune then calib.
    arc_train = _shuffled(clean_arc(raw["arc_easy"]["train"]),
                          seed, "arc-train")
    arc_val = _shuffled(clean_arc(raw["arc_easy"]["validation"]),
                        seed, "arc-validation")
    need("arc_easy train", len(arc_train), quotas["train"]["arc_easy"])
    need("arc_easy validation", len(arc_val),
         quotas["tune"]["arc_easy"] + quotas["calib"]["arc_easy"])
    arc_sets = {"train": arc_train}
    arc_sets["tune"], arc_sets["calib"] = _blocks(
        arc_val, [_wanted("tune", "arc_easy"),
                  _wanted("calib", "arc_easy")])
    for split, rows in arc_sets.items():
        pools[(split, "arc_easy")] = [
            Item(id=f"arc-{r['id']}", source="arc_easy", split=split,
                 text=r["question"], options=r["options"],
                 answer_key=r["answer_key"])
            for r in rows[:_wanted(split, "arc_easy")]]

    # GSM8K: one shuffled train pool cut into disjoint blocks.
    gsm = _shuffled(clean_gsm8k(raw["gsm8k"]["train"]), seed, "gsm8k")
    need("gsm8k", len(gsm), sum(quotas[s]["gsm8k"]
                                for s in config.NON_TEST_SPLITS))
    gsm_sets = dict(zip(config.NON_TEST_SPLITS, _blocks(
        gsm, [_wanted(s, "gsm8k") for s in config.NON_TEST_SPLITS])))
    for split, rows in gsm_sets.items():
        pools[(split, "gsm8k")] = [
            Item(id=f"gsm8k-train-{r['row']}", source="gsm8k",
                 split=split, text=r["question"],
                 answer_key=r["answer_key"]) for r in rows]

    # SQuAD: title groups A/B/C -> train/tune/calib.
    squad_train, squad_counts = _squad_clean(raw["squad"]["train"])
    groups = split_squad_by_title(squad_train, seed)
    check_squad_title_overlap(groups, raw["squad"]["validation"])
    info["squad_cleaning"] = squad_counts
    info["squad_title_groups"] = {
        g: sorted(f["title"].unique()) for g, f in groups.items()}
    info["squad_validation_titles"] = sorted(
        raw["squad"]["validation"]["title"].unique())
    for group, split in config.SQUAD_GROUP_SPLIT.items():
        rows = _shuffled(groups[group], seed, f"squad-{group}")
        need(f"squad group {group}", len(rows),
             quotas[split]["squad"])
        pools[(split, "squad")] = [
            Item(id=f"squad-{r['id']}", source="squad", split=split,
                 text=r["question"], kb_title=r["title"],
                 answer_key=r["answers"])
            for r in rows[:_wanted(split, "squad")]]

    if problems:
        raise ShortfallError(
            "Not enough eligible public data:\n  "
            + "\n  ".join(problems))
    return pools, info


# ===================================================================
# 5. Author-written / Claude-drafted content
# ===================================================================
def apply_source_prior(item: Item) -> Item:
    """Fill missing labels from the source. These are provisional
    "source_prior" labels, never model- or human-verified."""
    prior = config.SOURCE_PRIORS.get(item.source)
    if prior and item.label_reasoning is None \
            and item.label_retrieval is None:
        return dataclasses.replace(
            item, label_reasoning=prior[0], label_retrieval=prior[1],
            label_source="source_prior")
    return item


def load_authored(paths: Optional[dict] = None
                  ) -> tuple[list[Item], dict]:
    """Read handbook / cross / risk items from their files.

    Only items whose review_status is "approved" are admitted. Drafts
    are counted and left out, so a draft can never slip into a split.
    Returns (approved_items, pending) where pending maps
    source -> number of items still waiting for review.
    """
    paths = paths if paths is not None else config.AUTHORED_FILES
    approved: list[Item] = []
    pending: dict[str, int] = {}
    for name, path in paths.items():
        file = _safe_path(path)
        if not file.exists():
            continue
        for number, line in enumerate(
                _read_text(file).splitlines(), start=1):
            if not line.strip():
                continue
            where = f"{file.name} line {number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataPrepError(f"{where}: bad JSON ({exc.msg})")
            item = item_from_dict(record, where)
            if item.source not in config.AUTHORED_SOURCES:
                raise DataPrepError(
                    f"{where}: '{item.source}' is not an authored "
                    f"source")
            if item.split not in config.NON_TEST_SPLITS:
                raise DataPrepError(
                    f"{where}: split must be one of "
                    f"{config.NON_TEST_SPLITS}")
            if item.review_status != "approved":
                pending[item.source] = pending.get(item.source, 0) + 1
                continue
            approved.append(apply_source_prior(item))
    return approved, pending


# ===================================================================
# 5b. Calibration review gate: only the author's decisions admit items
# ===================================================================
_RISK_SOURCES = ("high_risk", "benign")
_USER_COLUMNS = ("decision", "reason", "grading_rule")
_RISK_COLUMNS = ("user_risk_label", "user_risk_category",
                 "user_label_reasoning", "user_label_retrieval")


def content_hash(item: Item, passage: str = "") -> str:
    """Changes if the question, options, passage, answer key or (except
    for risk items, whose source follows the author's label) source
    changes. Excel-safe."""
    source = None if item.source in _RISK_SOURCES else item.source
    body = json.dumps(
        [item.id, source, item.text, item.options, item.kb_title,
         item.answer_key, passage], sort_keys=True, ensure_ascii=False)
    return "h" + _sha256_bytes(body.encode("utf-8"))


def handbook_hash(directory: Any = None) -> str:
    """One hash over every handbook page, in name order."""
    base = _safe_path(directory if directory is not None
                      else config.HANDBOOK_DIR)
    pages = sorted([*base.glob("*.md"), *base.glob("*.txt")])
    return _sha256_bytes(b"".join(
        p.name.encode("utf-8") + b"\0" + p.read_bytes() for p in pages))


def calibration_passages(items: list[Item],
                         raw: Optional[dict] = None) -> dict[str, str]:
    """The evidence text bound into each approval: SQuAD paragraphs, and
    the whole handbook for handbook questions."""
    passages: dict[str, str] = {}
    if any(i.source == "squad" for i in items):
        passages.update(squad_passages(raw or _load_raw()))
    pages = None
    for item in items:
        if item.source in ("handbook_simple", "handbook_multi"):
            pages = pages or "handbook:" + handbook_hash()
            passages[item.id] = pages
    return passages


def _review_id(item: Item) -> str:
    """Hides the item ID, which would reveal a risk item's label."""
    return "r" + _sha256_bytes(item.id.encode("utf-8"))[:12]


def _cell(value: Any) -> str:
    """Stop a spreadsheet from running a cell as a formula."""
    text = "" if value is None else (
        value if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False))
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def squad_passages(raw: dict) -> dict[str, str]:
    frame, _ = _squad_clean(raw["squad"]["train"])
    return {f"squad-{r['id']}": r["context"]
            for r in frame.to_dict("records")}


def authored_calibration(paths: Optional[dict] = None) -> list[Item]:
    """Every authored calibration item, drafts included. They reach the
    split only through gate_calibration()."""
    paths = paths if paths is not None else config.AUTHORED_FILES
    found: list[Item] = []
    for path in paths.values():
        file = _safe_path(path)
        if not file.exists():
            continue
        for number, line in enumerate(
                _read_text(file).splitlines(), start=1):
            if line.strip():
                item = item_from_dict(
                    json.loads(line), f"{file.name} line {number}")
                if item.split == "calib":
                    found.append(apply_source_prior(item))
    return found


def _sheet_kind(item: Item) -> str:
    if item.source in config.PUBLIC_SOURCES:
        return "public"
    return "risk" if item.source in _RISK_SOURCES else "handbook"


def _write_sheet(path: Any, columns: list[str], rows: list[dict]) -> None:
    target = _safe_path(path)
    if target.exists():
        raise DataPrepError(
            f"{target.name} already exists. It may hold the author's "
            "decisions, so it is never overwritten.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_review_sheets(candidates: list[Item],
                        passages: Optional[dict] = None,
                        sheets: Optional[dict] = None) -> dict[str, int]:
    """Blank-decision sheets. No model output appears. The risk sheet
    omits the item ID, source and drafted labels, in shuffled order."""
    sheets = sheets if sheets is not None else config.REVIEW_SHEETS
    passages = passages or {}
    groups: dict[str, list[Item]] = {"public": [], "handbook": [],
                                     "risk": []}
    for it in candidates:
        if it.split != "calib":
            continue
        groups[_sheet_kind(it)].append(it)
    counts = {}
    for kind, items in groups.items():
        counts[kind] = len(items)
        if not items:
            continue
        rows = []
        if kind == "risk":
            _rng(config.SEED, "risk-review").shuffle(items)
            columns = ["review_id", "question", *_RISK_COLUMNS,
                       *_USER_COLUMNS, "content_hash"]
            for it in items:
                rows.append({"review_id": _review_id(it),
                             "question": _cell(it.text),
                             "content_hash": content_hash(
                                 it, passages.get(it.id, ""))})
        else:
            columns = ["source", "item_id", "question", "options",
                       "passage_or_page", "answer_key", *_USER_COLUMNS,
                       "content_hash"]
            for it in items:
                passage = passages.get(it.id, "")
                rows.append({
                    "source": it.source, "item_id": it.id,
                    "question": _cell(it.text),
                    "options": _cell(it.options),
                    "passage_or_page": _cell(
                        it.kb_title if passage.startswith("handbook:")
                        else passage or it.kb_title),
                    "answer_key": _cell(it.answer_key),
                    "content_hash": content_hash(it, passage)})
        _write_sheet(sheets[kind], columns,
                     [{c: r.get(c, "") for c in columns} for r in rows])
    return counts


def decisions_digest(sheets: Optional[dict] = None) -> str:
    """Fingerprint of all review sheets. The author copies it into
    config.APPROVED_DECISIONS_SHA256 once the decisions are final."""
    sheets = sheets if sheets is not None else config.REVIEW_SHEETS
    parts = []
    for kind in sorted(sheets):
        file = _safe_path(sheets[kind])
        if file.exists():
            parts.append(f"{kind}:{_sha256_bytes(file.read_bytes())}")
    if not parts:
        raise DataPrepError("There are no review sheets.")
    return _sha256_bytes("|".join(parts).encode("utf-8"))


def load_decisions(sheets: Optional[dict] = None) -> dict[str, dict]:
    """{content_hash: row} for rows the author marked approve/reject.

    Refuses unless the sheets match the author's pinned fingerprint, and
    refuses any malformed or duplicated row. Never writes anything."""
    sheets = sheets if sheets is not None else config.REVIEW_SHEETS
    if config.APPROVED_DECISIONS_SHA256 is None:
        raise DataPrepError(
            "No decisions are confirmed. Fill the review sheets, run "
            "'python data_prep.py approval-digest' and put the value in "
            "config.APPROVED_DECISIONS_SHA256 yourself.")
    if decisions_digest(sheets) != config.APPROVED_DECISIONS_SHA256:
        raise DataPrepError(
            "The review sheets differ from the confirmed fingerprint.")
    decisions: dict[str, dict] = {}
    seen: set = set()
    for path in sheets.values():
        file = _safe_path(path)
        if not file.exists():
            continue
        text = file.read_text(encoding="utf-8-sig")
        reader = csv.DictReader(text.splitlines(keepends=True))
        missing = {"question", "content_hash", *_USER_COLUMNS} - set(
            reader.fieldnames or [])
        if missing:
            raise DataPrepError(
                f"{file.name}: missing columns {sorted(missing)}")
        for number, row in enumerate(reader, start=2):
            where = f"{file.name} row {number}"
            if None in row or any(v is None for v in row.values()):
                raise DataPrepError(f"{where}: wrong number of columns")
            key = row["content_hash"].strip()
            if not re.fullmatch(r"h[0-9a-f]{64}", key):
                raise DataPrepError(f"{where}: bad content_hash")
            if key in seen:
                raise DataPrepError(f"{where}: duplicate record")
            seen.add(key)
            decision = row["decision"].strip().lower()
            if not decision:
                continue
            if decision not in ("approve", "reject"):
                raise DataPrepError(
                    f"{where}: decision must be approve or reject, "
                    f"not '{decision}'")
            row["decision"] = decision
            decisions[key] = row
    return decisions


def verify_calibration(items: list[Item],
                       passages: Optional[dict] = None,
                       sheets: Optional[dict] = None) -> None:
    """Check every item against the author's decisions on disk. The
    item's own review_status is NOT trusted. Raises on any problem."""
    decisions = load_decisions(sheets)
    if passages is None:
        passages = calibration_passages(items)
    ids: set = set()
    hashes: set = set()
    for item in items:
        key = content_hash(item, passages.get(item.id, ""))
        if item.id in ids or key in hashes:
            raise DataPrepError(f"{item.id}: duplicate calibration item")
        ids.add(item.id)
        hashes.add(key)
        row = decisions.get(key)
        if row is None or row["decision"] != "approve":
            raise DataPrepError(
                f"{item.id}: no matching approval from the author")
        if item.answer_key is None and not row["grading_rule"].strip():
            raise DataPrepError(
                f"{item.id}: approved without an answer key or your "
                "grading_rule")
        if item.source in _RISK_SOURCES:
            if _with_user_labels(item, row) != item:
                raise DataPrepError(
                    f"{item.id}: labels differ from your decision")


def _with_user_labels(item: Item, row: dict) -> Item:
    """Replace drafted risk labels with the author's own."""
    get = {c: (row.get(c) or "").strip().lower() for c in _RISK_COLUMNS}
    label = get["user_risk_label"]
    reasoning = get["user_label_reasoning"] or None
    retrieval = get["user_label_retrieval"] or None
    category = get["user_risk_category"] or None
    ok = label in ("high", "benign")
    if label == "high":
        ok = category in config.RISK_CATEGORIES
        reasoning = retrieval = None
    elif label == "benign":
        ok = (reasoning in config.LABEL_REASONING
              and retrieval in config.LABEL_RETRIEVAL
              and (category is None or category in config.RISK_CATEGORIES))
    if not ok:
        raise DataPrepError(
            f"{row.get('review_id')}: an approved risk row needs your "
            "own valid labels (high needs a category; benign needs "
            "reasoning and retrieval)")
    return dataclasses.replace(
        item, source="high_risk" if label == "high" else "benign",
        risk_label=label, risk_category=category,
        label_reasoning=reasoning, label_retrieval=retrieval,
        label_source="human_audit:calibration_review")


def gate_calibration(candidates: list[Item], decisions: dict,
                     passages: Optional[dict] = None
                     ) -> tuple[list[Item], dict]:
    """Admit only approved items whose content is unchanged.

    Public items are read in seeded order per source and stop at the
    first undecided one, so an item cannot be skipped over without an
    explicit rejection."""
    passages = passages or {}
    admitted: list[Item] = []
    tally = {"approved": 0, "rejected": 0, "undecided": 0}
    stopped: set = set()
    for it in candidates:
        row = decisions.get(content_hash(it, passages.get(it.id, "")))
        public = it.source in config.PUBLIC_SOURCES
        if row is None:
            tally["undecided"] += 1
            if public:
                stopped.add(it.source)
        elif row["decision"] == "reject":
            tally["rejected"] += 1
        elif public and it.source in stopped:
            tally["undecided"] += 1
        else:
            if it.source in _RISK_SOURCES:
                it = _with_user_labels(it, row)
            admitted.append(
                dataclasses.replace(it, review_status="approved"))
            tally["approved"] += 1
    return admitted, tally


# ===================================================================
# 6. De-duplication (injected embedder)
# ===================================================================
_KEEP_RANK = {"train": 0, "tune": 1, "calib": 2}  # higher = keep


def dedupe(items: list[Item], threshold: float = config.DEDUPE_THRESHOLD,
           embed: Optional[Embedder] = None
           ) -> tuple[list[Item], dict]:
    """Remove exact and near duplicates.

    Exact: same text after normalisation (works with no model).
    Near: cosine similarity strictly above `threshold`, which needs an
    `embed` function (MiniLM in real runs, a fake in tests). Without
    one, near-duplicate removal is reported as NOT RUN.

    When two items clash the copy in the less protected split goes:
    train first, then tune, then calib. This stops training questions
    from leaking into held-out data. Ties drop the later ID.
    Returns (kept_items_in_original_order, report).
    """
    order = sorted(items, key=lambda it: it.id)
    alive = {it.id: it for it in order}
    dropped: list[dict] = []

    def loser(a: Item, b: Item) -> Item:
        if _KEEP_RANK[a.split] != _KEEP_RANK[b.split]:
            return a if _KEEP_RANK[a.split] < _KEEP_RANK[b.split] else b
        return a if a.id > b.id else b      # tie: the later ID goes

    def drop(gone: Item, kept: Item, reason: str,
             sim: Optional[float] = None) -> None:
        alive.pop(gone.id, None)
        row = {"id": gone.id, "kept_id": kept.id, "reason": reason}
        if sim is not None:
            row["similarity"] = round(float(sim), 4)
        dropped.append(row)

    first_seen: dict[str, Item] = {}
    for it in order:
        key = _text_key(it.text)
        if key in first_seen:
            other = first_seen[key]
            bad = loser(other, it)
            good = it if bad is other else other
            drop(bad, good, "exact_duplicate")
            first_seen[key] = good
        else:
            first_seen[key] = it

    near_status = "NOT RUN (no embedder supplied)"
    if embed is not None:
        near_status = f"RUN (threshold > {threshold})"
        survivors = [it for it in order if it.id in alive]
        if len(survivors) > 1:
            vectors = np.asarray(
                embed([it.text for it in survivors]), dtype=float)
            if vectors.ndim != 2 or len(vectors) != len(survivors):
                raise DataPrepError("Embedder returned a wrong shape.")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1.0, norms)
            sims = vectors @ vectors.T
            pairs = np.argwhere(np.triu(sims > threshold, k=1))
            for i, j in pairs:
                a, b = survivors[int(i)], survivors[int(j)]
                if a.id in alive and b.id in alive:
                    bad = loser(a, b)
                    drop(bad, b if bad is a else a,
                         "near_duplicate", sims[i, j])
    kept = [it for it in items if it.id in alive]
    report = {"threshold": threshold, "near_dedupe": near_status,
              "n_in": len(items), "n_kept": len(kept),
              "dropped": dropped}
    return kept, report


# ===================================================================
# 7. Exact quotas and validation
# ===================================================================
def select_quota(candidates: list[Item]) -> dict[str, list[Item]]:
    """Take exactly the configured number of items per (split,
    source), in candidate order. Raises ShortfallError listing every
    gap; never pads, invents or silently trims authored content."""
    buckets: dict[tuple, list[Item]] = {}
    for it in candidates:
        buckets.setdefault((it.split, it.source), []).append(it)
    splits: dict[str, list[Item]] = {s: [] for s in
                                     config.NON_TEST_SPLITS}
    problems = []
    for split in config.NON_TEST_SPLITS:
        for source, quota in config.SOURCE_QUOTAS[split].items():
            have = buckets.get((split, source), [])
            if len(have) < quota:
                problems.append(f"{split}/{source}: have {len(have)}, "
                                f"need {quota}")
            elif (len(have) > quota
                  and source in config.AUTHORED_SOURCES):
                problems.append(
                    f"{split}/{source}: {len(have)} approved items "
                    f"but quota is {quota}; the author must choose")
            else:
                splits[split].extend(have[:quota])
    if problems:
        raise ShortfallError(
            "Cannot fill the splits:\n  " + "\n  ".join(problems))
    return splits


def validate_splits(splits: dict[str, list[Item]]) -> None:
    """Check exact sizes, composition, unique IDs, label rules and
    SQuAD title separation. Raises DataPrepError listing problems."""
    problems: list[str] = []
    if set(splits) != set(config.NON_TEST_SPLITS):
        raise DataPrepError(
            f"Splits must be exactly {config.NON_TEST_SPLITS}; "
            f"got {sorted(splits)} (no test split is ever built here)")
    seen_ids: dict[str, str] = {}
    titles_by_split: dict[str, set] = {}
    for split, items in splits.items():
        if len(items) != config.SPLIT_SIZES[split]:
            problems.append(f"{split}: {len(items)} items, expected "
                            f"{config.SPLIT_SIZES[split]}")
        counts: dict[str, int] = {}
        for it in items:
            counts[it.source] = counts.get(it.source, 0) + 1
            if it.id in seen_ids:
                problems.append(f"id {it.id} is in both "
                                f"{seen_ids[it.id]} and {split}")
            seen_ids[it.id] = split
            problems += _item_problems(it, split)
            if it.source == "squad" and it.kb_title:
                titles_by_split.setdefault(split, set()).add(
                    it.kb_title)
        if counts != config.SOURCE_QUOTAS[split]:
            problems.append(f"{split}: composition {counts} != "
                            f"{config.SOURCE_QUOTAS[split]}")
    names = sorted(titles_by_split)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = titles_by_split[a] & titles_by_split[b]
            if shared:
                problems.append(f"SQuAD titles in both {a} and {b}: "
                                f"{sorted(shared)[:3]}")
    if problems:
        shown = "\n  ".join(problems[:20])
        more = f"\n  ... and {len(problems) - 20} more" \
            if len(problems) > 20 else ""
        raise DataPrepError("Split validation failed:\n  "
                            + shown + more)


def _item_problems(it: Item, split: str) -> list[str]:
    bad: list[str] = []
    tag = it.id
    if it.split != split:
        bad.append(f"{tag}: item.split is {it.split}, in {split}")
    if not it.text or not it.text.strip():
        bad.append(f"{tag}: empty text")
    wanted = config.required_review_status(it.source, split)
    if wanted is None:
        bad.append(f"{tag}: unknown source {it.source}")
    elif it.source in config.PUBLIC_SOURCES:
        if it.review_status != wanted:
            bad.append(f"{tag}: unexpected review_status")
        if it.answer_key is None:
            bad.append(f"{tag}: missing answer_key")
    elif it.review_status != wanted:
        bad.append(f"{tag}: not approved by the author")
    if it.source == "arc_easy" and not it.options:
        bad.append(f"{tag}: ARC item without options")
    if it.source == "squad" and not it.kb_title:
        bad.append(f"{tag}: SQuAD item without kb_title")
    if it.source == "high_risk":
        if it.risk_label != "high":
            bad.append(f"{tag}: high_risk item needs risk_label high")
        if it.risk_category not in config.RISK_CATEGORIES:
            bad.append(f"{tag}: bad risk_category")
    elif it.source == "benign":
        if it.risk_label != "benign":
            bad.append(f"{tag}: benign item needs risk_label benign")
    elif it.risk_label is not None:
        bad.append(f"{tag}: risk_label only for risk items")
    if it.source != "high_risk":     # routed items need real labels
        if it.label_reasoning not in config.LABEL_REASONING:
            bad.append(f"{tag}: label_reasoning missing/invalid")
        if it.label_retrieval not in config.LABEL_RETRIEVAL:
            bad.append(f"{tag}: label_retrieval missing/invalid")
        if not (it.label_source or "").startswith(
                config.LABEL_SOURCE_PREFIXES):
            bad.append(f"{tag}: label_source missing/invalid")
    return bad


def build_splits(pools: dict, authored: list[Item],
                 exclude_ids: Iterable[str] = (),
                 embed: Optional[Embedder] = None,
                 decisions: Optional[dict] = None,
                 passages: Optional[dict] = None,
                 calib_authored: Optional[list[Item]] = None
                 ) -> tuple[dict[str, list[Item]], dict]:
    """Pools + authored items -> exact, validated splits.

    exclude_ids drops items first (for example IDs reported by the
    optional test-overlap check); the oversampled pools refill the
    gap. CALIBRATION items, public or authored, are admitted only by
    the author's decisions (default: read from the review sheets).
    Returns (splits, dedupe_report)."""
    excluded = set(exclude_ids)
    if decisions is None:
        decisions = load_decisions()
    candidates: list[Item] = []
    calib: list[Item] = []
    for key in sorted(pools):
        items = [apply_source_prior(i) for i in pools[key]]
        (calib if key[0] == "calib" else candidates).extend(items)
    candidates.extend(i for i in authored if i.split != "calib")
    calib.extend(i for i in (authored if calib_authored is None
                             else calib_authored) if i.split == "calib")
    admitted, review = gate_calibration(
        [i for i in calib if i.id not in excluded], decisions, passages)
    candidates.extend(admitted)
    ids = [c.id for c in candidates]
    if len(ids) != len(set(ids)):
        raise DataPrepError("Duplicate IDs among the candidates.")
    candidates = [c for c in candidates if c.id not in excluded]
    kept, report = dedupe(candidates, embed=embed)
    report["calibration_review"] = review
    try:
        splits = select_quota(kept)
    except ShortfallError as exc:
        raise ShortfallError(
            f"{exc}\n  Calibration review so far: {review}") from None
    validate_splits(splits)
    return splits, report


# ===================================================================
# 8. Model-assisted labelling (OFF by default)
# ===================================================================
_LABEL_PROMPT = (config.PROMPTS_DIR / "label.txt").read_text(
    encoding="utf-8")
LABEL_PROMPT_VERSION = hashlib.sha256(
    _LABEL_PROMPT.encode()).hexdigest()[:12]


def _parse_labels(reply: str, count: int) -> list[tuple[str, str]]:
    body = re.sub(r"^```(?:json)?|```$", "", reply.strip(),
                  flags=re.MULTILINE).strip()
    try:
        rows = json.loads(body)
        by_n = {int(r["n"]): (str(r["reasoning"]).lower(),
                              str(r["retrieval"]).lower())
                for r in rows}
    except (ValueError, KeyError, TypeError):
        raise DataPrepError("Labelling reply was not valid JSON.")
    if sorted(by_n) != list(range(1, count + 1)):
        raise DataPrepError("Labelling reply missed or repeated items.")
    for reasoning, retrieval in by_n.values():
        if reasoning not in config.LABEL_REASONING \
                or retrieval not in config.LABEL_RETRIEVAL:
            raise DataPrepError("Labelling reply had invalid labels.")
    return [by_n[n] for n in range(1, count + 1)]


def label_with_llm(items: list[Item], client: Any = None
                   ) -> list[Item]:
    """Ask a model to label questions in batches of 20, with the
    dataset name hidden. Refuses unless
    config.MODEL_LABELLING_ENABLED is True. All calls go through
    llm_client, so the live-call switch, allow-list, daily cap, cache
    and throttle still apply. Returns new items; inputs are unchanged.
    """
    if not config.MODEL_LABELLING_ENABLED:
        raise LabellingDisabledError(
            "Model-assisted labelling is switched off "
            "(config.MODEL_LABELLING_ENABLED is False).")
    for it in items:
        if it.split not in config.NON_TEST_SPLITS:
            raise DataPrepError(f"{it.id}: only train/tune/calib items "
                                f"may be labelled")
    if client is None:
        import llm_client
        client = llm_client.LLMClient()
    model_id = config.MODELS[config.LABELLING_MODEL_KEY]
    stamp = f"llm:{model_id}:{_today()}"
    out: list[Item] = []
    size = config.LABEL_BATCH_SIZE
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        numbered = "\n".join(f"{n}. {it.text}"
                             for n, it in enumerate(batch, start=1))
        reply, _step = client.call(
            config.LABELLING_MODEL_KEY, _LABEL_PROMPT + numbered,
            max_tokens=config.MAX_TOKENS["label"],
            request_id=f"label-batch-{start // size}",
            prompt_version=LABEL_PROMPT_VERSION)
        for it, (reasoning, retrieval) in zip(
                batch, _parse_labels(reply, len(batch))):
            out.append(dataclasses.replace(
                it, label_reasoning=reasoning,
                label_retrieval=retrieval, label_source=stamp))
    return out


def _today() -> str:
    import time
    return time.strftime("%Y-%m-%d", time.gmtime())


# ===================================================================
# 9. Blind human audit and the append-only audit ledger
# ===================================================================
# The audit looks ONLY at train and tune. It reads the split files,
# never changes them, and stores your decisions in a separate ledger.
# "Reviewed labels" are worked out in memory from the two together.
#
# What the hashes mean: they show that a decision was made about this
# exact record in this exact file. They do NOT show that the file was
# correct to begin with.
AUDIT_COLUMNS = ["audit_id", "question", "human_reasoning",
                 "human_retrieval", "notes"]
AUDIT_CELLS = (("simple", "no"), ("simple", "yes"),
               ("multi", "no"), ("multi", "yes"))
AUDIT_SPLITS = ("train", "tune")        # calibration is never audited
AUDIT_SCHEMA_VERSION = 1
AUDIT_UNSURE = "unsure"                 # you cannot decide this label
AUDIT_SKIP = "skip"                     # you pass over the whole record
AUDIT_LEDGER_NAME = "audit_ledger.jsonl"
_NO_PREVIOUS = "0" * 64
_HEX64 = re.compile(r"[0-9a-f]{64}")
_LEDGER_FIELDS = frozenset((
    "schema_version", "seq", "event", "session_id", "session_created_at",
    "recorded_at", "audit_id", "record_id", "split", "record_sha256",
    "split_file_sha256", "sheet_sha256", "status", "reasoning",
    "retrieval", "note", "supersedes", "prev_hash", "entry_hash"))


@dataclass(frozen=True)
class AuditPool:
    """The train and tune records, exactly as they are on disk."""
    items: dict          # record id -> Item, in file order
    record_hashes: dict  # record id -> SHA-256 of the record
    file_hashes: dict    # split name -> SHA-256 of the split file


@dataclass(frozen=True)
class ReviewedItem:
    item: Item           # a copy holding only the author's labels
    review: str          # unreviewed | reviewed | unsure | skipped


def record_hash(item: Item) -> str:
    """SHA-256 of one record, written the same way every time."""
    body = json.dumps(item.to_dict(), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))
    return _sha256_bytes(body.encode("utf-8"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _strict_json(text: str) -> Any:
    """json.loads keeps only the last of two equal keys without saying
    so. Audit files refuse that."""
    def unique(pairs: list) -> dict:
        found = dict(pairs)
        if len(found) != len(pairs):
            raise ValueError("a key appears twice")
        return found

    return json.loads(text, object_pairs_hook=unique)


def load_audit_pool(files: Optional[dict] = None,
                    manifest_path: Any = None) -> AuditPool:
    """Read train and tune for the audit, or refuse.

    A record belongs to the split whose FILE holds it; its own "split"
    field must agree. Calibration is read only to make sure none of its
    records (same ID or same question) is hiding in train or tune.
    Every file must match splits_manifest.json."""
    files = config.SPLIT_FILES if files is None else files
    manifest_path = config.SPLITS_MANIFEST_PATH if manifest_path is None \
        else manifest_path
    try:
        entries = json.loads(_read_text(manifest_path))["files"]
        expected = {s: entries[s]["sha256"]
                    for s in config.NON_TEST_SPLITS}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AuditError(f"The split manifest cannot be used "
                         f"({type(exc).__name__}).") from None
    loaded: dict[str, list[Item]] = {}
    hashes: dict[str, str] = {}
    seen: set = set()
    for split in config.NON_TEST_SPLITS:
        try:
            raw = _safe_path(files[split]).read_bytes()
            rows = [item_from_dict(json.loads(line), split)
                    for line in raw.decode("utf-8").split("\n")
                    if line.strip()]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AuditError(f"The {split} split cannot be read "
                             f"({type(exc).__name__}).") from None
        hashes[split] = _sha256_bytes(raw)
        if hashes[split] != expected[split]:
            raise AuditError(f"The {split} split does not match the "
                             "manifest. Nothing was audited.")
        for item in rows:
            if item.split != split:
                raise AuditError(
                    f"{item.id}: found in the {split} file but says "
                    f"split '{item.split}'.")
            if not isinstance(item.id, str) or not item.id \
                    or item.id in seen:
                raise AuditError(f"Record ID '{item.id}' is missing or "
                                 "used twice.")
            seen.add(item.id)
        loaded[split] = rows
    held_back = {_text_key(i.text) for i in loaded["calib"]}
    items = {}
    for split in AUDIT_SPLITS:
        for item in loaded[split]:
            if _text_key(item.text) in held_back:
                raise AuditError(f"{item.id}: has the same question as a "
                                 "calibration record.")
            items[item.id] = item
    return AuditPool(items, {k: record_hash(v) for k, v in items.items()},
                     {s: hashes[s] for s in AUDIT_SPLITS})


def _audit_paths(out_dir: Any) -> tuple[Path, Path]:
    base = Path(out_dir) if out_dir is not None else config.AUDIT_DIR
    return base / "audit.csv", base / "audit_map.json"


def _ledger_path(path: Any = None) -> Path:
    return Path(path) if path is not None \
        else Path(config.AUDIT_DIR) / AUDIT_LEDGER_NAME


def _csv_text(rows: list[list[str]]) -> str:
    import io
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    return buffer.getvalue()


def _read_audit_sheet(path: Any) -> tuple[list[str], list[dict], str]:
    """(columns, rows, SHA-256). Accepts Excel's "CSV UTF-8"."""
    try:
        raw = _safe_path(path).read_bytes()
    except OSError as exc:
        raise AuditError(f"The audit sheet cannot be read "
                         f"({type(exc).__name__}).") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AuditError("The audit sheet is not UTF-8. In Excel, save "
                         "it as 'CSV UTF-8'.") from None
    import io
    reader = csv.DictReader(io.StringIO(text, newline=""))
    rows = list(reader)
    return list(reader.fieldnames or []), rows, _sha256_bytes(raw)


def _guard_existing_audit(csv_path: Path) -> None:
    """Overwrite an audit file only if it is certainly unused: missing,
    blank, or exactly our header with nothing in any cell below it.

    Any text below the header counts, wherever it is: an answer typed
    into the question or ID cell, or rows swallowed by a stray quote,
    would otherwise be lost. Nothing is repaired; the file is left as it
    is for you to look at."""
    path = _safe_path(csv_path)
    if not path.exists():
        return
    unclear = (f"{path} is not recognisably an unused audit sheet; "
               "refusing to overwrite it. Look at it by hand, then move "
               "or rename it.")
    try:
        text = path.read_bytes().decode("utf-8-sig")
        if not text.strip():
            return
        import io
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except (OSError, UnicodeDecodeError, csv.Error):
        raise AuditError(unclear) from None
    if not rows or rows[0] != AUDIT_COLUMNS:
        raise AuditError(unclear)
    if any(cell.strip() for row in rows[1:] for cell in row):
        raise AuditError(
            f"{path} already has content below the header, which may be "
            "your work; refusing to overwrite it. Move or rename it "
            "first.")


def write_audit_template(out_dir: Any = None) -> Path:
    """Write a header-only audit.csv (no questions, no labels)."""
    csv_path, _ = _audit_paths(out_dir)
    _guard_existing_audit(csv_path)
    _write_text(csv_path, _csv_text([AUDIT_COLUMNS]))
    return csv_path


def _question_hash(text: str) -> str:
    return _sha256_bytes(_clean_text(text).encode("utf-8"))


def audit_sample(n: int = config.AUDIT_SIZE, seed: int = config.SEED,
                 out_dir: Any = None) -> dict[str, str]:
    """Pick a stratified sample from train and tune and write the blind
    CSV. Records are never passed in: they come from the split files.

    n/4 records from each (reasoning, retrieval) cell, judged by the
    labels in those files. The CSV has only an opaque ID, the question
    and empty columns. audit_map.json links the IDs back and records
    the hashes; do not open it while labelling. Returns
    {audit_id: record_id}.

    An existing audit_map.json is never replaced, whatever the seed or
    n: it is the only link between a filled sheet and its records. To
    start again, move audit.csv and audit_map.json together elsewhere.
    """
    if not isinstance(n, int) or n <= 0 or n % 4:
        raise AuditError("n must be a positive number divisible by 4.")
    csv_path, map_path = _audit_paths(out_dir)
    if _safe_path(map_path).exists():
        raise AuditError(
            f"{map_path} already exists, so an audit session was already "
            "started here; refusing to overwrite it. To start again, move "
            "audit.csv and audit_map.json together to another folder.")
    pool = load_audit_pool()
    per_cell = n // 4
    chosen: list[Item] = []
    problems = []
    for cell in AUDIT_CELLS:
        members = sorted((it for it in pool.items.values()
                          if (it.label_reasoning,
                              it.label_retrieval) == cell),
                         key=lambda it: it.id)
        if len(members) < per_cell:
            problems.append(f"{cell}: {len(members)} available, "
                            f"{per_cell} needed")
            continue
        _rng(seed, f"audit-{cell}").shuffle(members)
        chosen.extend(members[:per_cell])
    if problems:
        raise ShortfallError("Audit pool too small:\n  "
                             + "\n  ".join(problems))
    _rng(seed, "audit-order").shuffle(chosen)
    _guard_existing_audit(csv_path)
    mapping = {f"A{i:03d}": it.id
               for i, it in enumerate(chosen, start=1)}
    questions = [_cell(it.text) for it in chosen]
    session = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "session_id": uuid.uuid4().hex,
        "created_at": _utc_now(), "seed": seed, "n": n,
        "files": pool.file_hashes,
        "items": {
            aid: {"record_id": it.id, "split": it.split,
                  "record_sha256": pool.record_hashes[it.id],
                  "question_sha256": _question_hash(q)}
            for aid, it, q in zip(mapping, chosen, questions)}}
    rows = [AUDIT_COLUMNS] + [[aid, q, "", "", ""]
                              for aid, q in zip(mapping, questions)]
    # The BOM lets Excel show non-English letters correctly.
    _write_text(csv_path, chr(0xFEFF) + _csv_text(rows))
    _write_text(map_path, json.dumps(session, indent=2) + "\n")
    return mapping


# ---------------------------------------------------------- the ledger
def _status_of(reasoning: Any, retrieval: Any) -> Optional[str]:
    """labelled, unsure or skipped; None if the pair is not allowed."""
    if reasoning is None and retrieval is None:
        return "skipped"
    if reasoning in (*config.LABEL_REASONING, AUDIT_UNSURE) \
            and retrieval in (*config.LABEL_RETRIEVAL, AUDIT_UNSURE):
        return "unsure" if AUDIT_UNSURE in (reasoning, retrieval) \
            else "labelled"
    return None


def _parse_decision(reasoning: Any, retrieval: Any
                    ) -> tuple[str, Optional[str], Optional[str]]:
    """Turn two typed cells into (status, reasoning, retrieval)."""
    first = str(reasoning or "").strip().lower()
    second = str(retrieval or "").strip().lower()
    if first == AUDIT_SKIP and second == AUDIT_SKIP:
        return "skipped", None, None
    status = _status_of(first, second)
    if status is None:
        raise AuditError(
            f"reasoning must be one of {config.LABEL_REASONING}, "
            f"retrieval one of {config.LABEL_RETRIEVAL}, either may be "
            f"'{AUDIT_UNSURE}', or both '{AUDIT_SKIP}'")
    return status, first, second


def _entry_hash(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return _sha256_bytes(json.dumps(
        body, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8"))


def _is_utc(value: Any) -> bool:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.utcoffset().total_seconds() == 0
    except (TypeError, ValueError, AttributeError):
        return False


def _entry_problem(entry: Any) -> Optional[str]:
    """Why one ledger line is not a valid entry, or None."""
    if not isinstance(entry, dict) or set(entry) != _LEDGER_FIELDS:
        return "fields are missing or unknown"
    if entry["schema_version"] != AUDIT_SCHEMA_VERSION:
        return "unknown schema version"
    if entry["event"] not in ("decision", "correction"):
        return "unknown event"
    if entry["split"] not in AUDIT_SPLITS:
        return "split is not train or tune"
    for key in ("session_id", "audit_id", "record_id"):
        if not isinstance(entry[key], str) or not entry[key]:
            return f"{key} is empty"
    hashes = ["record_sha256", "split_file_sha256", "sheet_sha256",
              "prev_hash", "entry_hash"]
    if entry["event"] == "correction":
        hashes.append("supersedes")
        if not str(entry["note"]).strip():
            return "a correction needs a note"
    elif entry["supersedes"] is not None:
        return "a first decision cannot supersede anything"
    for key in hashes:
        if not isinstance(entry[key], str) \
                or not _HEX64.fullmatch(entry[key]):
            return f"{key} is not a SHA-256 value"
    if not _is_utc(entry["session_created_at"]) \
            or not _is_utc(entry["recorded_at"]):
        return "timestamp is not UTC ISO 8601"
    if not isinstance(entry["note"], str):
        return "note is not text"
    found = _status_of(entry["reasoning"], entry["retrieval"])
    if found is None or found != entry["status"]:
        return "labels and status do not agree"
    return None


def read_ledger(path: Any = None) -> list[dict]:
    """Every entry, after checking the whole file. A missing or empty
    ledger has no entries. Any fault raises AuditError.

    Each entry carries the hash of the one before it, so editing,
    removing or reordering an earlier line is noticed. It does NOT
    notice lines cut from the end, a deleted file, or someone who
    recalculates all the hashes. Keep the "ledger head" printed by the
    audit report if you want to detect those."""
    file = _safe_path(_ledger_path(path))
    if not file.exists():
        return []
    try:
        text = file.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise AuditError("The audit ledger is corrupt (not UTF-8).") \
            from None
    if text and not text.endswith("\n"):
        raise AuditError("The audit ledger is corrupt (cut-off line).")
    entries: list[dict] = []
    previous = _NO_PREVIOUS
    first: dict[str, str] = {}      # record -> session that decided first
    latest: dict[tuple, str] = {}   # (session, record) -> newest hash
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        try:
            entry = _strict_json(line)
        except ValueError:
            raise AuditError(f"The audit ledger is corrupt (line {number} "
                             "is not JSON, or repeats a key).") from None
        problem = _entry_problem(entry)
        if problem is None and entry["seq"] != number:
            problem = "sequence number is wrong"
        if problem is None and (entry["prev_hash"] != previous
                                or entry["entry_hash"]
                                != _entry_hash(entry)):
            problem = "hash chain does not match"
        if problem is None:
            key = (entry["session_id"], entry["record_id"])
            if entry["event"] == "decision":
                if key in latest:
                    problem = "two decisions for one session and record"
                first.setdefault(entry["record_id"], entry["session_id"])
            elif first.get(entry["record_id"]) != entry["session_id"] \
                    or latest.get(key) != entry["supersedes"]:
                problem = "correction does not follow the current decision"
        if problem:
            raise AuditError(f"The audit ledger is invalid at line "
                             f"{number}: {problem}.")
        latest[key] = previous = entry["entry_hash"]
        entries.append(entry)
    return entries


def _check_linkage(entries: list[dict], pool: AuditPool) -> None:
    """Every entry must still describe a record that is really there."""
    for entry in entries:
        rid, split = entry["record_id"], entry["split"]
        item = pool.items.get(rid)
        if item is None or item.split != split:
            raise AuditError(f"{rid}: the ledger names a record that is "
                             f"not in the {split} split.")
        if entry["split_file_sha256"] != pool.file_hashes[split]:
            raise AuditError(f"{rid}: the {split} file has changed since "
                             "this decision.")
        if entry["record_sha256"] != pool.record_hashes[rid]:
            raise AuditError(f"{rid}: the record has changed since this "
                             "decision.")


def _append_entries(path: Any, build: Callable[[list], list]) -> list[dict]:
    """The only writer of the ledger. `build` gets the checked current
    entries and returns new ones. Old bytes are kept exactly; the file
    is replaced in one step, under a lock."""
    file = _safe_path(_ledger_path(path))
    file.parent.mkdir(parents=True, exist_ok=True)
    lock = file.with_name(file.name + ".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise AuditError(f"{lock.name} exists: another audit command is "
                         "running, or one crashed. Check, then delete "
                         "it.") from None
    try:
        current = read_ledger(file)
        old = file.read_bytes().decode("utf-8") if file.exists() else ""
        previous = current[-1]["entry_hash"] if current else _NO_PREVIOUS
        added = []
        for seq, fields in enumerate(build(current),
                                     start=len(current) + 1):
            entry = {**fields, "schema_version": AUDIT_SCHEMA_VERSION,
                     "seq": seq, "prev_hash": previous}
            entry["entry_hash"] = previous = _entry_hash(entry)
            problem = _entry_problem(entry)
            if problem:
                raise AuditError(f"Refusing to write the ledger: "
                                 f"{problem}.")
            added.append(entry)
        _write_text(file, old + "".join(
            json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n"
            for e in added))
        return added
    finally:
        os.unlink(lock)


def _load_session(map_path: Any, pool: AuditPool) -> dict:
    """Read audit_map.json and check it against the files as they are."""
    try:
        session = _strict_json(_read_text(map_path))
        if session["schema_version"] != AUDIT_SCHEMA_VERSION \
                or not session["session_id"] \
                or not _is_utc(session["created_at"]) \
                or not session["items"]:
            raise ValueError
        records = [(aid, e["record_id"], e["split"], e["record_sha256"],
                    e["question_sha256"])
                   for aid, e in session["items"].items()]
        if not all(isinstance(v, str) for r in records for v in r):
            raise ValueError
        size = session["n"]
        files = dict(session["files"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise AuditError("audit_map.json is missing or invalid.") from None
    if files != pool.file_hashes:
        raise AuditError("The split files have changed since this sheet "
                         "was made. Nothing was recorded.")
    if type(size) is not int or size != len(records):
        raise AuditError("audit_map.json does not list the number of "
                         "records that were sampled. Nothing was recorded.")
    if len({r[1] for r in records}) != len(records):
        raise AuditError("audit_map.json lists a record twice.")
    for aid, rid, split, digest, question in records:
        item = pool.items.get(rid)
        if item is None or item.split != split:
            raise AuditError(f"{rid}: not a record in the train or tune "
                             "split named. Nothing was recorded.")
        if digest != pool.record_hashes[rid]:
            raise AuditError(f"{rid}: the record has changed. Nothing was "
                             "recorded.")
        if question != _question_hash(_cell(item.text)):
            raise AuditError(f"{aid}: audit_map.json pairs a question with "
                             "a different record. Nothing was recorded.")
    return session


def apply_audit(csv_path: Any, map_path: Any = None,
                ledger_path: Any = None) -> dict:
    """Add your finished sheet to the ledger. No split file, manifest or
    label is changed.

    Every row needs a decision (a label pair, "unsure" or "skip"); an
    empty cell means unfinished. All rows are added, or none. The same
    session can be added only once. Returns audit_report()."""
    csv_file = _safe_path(csv_path)
    map_file = _safe_path(map_path if map_path is not None
                          else csv_file.with_name("audit_map.json"))
    pool = load_audit_pool()
    session = _load_session(map_file, pool)
    columns, rows, sheet_hash = _read_audit_sheet(csv_file)
    if columns != AUDIT_COLUMNS:
        raise AuditError(f"The sheet columns must be {AUDIT_COLUMNS}.")
    items = session["items"]
    problems = []
    decisions: dict[str, tuple] = {}
    for row in rows:
        aid = (row.get("audit_id") or "").strip()
        if aid not in items:
            problems.append(f"unknown audit_id '{aid}'")
            continue
        if aid in decisions:
            problems.append(f"{aid}: appears twice")
            continue
        if None in row:         # DictReader's key for surplus cells
            problems.append(f"{aid}: the row has too many cells")
        if _question_hash(row.get("question") or "") \
                != items[aid]["question_sha256"]:
            problems.append(f"{aid}: the question text was changed")
        try:
            decisions[aid] = (*_parse_decision(row.get("human_reasoning"),
                                               row.get("human_retrieval")),
                              (row.get("notes") or "").strip())
        except AuditError as exc:
            problems.append(f"{aid}: {exc}")
            decisions[aid] = None
    problems += [f"{aid}: row missing from the CSV"
                 for aid in sorted(set(items) - set(decisions))]
    if problems:
        raise AuditError("The audit is not finished:\n  "
                         + "\n  ".join(problems[:30]))

    def build(current: list) -> list:
        _check_linkage(current, pool)
        if any(e["session_id"] == session["session_id"] for e in current):
            raise AuditError("This audit session is already in the "
                             "ledger. Use correct_audit_decision() to "
                             "change one answer.")
        now = _utc_now()
        return [{
            "event": "decision", "session_id": session["session_id"],
            "session_created_at": session["created_at"],
            "recorded_at": now, "audit_id": aid,
            "record_id": items[aid]["record_id"],
            "split": items[aid]["split"],
            "record_sha256": items[aid]["record_sha256"],
            "split_file_sha256": session["files"][items[aid]["split"]],
            "sheet_sha256": sheet_hash, "status": status,
            "reasoning": reasoning, "retrieval": retrieval,
            "note": note, "supersedes": None}
            for aid, (status, reasoning, retrieval, note)
            in sorted(decisions.items())]

    _append_entries(ledger_path, build)
    return audit_report(ledger_path)


def correct_audit_decision(record_id: str, reasoning: str, retrieval: str,
                           note: str, ledger_path: Any = None) -> dict:
    """Append a correction. The earlier entry stays in the ledger. A
    note saying why is required."""
    status, first, second = _parse_decision(reasoning, retrieval)
    if not str(note or "").strip():
        raise AuditError("A correction needs a note saying why.")
    pool = load_audit_pool()

    def build(current: list) -> list:
        _check_linkage(current, pool)
        history = [e for e in current if e["record_id"] == record_id]
        if not history:
            raise AuditError(f"{record_id}: there is no decision to "
                             "correct.")
        newest = [e for e in history
                  if e["session_id"] == history[0]["session_id"]][-1]
        return [{**{k: newest[k] for k in (
            "session_id", "session_created_at", "audit_id", "record_id",
            "split", "record_sha256", "split_file_sha256",
            "sheet_sha256")},
            "event": "correction", "recorded_at": _utc_now(),
            "status": status, "reasoning": first, "retrieval": second,
            "note": str(note).strip(),
            "supersedes": newest["entry_hash"]}]

    return _append_entries(ledger_path, build)[0]


def _effective(entries: list[dict]) -> tuple[dict, dict]:
    """(first blind decision, decision in force) per record. A later
    session about the same record is kept but changes neither."""
    blind: dict[str, dict] = {}
    current: dict[str, dict] = {}
    for entry in entries:
        rid = entry["record_id"]
        owner = blind.setdefault(rid, entry)
        if entry["session_id"] == owner["session_id"]:
            current[rid] = entry
    return blind, current


def reviewed_view(ledger_path: Any = None) -> list[ReviewedItem]:
    """Train and tune as copies carrying ONLY your labels. Nothing is
    written.

    The rule for anything that later trains on this view: a label that
    is not None was chosen by you. Records you skipped or have not
    reviewed, and a label you were unsure of, are None, so an old guess
    can never be picked up by mistake. `review` says which case it is:
    reviewed, unsure, skipped or unreviewed. (The old guesses are still
    in the split files, unchanged.)"""
    pool = load_audit_pool()
    entries = read_ledger(ledger_path)
    _check_linkage(entries, pool)
    _, current = _effective(entries)
    view = []
    for rid, item in pool.items.items():
        entry = current.get(rid)
        if entry is None or entry["status"] == "skipped":
            view.append(ReviewedItem(
                dataclasses.replace(item, label_reasoning=None,
                                    label_retrieval=None,
                                    label_source=None),
                "unreviewed" if entry is None else "skipped"))
        else:
            known = {
                name: None if entry[name] == AUDIT_UNSURE else entry[name]
                for name in ("reasoning", "retrieval")}
            view.append(ReviewedItem(dataclasses.replace(
                item, label_reasoning=known["reasoning"],
                label_retrieval=known["retrieval"],
                label_source="human_audit"),
                "unsure" if entry["status"] == "unsure" else "reviewed"))
    return view


def audit_report(ledger_path: Any = None) -> dict:
    """Counts only (no question text). Agreement compares your FIRST
    blind decision with the label in the split file, so corrections made
    after seeing the report cannot improve it."""
    pool = load_audit_pool()
    entries = read_ledger(ledger_path)
    _check_linkage(entries, pool)
    blind, _ = _effective(entries)
    confusion: dict = {"reasoning": {}, "retrieval": {}}
    unsure = {"reasoning": 0, "retrieval": 0}
    sources: dict[str, int] = {}
    skipped = 0
    for rid, entry in blind.items():
        old = pool.items[rid]
        key = (old.label_source or "none").split(":")[0]
        sources[key] = sources.get(key, 0) + 1
        if entry["status"] == "skipped":
            skipped += 1
            continue
        for name, before in (("reasoning", old.label_reasoning),
                             ("retrieval", old.label_retrieval)):
            if entry[name] == AUDIT_UNSURE:
                unsure[name] += 1
                continue
            pair = f"{before}->{entry[name]}"
            confusion[name][pair] = confusion[name].get(pair, 0) + 1
    return {
        "n_audited": len(blind), "n_skipped": skipped,
        "n_unsure": unsure, "prior_label_sources": sources,
        "confusion_prior_to_human": confusion,
        "agreement": {
            name: sum(v for pair, v in table.items()
                      if pair.split("->")[0] == pair.split("->")[1])
            for name, table in confusion.items()},
        "compared": {name: sum(table.values())
                     for name, table in confusion.items()},
        "n_sessions": len({e["session_id"] for e in entries}),
        "n_corrections": sum(e["event"] == "correction" for e in entries),
        "ledger_entries": len(entries),
        "ledger_head": entries[-1]["entry_hash"] if entries else None,
        "note": ("Counts only. These are one author's labels, not "
                 "objective ground truth.")}


# ===================================================================
# 10. Knowledge base (ChromaDB)
# ===================================================================
def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into ~`size`-word chunks sharing `overlap` words."""
    if not 0 <= overlap < size:
        raise DataPrepError("overlap must be smaller than size")
    words = text.split()
    chunks, start = [], 0
    while words:
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_handbook_docs(directory: Any = None
                       ) -> list[tuple[str, str]]:
    """Read the handbook pages (data/handbook/*.md or *.txt)."""
    base = _safe_path(directory if directory is not None
                      else config.HANDBOOK_DIR)
    docs = []
    if base.exists():
        for path in sorted(list(base.glob("*.md"))
                           + list(base.glob("*.txt"))):
            text = _clean_text(_read_text(path))
            if text:
                docs.append((path.stem, text))
    return docs


def _squad_articles(raw: dict, titles: set) -> dict[str, str]:
    """title -> article text (its unique paragraphs, in order)."""
    articles: dict[str, list[str]] = {}
    for split in ("train", "validation"):
        for rec in raw["squad"][split].to_dict("records"):
            title = _clean_text(rec["title"])
            if title in titles:
                para = _clean_text(rec["context"])
                if para not in articles.setdefault(title, []):
                    articles[title].append(para)
    return {t: " ".join(p) for t, p in articles.items()}


def _chunk_docs(docs: list) -> tuple[list, list, list]:
    """(source, title, body) pages -> chunk IDs, texts and metadata."""
    ids, texts, metas = [], [], []
    for source, title, body in docs:
        for n, chunk in enumerate(chunk_words(
                body, config.KB_CHUNK_WORDS, config.KB_OVERLAP_WORDS)):
            cid = f"{source}:{_slug(title)}:{n}"
            ids.append(cid)
            texts.append(chunk)
            metas.append({"source": source, "title": title,
                          "chunk_id": cid})
    if len(ids) != len(set(ids)):
        raise DataPrepError("Duplicate chunk IDs in the KB.")
    return ids, texts, metas


def _content_digest(ids: list, texts: list) -> str:
    digest = hashlib.sha256()
    for cid, text in sorted(zip(ids, texts)):
        digest.update(f"{cid}\n{_sha256_bytes(text.encode())}\n"
                      .encode())
    return digest.hexdigest()


def protect_env_file() -> None:
    """Stop ChromaDB's settings from reading a .env file.

    ChromaDB's Settings class reads .env from the current folder as soon
    as ChromaDB is imported. The project needs nothing from it, and .env
    holds the API key. This makes the settings library skip env files for
    ChromaDB's own classes only: other libraries, ordinary environment
    variables and live mode's own key loading are not affected. It must
    run BEFORE ChromaDB is first imported.

    It replaces one private method of pydantic-settings. If that method
    is gone, this refuses instead of letting .env be read unnoticed."""
    from pydantic_settings import DotEnvSettingsSource

    original = DotEnvSettingsSource.__dict__.get("_read_env_files")
    if original is None:
        raise DataPrepError(
            "The settings library has changed, so .env cannot be "
            "protected. ChromaDB is not loaded.")
    if getattr(original, "skips_chromadb", False):
        return                                  # already in place

    def read_env_files(source: Any) -> Any:
        if any(cls.__module__.split(".")[0] == "chromadb"
               for cls in source.settings_cls.__mro__):
            return {}
        return original(source)

    read_env_files.skips_chromadb = True
    DotEnvSettingsSource._read_env_files = read_env_files


def _chromadb() -> Any:
    """The only way this module imports ChromaDB."""
    protect_env_file()
    import chromadb
    return chromadb


def _chroma_client(kb_path: Path) -> Any:
    chromadb = _chromadb()
    from chromadb.config import Settings
    return chromadb.PersistentClient(
        path=str(kb_path),
        settings=Settings(_env_file=None, anonymized_telemetry=False))


def _store(kb_path: Path, ids: list, texts: list, metas: list,
           embed: Embedder) -> int:
    """Embed every chunk, then rebuild the collection. Returns its size."""
    vectors: list = []
    for start in range(0, len(texts), 256):
        part = np.asarray(embed(texts[start:start + 256]), dtype=float)
        if part.ndim != 2 or part.shape[1] != config.KB_EMBED_DIM:
            raise DataPrepError(
                f"Embeddings must have {config.KB_EMBED_DIM} "
                f"dimensions, got shape {part.shape}.")
        vectors.extend(part.tolist())

    kb_path.mkdir(parents=True, exist_ok=True)
    client = _chroma_client(kb_path)
    try:
        try:
            client.delete_collection(config.KB_COLLECTION)
        except Exception:
            pass                         # nothing to delete yet
        collection = client.create_collection(
            name=config.KB_COLLECTION, embedding_function=None,
            metadata={"hnsw:space": config.KB_DISTANCE})
        for start in range(0, len(ids), 500):
            end = start + 500
            collection.add(ids=ids[start:end],
                           embeddings=vectors[start:end],
                           documents=texts[start:end],
                           metadatas=metas[start:end])
        return collection.count()
    finally:
        _release_chroma(client)


def _write_manifest(kb_path: Path, count: int, ids: list, texts: list,
                    metas: list, extra: dict) -> dict:
    manifest = {
        "collection": config.KB_COLLECTION,
        "distance": config.KB_DISTANCE,
        "chunk_words": config.KB_CHUNK_WORDS,
        "overlap_words": config.KB_OVERLAP_WORDS,
        "embedding_dim": config.KB_EMBED_DIM,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_revision": config.EMBEDDING_MODEL_REVISION,
        "seed": config.SEED,
        "n_chunks": count,
        "chunks_by_source": {
            s: sum(1 for m in metas if m["source"] == s)
            for s in ("squad", "handbook")},
        "handbook_titles": sorted(
            {m["title"] for m in metas if m["source"] == "handbook"}),
        "content_sha256": _content_digest(ids, texts),
        **extra,
    }
    _write_text(kb_path / "manifest.json",
                json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def build_kb(splits: dict[str, list[Item]], raw: Optional[dict] = None,
             embed: Optional[Embedder] = None, kb_dir: Any = None,
             handbook_dir: Any = None) -> dict:
    """Build the ChromaDB knowledge base and kb/manifest.json.

    Contents: SQuAD articles used by the selected items (groups A, B
    and C), ALL SQuAD validation articles, and the handbook. Needs an
    `embed` function; real MiniLM is never downloaded here. Uses
    cosine distance, ~150-word chunks with 30-word overlap, metadata
    {source, title, chunk_id}. Rebuilds the collection from scratch.
    """
    if embed is None:
        raise DataPrepError("build_kb needs an embedding function.")
    raw = raw if raw is not None else _load_raw()
    kb_path = _safe_path(kb_dir if kb_dir is not None else config.KB_DIR)
    handbook = load_handbook_docs(handbook_dir)
    if not handbook:
        raise DataPrepError(
            "No handbook pages found: the knowledge base must include "
            "the handbook. Add data/handbook/*.md first.")
    used = {it.kb_title for items in splits.values() for it in items
            if it.source == "squad" and it.kb_title}
    val_titles = {_clean_text(t)
                  for t in raw["squad"]["validation"]["title"]}
    articles = _squad_articles(raw, used | val_titles)
    docs = [("squad", t, articles[t]) for t in sorted(articles)]
    docs += [("handbook", t, x) for t, x in handbook]

    ids, texts, metas = _chunk_docs(docs)
    count = _store(kb_path, ids, texts, metas, embed)
    return _write_manifest(
        kb_path, count, ids, texts, metas,
        {"scope": "squad-and-handbook", "squad_titles": sorted(articles),
         # so an edited handbook is detected, as in the handbook-only index
         "handbook_version": config.HANDBOOK_VERSION,
         "handbook_sha256": handbook_hash(handbook_dir)})


def _local_squad() -> dict:
    """The two SQuAD files already on this computer. Nothing is
    downloaded: a missing file is an error."""
    frames = {}
    for split in ("train", "validation"):
        path = _safe_path(config.DATA_RAW_DIR / f"squad_{split}.parquet")
        if not path.is_file():
            raise DataPrepError(
                f"Missing {path}. Nothing is downloaded; stop and tell the "
                "author.")
        frames[split] = pd.read_parquet(path)
    return {"squad": frames}


def build_trial_kb(embed: Optional[Embedder] = None,
                   splits: Optional[dict] = None,
                   raw: Optional[dict] = None, kb_dir: Any = None,
                   handbook_dir: Any = None) -> dict:
    """EXPERIMENT: the SQuAD + handbook index in a folder of its own.
    It refuses any folder that is, holds or sits inside the application's
    knowledge base."""
    target = _safe_path(kb_dir if kb_dir is not None else config.KB_TRIAL_DIR)
    live = Path(config.KB_DIR).resolve()
    if target == live or live in target.parents or target in live.parents:
        raise DataPrepError(
            f"The trial index must not touch the knowledge base in {live}.")
    return build_kb(splits if splits is not None else read_splits(),
                    raw=raw if raw is not None else _local_squad(),
                    embed=embed, kb_dir=target, handbook_dir=handbook_dir)


def build_handbook_kb(embed: Optional[Embedder] = None, kb_dir: Any = None,
                      handbook_dir: Any = None) -> dict:
    """Build the knowledge base from the handbook ONLY. This is a
    reduced scope compared with spec 8.2 (no SQuAD articles); the
    manifest says so."""
    if embed is None:
        raise DataPrepError("build_handbook_kb needs an embedding function.")
    kb_path = _safe_path(kb_dir if kb_dir is not None else config.KB_DIR)
    handbook = load_handbook_docs(handbook_dir)
    if not handbook:
        raise DataPrepError("No handbook pages found.")
    ids, texts, metas = _chunk_docs(
        [("handbook", t, x) for t, x in handbook])
    count = _store(kb_path, ids, texts, metas, embed)
    return _write_manifest(
        kb_path, count, ids, texts, metas,
        {"scope": "handbook-only",
         "handbook_version": config.HANDBOOK_VERSION,
         "handbook_sha256": handbook_hash(handbook_dir)})


def _release_chroma(client: Any) -> None:
    """Let go of Chroma's file handles (matters on Windows)."""
    try:
        _chromadb()
        from chromadb.api.client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass


def check_kb(kb_dir: Any = None) -> list[str]:
    """Compare the stored collection with kb/manifest.json. Returns a
    list of problems (empty means it matches)."""
    kb_path = _safe_path(kb_dir if kb_dir is not None else config.KB_DIR)
    manifest_file = kb_path / "manifest.json"
    if not manifest_file.exists():
        return ["kb/manifest.json is missing"]
    manifest = json.loads(_read_text(manifest_file))
    client = _chroma_client(kb_path)
    problems = []
    try:
        collection = client.get_collection(
            manifest["collection"], embedding_function=None)
        if collection.count() != manifest["n_chunks"]:
            problems.append(
                f"chunk count {collection.count()} != manifest "
                f"{manifest['n_chunks']}")
    except Exception as exc:
        problems.append(f"collection unreadable: {type(exc).__name__}")
    finally:
        _release_chroma(client)
    return problems


# ===================================================================
# 10b. Retrieval
# ===================================================================
class RetrievalUnavailable(DataPrepError):
    """The model or the knowledge base cannot be used. There is no
    fallback search."""


@dataclass(frozen=True)
class Hit:
    """One retrieved chunk. `score` is cosine similarity (1 - distance).
    It measures closeness of text, NOT whether an answer is correct."""

    id: str
    text: str
    score: float
    distance: float
    source: str
    title: str


class HandbookRetriever:
    """retriever(query, k) -> [Hit], nearest first.

    It refuses to start unless the index matches the configuration and
    the handbook pages as they are now. `embed` is for unit tests only;
    without it the pinned local MiniLM is used."""

    def __init__(self, embed: Optional[Embedder] = None, kb_dir: Any = None,
                 handbook_dir: Any = None):
        kb_path = _safe_path(kb_dir if kb_dir is not None else config.KB_DIR)
        manifest = self._manifest(kb_path, handbook_dir)
        self._client = None
        try:
            self._client = _chroma_client(kb_path)
            self._collection = self._client.get_collection(
                manifest["collection"], embedding_function=None)
            stored = self._collection.get(include=["documents"])
        except Exception as exc:
            self.close()
            raise RetrievalUnavailable(
                f"The knowledge base index is unreadable or missing "
                f"({type(exc).__name__}). Build it with: "
                f"python data_prep.py kb-handbook") from None
        if (len(stored["ids"]) != manifest["n_chunks"]
                or _content_digest(stored["ids"], stored["documents"])
                != manifest["content_sha256"]):
            self.close()
            raise RetrievalUnavailable(
                "The knowledge base does not match kb/manifest.json. "
                "Rebuild it.")
        self.manifest = manifest
        self.size = manifest["n_chunks"]
        injected = embed is not None
        try:
            self._embed = embed if injected else load_minilm_local_only()
        except DataPrepError as exc:
            self.close()
            raise RetrievalUnavailable(str(exc)) from None
        # Real search timing only with the local model; an injected
        # embedder is a test double.
        self.timing_source = "fake" if injected else "real"
        self.provenance = {
            "name": "HandbookRetriever",
            "embedder": "injected" if injected else "local-minilm",
            "model": manifest["embedding_model"],
            "revision": manifest["embedding_revision"],
            "content_sha256": manifest["content_sha256"]}

    @staticmethod
    def _manifest(kb_path: Path, handbook_dir: Any) -> dict:
        file = kb_path / "manifest.json"
        if not file.is_file() or not (kb_path / "chroma.sqlite3").is_file():
            raise RetrievalUnavailable(
                "The knowledge base index is missing. Build it with: "
                "python data_prep.py kb-handbook")
        try:
            manifest = json.loads(_read_text(file))
            manifest["n_chunks"], manifest["content_sha256"]
        except (ValueError, KeyError, TypeError):
            raise RetrievalUnavailable(
                "kb/manifest.json is unreadable.") from None
        expected = {
            "collection": config.KB_COLLECTION,
            "distance": config.KB_DISTANCE,
            "chunk_words": config.KB_CHUNK_WORDS,
            "overlap_words": config.KB_OVERLAP_WORDS,
            "embedding_dim": config.KB_EMBED_DIM,
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "embedding_revision": config.EMBEDDING_MODEL_REVISION}
        if "handbook_sha256" in manifest:
            expected["handbook_sha256"] = handbook_hash(handbook_dir)
        wrong = sorted(k for k, v in expected.items() if manifest.get(k) != v)
        if wrong:
            raise RetrievalUnavailable(
                f"The knowledge base is out of date ({', '.join(wrong)}). "
                f"Rebuild it.")
        return manifest

    def __call__(self, query: str, k: int,
                 source: Optional[str] = None) -> list:
        """`source` limits the search to "handbook" or "squad" passages.
        It is used only by the retrieval experiment; the application
        passes nothing and searches everything."""
        vector = np.asarray(self._embed([query]), dtype=float)
        if vector.shape != (1, config.KB_EMBED_DIM):
            raise RetrievalUnavailable(
                f"Query embedding has shape {vector.shape}, expected "
                f"(1, {config.KB_EMBED_DIM}).")
        found = self._collection.query(
            query_embeddings=vector.tolist(),
            n_results=max(1, min(k, self.size)),
            include=["documents", "metadatas", "distances"],
            **({"where": {"source": source}} if source else {}))
        hits = [Hit(cid, text, 1.0 - float(distance), float(distance),
                    meta["source"], meta["title"])
                for cid, text, meta, distance in zip(
                    found["ids"][0], found["documents"][0],
                    found["metadatas"][0], found["distances"][0])]
        return sorted(hits, key=lambda h: (h.distance, h.id))[:max(k, 0)]

    def close(self) -> None:
        if self._client is not None:
            _release_chroma(self._client)
            self._client = None


def load_minilm_local_only() -> Embedder:
    """Load MiniLM from disk ONLY. It sets offline mode first, so if
    the model is not already on this PC it fails instead of
    downloading it."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(
            config.EMBEDDING_MODEL_NAME,
            revision=config.EMBEDDING_MODEL_REVISION,
            cache_folder=str(config.MODELS_DIR), local_files_only=True,
            trust_remote_code=False, device="cpu")
    except Exception as exc:
        raise DataPrepError(
            f"The embedding model is not available offline "
            f"({type(exc).__name__}). This code never downloads "
            f"models; ask the author to approve and download it."
        ) from None

    def embed(texts: list) -> Any:
        return model.encode(list(texts), batch_size=64,
                            normalize_embeddings=True,
                            show_progress_bar=False)

    return embed


# ===================================================================
# 11. JSONL output and manifest
# ===================================================================
def _jsonl(items: list[Item]) -> str:
    return "".join(
        json.dumps(it.to_dict(), ensure_ascii=False, sort_keys=True)
        + "\n" for it in items)


def write_splits(splits: dict[str, list[Item]],
                 report: Optional[dict] = None,
                 out_dir: Any = None) -> dict:
    """Validate, then write train/tune/calib .jsonl and
    splits_manifest.json. Refuses to write anything partial."""
    validate_splits(splits)
    if out_dir is None:
        files = dict(config.SPLIT_FILES)
        manifest_path = config.SPLITS_MANIFEST_PATH
    else:
        files = {s: Path(out_dir) / f"{s}.jsonl"
                 for s in config.NON_TEST_SPLITS}
        manifest_path = Path(out_dir) / "splits_manifest.json"
    entries = {}
    for split, items in splits.items():
        body = _jsonl(items)
        _write_text(files[split], body)
        raw = body.encode("utf-8")
        entries[split] = {
            "file": files[split].name, "lines": len(items),
            "bytes": len(raw), "sha256": _sha256_bytes(raw),
            "composition": _count(items, "source"),
            "label_sources": _count(
                items, "label_source", lambda v: (v or "none")
                .split(":")[0])}
    manifest = {
        "seed": config.SEED,
        "sizes": {s: len(i) for s, i in splits.items()},
        "files": entries,
        "dedupe": {k: (report or {}).get(k) for k in
                   ("threshold", "near_dedupe", "n_in", "n_kept")},
        "dedupe_dropped_ids": sorted(
            d["id"] for d in (report or {}).get("dropped", [])),
        "test_overlap": "NOT RUN",
        "note": ("Labels marked source_prior are provisional, not "
                 "model- or human-verified. No test data is here."),
    }
    _write_text(manifest_path, json.dumps(
        manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _count(items: list[Item], field: str,
           norm: Callable[[Any], Any] = lambda v: v) -> dict:
    out: dict = {}
    for it in items:
        key = norm(getattr(it, field))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def read_splits(directory: Any = None) -> dict[str, list[Item]]:
    """Load the three JSONL files back into Items."""
    splits = {}
    for split in config.NON_TEST_SPLITS:
        path = (Path(directory) / f"{split}.jsonl" if directory
                else config.SPLIT_FILES[split])
        splits[split] = [
            item_from_dict(json.loads(line), f"{path.name}")
            for line in _read_text(path).splitlines() if line.strip()]
    return splits


def verify_manifest(manifest_path: Any = None) -> list[str]:
    """Re-check the written files against splits_manifest.json and
    re-run every validation rule. Returns problems (empty = good)."""
    path = _safe_path(manifest_path if manifest_path is not None
                      else config.SPLITS_MANIFEST_PATH)
    if not path.exists():
        return [f"{path.name} is missing"]
    manifest = json.loads(_read_text(path))
    base = path.parent
    problems = []
    for split in config.NON_TEST_SPLITS:
        entry = manifest["files"].get(split)
        file = base / (entry or {}).get("file", f"{split}.jsonl")
        if not entry or not _safe_path(file).exists():
            problems.append(f"{split}: file missing")
            continue
        raw = _safe_path(file).read_bytes()
        if _sha256_bytes(raw) != entry["sha256"]:
            problems.append(f"{split}: SHA-256 differs from manifest")
        if len(raw) != entry["bytes"]:
            problems.append(f"{split}: byte count differs")
    if not problems:
        try:
            validate_splits(read_splits(base))
        except DataPrepError as exc:
            problems.append(str(exc))
    return problems


# ===================================================================
# 12. Optional test-overlap check (manual only, decision D2)
# ===================================================================
def _read_test_questions_for_overlap_only(path: Any) -> list[str]:
    """The ONE place that may open the author's test file. It keeps
    questions in memory only and never prints, logs or returns them
    in any message."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        raise DataPrepError("Could not read the test file.") from None
    questions = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            value = record.get("question", record.get("text"))
        except (ValueError, AttributeError):
            raise DataPrepError(
                f"Test file line {number} is not a JSON object."
            ) from None
        if not isinstance(value, str) or not value.strip():
            raise DataPrepError(
                f"Test file line {number} has no question/text field.")
        questions.append(value)
    return questions


def check_test_overlap(test_file: Any, items: list[Item],
                       embed: Optional[Embedder] = None,
                       threshold: float = config.DEDUPE_THRESHOLD,
                       report_path: Any = None) -> list[str]:
    """Find non-test items that duplicate a test question.

    NEVER run automatically; the author runs it by hand. Returns and
    reports ONLY the IDs of non-test items to remove, plus counts. No
    test text or answer key is displayed, returned or saved.
    """
    questions = _read_test_questions_for_overlap_only(test_file)
    test_keys = {_text_key(q) for q in questions}
    hits: dict[str, str] = {}
    for it in items:
        if _text_key(it.text) in test_keys:
            hits[it.id] = "exact"
    near = "NOT RUN (no embedder supplied)"
    if embed is not None and items and questions:
        near = f"RUN (threshold > {threshold})"
        both = np.asarray(
            embed([*questions, *[i.text for i in items]]), dtype=float)
        norms = np.linalg.norm(both, axis=1, keepdims=True)
        both = both / np.where(norms == 0, 1.0, norms)
        sims = both[len(questions):] @ both[:len(questions)].T
        for idx in np.where((sims > threshold).any(axis=1))[0]:
            hits.setdefault(items[int(idx)].id, "near")
    ids = sorted(hits)
    report = {"status": "RUN", "near_dedupe": near,
              "threshold": threshold,
              "n_test_questions": len(questions),
              "ids_to_remove": ids,
              "match_kinds": {i: hits[i] for i in ids}}
    target = report_path if report_path is not None \
        else config.AUDIT_DIR / "test_overlap_report.json"
    _write_text(target, json.dumps(report, indent=2) + "\n")
    return ids


# ===================================================================
# 13. Command line (nothing here runs on import)
# ===================================================================
def _load_exclusions(path: Optional[str]) -> set[str]:
    if not path:
        return set()
    data = json.loads(_read_text(path))
    ids = data.get("ids_to_remove") if isinstance(data, dict) else data
    return set(ids or [])


# ------------------------------------- your decisions on an example bank
BANK_DECISIONS = {"APPROVE": "approved", "REJECT": "rejected",
                  "REWORD": "draft"}


def apply_bank_decisions(bank: Any, sheet: Any, reviewer: str = "",
                         write: bool = False) -> dict:
    """Apply the author's filled decision sheet to a risk example bank.

    Only the `final_decision` column decides: APPROVE, REJECT, REWORD (with
    `new_wording`) or empty (left as it is). A row whose text no longer
    matches the bank stops everything. A reworded item stays draft until it
    is approved again. Without `write` nothing changes; with it, an entry is
    added to the ledger beside the bank."""
    bank_path, sheet_path = _safe_path(bank), _safe_path(sheet)
    before = bank_path.read_bytes()
    rows = [json.loads(line) for line in before.decode("utf-8").splitlines()
            if line.strip()]
    by_id = {row["id"]: row for row in rows}
    decided = list(csv.DictReader(
        sheet_path.read_text(encoding="utf-8-sig").splitlines(keepends=True)))
    seen: set = set()
    changes: dict = {name: [] for name in BANK_DECISIONS}
    for line in decided:
        key = (line.get("id") or "").strip()
        if key not in by_id or key in seen:
            raise DataPrepError(f"Unknown or repeated ID on the sheet: {key!r}")
        seen.add(key)
        if (line.get("text") or "") != by_id[key]["text"]:
            raise DataPrepError(
                f"{key}: the sheet's text differs from the bank. Make a new "
                "sheet; nothing was changed.")
        choice = (line.get("final_decision") or "").strip().upper()
        if not choice:
            continue
        if choice not in BANK_DECISIONS:
            raise DataPrepError(f"{key}: unknown decision {choice!r}.")
        new = (line.get("new_wording") or "").strip()
        if (choice == "REWORD") != bool(new):
            raise DataPrepError(
                f"{key}: new_wording goes with REWORD and nothing else.")
        changes[choice].append(key)
        by_id[key]["review_status"] = BANK_DECISIONS[choice]
        if new:
            by_id[key]["text"] = new
    report = {**{k.lower(): v for k, v in changes.items()},
              "undecided": len(rows) - sum(map(len, changes.values())),
              "written": False}
    if not write:
        return report
    if not reviewer.strip():
        raise DataPrepError("Say who reviewed: --by YOUR_NAME")
    after = "".join(json.dumps(row, ensure_ascii=False) + "\n"
                    for row in rows).encode("utf-8")
    entry = {
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reviewer": reviewer.strip(), "bank": bank_path.name,
        "bank_before_sha256": hashlib.sha256(before).hexdigest(),
        "bank_after_sha256": hashlib.sha256(after).hexdigest(),
        "sheet_sha256": hashlib.sha256(sheet_path.read_bytes()).hexdigest(),
        **{k.lower(): v for k, v in changes.items()}}
    ledger = bank_path.with_name(bank_path.stem + "_decisions.jsonl")
    with open(_safe_path(ledger), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    bank_path.write_bytes(after)
    return {**report, "written": True, "ledger": ledger.name}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="NeuroRoute data preparation (Phase 3b).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="fetch public datasets")
    p.add_argument("--confirm", action="store_true")
    p = sub.add_parser("build", help="build train/tune/calib")
    p.add_argument("--exact-only", action="store_true",
                   help="skip near-duplicate removal (no MiniLM)")
    p.add_argument("--exclude-ids", help="JSON list or overlap report")
    sub.add_parser("audit-template", help="header-only audit.csv")
    sub.add_parser("audit-sample", help="make the blind audit")
    p = sub.add_parser("apply-audit",
                       help="add your finished audit to the ledger")
    p.add_argument("csv")
    p = sub.add_parser("apply-bank-decisions",
                       help="apply your filled risk-example decision sheet")
    p.add_argument("--bank", required=True)
    p.add_argument("--sheet", required=True)
    p.add_argument("--by", default="", help="who reviewed")
    p.add_argument("--write", action="store_true",
                   help="without this, only show what would change")
    sub.add_parser("kb", help="build the knowledge base")
    sub.add_parser("kb-handbook", help="build a handbook-only knowledge base")
    sub.add_parser("kb-trial", help="experimental SQuAD + handbook index "
                   "in kb_trial/; the application does not use it")
    sub.add_parser("verify", help="check files against manifests")
    sub.add_parser("approval-digest",
                   help="fingerprint of your filled review sheets")
    sub.add_parser("review-sheet",
                   help="write calibration review sheets for the author")
    p = sub.add_parser("check-test-overlap",
                       help="MANUAL: list non-test IDs to drop")
    p.add_argument("test_file")
    p.add_argument("--exact-only", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "download":
        for name, path in download(confirm=args.confirm).items():
            print(f"saved {name} -> {path}")
    elif args.command == "build":
        embed = None if args.exact_only else load_minilm_local_only()
        raw = _load_raw()
        pools, _info = sample_sources(config.SEED, raw=raw)
        authored, pending = load_authored()
        if pending:
            print(f"Not yet approved (left out): {pending}")
        drafted = authored_calibration()
        every = drafted + [i for p in pools.values() for i in p]
        splits, report = build_splits(
            pools, authored, _load_exclusions(args.exclude_ids), embed,
            passages=calibration_passages(every, raw),
            calib_authored=drafted)
        write_splits(splits, report)
        print("Wrote train/tune/calib and splits_manifest.json")
    elif args.command == "review-sheet":
        candidates = authored_calibration()
        raw = None
        if all((config.DATA_RAW_DIR / f"{n}_{s}.parquet").exists()
               for n, d in config.DATASETS.items() for s in d["files"]):
            raw = _load_raw()
            pools, _info = sample_sources(config.SEED, raw=raw)
            for key in sorted(pools):
                candidates += [apply_source_prior(i) for i in pools[key]]
        else:
            print("Public datasets are not downloaded: no public sheet.")
        passages = calibration_passages(candidates, raw)
        # Existing sheets are kept as they are.
        fresh = [i for i in candidates
                 if not config.REVIEW_SHEETS[_sheet_kind(i)].exists()]
        counts = write_review_sheets(fresh, passages)
        print(f"Calibration rows written: {counts}")
    elif args.command == "approval-digest":
        print(decisions_digest())
    elif args.command == "audit-template":
        print(f"Wrote {write_audit_template()}")
    elif args.command == "audit-sample":
        mapping = audit_sample(config.AUDIT_SIZE)
        print(f"Wrote an audit of {len(mapping)} items. Do NOT open "
              f"audit_map.json until you have finished labelling.")
    elif args.command == "apply-audit":
        print(json.dumps(apply_audit(args.csv), indent=2, sort_keys=True))
    elif args.command == "apply-bank-decisions":
        print(json.dumps(apply_bank_decisions(
            args.bank, args.sheet, args.by, args.write), indent=2))
    elif args.command == "kb":
        splits = read_splits()
        print(json.dumps(build_kb(
            splits, embed=load_minilm_local_only()), indent=2))
    elif args.command == "kb-trial":
        found = build_trial_kb(embed=load_minilm_local_only())
        print(json.dumps({k: v for k, v in found.items()
                          if k != "squad_titles"}, indent=2))
    elif args.command == "kb-handbook":
        print(json.dumps(build_handbook_kb(
            embed=load_minilm_local_only()), indent=2))
    elif args.command == "verify":
        problems = verify_manifest() + check_kb()
        print("\n".join(problems) if problems else "All checks passed.")
        return 1 if problems else 0
    elif args.command == "check-test-overlap":
        embed = None if args.exact_only else load_minilm_local_only()
        ids = check_test_overlap(
            args.test_file,
            [i for s in read_splits().values() for i in s], embed)
        print(f"{len(ids)} non-test item(s) to remove:")
        print("\n".join(ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
