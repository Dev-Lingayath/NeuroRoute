"""executor.py - runs graphs and checks answers.

Beginner note: run() is the main loop: route, compose, execute, check,
decide, escalate, stop. Model output is untrusted text. Nothing here
ever uses eval() or exec().

All model calls go through an object with LLMClient's call() method, so
llm_client.py's money safeguards always apply. The retriever and the
evidence (NLI) scorer are passed in. LocalNLI is a scorer that reads a
model already on this computer; nothing uses it unless it is passed in.

A passing check is not proof of a correct answer. In particular the
calculator check proves the arithmetic, NOT that the right sum was
chosen.

Source of truth: docs/NeuroRoute_Specification.pdf, sections 3 and 6.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import json
import math
import numbers
import operator
import os
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Union

import config
import llm_client
import router

Number = Union[int, float]

PASS, FAIL, NA = "pass", "fail", "n/a"

# Failure codes, stored in CheckResult.detail["code"]. Later escalation
# logic reads the code, never the human-readable reason.
MISSING_ANSWER = "missing_answer"
EMPTY_ANSWER = "empty_answer"
MULTIPLE_ANSWERS = "multiple_answers"
NOT_FOUND = "not_found"
REFUSAL = "refusal"
BAD_LETTER = "bad_letter"
BAD_NUMBER = "bad_number"
MISSING_STATEMENT = "missing_statement"
MALFORMED_TAGS = "malformed_tags"
BAD_EXPRESSION = "bad_expression"
MISSING_RESULT = "missing_result"
WRONG_RESULT = "wrong_result"
FINAL_MISMATCH = "final_mismatch"
AMBIGUOUS_FINAL = "ambiguous_final"


# ===================================================================
# 1. Restricted calculator
# ===================================================================
MAX_EXPRESSION_CHARS = 200   # spec 10.3
MAX_EXPONENT = 10            # spec 10.3
TOLERANCE = 1e-6             # spec 6.2

_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class CalcError(ValueError):
    """The expression is not allowed or cannot be computed."""


def _bounded(value: object) -> Number:
    if isinstance(value, complex):
        raise CalcError("result is not a real number")
    # config.CALC_MAX_MAGNITUDE stops nested powers growing without
    # limit. This comparison also rejects nan and inf.
    if not abs(value) <= config.CALC_MAX_MAGNITUDE:
        raise CalcError("number is too large or not finite")
    return value


def _evaluate(node: ast.AST) -> Number:
    if isinstance(node, ast.Constant):
        # type() on purpose: True and False are not numbers here.
        if type(node.value) not in (int, float):
            raise CalcError("only numbers are allowed")
        return _bounded(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _bounded(_UNARY[type(node.op)](_evaluate(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalcError(f"exponent above {MAX_EXPONENT}")
        try:
            value = _BINARY[type(node.op)](left, right)
        except ZeroDivisionError:
            raise CalcError("division by zero") from None
        except (OverflowError, ValueError) as exc:
            raise CalcError(f"cannot compute: {exc}") from None
        return _bounded(value)
    raise CalcError(f"not allowed: {type(node).__name__}")


def safe_eval(expr: str) -> Number:
    """Evaluate plain arithmetic: numbers, brackets and + - * / ** %."""
    if not isinstance(expr, str) or not expr.strip():
        raise CalcError("empty expression")
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise CalcError("expression is too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        return _evaluate(tree.body)
    except CalcError:
        raise
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CalcError("cannot parse expression") from None


# ===================================================================
# 2. Parsing numbers and the answer template
# ===================================================================
# 29700, 29,700, 2,00,000 (Indian grouping), 99.5, .5
_DIGITS = (r"(?:\d{1,3}(?:,\d{3})+"          # Western grouping
           r"|\d{1,2}(?:,\d{2})*,\d{3}"      # Indian grouping
           r"|\d+)(?:\.\d+)?|\.\d+")
_CURRENCY = r"(?:₹|US\$|\$|Rs\.?|INR)"
_ANY_NUMBER = re.compile(rf"(?<![\w.])-?(?:{_DIGITS})(?![\d])")
_WHOLE_NUMBER = re.compile(
    rf"^\s*(-)?\s*(?:{_CURRENCY}\s*)?(-)?({_DIGITS})\s*%?\s*\.?\s*$",
    re.IGNORECASE)
_LABEL_LINE = re.compile(
    r"^[ \t]*(ANSWER|STATEMENT)[ \t]*:[ \t]*(.*)$")


def parse_number(text: str) -> Optional[float]:
    """The value if the WHOLE text is one number (currency sign, commas
    and % allowed), otherwise None."""
    match = _WHOLE_NUMBER.match(text or "")
    if not match or (match.group(1) and match.group(2)):
        return None
    value = float(match.group(3).replace(",", ""))
    return -value if match.group(1) or match.group(2) else value


def numbers_in(text: str) -> list[float]:
    """Every number that appears in the text."""
    return [float(m.group(0).replace(",", ""))
            for m in _ANY_NUMBER.finditer(text)]


@dataclass(frozen=True)
class ParsedAnswer:
    answers: tuple[str, ...]       # one entry per ANSWER: line
    statement: Optional[str]       # STATEMENT: text, may span lines

    @property
    def answer(self) -> Optional[str]:
        return self.answers[0] if self.answers else None


def parse_template(text: str) -> ParsedAnswer:
    """Read the ANSWER: line(s) and the STATEMENT: block."""
    answers: list[str] = []
    statement: list[str] = []
    in_statement = False
    for line in (text or "").splitlines():
        match = _LABEL_LINE.match(line)
        if match:
            label, rest = match.group(1), match.group(2).strip()
            in_statement = label == "STATEMENT"
            if in_statement:
                statement.append(rest)
            else:
                answers.append(rest)
        elif in_statement and line.strip():
            statement.append(line.strip())
    joined = " ".join(part for part in statement if part)
    return ParsedAnswer(tuple(answers), joined or None)


# ===================================================================
# 3. Format check (spec 6.2). It always runs.
# ===================================================================
_LETTER = re.compile(r"^\(?([A-E])\)?\.?$")


@dataclass(frozen=True)
class AnswerExpectation:
    """What shape the answer must have."""
    letter: bool = False      # multiple-choice options were given
    number: bool = False      # a number is expected
    statement: bool = False   # retrieval ran

    def __post_init__(self) -> None:
        if self.letter and self.number:
            raise ValueError("expect a letter or a number, not both")


def _result(name: str, status: str, code: Optional[str] = None,
            reason: Optional[str] = None,
            **detail: object) -> config.CheckResult:
    if code:
        detail["code"] = code
    return config.CheckResult(name, status, reason, detail)


def check_format(answer: str,
                 expect: AnswerExpectation = AnswerExpectation()
                 ) -> config.CheckResult:
    def fail(code: str, reason: str) -> config.CheckResult:
        return _result("format", FAIL, code, reason)

    parsed = parse_template(answer)
    if not parsed.answers:
        return fail(MISSING_ANSWER, "no ANSWER: line")
    if len(parsed.answers) > 1:
        return fail(MULTIPLE_ANSWERS, "more than one ANSWER: line")
    value = parsed.answer or ""
    if not value:
        return fail(EMPTY_ANSWER, "ANSWER: is empty")
    low = value.lower().replace("’", "'")
    if re.search(r"\bnot_found\b", low):
        return fail(NOT_FOUND, "the model reported NOT_FOUND")
    if any(phrase in low for phrase in config.REFUSAL_PHRASES):
        return fail(REFUSAL, "the answer is a refusal")
    if expect.letter and not _LETTER.match(value):
        return fail(BAD_LETTER, "expected a single letter A to E")
    if expect.number and parse_number(value) is None:
        return fail(BAD_NUMBER, "expected a number")
    if expect.statement and not parsed.statement:
        return fail(MISSING_STATEMENT, "no STATEMENT: after retrieval")
    return _result("format", PASS, answer=value)


# ===================================================================
# 4. Calculator check (spec 6.2)
# ===================================================================
_OPEN, _CLOSE = "<calc>", "</calc>"
_TAG = re.compile(r"<calc>(.*?)</calc>", re.DOTALL | re.IGNORECASE)
# "= 17" or "= ₹29,700" straight after the closing tag.
_STATED = re.compile(
    rf"\s*=\s*(-)?\s*(?:{_CURRENCY}\s*)?(-)?({_DIGITS})(?!,\d)(?![\d.]*[A-Za-z])",
    re.IGNORECASE)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0.0, abs_tol=TOLERANCE)


# When several tags fail, the most serious problem is reported first.
_CALC_SEVERITY = (BAD_EXPRESSION, WRONG_RESULT, MISSING_RESULT)


_NUMBER_WORD = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
                r"eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand)")
_HEDGE_WORD = re.compile(
    rf"\bor\s+{_NUMBER_WORD}\b|\b(?:either|maybe|perhaps|possibly)\b",
    re.IGNORECASE)
# Text that, alone between two numbers, offers them as a bare list.
_BARE_JOIN = ("", ",", ";", "/", "-", "&", "and", ", and", "or", ", or", "to")
_FINAL_BEFORE = re.compile(
    rf"(?:\btotal(?:\s+(?:of|is))?|\banswer\s+is|=)\s*:?\s*(?:{_CURRENCY}\s*)?$",
    re.IGNORECASE)
_FINAL_AFTER = re.compile(r"^\s*(?:[A-Za-z]+\s+)?in\s+total\b", re.IGNORECASE)
_NEGATION = re.compile(
    rf"\b(?:not|never)\s+(?:{_CURRENCY}\s*)?$", re.IGNORECASE)
_UNIT_AFTER = re.compile(r"^\s*(?!(?:and|or|not|to)\b)[A-Za-z]{2,}")


def _judge_final(final: str, last: float,
                 known: list) -> Optional[tuple[str, str]]:
    """Which number does ANSWER present as the result? Returns None if it
    is clearly the last calculator result, else (code, reason). When in
    doubt the answer is ambiguous, never accepted."""
    matches = list(_ANY_NUMBER.finditer(final))
    values = [float(m.group(0).replace(",", "")) for m in matches]
    if len(matches) == 1:
        whole = parse_number(final)
        values = [values[0] if whole is None else whole]
    if _HEDGE_WORD.search(final):
        return AMBIGUOUS_FINAL, "ANSWER offers alternatives or hedges"
    for first, second in zip(matches, matches[1:]):
        gap = re.sub(_CURRENCY, "", final[first.end():second.start()],
                     flags=re.IGNORECASE)
        if " ".join(gap.lower().split()).strip(" %") in _BARE_JOIN:
            return AMBIGUOUS_FINAL, "ANSWER lists several bare numbers"
    marked = []
    for match, value in zip(matches, values):
        before = final[:match.start()]
        if _NEGATION.search(before):
            if _close(value, last):
                return AMBIGUOUS_FINAL, "ANSWER negates the result"
        elif (_FINAL_BEFORE.search(before)
              or _FINAL_AFTER.match(final[match.end():])):
            marked.append(value)
    if marked and not _close(marked[-1], last):
        return (FINAL_MISMATCH,
                f"ANSWER marks {marked[-1]} as final, not {last}")
    position = next((i for i, v in enumerate(values) if _close(v, last)),
                    None)
    if position is None:
        return (FINAL_MISMATCH,
                f"the last result {last} is not in ANSWER {values}")
    if len(values) == 1:
        return None
    extra = [v for v in values if not any(_close(v, k) for k in known)]
    if extra:
        return AMBIGUOUS_FINAL, f"ANSWER holds unexplained numbers: {extra}"
    if not marked:
        # A number before the result must read as a quantity with a unit
        # ("10 hours, 600 minutes"), not as a competing result.
        for match in matches[:position]:
            if not _UNIT_AFTER.match(final[match.end():]):
                return AMBIGUOUS_FINAL, "unclear which number is final"
    return None


def check_calc(answer: str, question: str = "") -> config.CheckResult:
    """n/a with no tags. Otherwise every tag must evaluate and state its
    result as "<calc>EXPR</calc> = VALUE".

    The number ANSWER presents as final must be the last result.
    Alternatives ("4 or 2"), bare lists and hedges are ambiguous. Any
    other number must be a result, an operand or from the question.
    This is a set of text rules, not language understanding."""
    text = answer or ""
    low = text.lower()
    opens, closes = low.count(_OPEN), low.count(_CLOSE)
    if not opens and not closes:
        return _result("calculator", NA, reason="no <calc> tags")
    tags: list[dict] = []

    def fail(code: str, reason: str) -> config.CheckResult:
        return _result("calculator", FAIL, code, reason, tags=tags)

    matches = list(_TAG.finditer(text))
    nested = any(_OPEN in m.group(1).lower() for m in matches)
    if nested or not (opens == closes == len(matches)):
        return fail(MALFORMED_TAGS, "unbalanced or nested <calc> tags")

    # Evaluate every tag first, so a later retry can be given all the
    # correct results.
    problems: list[tuple[str, str]] = []
    for match in matches:
        expr = match.group(1).strip()
        entry: dict = {"expr": expr, "computed": None, "stated": None,
                       "code": None}
        tags.append(entry)

        def note(code: str, reason: str) -> None:
            entry["code"] = code
            problems.append((code, reason))

        try:
            entry["computed"] = safe_eval(expr)
        except CalcError as exc:
            note(BAD_EXPRESSION, f"'{expr[:40]}': {exc}")
            continue
        stated = _STATED.match(text, match.end())
        if not stated:
            note(MISSING_RESULT,
                 f"no readable stated result after '{expr[:40]}'")
            continue
        value = float(stated.group(3).replace(",", ""))
        if stated.group(1) or stated.group(2):
            value = -value
        entry["stated"] = value
        if not _close(value, entry["computed"]):
            note(WRONG_RESULT,
                 f"'{expr[:40]}' is {entry['computed']}, not {value}")
    if problems:
        code, reason = min(
            problems, key=lambda p: _CALC_SEVERITY.index(p[0]))
        result = fail(code, reason)
        result.detail["codes"] = [c for c, _ in problems]
        return result

    parsed = parse_template(text)
    if len(parsed.answers) != 1 or not parsed.answer:
        return fail(MISSING_ANSWER, "no single ANSWER: to compare")
    # A calc tag written on the ANSWER line is not a second number.
    final = _TAG.sub("", parsed.answer).strip().lstrip("=").strip()
    last = tags[-1]["computed"]
    if not final:
        final = str(tags[-1]["stated"])
    if not numbers_in(final):
        return _result("calculator", PASS, tags=tags,
                       final_compared=False)
    known = [t["computed"] for t in tags] + numbers_in(question)
    for tag in tags:
        known += numbers_in(re.sub(r"[-+*/%()]", " ", tag["expr"]))
    problem = _judge_final(final, last, known)
    if problem:
        return fail(*problem)
    return _result("calculator", PASS, tags=tags, final_compared=True)


def run_local_checks(
        answer: str,
        expect: AnswerExpectation = AnswerExpectation(),
        question: str = ""
) -> dict[str, config.CheckResult]:
    """The two checks that need no model, keyed as in the trace."""
    return {"format": check_format(answer, expect),
            "calculator": check_calc(answer, question)}


def failed_checks(checks: dict[str, config.CheckResult]) -> list[str]:
    return [name for name, result in checks.items()
            if result.status == FAIL]


# ===================================================================
# 5. Pluggable components
# ===================================================================
@dataclass(frozen=True)
class Passage:
    id: str
    text: str
    score: float = 0.0


class LLM(Protocol):
    """LLMClient satisfies this."""

    def call(self, model_key: str, prompt: str,
             image_path: Optional[str] = None, max_tokens: int = 512,
             request_id: str = "",
             prompt_version: Optional[str] = None,
             max_attempts: Optional[int] = None,
             time_left_s: Optional[float] = None
             ) -> tuple[str, config.Step]: ...


Retriever = Callable[[str, int], list]        # (query, k) -> [Passage]
# (premise, hypothesis) -> (contradiction, entailment) or
# (contradiction, entailment, neutral) probabilities
NLIScorer = Callable[[str, str], tuple]


class Verifier(Protocol):
    kind: str            # "llm" or "simulated"
    uses_model_call: bool

    def review(self, prompt: str, call: Callable) -> str: ...


class LLMVerifier:
    """The large model with a separate prompt (spec 8.1)."""

    kind = "llm"
    uses_model_call = True

    @property
    def provenance(self) -> dict:
        return {"name": "LLMVerifier",
                "model": config.MODELS.get("verifier")}

    def review(self, prompt: str, call: Callable) -> str:
        return call("verifier", prompt, "verifier")


class FakeVerifier:
    """Scripted replies, for tests and offline demos ONLY. It reviews
    nothing, so it cannot accept a high-risk answer unless the caller
    explicitly sets allow_simulated_verification (tests do)."""

    kind = "simulated"
    uses_model_call = False
    timing_source = "fake"
    provenance = {"name": "FakeVerifier"}

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def review(self, prompt: str, call: Callable) -> str:
        self.prompts.append(prompt)
        if not self.replies:
            return ""
        return (self.replies.pop(0) if len(self.replies) > 1
                else self.replies[0])


@dataclass
class Components:
    llm: LLM
    retriever: Optional[Retriever] = None
    nli: Optional[NLIScorer] = None
    # None means no verifier can be called. A graph that needs one then
    # records it as unavailable; it is never treated as a pass.
    verifier: Optional[Verifier] = field(default_factory=LLMVerifier)
    reasoning_estimator: Optional[router.Estimator] = None
    retrieval_estimator: Optional[router.Estimator] = None
    similarity: Optional[router.SimilarityScorer] = None
    reliability_path: Optional[Path] = None
    clock: Callable[[], float] = time.monotonic
    allow_simulated_verification: bool = False
    # None means no image can be read, so images are refused.
    image_reader: Optional[Any] = None


# ===================================================================
# 6. Strict JSON parsing and the verifier check
# ===================================================================
def _no_duplicates(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def _no_constants(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def parse_json(text: str) -> Optional[dict]:
    """The first {...} object in the text (code fences and surrounding
    words allowed, spec 6.2), or None. The object itself must be strict
    JSON: no duplicate keys, NaN or Infinity."""
    if not isinstance(text, str) or len(text) > config.MAX_JSON_CHARS:
        return None
    start = text.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder(object_pairs_hook=_no_duplicates,
                               parse_constant=_no_constants)
    try:
        value, _ = decoder.raw_decode(text, start)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


_VERDICT_KEYS = {"supported": bool, "claims": list,
                 "prohibited_action": bool, "needs_owner": bool,
                 "issues": list}
_CLAIM_KEYS = {"text", "passage_id", "status"}
_CLAIM_STATUS = ("supported", "unsupported", "contradicted")


def validate_verdict(data: Optional[dict]) -> Optional[str]:
    """None if the verifier JSON matches the schema, else the problem."""
    if data is None:
        return "not a JSON object"
    if set(data) != set(_VERDICT_KEYS):
        return "wrong set of keys"
    for key, kind in _VERDICT_KEYS.items():
        if type(data[key]) is not kind:
            return f"'{key}' has the wrong type"
    for claim in data["claims"]:
        if not isinstance(claim, dict) or set(claim) != _CLAIM_KEYS:
            return "a claim has the wrong shape"
        if not all(isinstance(v, str) for v in claim.values()):
            return "claim values must be text"
        if claim["status"] not in _CLAIM_STATUS:
            return "unknown claim status"
    if not all(isinstance(i, str) for i in data["issues"]):
        return "issues must be text"
    return None


def check_verifier(raw: str, passage_ids: set) -> config.CheckResult:
    def fail(code: str, reason: str, **detail: Any) -> config.CheckResult:
        return _result("verifier", FAIL, code, reason, **detail)

    data = parse_json(raw)
    problem = validate_verdict(data)
    if problem:
        return fail("unreadable", problem)
    detail = {"claims": data["claims"], "issues": data["issues"],
              "needs_owner": data["needs_owner"],
              "prohibited_action": data["prohibited_action"]}
    if data["prohibited_action"]:
        return fail("prohibited_action", "a prohibited action", **detail)
    if not data["supported"] or not data["claims"]:
        return fail("unsupported", "answer not supported", **detail)
    for claim in data["claims"]:
        if claim["status"] != "supported":
            return fail("unsupported", f"a claim is {claim['status']}",
                        **detail)
        if claim["passage_id"] not in passage_ids:
            return fail("bad_citation", "cites a passage that was not "
                        "retrieved", **detail)
    return _result("verifier", PASS, **detail)


# ===================================================================
# 7. Evidence (NLI) check (spec 6.2)
# ===================================================================
def _windows(passage: str) -> list[str]:
    parts = router.sentences(passage)
    if len(parts) < 2:
        return parts
    return [f"{a} {b}" for a, b in zip(parts, parts[1:])]


class NLIUnavailable(Exception):
    """The evidence model cannot be used. The message is written here, so
    it holds no file path or library text."""


# The output order of the model (spec 6.2). LocalNLI refuses a model whose
# own configuration says anything else.
NLI_LABELS = {0: "contradiction", 1: "entailment", 2: "neutral"}


def _check_labels(id2label: Any) -> None:
    try:
        found = {int(k): str(v).lower() for k, v in dict(id2label).items()}
    except (TypeError, ValueError):
        found = None
    if found != NLI_LABELS:
        raise NLIUnavailable("the model's labels are not the expected "
                             "contradiction, entailment, neutral")


def _load_cross_encoder(folder: Path) -> Any:
    """Load from disk only, on the CPU. Offline mode is set first, so a
    missing file fails instead of being downloaded."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from sentence_transformers import CrossEncoder
    return CrossEncoder(str(folder), device="cpu", local_files_only=True,
                        revision=config.NLI_MODEL_REVISION,
                        trust_remote_code=False)


class LocalNLI:
    """The local evidence model as an NLIScorer. Nothing is loaded until
    load() or the first score; it loads once and is then reused. A failed
    load is remembered, not retried."""

    def __init__(self, loader: Optional[Callable[[Path], Any]] = None,
                 folder: Any = None,
                 embedder_loader: Optional[Callable[[], Callable]] = None):
        self._loader = loader
        self._embedder_loader = embedder_loader
        self._embed: Any = None
        self.folder = Path(folder) if folder is not None else (
            Path(config.MODELS_DIR)
            / ("models--" + config.NLI_MODEL_NAME.replace("/", "--"))
            / "snapshots" / config.NLI_MODEL_REVISION)
        self._model: Any = None
        self._lock = threading.Lock()
        self.load_error: Optional[str] = None

    @property
    def provenance(self) -> dict:
        return {"name": "LocalNLI", "model": config.NLI_MODEL_NAME,
                "revision": config.NLI_MODEL_REVISION}

    @property
    def timing_source(self) -> str:
        """Real timings only with the real loader; an injected loader is
        a test double."""
        return "fake" if self._loader is not None else "real"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if self.load_error is None:
                try:
                    model = self._load()
                    self._embed = self._load_embedder()
                    self._model = model
                    return
                except NLIUnavailable as exc:
                    self.load_error = str(exc)
                except Exception as exc:  # noqa: BLE001 - type name only
                    self.load_error = ("the model could not be loaded "
                                       f"({type(exc).__name__})")
            raise NLIUnavailable(self.load_error)

    def _load(self) -> Any:
        try:
            settings = json.loads((self.folder / "config.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            raise NLIUnavailable("the model is not on this computer, or its "
                                 "configuration is unreadable") from None
        _check_labels(settings.get("id2label"))
        model = (self._loader or _load_cross_encoder)(self.folder)
        _check_labels(model.model.config.id2label)   # what really loaded
        return model

    def _load_embedder(self) -> Any:
        """The embedding model already used for search. With a stand-in
        evidence model there is none unless one is given too."""
        if self._embedder_loader is not None:
            return self._embedder_loader()
        if self._loader is not None:
            return None
        import data_prep

        return data_prep.load_minilm_local_only()

    def similarity(self, first: str, second: str) -> Optional[float]:
        """Cosine similarity of two sentences, or None without a model."""
        self.load()
        if self._embed is None:
            return None
        with self._lock:
            a, b = self._embed([first, second])
        return float(sum(x * y for x, y in zip(a, b)))

    def __call__(self, premise: str, claim: str) -> tuple:
        self.load()
        with self._lock:
            scores = self._model.predict(
                [(premise, claim)], apply_softmax=True,
                show_progress_bar=False)
        return tuple(float(x) for x in scores[0])


def _probabilities(output: Any) -> Optional[tuple]:
    """(contradiction, entailment, neutral or None), or None if the output
    is not two or three probabilities."""
    if hasattr(output, "tolist"):
        output = output.tolist()
    if not isinstance(output, (tuple, list)) or len(output) not in (2, 3):
        return None
    for value in output:
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or not 0.0 <= value <= 1.0):
            return None
    values = [float(v) for v in output]
    return (values[0], values[1], values[2] if len(values) == 3 else None)


def _claim_label(contradiction: float, entailment: float) -> str:
    if contradiction >= config.NLI_CONTRA:
        return "contradiction"
    return "entailment" if entailment >= config.NLI_ENTAIL else "neutral"


# The evidence is compared with the STATEMENT sentences. A short answer
# ("21 days", "No") is not a claim the model can judge alone, so the ANSWER
# must also be tied to the statement. Both steps fail closed.
_FILLER = frozenset("a an and are as at be by each for from in is it its of "
                    "on or per that the their there this to was were with".split())
_YES_NO = re.compile(r"^\s*(yes|no)\b", re.IGNORECASE)


def _content_words(text: str) -> set:
    """Lower-case words without filler; a plural "s" is ignored."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in words if w not in _FILLER}


def spoken_answer(answer: str, question: str) -> str:
    """An option letter replaced by that option's text, if the question
    lists it ("B. a badge"). Anything else is returned unchanged."""
    letter = _LETTER.match((answer or "").strip())
    if letter:
        option = re.search(rf"(?m)^\s*{letter.group(1)}[.)]\s+(.+)$",
                           question or "")
        if option:
            return option.group(1).strip()
    return answer


def answer_matches_statement(answer: str,
                             statement: str) -> Optional[tuple]:
    """None if every number and word of the answer is in the statement,
    else (code, reason). It compares wording only, not meaning."""
    value = (answer or "").strip().rstrip(".")
    if not value:
        return "answer_unverifiable", "there is no answer to compare"
    if _YES_NO.match(value) or _LETTER.match(value):
        return ("answer_unverifiable", "a yes/no or option-letter answer "
                "cannot be matched to the statement")
    numbers_said = numbers_in(statement)
    if any(not any(_close(n, m) for m in numbers_said)
           for n in numbers_in(value)):
        return "answer_mismatch", "a number in the answer is not in the statement"
    if not _content_words(value) <= _content_words(statement):
        return "answer_mismatch", "words in the answer are not in the statement"
    if not _content_words(value) and not numbers_in(value):
        return "answer_unverifiable", "the answer holds nothing to compare"
    return None


# Words that never say what a sentence is about.
_MODALS = frozenset("must may might shall should can could will would".split())
_PERIODS = {"annually": "year", "yearly": "year", "annum": "year",
            "monthly": "month", "weekly": "week", "daily": "day",
            "hourly": "hour"}
# Sharing ONE of these and nothing else is not sharing a subject: a number
# of days or characters can be about anything.
_UNITS = frozenset("second minute hour day week month year character percent "
                   "rupee dollar".split())


def _topic_words(text: str) -> list:
    """Content words in order: lower case, no filler or modal verbs, no
    numbers, no possessive or plural "s"; "annually" reads as "year"."""
    words = re.findall(r"[^\W\d_]+", re.sub(r"['\u2019]s\b", "", text.lower()))
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w
             for w in words if w not in _FILLER and w not in _MODALS]
    return [_PERIODS.get(w, w) for w in words]


def _only_a_unit_shared(claim: str, sentence: str) -> bool:
    shared = set(_topic_words(claim)) & set(_topic_words(sentence))
    return len(shared) == 1 and shared <= _UNITS


def window_relevance(claim: str, window: str) -> tuple:
    """(level, direct). "unrelated": no topic word in common. "relevant":
    one sentence of the window keeps every pair of neighbouring topic
    words of the claim. Anything else is "ambiguous". direct: that
    sentence also holds every number of the claim."""
    wanted = _topic_words(claim)
    if not wanted:
        return "ambiguous", False
    if not set(wanted) & set(_topic_words(window)):
        return "unrelated", False
    pairs = set(zip(wanted, wanted[1:]))
    level, direct = "ambiguous", False
    for sentence in router.sentences(window):
        found = _topic_words(sentence)
        if not (pairs <= set(zip(found, found[1:]))
                and set(wanted) <= set(found)):
            continue
        level = "relevant"
        said = numbers_in(sentence)
        direct = direct or all(any(_close(n, m) for m in said)
                               for n in numbers_in(claim))
    return level, direct


# The same quantity written two ways ("120 minutes", "2 hours") misleads the
# evidence model, so the passage is restated in the claim's own words. Only
# EQUAL quantities are touched. "working days" never match.
_WORD_NUMBERS = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen "
    "twenty".split(), 1)}
_WORD_NUMBERS.update({"thirty": 30, "sixty": 60, "ninety": 90})
_UNIT_SIZE = {"second": ("s", 1), "minute": ("s", 60), "hour": ("s", 3600),
              "day": ("s", 86400), "week": ("s", 604800),
              "month": ("m", 1), "year": ("m", 12)}
_QUANTITY = re.compile(
    rf"(?<![\d.,])\b(\d+(?:\.\d+)?|{'|'.join(_WORD_NUMBERS)})[\s-]+"
    rf"({'|'.join(_UNIT_SIZE)})s?\b", re.IGNORECASE)
_CLOCK = re.compile(
    r"(?<![\d.:])\b(?:([01]?\d|2[0-3]):([0-5]\d)(?:\s*([ap])\.?m\b)?"
    r"|(1[0-2]|0?[1-9])\s*([ap])\.?m\b)", re.IGNORECASE)


def _amount(match: re.Match) -> tuple:
    number, unit = match.group(1).lower(), match.group(2).lower()
    dimension, size = _UNIT_SIZE[unit]
    value = _WORD_NUMBERS.get(number)
    return dimension, size * (float(number) if value is None else value)


def _clock(match: re.Match) -> tuple:
    hour = int(match.group(1) or match.group(4))
    half = (match.group(3) or match.group(5) or "").lower()
    if half:
        hour = hour % 12 + (12 if half == "p" else 0)
    return "clock", hour * 60 + int(match.group(2) or 0)


def _restate(text: str, claim: str) -> str:
    for pattern, key in ((_QUANTITY, _amount), (_CLOCK, _clock)):
        said = {key(m): m.group(0) for m in pattern.finditer(claim)}
        if said:
            text = pattern.sub(
                lambda m: said.get(key(m), m.group(0)), text)
    return text


_CALENDAR = frozenset(
    "january february march april may june july august september october "
    "november december monday tuesday wednesday thursday friday saturday "
    "sunday".split())


def _names(text: str) -> set:
    """Capitalised words inside a sentence: places, products, teams."""
    found = set()
    for sentence in router.sentences(text):
        for word in re.findall(r"[^\W\d_]+", sentence)[1:]:
            low = word.lower()
            if (len(word) > 2 and word[0].isupper() and word[1:].islower()
                    and low not in _CALENDAR and low not in _FILLER):
                found.add(low)
    return found


def _other_name(claim: str, window: str) -> bool:
    """True if the claim names something the window does not mention, and
    the window names something else (Pune against Mumbai)."""
    wanted = _names(claim)
    mentioned = set(re.findall(r"[^\W\d_]+", window.lower()))
    return bool(wanted) and not wanted & mentioned and bool(_names(window))


def _reworded_dispute(claim: str, window: str, ask: Callable,
                      similarity: Callable) -> tuple:
    """For a window sharing no word with the claim: (score, both ways).
    Only sentences the embedding model finds related are weighed."""
    worst, both = 0.0, False
    for sentence in router.sentences(window):
        close = similarity(sentence, claim)
        if close is None or close < config.NLI_RELATED_SIMILARITY:
            continue
        there = ask(sentence, claim)[0]
        back = ask(claim, sentence)[0]
        worst = max(worst, there, back)
        both = both or min(there, back) >= config.NLI_CONTRA
    return worst, both


class _InvalidScores(Exception):
    """The evidence model returned something that is not probabilities."""


def _two_way(claim: str, window: str, ask: Callable, label: int) -> bool:
    """True if one sentence of the window and the claim contradict (label 0)
    or entail (label 1) EACH OTHER. A real restatement or denial holds in
    both directions; a sentence about a neighbouring matter usually does
    not. A denial must also share more than a unit of measure with the
    claim, and support must hold the claim's numbers."""
    limit = config.NLI_CONTRA if label == 0 else config.NLI_ENTAIL
    topic = set(_topic_words(claim))
    for sentence in router.sentences(window):
        if topic and not topic & set(_topic_words(sentence)):
            continue
        if label == 0 and _only_a_unit_shared(claim, sentence):
            continue
        if label == 1:
            said = numbers_in(sentence)
            if not all(any(_close(n, m) for m in said)
                       for n in numbers_in(claim)):
                continue
        if (ask(sentence, claim)[label] >= limit
                and ask(claim, sentence)[label] >= limit):
            return True
    return False


def _judge_windows(claim: str, windows: list, pairs: list, ask: Callable,
                   strict: bool = False,
                   similarity: Optional[Callable] = None) -> dict:
    """The scores of one claim, and the disagreements it cannot settle.

    Support comes only from a window sharing a content word with the claim
    and naming nothing else. A disagreement is one of three things:
    - counted: it contradicts the claim;
    - unresolved: it may, so the claim can be neither passed nor called
      contradicted. That is a one-way disagreement next to a clear
      statement of the claim (counted instead when the risk is high), one
      about a differently named thing, or a one-way one in other words;
    - nothing: the window is not about the claim."""
    if config.NLI_RELEVANCE:
        levels = [window_relevance(claim, w["text"]) for w in windows]
    else:
        levels = [("relevant", False)] * len(windows)
    related = [i for i, (level, _) in enumerate(levels) if level != "unrelated"]
    elsewhere = [i for i in related if config.NLI_RELEVANCE
                 and _other_name(claim, windows[i]["text"])]
    usable = [i for i in related if i not in elsewhere]
    against = {i: pairs[i][0] for i in usable}
    unresolved = [i for i in elsewhere if pairs[i][0] >= config.NLI_CONTRA]
    disputed = [i for i in usable if pairs[i][0] >= config.NLI_CONTRA]
    direct = False
    if config.NLI_RELEVANCE and not strict and disputed:
        supporting = [i for i in usable if pairs[i][1] >= config.NLI_ENTAIL]
        direct = (any(levels[i][1] for i in supporting)        # same words
                  or any(_two_way(claim, windows[i]["text"], ask, 1)
                         for i in supporting))                 # paraphrase
    for i in disputed:
        if (direct and levels[i][0] != "relevant"
                and not _two_way(claim, windows[i]["text"], ask, 0)):
            unresolved.append(i)
            del against[i]
    if similarity is not None:
        for i, (level, _) in enumerate(levels):
            if level != "unrelated":
                continue
            score, both = _reworded_dispute(claim, windows[i]["text"], ask,
                                            similarity)
            if score < config.NLI_CONTRA:
                continue
            if both or strict:
                against[i] = score
            else:
                unresolved.append(i)
    support = max(usable, key=lambda i: pairs[i][1], default=None)
    contra = max(against, key=against.get, default=None)
    contradiction = 0.0 if contra is None else against[contra]
    entailment = 0.0 if support is None else pairs[support][1]
    return {
        "claim": claim, "contradiction": contradiction,
        "entailment": entailment,
        # From the window that supports the claim best.
        "neutral": None if support is None else pairs[support][2],
        "label": _claim_label(contradiction, entailment),
        # One window supports it and one contradicts it. This does not say
        # which is right, so it still cannot pass.
        "conflicting_evidence": (contradiction >= config.NLI_CONTRA
                                 and entailment >= config.NLI_ENTAIL),
        "entailment_window": support, "contradiction_window": contra,
        "stated_directly": direct,
        "windows_unrelated": len(windows) - len(related),
        "unresolved": len(unresolved),
        "unresolved_windows": sorted(unresolved)}


# Shown with every pass, so it is never read as a proof.
EVIDENCE_SCREEN_PASS = ("evidence screening only: a retrieved passage "
                        "supports the statement; this does not show the "
                        "answer is correct")


def check_nli(statement: Optional[str], passages: list,
              scorer: Optional[NLIScorer], answer: Optional[str] = None,
              question: str = "",
              strict: bool = False) -> config.CheckResult:
    """Every claim must be entailed and none contradicted. A missing
    scorer, statement or passage is a FAIL, never "n/a", so an unchecked
    answer cannot be accepted. A scorer that fails or returns anything but
    probabilities makes the check "unavailable".

    With `answer` (the graph always passes it) the ANSWER must also agree
    with the statement: the model must not find it contradicted. A short
    answer's words and numbers must be in the statement; a full sentence may
    instead be entailed by it. Without `answer` only the
    statement is judged, as in the 30-pair diagnostic. The scores are model
    outputs, not the chance that the answer is correct."""
    def fail(code: str, reason: str, **detail: Any) -> config.CheckResult:
        return _result("nli", FAIL, code, reason, **detail)

    if scorer is None:
        return fail("unavailable", "no evidence model is available")
    claims = router.sentences(statement or "")
    windows = [{"passage_id": p.id, "text": w}
               for p in passages for w in _windows(p.text)]
    if not claims or not windows:
        return fail("unsupported", "no claim or no passage to compare")
    if len(claims) > config.MAX_CLAIMS:
        return fail("unsupported", "more claims than can be checked")
    scored = []
    seen: dict = {}

    def ask(premise: str, claim: str) -> tuple:
        if (premise, claim) not in seen:
            found = _probabilities(scorer(premise, claim))
            if found is None:
                raise _InvalidScores
            seen[(premise, claim)] = found
        return seen[(premise, claim)]

    try:
        similarity = getattr(scorer, "similarity", None)
        for claim in claims:
            said = [{**w, "text": _restate(w["text"], claim)} for w in windows]
            pairs = [ask(w["text"], claim) for w in said]
            scored.append(_judge_windows(claim, said, pairs, ask, strict,
                                         similarity))
    except _InvalidScores:
        return fail("unavailable", "the evidence model returned invalid "
                    "output", error="invalid_output")
    except NLIUnavailable as exc:
        return fail("unavailable", f"evidence model unavailable: {exc}",
                    error="NLIUnavailable")
    except Exception as exc:  # noqa: BLE001 - type name only, fail closed
        return fail("unavailable", "the evidence model failed",
                    error=type(exc).__name__)
    detail = {"claims": scored, "windows": windows}
    against = [s for s in scored if s["contradiction"] >= config.NLI_CONTRA]
    if against:
        # The code stays "contradiction" (spec 6.2); only the wording and
        # the flag tell a conflict apart from an unopposed contradiction.
        conflict = all(s["conflicting_evidence"] for s in against)
        return fail("contradiction",
                    "the evidence conflicts: a claim is both supported and "
                    "contradicted" if conflict else "a claim is contradicted",
                    conflicting_evidence=conflict, **detail)
    if any(not s["entailment"] >= config.NLI_ENTAIL for s in scored):
        return fail("unsupported", "a claim is not entailed", **detail)

    def passed() -> config.CheckResult:
        # Supported, and nothing counts against it. A disagreement that
        # could not be settled still stops the pass.
        open_ones = sum(s["unresolved"] for s in scored)
        if open_ones:
            return fail("uncertain", "supported, but passages that may "
                        f"disagree could not be resolved: {open_ones}",
                        **detail)
        return _result("nli", PASS, reason=EVIDENCE_SCREEN_PASS, **detail)

    if answer is None:
        return passed()

    # The statement is supported. Now the answer. The composed sentence holds
    # the question, so it is used for scoring only and never stored.
    answer = spoken_answer(answer, question)
    value = answer.strip().rstrip(".")
    sentence = len(value.split()) >= 4        # a claim in its own right
    if value and sentence:
        try:
            direct = _probabilities(scorer(statement, f"{value}."))
        except Exception as exc:  # noqa: BLE001 - type name only
            return fail("unavailable", "the evidence model failed",
                        error=type(exc).__name__)
        if direct is None:
            return fail("unavailable", "the evidence model returned "
                        "invalid output", error="invalid_output")
        detail["answer_entailment"] = direct[1]
        detail["answer_contradiction"] = direct[0]
        if direct[0] >= config.NLI_CONTRA:
            return fail("contradiction",
                        "the answer contradicts its own statement",
                        conflicting_evidence=False, **detail)
        said = numbers_in(statement or "")
        if direct[1] >= config.NLI_ENTAIL and all(
                any(_close(n, m) for m in said) for n in numbers_in(value)):
            return passed()
        # otherwise only the stricter wording rule can still confirm it
    if answer.strip() and not sentence:
        try:
            composed = _probabilities(scorer(
                statement, f'The answer to the question "{question}" is '
                           f'{answer.strip().rstrip(".")}.'))
        except Exception as exc:  # noqa: BLE001 - type name only, fail closed
            return fail("unavailable", "the evidence model failed",
                        error=type(exc).__name__)
        if composed is None:
            return fail("unavailable", "the evidence model returned "
                        "invalid output", error="invalid_output")
        detail["answer_contradiction"] = composed[0]
        if composed[0] >= config.NLI_CONTRA:
            return fail("contradiction",
                        "the answer contradicts its own statement",
                        conflicting_evidence=False, **detail)
    problem = answer_matches_statement(answer, statement or "")
    if problem:
        return fail(problem[0], problem[1], **detail)
    return passed()


# ===================================================================
# 8. One attempt at a graph, with budgets
# ===================================================================
class BudgetExceeded(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason          # budget_calls, budget_time, ...


class ComponentError(Exception):
    """A needed component is missing or failed."""


class ToolFailed(Exception):
    """The calculator tool node could not produce a result."""


def _format_number(value: Number) -> str:
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".12g")


@dataclass
class State:
    """What the next attempt will use."""
    use_retrieval: bool
    model: str                 # "small" or "large"
    use_verifier: bool
    top_k: int
    high_risk: bool
    search_text: str
    use_tool: bool = False     # the calculator tool node answers

    @classmethod
    def from_graph(cls, graph: config.Graph, text: str) -> "State":
        # The composed nodes are the authority; steps is the same list.
        kinds = [n.kind for n in graph.nodes] or list(graph.steps)
        return cls(
            use_retrieval="retrieve" in kinds,
            model="large" if "llm_large" in kinds else "small",
            use_verifier="verify" in kinds, top_k=graph.top_k,
            high_risk=graph.name == "safe", search_text=text,
            use_tool="calc_tool" in kinds)

    @property
    def graph_name(self) -> str:
        """The reliability group of the path actually being run: the
        retrieval and model used for the final answer. High risk is
        always "safe". A verifier added to a low-risk answer does not
        change the group: "safe" was measured on high-risk questions."""
        if self.high_risk:
            return "safe"
        if self.use_tool:
            return config.TOOL_GRAPH_NAME
        if self.use_retrieval:
            return "grounded_reason" if self.model == "large" else "grounded"
        return "reason" if self.model == "large" else "fast"


def state_steps(state: State) -> list[str]:
    """The node kinds a state actually runs, for the node records."""
    steps = ["retrieve"] if state.use_retrieval else []
    steps.append("calc_tool" if state.use_tool else
                 "llm_large" if state.model == "large" else "llm_small")
    steps.append("format_check")
    if state.use_retrieval:
        steps.append("nli_check")
    if not state.use_tool:
        steps.append("calc_check")
    if state.use_verifier:
        steps.append("verify")
    return config.canonical_steps(steps)


def _error_code(exc: BaseException) -> str:
    """A short code for a node record. Never the message: a message
    can quote what a model wrote."""
    if isinstance(exc, BudgetExceeded):
        return exc.reason
    if isinstance(exc, (ComponentError, ToolFailed)):
        return str(exc)
    if isinstance(exc, llm_client.LLMBlockedError):
        return f"llm_blocked:{exc.reason}"
    return type(exc).__name__


def _failure_kind(exc: BaseException) -> str:
    """Which of config.FAILURE_KINDS an interruption was. An exception is
    never "check_failed": no check gave a verdict."""
    if isinstance(exc, BudgetExceeded):
        return config.KIND_LIMIT
    if isinstance(exc, llm_client.LLMBlockedError):
        return config.KIND_BLOCKED
    return config.KIND_ERROR


# The node kinds whose "failed" can be a verdict on the answer.
_CHECK_NODES = ("format_check", "calc_check", "nli_check", "verify")


def _node_failure_kind(kind: str, status: str, output: dict) -> Optional[str]:
    """For a node that finished without an exception. A check that could
    not run its model ("unavailable") is an error, not a verdict."""
    if status != config.NODE_FAILED:
        return None
    if kind in _CHECK_NODES and output.get("code") != "unavailable":
        return config.KIND_CHECK_FAILED
    return config.KIND_ERROR


def _fill(template: str, **values: str) -> str:
    """Replace {name} placeholders in ONE pass, so braces inside a
    question or passage are never expanded."""
    return re.sub(r"\{(instruction|passages|question|answer)\}",
                  lambda m: values.get(m.group(1), m.group(0)), template)


def _template(name: str) -> tuple[str, str]:
    path = config.PROMPTS_DIR / f"{name}.txt"
    return (path.read_text(encoding="utf-8"),
            llm_client.prompt_file_hash(path))


def _shape(state: State) -> tuple:
    """What decides which nodes a state runs."""
    return (state.use_retrieval, state.model, state.use_verifier,
            state.use_tool)


@dataclass
class NodeResult:
    """What a node handler hands back to the graph walker. The walker
    writes the node record from it; a handler never records itself."""
    status: str = config.NODE_OK
    output: dict = field(default_factory=dict)
    reason: Optional[str] = None
    error: Optional[str] = None
    # Raised by the walker AFTER the failed node has been recorded.
    abort: Optional[BaseException] = None
    # True = this attempt ends here (an identical call was already made).
    stop: bool = False


# ===================================================================
# Execution observer (R4 phase 2)
# ===================================================================
# A passive, optional report of what the executor actually did. It reads;
# it never decides. Events carry codes, ids, statuses and counts only:
# every field is on an allow-list per event type, values are plain data
# (bool, number, short redacted string, or small lists and dicts of
# those), and nothing from the question, answer, passages or node inputs
# and outputs is ever passed in.
EVENT_FIELDS: dict = {
    "graph_composed": ("graph", "mode", "nodes", "order", "node_count"),
    "node_started": ("node", "kind", "attempt"),
    "node_completed": ("node", "kind", "attempt", "status", "duration_ms",
                       "source"),
    "node_failed": ("node", "kind", "attempt", "status", "duration_ms",
                    "source", "error", "failure_kind"),
    "node_skipped": ("node", "kind", "attempt", "status", "duration_ms",
                     "source", "reason"),
    "escalation_requested": ("n", "reason", "action", "checks_before"),
    "graph_recomposed": ("n", "trigger", "decision", "action", "from_graph",
                         "to_graph", "nodes", "stop_reason",
                         "model_calls_needed"),
    "execution_terminated": ("status", "reason", "final_graph",
                             "model_calls", "api_calls", "escalations",
                             "wall_ms", "events_emitted", "events_dropped",
                             "stop_kind"),
}
_STOP = object()
_TEXT_LIMIT, _ITEM_LIMIT = 80, 50


def _plain(value: Any, depth: int = 0) -> Any:
    """A fresh, bounded, redacted copy of plain data. Anything that is
    not plain data becomes None, so no object can leak through."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact(value)[:_TEXT_LIMIT]
    if depth >= 3:
        return None
    if isinstance(value, (list, tuple)):
        return [_plain(v, depth + 1) for v in list(value)[:_ITEM_LIMIT]]
    if isinstance(value, dict):
        return {str(redact(str(k)))[:_TEXT_LIMIT]: _plain(v, depth + 1)
                for k, v in list(value.items())[:_ITEM_LIMIT]}
    return None


class EventSink:
    """Records events and delivers them to an observer without letting it
    touch the run.

    Events get a sequence number and t_ms (milliseconds on ONE monotonic
    clock started when the request began) on the executor's thread. With
    a log list, a private copy is appended there at once, so the record
    is complete whatever the observer does. For an observer they then go
    through a bounded FIFO queue to a daemon thread that calls it. So:
    order is the order of emission; a slow observer cannot block the
    executor (a full queue drops the newest event and counts it); an
    observer that raises is ignored. Nothing is accepted after
    execution_terminated. With no observer and no log every method does
    nothing; with no observer no thread is started."""

    def __init__(self, observer: Optional[Callable] = None,
                 clock: Callable[[], float] = time.perf_counter,
                 log: Optional[list] = None):
        self.enabled = observer is not None
        self._log = log
        self._observer, self._clock = observer, clock
        self._t0 = clock()
        self._seq = 0
        self.dropped = 0
        self._ended = False
        self._abandon = False
        self._held: Optional[list] = None      # see held()
        self._queue: Optional[queue.Queue] = None
        self._thread: Optional[threading.Thread] = None

    def _start(self) -> None:
        self._queue = queue.Queue(maxsize=config.OBSERVER_QUEUE_MAX)
        self._thread = threading.Thread(target=self._deliver, daemon=True)
        self._thread.start()

    def _deliver(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP or self._abandon:
                return
            try:
                self._observer(item)
            except Exception:  # noqa: BLE001 - an observer never matters
                pass

    @contextlib.contextmanager
    def held(self):
        """Events emitted inside are numbered and logged at once, but
        delivered to the observer only on the way out."""
        self._held = []
        try:
            yield
        finally:
            waiting, self._held = self._held, None
            for event in waiting:
                self._send(event)

    def emit(self, event_type: str, /, **fields: Any) -> None:
        """Number the event, log it, and deliver it to the observer."""
        if self._ended or not (self.enabled or self._log is not None):
            return
        try:
            allowed = EVENT_FIELDS[event_type]
            final = event_type == "execution_terminated"
            self._seq += 1
            data = {k: _plain(v) for k, v in fields.items() if k in allowed}
            if final:
                self._ended = True
                data["events_emitted"] = self._seq
                data["events_dropped"] = self.dropped
            event = {"type": event_type, "seq": self._seq,
                     "t_ms": round((self._clock() - self._t0) * 1000.0, 3),
                     **data}
            if self._log is not None:
                self._log.append(copy.deepcopy(event))
        except Exception:  # noqa: BLE001 - reporting never breaks a run
            return
        if self._held is not None:
            self._held.append(event)
        else:
            self._send(event)

    def _send(self, event: dict) -> None:
        if not self.enabled:
            return
        try:
            if self._queue is None:
                self._start()
            if event["type"] == "execution_terminated":
                self._queue.put(event, timeout=config.OBSERVER_FLUSH_SECONDS)
            else:
                self._queue.put_nowait(event)
        except queue.Full:
            self.dropped += 1
        except Exception:  # noqa: BLE001 - reporting never breaks a run
            pass

    def close(self) -> None:
        """Wait (bounded) for queued events to be delivered, then stop."""
        self._ended = True
        thread = self._thread
        if thread is None:
            return
        try:
            self._queue.put(_STOP, timeout=config.OBSERVER_FLUSH_SECONDS)
        except queue.Full:
            self._abandon = True
        thread.join(timeout=config.OBSERVER_FLUSH_SECONDS)
        if thread.is_alive():
            self._abandon = True        # a stuck observer gets nothing more


_NO_EVENTS = EventSink(None)


@dataclass
class Walk:
    """The state of one pass over a node list."""
    state: State
    instruction: str
    nodes: list
    kinds: frozenset
    answer: Optional[str] = None
    checks: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)    # node id -> status
    blocked: set = field(default_factory=set)     # failed or skipped ids
    published: bool = False


class Execution:
    """The steps, counters and limits of ONE request. attempt() walks a
    node list: the composed graph's own nodes for the path the router
    chose, or a list rebuilt by router.build_nodes after an escalation
    changed the state. Each node runs through NODE_HANDLERS."""

    def __init__(self, components: Components, graph: config.Graph,
                 query: config.Query, trace: config.Trace,
                 expect: AnswerExpectation,
                 events: Optional[EventSink] = None):
        self.events = events or _NO_EVENTS
        self.c, self.graph, self.query = components, graph, query
        self.trace, self.expect = trace, expect
        self.started = components.clock()
        self.calls = 0
        self.verifier_calls = 0
        self.answer_model: Optional[str] = None   # None: a tool answered
        self.unreadable = 0          # unreadable replies in this verify node
        self.last_nodes: list = []   # the node list walked most recently
        self.passages: list = []
        self.sent: set = set()      # prompts already sent
        self._t0 = time.perf_counter()
        self.attempt_no = 0
        self._needs: dict = {}
        self.initial_state = State.from_graph(graph, query.text)
        self.plan(self.initial_state)
        # Set only by run_calibration (leave-one-out and recording).
        self.lookup: Optional[Callable] = None
        self.observe: Optional[Callable] = None

    # ---------------------------------------------------- the node list
    def nodes_for(self, state: State) -> list:
        """The nodes this state runs. While the state still matches the
        composed graph, those are the graph's own nodes (unknown kinds
        included, so they are refused rather than ignored). After an
        escalation changed the state, router.build_nodes composes the
        list for the new path."""
        if self.graph.nodes and _shape(state) == _shape(self.initial_state):
            return list(self.graph.nodes)
        return router.build_nodes(state_steps(state))

    def plan(self, state: State) -> None:
        """Remember which node needs which for the state about to run."""
        try:
            nodes = self.nodes_for(state)
        except router.GraphError:
            nodes = []
        self._needs = {n.id: list(n.needs) for n in nodes}

    def _ordered(self, nodes: list) -> list:
        """Dependency order, or a refusal before any node runs: a
        missing dependency, a cycle, no single answer node, or a kind
        with no handler. Nothing is run and nothing is made up."""
        try:
            order = router.execution_order(nodes)
        except router.GraphError:
            raise ComponentError("invalid_graph") from None
        generators = [n for n in order
                      if n.kind in config.NODE_KINDS
                      and config.NODE_KINDS[n.kind]["role"] == "generator"]
        if len(generators) != 1:
            raise ComponentError("invalid_graph")
        for node in order:
            if node.kind not in NODE_HANDLERS:
                self._add_run(node.kind, config.NODE_FAILED, 0.0,
                              time.perf_counter(), None, None,
                              error="unknown_node_kind",
                              failure_kind=config.KIND_ERROR)
                raise ComponentError("unknown_node_kind")
        return order

    # ---------------------------------------------------- node records
    def _add_run(self, kind: str, status: str, began: float, start: float,
                 input: Optional[dict], output: Optional[dict],
                 error: Optional[str] = None,
                 reason: Optional[str] = None,
                 failure_kind: Optional[str] = None) -> None:
        self.trace.node_runs.append(config.NodeRun(
            node=kind, kind=kind, status=status, attempt=self.attempt_no,
            escalation=len(self.trace.escalations),
            started_ms=round(began, 3),
            ms=round((time.perf_counter() - start) * 1000.0, 3),
            needs=list(self._needs.get(kind, [])),
            planned=kind in self.graph.steps, input=dict(input or {}),
            output=dict(output or {}), error=error, reason=reason,
            source=self._source_of(kind), failure_kind=failure_kind))
        run = self.trace.node_runs[-1]
        name = {config.NODE_OK: "node_completed",
                config.NODE_FAILED: "node_failed",
                config.NODE_SKIPPED: "node_skipped"}.get(status)
        if name:
            self.events.emit(name, node=kind, kind=kind, attempt=run.attempt,
                             status=status, duration_ms=run.ms,
                             source=run.source, error=error, reason=reason,
                             failure_kind=failure_kind)

    def _source_of(self, kind: str) -> str:
        """What did the work for this node, for timing evidence. The
        format, calculator and calculator-tool nodes are local
        deterministic code, so their timings are real. Every other node
        takes the label of the component it used; a component that does
        not say what it is counts as "unknown", never as real."""
        if kind in ("calc_tool", "format_check", "calc_check"):
            return "real"
        if kind in ("llm_small", "llm_large", "rewrite"):
            return timing_source(self.c.llm)
        if kind == "retrieve":
            return timing_source(self.c.retriever)
        if kind == "nli_check":
            return timing_source(self.c.nli)
        if kind == "verify":
            verifier = self.c.verifier
            if verifier is None:
                return "unknown"
            if getattr(verifier, "uses_model_call", False):
                return timing_source(self.c.llm)    # the model does it
            return timing_source(verifier)
        return "unknown"

    @contextlib.contextmanager
    def _node(self, kind: str, input: Optional[dict] = None):
        """Record one node run. The body sets rec["output"], and may set
        rec["status"], rec["reason"], rec["error"] and rec["input"]. An
        exception records a failed node and is raised again."""
        rec: dict = {"status": config.NODE_OK, "output": {}, "reason": None,
                     "input": input, "error": None}
        start = time.perf_counter()
        began = (start - self._t0) * 1000.0
        self.events.emit("node_started", node=kind, kind=kind,
                         attempt=self.attempt_no)
        try:
            yield rec
        except Exception as exc:
            self._add_run(kind, config.NODE_FAILED, began, start,
                          rec["input"], rec["output"],
                          error=_error_code(exc),
                          failure_kind=_failure_kind(exc))
            raise
        self._add_run(kind, rec["status"], began, start, rec["input"],
                      rec["output"], error=rec["error"],
                      reason=rec["reason"],
                      failure_kind=_node_failure_kind(
                          kind, rec["status"], rec["output"]))

    def _skip(self, kind: str, reason: str) -> None:
        now = time.perf_counter()
        self._add_run(kind, config.NODE_SKIPPED,
                      (now - self._t0) * 1000.0, now, None, None,
                      reason=reason)

    # ---------------------------------------------------- budgets
    def _guard(self, model_call: bool = False) -> None:
        if self.c.clock() - self.started >= self.graph.max_seconds:
            raise BudgetExceeded("budget_time")
        if len(self.trace.steps) >= config.MAX_EXECUTION_STEPS:
            raise BudgetExceeded("budget_steps")
        if model_call and self.calls >= self.graph.max_calls:
            raise BudgetExceeded("budget_calls")

    def remaining(self) -> dict:
        """What the budgets still allow, for the recomposition planner."""
        return {
            "calls": self.graph.max_calls - self.calls,
            "steps": config.MAX_EXECUTION_STEPS - len(self.trace.steps),
            "seconds": self.graph.max_seconds
            - (self.c.clock() - self.started)}

    def _api_retries(self) -> int:
        log = getattr(self.c.llm, "attempt_log", None)
        if log is None:
            return 0
        return sum(a["kind"] == "retry" for a in log()
                   if a["request_id"] == self.trace.request_id)

    # ---------------------------------------------------- the operations
    def llm(self, model_key: str, prompt: str, template_hash: str,
            node: str = "llm", max_key: str = "answer",
            rec: Optional[dict] = None) -> str:
        """A model call. With rec (the walker's record of the graph node
        that is running) it fills that record; without, it records its
        own node, as the query rewrite does. The verifier records
        itself."""
        kind = {"llm": ("llm_large" if model_key == "large"
                        else "llm_small"), "rewrite": "rewrite"}.get(node)
        if kind is None:            # the verifier records itself
            return self._llm(model_key, prompt, template_hash, node,
                             max_key)
        if rec is not None:
            rec["input"] = {"prompt_chars": len(prompt)}
            text = self._llm(model_key, prompt, template_hash, node,
                             max_key)
            rec["output"] = self._llm_output(text)
            return text
        with self._node(kind, {"prompt_chars": len(prompt)}) as own:
            text = self._llm(model_key, prompt, template_hash, node,
                             max_key)
            own["output"] = self._llm_output(text)
        return text

    def _llm_output(self, text: str) -> dict:
        step = self.trace.steps[-1]
        return {"reply_chars": len(text), "model": step.model,
                "cached": step.cached, "tokens_in": step.tokens_in,
                "tokens_out": step.tokens_out}

    def _llm(self, model_key: str, prompt: str, template_hash: str,
             node: str, max_key: str) -> str:
        self._guard(model_call=True)
        self.calls += 1
        before = self._api_retries()
        left = self.graph.max_seconds - (self.c.clock() - self.started)
        try:
            text, step = self.c.llm.call(
                model_key, prompt, max_tokens=config.MAX_TOKENS[max_key],
                request_id=self.trace.request_id,
                prompt_version=template_hash,
                max_attempts=self.graph.max_calls - self.calls + 1,
                time_left_s=left if math.isfinite(left) else None)
        except llm_client.LLMBudgetError as exc:
            raise BudgetExceeded(exc.reason) from None
        finally:
            # API retries are made inside llm_client; they still use up
            # this request's call budget.
            self.calls += self._api_retries() - before
        step.node = node
        self.trace.steps.append(step)
        return text

    def retrieve(self, text: str, k: int,
                 rec: Optional[dict] = None) -> list:
        """A search. With rec (the walker's record) it fills that
        record; without, it records its own node (the escalation
        probe)."""
        if rec is not None:
            passages, rec["output"] = self._retrieve(text, k, rec)
            return passages
        with self._node("retrieve") as own:
            passages, own["output"] = self._retrieve(text, k, own)
        return passages

    def _retrieve(self, text: str, k: int, rec: dict) -> tuple:
        rec["input"] = {"top_k": k, "query_chars": len(text)}
        self._guard()
        if self.c.retriever is None:
            raise ComponentError("retriever_unavailable")
        start = time.perf_counter()
        passages = list(self.c.retriever(text, k))[:k]
        self.trace.steps.append(config.Step(
            node="retrieve", ms=(time.perf_counter() - start) * 1000.0,
            detail={"top_k": k, "ids": [p.id for p in passages],
                    "scores": [p.score for p in passages]}))
        return passages, {
            "passages": len(passages), "ids": [p.id for p in passages],
            "top_score": max((p.score for p in passages), default=None)}

    def _passage_block(self) -> str:
        if not self.passages:
            return "(none)"
        return "\n".join(f"[{p.id}] {p.text}" for p in self.passages)

    def _accept_answer(self, walk: Walk, text: str) -> None:
        """A generator node produced an answer."""
        walk.answer = text
        self.trace.checks = {}      # never keep an older answer's checks
        parsed = parse_template(text)
        self.trace.answer = parsed.answer
        self.trace.statement = parsed.statement

    def verify(self, answer: str,
               rec: Optional[dict] = None) -> config.CheckResult:
        """The verifier node. With rec it fills the walker's record;
        without, it records its own node."""
        if rec is None:
            with self._node("verify") as own:
                return self._verify_node(answer, own)
        return self._verify_node(answer, rec)

    def _verify_node(self, answer: str, rec: dict) -> config.CheckResult:
        rec["input"] = {"answer_chars": len(answer)}
        self.unreadable = 0
        try:
            result = self._verify(answer)
        except Exception as exc:
            if self.unreadable:
                self._mark_incomplete(exc)
            raise
        rec["status"] = (config.NODE_OK if result.status == PASS
                         else config.NODE_FAILED)
        rec["output"] = {"kind": result.detail.get("kind"),
                         "code": result.detail.get("code"),
                         "needs_owner": result.detail.get("needs_owner"),
                         "reviews": self.verifier_calls}
        return result

    def _mark_incomplete(self, exc: BaseException) -> None:
        """A review ran, its reply was unreadable and the re-ask never
        finished. There is no verdict, so the status stays n/a, but it
        must not read as "not run"."""
        self.trace.checks["verifier"] = _result(
            "verifier", NA,
            reason="attempted, not completed: the reply was unreadable and "
                   f"the re-ask was stopped ({_error_code(exc)})",
            incomplete=True, reviews=self.unreadable,
            stopped_by=_failure_kind(exc), kind=self.c.verifier.kind)

    def _verify(self, answer: str) -> config.CheckResult:
        """One review, plus one re-ask if the JSON is unreadable."""
        if self.c.verifier is None:
            return _result("verifier", FAIL, "unavailable",
                           "no verifier is available")
        refused = None
        if reviews_itself(self.c.verifier, self.answer_model):
            refused = ("self_review", "the verifier model wrote this answer, "
                       "so it may not review it")
        elif not self.passages:
            refused = ("no_evidence", "there are no passages to review against")
        if refused:         # no call is made and nothing is spent
            result = _result("verifier", FAIL, *refused,
                             kind=self.c.verifier.kind)
            self.trace.steps.append(config.Step(node="verify", detail={
                "kind": self.c.verifier.kind, "status": result.status,
                "code": refused[0], "needs_owner": None}))
            return result
        template, digest = _template("verifier")
        ids = {p.id for p in self.passages}
        result = _result("verifier", FAIL, "unreadable", "not run")
        for instruction in ("", "Your last reply was not valid. Return "
                                "only the JSON object."):
            if self.verifier_calls >= config.MAX_VERIFIER_CALLS:
                raise BudgetExceeded("budget_verifier")
            prompt = _fill(template, instruction=instruction,
                           passages=self._passage_block(),
                           question=self.query.text, answer=answer)
            uses_model = self.c.verifier.uses_model_call
            self._guard(model_call=uses_model)
            self.verifier_calls += 1
            raw = self.c.verifier.review(
                prompt, lambda key, text, max_key: self.llm(
                    key, text, digest, node="verify", max_key=max_key))
            result = check_verifier(raw, ids)
            record = {"kind": self.c.verifier.kind,
                      "status": result.status,
                      "code": result.detail.get("code"),
                      "needs_owner": result.detail.get("needs_owner")}
            if uses_model:
                self.trace.steps[-1].detail.update(record)
            else:
                self.trace.steps.append(
                    config.Step(node="verify", detail=record))
            if result.detail.get("code") != "unreadable":
                break
            self.unreadable += 1
        result.detail["kind"] = self.c.verifier.kind
        return result

    # ---------------------------------------------------- the walker
    def _publish(self, walk: Walk) -> None:
        """Fill in the checks no node produced and hand the dict to the
        trace. The same dict object is kept, so a later verifier result
        appears in the trace as before."""
        absent = "not in this graph"
        defaults = {
            "format": _result("format", NA, reason=absent),
            "calculator": _result("calculator", NA, reason=absent),
            "nli": _result("nli", NA, reason=(
                absent if "retrieve" in walk.kinds else "no retrieval")),
            "verifier": _result("verifier", NA, reason="not run")}
        merged = {name: walk.checks.get(name, default)
                  for name, default in defaults.items()}
        walk.checks.clear()
        walk.checks.update(merged)
        self.trace.checks = walk.checks
        walk.published = True

    def _run_nodes(self, walk: Walk, order: list) -> bool:
        """Run the nodes in order. A node whose prerequisite failed (or
        was skipped for that reason) is skipped, never run. Returns False
        when the attempt ended early because the call was a repeat."""
        for node in order:
            if node.kind == "verify" and not walk.published:
                self._publish(walk)
            if node.id in walk.status:           # never run a node twice
                continue
            failed = [n for n in node.needs if n in walk.blocked]
            if failed:
                check = config.NODE_KINDS.get(failed[0], {}).get(
                    "role") == "check"
                self._skip(node.kind, "an earlier check failed" if check
                           else f"dependency failed: {failed[0]}")
                walk.status[node.id] = config.NODE_SKIPPED
                walk.blocked.add(node.id)
                continue
            handler = NODE_HANDLERS[node.kind]
            with self._node(node.kind) as rec:
                result = handler(self, walk, node, rec)
                rec["status"] = result.status
                if result.output:
                    rec["output"] = result.output
                rec["reason"], rec["error"] = result.reason, result.error
            walk.status[node.id] = result.status
            if result.status == config.NODE_FAILED:
                walk.blocked.add(node.id)
            if result.abort is not None:
                raise result.abort
            if result.stop:
                return False
        return True

    def attempt(self, state: State, instruction: str = ""
                ) -> Optional[tuple[str, dict]]:
        """Walk the graph once: answer, run the checks that apply, and
        the verifier only if every check it depends on passed. None
        means this exact call was already made."""
        self.attempt_no += 1
        nodes = self.nodes_for(state)
        self.last_nodes = nodes
        self._needs = {n.id: list(n.needs) for n in nodes}
        order = self._ordered(nodes)
        walk = Walk(state, instruction, nodes,
                    frozenset(n.kind for n in nodes))
        self.passages = []
        try:
            completed = self._run_nodes(walk, order)
        except Exception:
            self._keep_checks(walk)
            raise
        if not completed:
            return None
        if not walk.published:
            self._publish(walk)
        return walk.answer, walk.checks

    def _keep_checks(self, walk: Walk) -> None:
        """The attempt is stopping part-way. Keep the checks that did run
        and record their failures. A check that was never reached gets no
        entry at all, so it cannot look passed or failed."""
        if walk.checks and not walk.published:
            self.trace.checks = walk.checks
        _record_failures(self.trace, walk.checks, walk.state.graph_name,
                         self.attempt_no)

    def add_verifier(self, state: State, checks: Mapping,
                     answer: str) -> dict:
        """Escalation: the same answer, one more node. Only the verify
        node runs; the nodes that already ran count as done."""
        self.plan(state)
        nodes = self.nodes_for(state)
        self.last_nodes = nodes
        order = self._ordered(nodes)
        walk = Walk(state, "", nodes, frozenset(n.kind for n in nodes),
                    answer=answer, checks=dict(checks), published=True)
        for node in order:
            if node.kind != "verify":
                walk.status[node.id] = config.NODE_OK
        self._run_nodes(walk, [n for n in order if n.kind == "verify"])
        self.trace.checks = walk.checks
        return walk.checks


# ===================================================================
# 8b. Node handlers: ONE per node kind. A handler does the node's real
#     work and returns a NodeResult; the walker records it. No handler
#     exists for a kind that is not built, and the walker refuses such
#     a graph instead of pretending.
# ===================================================================
def _check_result(result: config.CheckResult) -> NodeResult:
    status = {PASS: config.NODE_OK, FAIL: config.NODE_FAILED,
              NA: config.NODE_SKIPPED}[result.status]
    return NodeResult(
        status, {"result": result.status,
                 "code": result.detail.get("code")},
        reason=result.reason if result.status == NA else None)


def _node_retrieve(run: Execution, walk: Walk, node: config.GraphNode,
                   rec: dict) -> NodeResult:
    run.passages = run.retrieve(
        walk.state.search_text, walk.state.top_k, rec=rec)
    return NodeResult(output=rec["output"])


def _node_calc_tool(run: Execution, walk: Walk, node: config.GraphNode,
                    rec: dict) -> NodeResult:
    """The calculator as a node: it takes the arithmetic expression found
    in the request, evaluates it with safe_eval (restricted AST, no
    other code runs) and returns a normal ANSWER: line. No model runs."""
    rec["input"] = {"request_chars": len(run.query.text)}
    key = ("tool", run.query.text)
    if key in run.sent:
        return NodeResult(config.NODE_SKIPPED,
                          reason="identical call already made", stop=True)
    run.sent.add(key)
    run._guard()
    start = time.perf_counter()
    expression = router.extract_arithmetic(run.query.text)
    detail: dict = {"expression": expression, "ok": False,
                    "value": None, "error": None}
    try:
        if expression is None:
            raise CalcError("no arithmetic expression found")
        detail["value"] = safe_eval(expression)
        detail["ok"] = True
    except CalcError as exc:
        detail["error"] = str(exc)
    run.trace.steps.append(config.Step(
        node="calc_tool", ms=(time.perf_counter() - start) * 1000.0,
        detail=detail))
    output = {"expression": expression, "value": detail["value"],
              "ok": detail["ok"]}
    if not detail["ok"]:
        output["error"] = detail["error"]
        return NodeResult(config.NODE_FAILED, output, error=detail["error"],
                          abort=ToolFailed(detail["error"]))
    run.answer_model = None
    run._accept_answer(walk, f"ANSWER: {_format_number(detail['value'])}")
    return NodeResult(output=output)


def _node_llm(run: Execution, walk: Walk, node: config.GraphNode,
              rec: dict) -> NodeResult:
    key = "large" if node.kind == "llm_large" else "small"
    template, digest = _template("answer")
    prompt = _fill(template, instruction=walk.instruction,
                   passages=run._passage_block(),
                   question=run.query.text)
    if (key, prompt) in run.sent:
        return NodeResult(config.NODE_SKIPPED,
                          reason="identical call already made", stop=True)
    run.sent.add((key, prompt))
    text = run.llm(key, prompt, digest, rec=rec)
    run.answer_model = config.MODELS.get(key)     # who wrote this answer
    run._accept_answer(walk, text)
    return NodeResult(output=rec["output"])


def _node_format_check(run: Execution, walk: Walk, node: config.GraphNode,
                       rec: dict) -> NodeResult:
    # statement= is needed whenever passages were retrieved.
    expect = dataclasses.replace(
        run.expect,
        statement=run.expect.statement or "retrieve" in walk.kinds)
    result = check_format(walk.answer, expect)
    walk.checks["format"] = result
    return _check_result(result)


def _node_calc_check(run: Execution, walk: Walk, node: config.GraphNode,
                     rec: dict) -> NodeResult:
    result = check_calc(walk.answer, run.query.text)
    walk.checks["calculator"] = result
    return _check_result(result)


def _node_nli_check(run: Execution, walk: Walk, node: config.GraphNode,
                    rec: dict) -> NodeResult:
    rec["input"] = {"passages": len(run.passages)}
    run._guard()
    start = time.perf_counter()
    parsed = parse_template(walk.answer)
    # Two ANSWER: lines are no single answer: none of them can be confirmed.
    answer = parsed.answer if len(parsed.answers) == 1 else ""
    result = check_nli(parsed.statement, run.passages, run.c.nli,
                       answer or "", run.query.text,
                       run.initial_state.high_risk)
    record = {"result": result.status, "code": result.detail.get("code")}
    # Kept on the step too, so an earlier attempt is not lost when its
    # check result is replaced.
    if result.reason:
        record["reason"] = result.reason
    record.update({k: result.detail[k] for k in ("claims", "windows")
                   if k in result.detail})
    run.trace.steps.append(config.Step(
        node="nli", ms=(time.perf_counter() - start) * 1000.0,
        detail=record))
    walk.checks["nli"] = result
    return NodeResult(
        config.NODE_OK if result.status == PASS else config.NODE_FAILED,
        {"result": result.status, "code": result.detail.get("code"),
         "claims": len(result.detail.get("claims", []))})


def _node_verify(run: Execution, walk: Walk, node: config.GraphNode,
                 rec: dict) -> NodeResult:
    result = run.verify(walk.answer, rec=rec)
    walk.checks["verifier"] = result
    return NodeResult(rec["status"], rec["output"])


# Every node kind that can run, and the one function that runs it.
NODE_HANDLERS: dict[str, Callable] = {
    "retrieve": _node_retrieve,
    "calc_tool": _node_calc_tool,
    "llm_small": _node_llm,
    "llm_large": _node_llm,
    "format_check": _node_format_check,
    "calc_check": _node_calc_check,
    "nli_check": _node_nli_check,
    "verify": _node_verify,
}


# ===================================================================
# 8c. Resource evidence and estimates. An ESTIMATE is never a
#     measurement and never changes a routing decision: it is only
#     stored next to the trace and shown. Latency estimates use REAL
#     timings only; scripted, fake and unlabelled ones are counted but
#     never used, and a node kind without enough real timings is
#     reported as not measured (None), never as zero.
# ===================================================================
def timing_source(component: Any) -> str:
    """"real", "scripted", "fake" or "unknown" for a component. A
    component says so with a timing_source attribute; a wrapper is
    judged by what it wraps; otherwise the provenance name is read. A
    component that does not say counts as "unknown" and is never used as
    real evidence."""
    if component is None:
        return "unknown"
    declared = getattr(component, "timing_source", None)
    if declared in config.TIMING_SOURCES:
        return declared
    inner = getattr(component, "inner", None)
    if inner is not None and inner is not component:
        return timing_source(inner)
    provenance = getattr(component, "provenance", None)
    name = str(provenance.get("name", "") if isinstance(provenance, dict)
               else "").lower()
    if "scripted" in name or "simulated" in name:
        return "scripted"
    if "fake" in name or "mock" in name:
        return "fake"
    return "unknown"


def plan_counts(graph: config.Graph) -> dict:
    """What the composed graph PLANS to use. Counts from the node list
    alone; the actual counts are in the trace's other totals."""
    try:
        nodes = list(graph.nodes) or router.build_nodes(graph.steps)
    except router.GraphError:
        nodes = []
    kinds = [n.kind for n in nodes]
    model = [k for k in kinds
             if config.NODE_KINDS.get(k, {}).get("model_call")
             and k != "verify"]
    return {
        "basis": "composed graph: an estimate, not a measurement",
        "nodes_planned": len(kinds),
        "model_calls_planned": len(model),
        "retrievals_planned": kinds.count("retrieve"),
        "tool_calls_planned": kinds.count("calc_tool"),
        "verifier_planned": "verify" in kinds,
        "verifier_reviews_at_most": (config.MAX_VERIFIER_CALLS
                                     if "verify" in kinds else 0),
        "call_limit": graph.max_calls,
        "step_limit": config.MAX_EXECUTION_STEPS,
        "escalations_allowed": graph.max_escalations}


def timing_table(runs: Any) -> dict:
    """{kind: {source: {n, median_ms, min_ms, max_ms}}} from node records.
    Only a node that ran and succeeded counts. A replayed (cached) model
    reply is left out: it measures a local lookup, not the model."""
    samples: dict = {}
    for run in runs:
        if run.status != config.NODE_OK or run.attempt <= 0:
            continue
        if isinstance(run.output, dict) and run.output.get("cached"):
            continue
        source = (run.source if run.source in config.TIMING_SOURCES
                  else "unknown")
        samples.setdefault(run.kind, {}).setdefault(source, []).append(
            float(run.ms))
    return {kind: {source: {"n": len(values),
                            "median_ms": statistics.median(values),
                            "min_ms": min(values), "max_ms": max(values)}
                   for source, values in by_source.items()}
            for kind, by_source in samples.items()}


def estimate_latency(kinds: Any, table: Mapping,
                     min_samples: Optional[int] = None) -> dict:
    """The first attempt's latency from REAL timings only: the median of
    each node kind, summed. The total exists only when every node has
    enough real samples; otherwise total_ms is None and "missing" says
    which kinds. Escalation, retries and queueing are not included."""
    needed = config.MIN_REAL_TIMINGS if min_samples is None else min_samples
    per_node, missing = [], []
    for kind in kinds:
        by_source = table.get(kind, {})
        real = by_source.get("real")
        ignored = sum(v["n"] for s, v in by_source.items() if s != "real")
        if real is not None and real["n"] >= needed:
            per_node.append({"kind": kind, "ms": real["median_ms"],
                             "real_samples": real["n"],
                             "ignored_not_real": ignored})
        else:
            per_node.append({"kind": kind, "ms": None,
                             "real_samples": real["n"] if real else 0,
                             "ignored_not_real": ignored})
            missing.append(kind)
    total = None if missing or not per_node else sum(
        n["ms"] for n in per_node)
    return {"per_node": per_node, "total_ms": total, "missing": missing,
            "complete": total is not None, "min_samples": needed,
            "basis": "median of real timings, first attempt, sequential"}


def _ram_mb() -> tuple:
    """(total, available) in MB, or (None, None). Standard library only."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong),
                            ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong),
                            ("page_avail", ctypes.c_ulonglong),
                            ("virt_total", ctypes.c_ulonglong),
                            ("virt_avail", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]

            status = MemoryStatus()
            status.length = ctypes.sizeof(MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(
                    ctypes.byref(status)):
                return None, None
            return status.total // 2**20, status.avail // 2**20
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        free = os.sysconf("SC_AVPHYS_PAGES")
        return pages * size // 2**20, free * size // 2**20
    except Exception:  # noqa: BLE001 - unknown is reported as unknown
        return None, None


def machine_resources(runner: Callable = subprocess.run) -> dict:
    """What this computer has right now, MEASURED when called. No
    package is imported or installed. The GPU is read from nvidia-smi
    when it exists; whether the installed torch can use it is reported
    only if torch is already loaded in this process, never by importing
    it."""
    total, free = _ram_mb()
    gpus, gpu_note = None, "nvidia-smi not found"
    try:
        done = runner(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False)
        if done.returncode == 0:
            found = []
            for line in done.stdout.strip().splitlines():
                name, _, memory = line.rpartition(",")
                found.append({"name": name.strip(),
                              "memory_mb": int(float(memory.strip()))})
            gpus = found
            gpu_note = None if gpus else "nvidia-smi listed no GPU"
        else:
            gpu_note = "nvidia-smi failed"
    except FileNotFoundError:
        pass
    except Exception as exc:  # noqa: BLE001 - say what, not the message
        gpu_note = f"nvidia-smi could not be read ({type(exc).__name__})"
    torch = sys.modules.get("torch")
    cuda = None
    if torch is not None:
        try:
            cuda = bool(torch.cuda.is_available())
        except Exception:  # noqa: BLE001
            cuda = None
    return {"cpu_threads": os.cpu_count(), "ram_total_mb": total,
            "ram_available_mb": free, "gpus": gpus, "gpu_note": gpu_note,
            "torch_cuda_usable": cuda,
            "torch_cuda_note": (None if cuda is not None else
                                "torch is not loaded in this process, so "
                                "this was not checked")}



# ===================================================================
# 9. Reliability (spec 6.3): how often a PATH was right on the
#    calibration split. It is NOT the probability that this particular
#    answer is correct.
# ===================================================================
def wilson(k: int, n: int,
           z: float = config.WILSON_Z) -> tuple[float, float]:
    """95% Wilson score interval for k correct out of n."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n and n > 0")
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = (z / denominator) * math.sqrt(
        p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def reliability_group(graph: str, actions: tuple = ()) -> str:
    """The calibration group of one exact execution path. An escalated
    answer never shares a group with first-attempt answers."""
    if actions:
        return f"{graph}|after:{'+'.join(actions)}|all_pass"
    return f"{graph}|all_pass"


def _file_hash(path: Any) -> Optional[str]:
    path = Path(path)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _value_hash(*names: str) -> str:
    def plain(value: Any) -> Any:
        if isinstance(value, dict):
            return sorted((str(k), plain(v)) for k, v in value.items())
        if isinstance(value, (set, frozenset)):
            return sorted(str(v) for v in value)
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value

    body = json.dumps([[n, plain(getattr(config, n))] for n in names])
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


_COMPONENTS = ("llm", "retriever", "nli", "verifier", "reasoning_estimator",
               "retrieval_estimator", "similarity")
_CODE_FILES = ("llm_client.py", "data_prep.py", "evaluate.py", "router.py",
               "executor.py")
UNDECLARED = "undeclared"


def _identity(part: Any) -> Any:
    """What a component says it is, plus a hash of the file that
    implements it. The declaration is SELF-REPORTED: matching it does not
    show the component was tested or is the model it names."""
    if part is None:
        return "absent"
    declared = getattr(part, "provenance", None)
    if not isinstance(declared, dict) or not declared:
        return UNDECLARED
    try:
        source = inspect.getsourcefile(
            part if inspect.isroutine(part) else type(part))
        body = json.loads(json.dumps(declared, sort_keys=True))
    except (TypeError, ValueError, OSError):
        return UNDECLARED
    identity = {"declared": body, "implementation": _file_hash(source or "")}
    if hasattr(part, "kind"):
        identity["kind"] = part.kind
    return identity


def component_identities(components: Any) -> dict:
    return {name: _identity(getattr(components, name, None))
            for name in _COMPONENTS}


def current_provenance(components: Any = None) -> dict:
    """Everything that, if changed, makes old calibration records stale."""
    artifacts = Path(config.ARTIFACTS_DIR)
    classifiers = {} if not artifacts.is_dir() else {
        p.name: _file_hash(p) for p in sorted(artifacts.iterdir())
        if p.is_file() and p.name != Path(config.RELIABILITY_PATH).name}
    handbook = Path(config.HANDBOOK_DIR)
    return {
        "models": dict(config.MODELS),
        "prompts": {n: _file_hash(Path(config.PROMPTS_DIR) / f"{n}.txt")
                    for n in ("answer", "verifier", "rewrite")},
        "settings": _value_hash(
            "TEMPERATURE", "THINKING_BUDGET", "MAX_TOKENS", "BARS",
            "MIN_GROUP_N", "WILSON_Z", "NLI_ENTAIL", "NLI_CONTRA",
            "RETRIEVAL_CUTOFF", "MAX_CLAIMS", "ESCALATION_TOP_K",
            "MAX_VERIFIER_CALLS", "MAX_EXECUTION_STEPS", "MAX_JSON_CHARS",
            "CALC_MAX_MAGNITUDE", "REFUSAL_PHRASES", "KB_COLLECTION",
            "KB_DISTANCE", "KB_CHUNK_WORDS", "KB_OVERLAP_WORDS",
            "KB_EMBED_DIM", "EMBEDDING_MODEL_NAME", "SEED", "SPLIT_SIZES",
            "SOURCE_QUOTAS"),
        "routing": _value_hash(
            "GRAPH_STEPS", "ROUTING_TABLE", "PROFILES", "RISK_CATEGORIES",
            "RISK_OBJECT_TERMS", "RISK_ACTION_CUES",
            "RISK_PROTECTIVE_CUES"),
        "code": {n: _file_hash(Path(config.CODE_ROOT) / n)
                 for n in _CODE_FILES},
        "knowledge_base": _file_hash(config.KB_MANIFEST_PATH),
        "handbook": {p.name: _file_hash(p)
                     for p in sorted(handbook.glob("*.md"))},
        "classifiers": classifiers,
        "calibration_items": _file_hash(config.SPLIT_FILES["calib"]),
        "approval_decisions": {k: _file_hash(v) for k, v in
                               sorted(config.REVIEW_SHEETS.items())},
        "components": component_identities(components),
    }


def provenance_problems(recorded: Any, components: Any = None,
                        check_components: bool = True) -> list[str]:
    """Names of the parts that are missing or differ. Empty = current.
    check_components=False is for building records offline; the recorded
    identities must still all be declared."""
    now = current_provenance(components)
    if not isinstance(recorded, dict):
        return sorted(now)
    problems = set(recorded) ^ set(now)
    problems |= {k for k, v in now.items()
                 if (check_components or k != "components")
                 and (k not in recorded or recorded[k] != v)}
    parts = recorded.get("components")
    if (not isinstance(parts, dict) or set(parts) != set(_COMPONENTS)
            or UNDECLARED in parts.values()):
        problems.add("components")
    if now["calibration_items"] is None:
        problems.add("calibration_items")
    return sorted(problems)


# ------------------------------------------------------ record integrity
_RECORD_KEYS = {"schema", "source", "provenance", "inputs", "groups",
                "digest"}
_GROUP_KEYS = {"graph", "actions", "k", "n", "rate", "wilson_lo",
               "wilson_hi"}


def _digest(data: dict) -> str:
    body = {k: v for k, v in data.items() if k != "digest"}
    return hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _group_entry(name: str, k: int, n: int) -> dict:
    graph, *rest = name.split("|")
    actions = rest[0][len("after:"):].split("+") if len(rest) == 2 else []
    rate = low = high = None
    if type(k) is int and type(n) is int and 0 <= k <= n and n > 0:
        rate = k / n
        low, high = wilson(k, n)
    return {"graph": graph, "actions": actions, "k": k, "n": n,
            "rate": rate, "wilson_lo": low, "wilson_hi": high}


def make_records(counts: Mapping, provenance: dict,
                 inputs: Mapping) -> dict:
    """The only record format. counts: {group name: (k, n)}."""
    data = {"schema": 2, "source": "calibration split",
            "provenance": provenance, "inputs": dict(inputs),
            "groups": {name: _group_entry(name, k, n)
                       for name, (k, n) in sorted(counts.items())}}
    data["digest"] = _digest(data)
    return data


def _check_records(data: Any) -> Optional[str]:
    if not isinstance(data, dict) or set(data) != _RECORD_KEYS:
        return "wrong set of keys"
    if data["schema"] != 2 or data["source"] != "calibration split":
        return "unknown schema or source"
    if data["digest"] != _digest(data):
        return "contents do not match the digest"
    if not isinstance(data["groups"], dict):
        return "groups must be an object"
    for name, entry in data["groups"].items():
        if not isinstance(entry, dict) or set(entry) != _GROUP_KEYS:
            return f"{name}: incomplete entry"
        k, n = entry["k"], entry["n"]
        if (type(k) is not int or type(n) is not int
                or not 0 <= k <= n or n < 1):
            return f"{name}: impossible counts"
        if reliability_group(entry["graph"],
                             tuple(entry["actions"])) != name:
            return f"{name}: path does not match the group name"
        if entry != _group_entry(name, k, n):
            return f"{name}: rate or interval does not match k and n"
    return None


def read_records(path: Optional[Path] = None
                 ) -> tuple[Optional[dict], Optional[str]]:
    """(records, None), or (None, why they are refused). Nothing is ever
    repaired. The file must match the author's pinned fingerprint."""
    file = Path(config.RELIABILITY_PATH if path is None else path)
    try:
        raw = file.read_bytes()
        if config.APPROVED_RECORDS_SHA256 is None:
            return None, "no records have been confirmed by the author"
        if hashlib.sha256(raw).hexdigest() != config.APPROVED_RECORDS_SHA256:
            return None, "file differs from the confirmed fingerprint"
        data = json.loads(raw.decode("utf-8"),
                          object_pairs_hook=_no_duplicates,
                          parse_constant=_no_constants)
        problem = _check_records(data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError,
            RecursionError):
        return None, "missing or unreadable"
    return (None, problem) if problem else (data, None)


def lookup_reliability(graph: str, path: Optional[Path] = None,
                       actions: tuple = (),
                       components: Any = None) -> config.Reliability:
    """The path's group (see reliability_group; there is no fallback).

    Refused records (read_records), stale provenance, a missing group or
    undeclared components all give n = 0, which can never lead to
    ACCEPTED. A rate is shown only when n >= config.MIN_GROUP_N."""
    group = reliability_group(graph, actions)
    empty = config.Reliability(group=group, k=0, n=0)
    data, _problem = read_records(path)
    if data is None or group not in data["groups"]:
        return empty
    if provenance_problems(data["provenance"], components):
        return empty
    k, n = data["groups"][group]["k"], data["groups"][group]["n"]
    if n < config.MIN_GROUP_N:
        return config.Reliability(group=group, k=k, n=n)
    low, high = wilson(k, n)
    return config.Reliability(group=group, k=k, n=n, rate=k / n,
                              wilson_lo=low, wilson_hi=high,
                              sufficient=True)


def describe_reliability(r: config.Reliability) -> str:
    """The sentence shown to a person."""
    graph, *rest = r.group.split("|")
    label = config.display_name(graph)
    if rest and rest[0].startswith("after:"):
        steps = rest[0][len("after:"):].replace("+", ", ")
        label += f" after escalation ({steps})"
    if not r.sufficient:
        return (f"Insufficient data for {label}: {r.n} calibration "
                f"cases, {config.MIN_GROUP_N} needed.")
    return (f"{label}: observed accuracy {r.rate:.0%} ({r.k} of {r.n} "
            "correct on the calibration split). 95% Wilson interval: "
            f"{r.wilson_lo:.0%} to {r.wilson_hi:.0%}. The observed figure "
            "is not a guarantee, and describes the path, not this answer.")


# ===================================================================
# 10. Acceptance (spec 6.3) and failure-targeted escalation (6.5)
# ===================================================================
ACCEPTED = "ACCEPTED"
UNVERIFIED = "RETURNED_UNVERIFIED"
REVIEW = "HUMAN_REVIEW"
ERROR = "ERROR"
ADD_CHECK = "ESCALATE_ADD_CHECK"
ESCALATE_OR_STOP = "ESCALATE_OR_STOP"


def acceptance_figure(reliability: config.Reliability) -> float:
    """What the bar is compared with, by config.ACCEPTANCE_POLICY. An
    unknown policy accepts nothing."""
    k, n = reliability.k, reliability.n
    if n <= 0:
        return 0.0
    if config.ACCEPTANCE_POLICY == "wilson_lower":
        return wilson(k, n)[0]
    if config.ACCEPTANCE_POLICY == "point_estimate":
        return k / n
    return 0.0


def decide(checks: Mapping, high_risk: bool,
           reliability: config.Reliability, escalations_used: int,
           max_escalations: int, stronger_available: bool) -> str:
    if any(c.status == FAIL for c in checks.values()):
        return ESCALATE_OR_STOP
    can_add = escalations_used < max_escalations and stronger_available
    verified = ("verifier" in checks
                and checks["verifier"].status == PASS)
    if not reliability.sufficient or reliability.n < config.MIN_GROUP_N:
        if high_risk:
            return REVIEW          # never accept on thin evidence
        return ADD_CHECK if can_add else UNVERIFIED
    bar = config.BARS["high" if high_risk else "low"]
    if acceptance_figure(reliability) >= bar:
        return REVIEW if high_risk and not verified else ACCEPTED
    if can_add:
        return ADD_CHECK
    return REVIEW if high_risk else UNVERIFIED


def failure_key(checks: Mapping) -> Optional[str]:
    """Which failure to deal with first (flow order of spec 6.4)."""
    def code(name: str) -> Optional[str]:
        result = checks.get(name)
        if result is None or result.status != FAIL:
            return None
        return result.detail.get("code")

    if code("format"):
        absent = (NOT_FOUND, EMPTY_ANSWER, REFUSAL)
        return ("format_not_found" if code("format") in absent
                else "format_other")
    if code("calculator"):
        return "calculator"
    if code("nli"):
        known = {"contradiction": "nli_contradiction",
                 "unavailable": "nli_unavailable",
                 # a yes/no answer cannot be confirmed however much is
                 # searched, so no further calls are spent on it
                 "answer_unverifiable": "nli_unverifiable",
                 "uncertain": "nli_uncertain"}
        return known.get(code("nli"), "nli_unsupported")
    if code("verifier"):
        return "verifier"
    return None


@dataclass(frozen=True)
class Plan:
    action: str
    state: State
    instruction: str = ""
    rewrite_query: bool = False


_STRICT_FORMAT = ("Follow the required format exactly: one ANSWER: line"
                  " and, if passages are given, a STATEMENT: line.")


def next_escalation(failure: str, state: State, checks: Mapping,
                    used: set, can_retrieve: bool,
                    top_score: Optional[float]) -> Optional[Plan]:
    """The one step that targets this failure, or None to stop. Each
    kind of failure is tried at most once."""
    if failure in used or failure in ("verifier", "nli_unavailable",
                                      "nli_unverifiable", "nli_uncertain"):
        return None
    if failure.startswith("format"):
        small = state.model == "small"
        if failure == "format_not_found" and small:
            if state.use_retrieval:      # "Grounded rules apply"
                return next_escalation(
                    "nli_unsupported", state, checks, used,
                    can_retrieve, top_score)
            cutoff = config.RETRIEVAL_CUTOFF
            if (can_retrieve and cutoff is not None
                    and top_score is not None and top_score >= cutoff):
                return Plan("add_retrieval", dataclasses.replace(
                    state, use_retrieval=True))
            return Plan("use_large_model", dataclasses.replace(
                state, model="large"))
        return Plan("reask_strict_format", state, _STRICT_FORMAT)
    if failure == "calculator":
        correct = "; ".join(
            f"{t['expr']} = {t['computed']}"
            for t in checks["calculator"].detail.get("tags", [])
            if t["computed"] is not None)
        return Plan("reask_with_calculator_results", state,
                    "Redo the arithmetic. State each result after its "
                    f"tag. Calculator results: {correct or 'none'}")
    if failure == "nli_contradiction":
        return Plan("reask_quoting_passage", state,
                    "Quote the relevant passage word for word and do "
                    "not contradict it.")
    if failure == "nli_unsupported":
        return Plan("rewrite_query_and_retrieve_more",
                    dataclasses.replace(state,
                                        top_k=config.ESCALATION_TOP_K),
                    "Use only the passages.", rewrite_query=True)
    return None


# ===================================================================
# 10b. Recomposition: after a failed attempt the path is RECONSIDERED,
#      not just patched. recompose() is pure: it reads the state, the
#      failure, the history of paths already tried and the budget that
#      is left, and returns one decision: a validated next path, or a
#      stop with its reason. It proposes the same steps next_escalation
#      always did (so existing outcomes are unchanged) and then refuses
#      any proposal that would repeat a path, weaken the check, break
#      the node rules, or cost more than what is left. Estimated
#      latency plays no part in the choice.
# ===================================================================
def path_signature(state: State, instruction: str = "",
                   rewrite: bool = False) -> tuple:
    """What makes one attempt different from another: the nodes it runs,
    how many passages it retrieves, what it is told, and whether the
    search was rewritten. Two attempts with the same signature would be
    the same call again."""
    return (_shape(state), state.top_k, instruction, bool(rewrite))


def signature_text(signature: tuple) -> str:
    """The signature as text for the trace. The instruction is shown as
    a short hash: it can quote a calculator result."""
    (retrieval, model, verifier, tool), top_k, instruction, rewrite = \
        signature
    digest = (hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:8]
              if instruction else "-")
    return (f"retrieve={int(retrieval)} model={model} verify="
            f"{int(verifier)} tool={int(tool)} top_k={top_k} "
            f"instruction={digest} rewrite={int(rewrite)}")


def weakens(old: State, new: State) -> Optional[str]:
    """Why `new` would check LESS than `old`, or None. Falling back from
    the calculator tool to a model is not a weaker check: the model's
    answer is calculator-checked."""
    if old.high_risk and not new.high_risk:
        return "high_risk_downgrade"
    if old.use_tool:
        return None
    if old.use_retrieval and not new.use_retrieval:
        return "evidence_dropped"
    if old.use_verifier and not new.use_verifier:
        return "verifier_dropped"
    if old.model == "large" and new.model == "small":
        return "model_downgrade"
    return None


@dataclass(frozen=True)
class RecomposeRequest:
    """Everything the planner may use. Nothing here is invented: an
    unknown value is None."""
    state: State
    failure: Optional[str]              # failure_key(), or None
    wanted: Optional[str]               # a requested action (below)
    checks: Mapping
    used: frozenset                     # failures already dealt with
    history: frozenset                  # signatures already attempted
    escalations_used: int
    max_escalations: int
    can_retrieve: bool
    top_score: Optional[float]          # best retrieval score, if probed
    verifier_uses_model: bool
    verifier_calls: int
    calls_left: int
    steps_left: int
    seconds_left: float
    text: str = ""                      # the original question


WANTED = ("tool_failed", "add_retrieval_and_nli", "add_verifier",
          "different_method_attempt")


@dataclass(frozen=True)
class Recomposition:
    """One decision. kind is "attempt" (run a new answer), "add_check"
    (same answer, one more node) or "stop"."""
    kind: str
    trigger: str
    action: str
    state: Optional[State]
    instruction: str
    rewrite_query: bool
    stop_reason: Optional[str]
    rationale: str
    from_graph: str
    to_graph: Optional[str]
    nodes: tuple
    signature: Optional[tuple]
    model_calls_needed: int
    calls_left: int
    steps_left: int
    seconds_left: float

    @property
    def stop(self) -> bool:
        return self.kind == "stop"

    def record(self, n: int) -> dict:
        """For trace.totals["recomposition"]: codes, counts and a hashed
        signature only. No question, answer or passage text."""
        return {
            "n": n, "trigger": self.trigger, "decision": self.kind,
            "action": self.action, "from_graph": self.from_graph,
            "to_graph": self.to_graph, "nodes": list(self.nodes),
            "stop_reason": self.stop_reason, "rationale": self.rationale,
            "signature": (signature_text(self.signature)
                          if self.signature else None),
            "model_calls_needed": self.model_calls_needed,
            "left": {"calls": self.calls_left, "steps": self.steps_left,
                     "seconds": round(self.seconds_left, 3)}}


def recompose(req: RecomposeRequest) -> Recomposition:
    old = req.state
    trigger = req.wanted or req.failure or "unknown"
    left = dict(calls_left=req.calls_left, steps_left=req.steps_left,
                seconds_left=req.seconds_left)

    def stop(reason: str, why: str, plan: Optional[Plan] = None,
             need: int = 0) -> Recomposition:
        sig = (path_signature(plan.state, plan.instruction,
                              plan.rewrite_query) if plan else None)
        # A budget stop keeps the state it would have run, so the trace
        # still names the path that was reached for and not run.
        return Recomposition(
            "stop", trigger, plan.action if plan else "stop",
            plan.state if plan and reason.startswith("budget_") else None,
            "", False, reason, why, old.graph_name, None,
            tuple(state_steps(plan.state)) if plan else (), sig, need,
            **left)

    if (req.wanted != "tool_failed"
            and req.escalations_used >= req.max_escalations):
        return stop("escalation_limit", "the escalation limit is reached")
    if req.wanted == "tool_failed":
        plan = Plan("use_small_model", dataclasses.replace(
            old, use_tool=False, model="small"))
        why = "the calculator could not compute it; a small model tries"
    elif req.wanted == "add_retrieval_and_nli":
        plan = Plan("add_retrieval_and_nli", dataclasses.replace(
            old, use_retrieval=True), "Use only the passages.")
        why = "reliability is not enough; add search and the evidence check"
    elif req.wanted == "add_verifier":
        plan = Plan("add_verifier", dataclasses.replace(
            old, use_verifier=True))
        why = "reliability is not enough; add the verifier"
    elif req.wanted == "different_method_attempt":
        plan = Plan("different_method_attempt", old, _SECOND_METHOD)
        why = "multi-step answer without tags; solve it another way"
    else:
        plan = next_escalation(
            req.failure or "", old, req.checks, set(req.used),
            req.can_retrieve, req.top_score)
        if plan is None:
            return stop(f"no_step_for_{req.failure}",
                        f"no safe step targets '{req.failure}'")
        why = f"the step that targets '{req.failure}'"

    new = plan.state
    problem = weakens(old, new)
    if problem:
        return stop(problem, "the proposed path checks less than the "
                    "current one", plan)
    nodes = state_steps(new)
    try:
        router.validate_graph(router.build_nodes(nodes),
                              high_risk=new.high_risk,
                              max_steps=config.MAX_EXECUTION_STEPS)
    except router.GraphError:
        return stop("invalid_graph", "the proposed graph is not valid",
                    plan)
    signature = path_signature(new, plan.instruction, plan.rewrite_query)
    if signature in req.history:
        return stop("repeat_path", "this exact path was already tried",
                    plan)

    adding = plan.action == "add_verifier"
    if adding:
        need = 1 if req.verifier_uses_model else 0
        if req.verifier_calls >= config.MAX_VERIFIER_CALLS:
            return stop("budget_verifier", "no verifier review is left",
                        plan, need)
    else:
        need = (int(new.use_tool is False) + int(plan.rewrite_query))
    if req.seconds_left <= 0:
        return stop("budget_time", "no time is left", plan, need)
    if req.steps_left <= 0:
        return stop("budget_steps", "no steps are left", plan, need)
    if need > req.calls_left:
        return stop("budget_calls", f"the path needs {need} model call(s) "
                    f"and {req.calls_left} are left", plan, need)
    return Recomposition(
        "add_check" if adding else "attempt", trigger, plan.action, new,
        plan.instruction, plan.rewrite_query, None, why, old.graph_name,
        new.graph_name, tuple(nodes), signature, need, **left)


# ===================================================================
# 11. The main loop (spec 3.2)
# ===================================================================
_SECOND_METHOD = ("Solve step by step by a different method and use "
                  "<calc> tags.")


@dataclass
class Outcome:
    status: str
    reason: str
    state: Optional[State] = None


def _final_value(answer: Optional[str]) -> object:
    number = parse_number(answer or "")
    if number is not None:
        return number
    return " ".join((answer or "").lower().split()).rstrip(".")


def _record_failures(trace: config.Trace, checks: Mapping,
                     graph_name: str, attempt: int) -> None:
    """attempt is the same number the node records use."""
    for name, result in checks.items():
        if result.status == FAIL:
            trace.totals.setdefault("failures", []).append({
                "graph": graph_name, "check": name,
                "code": result.detail.get("code"),
                "reason": result.reason, "attempt": attempt})


def _evidence_ready(c: Components) -> bool:
    """A scorer that already failed to load cannot add a check."""
    return c.nli is not None and getattr(c.nli, "load_error", None) is None


def reviews_itself(verifier: Any, answer_model: Optional[str]) -> bool:
    """True if a model-based verifier would be the model that answered."""
    return (bool(getattr(verifier, "uses_model_call", False))
            and answer_model is not None
            and config.MODELS.get("verifier") == answer_model)


def _stronger_available(state: State, c: Components) -> bool:
    if state.use_tool:      # a computed result gains nothing from a model
        return False
    if not state.use_retrieval:
        return c.retriever is not None and _evidence_ready(c)
    return (not state.use_verifier and c.verifier is not None
            and not reviews_itself(c.verifier,
                                   config.MODELS.get(state.model)))


def _drive(run: Execution, state: State,
           multi_step: bool) -> Outcome:
    """Attempt, check, decide, escalate, until a status is reached."""
    c, trace, graph = run.c, run.trace, run.graph
    used: set = set()
    contradiction = False
    current = state
    history: set = {path_signature(state)}
    trace.totals.setdefault("recomposition", [])

    def stop(status: str, reason: str) -> Outcome:
        # An unresolved contradiction always needs a person (spec 6.5).
        if contradiction and status != ACCEPTED:
            return Outcome(REVIEW, reason, current)
        return Outcome(status, reason, current)

    def failed_status() -> str:
        return REVIEW if current.high_risk else UNVERIFIED

    def log_escalation(failure: str, action: str, checks: Mapping) -> None:
        if not trace.escalations:      # still the first attempt's
            trace.first_answer = trace.answer
        trace.escalations.append({
            "n": len(trace.escalations) + 1, "reason": failure,
            "action": action,
            "checks_before": {k: v.status for k, v in checks.items()}})
        run.events.emit("escalation_requested", **trace.escalations[-1])

    def replan(failure: Optional[str], checks: Mapping,
               wanted: Optional[str] = None,
               score: Optional[float] = None) -> Recomposition:
        left = run.remaining()
        decision = recompose(RecomposeRequest(
            state=current, failure=failure, wanted=wanted, checks=checks,
            used=frozenset(used), history=frozenset(history),
            escalations_used=len(trace.escalations),
            max_escalations=graph.max_escalations,
            can_retrieve=c.retriever is not None and _evidence_ready(c),
            top_score=score,
            verifier_uses_model=bool(getattr(
                c.verifier, "uses_model_call", False)),
            verifier_calls=run.verifier_calls, calls_left=left["calls"],
            steps_left=left["steps"], seconds_left=left["seconds"],
            text=run.query.text))
        trace.totals["recomposition"].append(
            decision.record(len(trace.totals["recomposition"]) + 1))
        run.events.emit("graph_recomposed", **trace.totals["recomposition"][-1])
        if decision.signature is not None and not decision.stop:
            history.add(decision.signature)
        return decision

    def halt(decision: Recomposition, failure: str, action: str,
             checks: Mapping) -> Outcome:
        """End the request on a stop decision. A budget stop is logged
        as the escalation it would have been and names the path that was
        reached for; nothing over budget is run."""
        nonlocal current
        if str(decision.stop_reason).startswith("budget_"):
            trace.totals["stop_kind"] = config.KIND_LIMIT
        if decision.state is not None:
            log_escalation(failure, action, checks)
            current = decision.state
        return stop(failed_status(), decision.stop_reason)

    try:
        try:
            _, checks = run.attempt(current)
        except ToolFailed:
            # The tool could not compute it: say so, then let a small
            # model try. This counts as an escalation.
            decision = replan("tool_failed", {}, wanted="tool_failed")
            if decision.stop:
                return halt(decision, "tool_failed", "use_small_model", {})
            log_escalation("tool_failed", "use_small_model", {})
            current = decision.state
            _, checks = run.attempt(current)
        while True:
            _record_failures(trace, checks, current.graph_name,
                             run.attempt_no)
            failure = failure_key(checks)
            # A contradiction stays unresolved until a later evidence check
            # passes, even if the next failure is a different one.
            evidence = checks["nli"]
            if evidence.detail.get("code") == "contradiction":
                contradiction = True
            elif evidence.status == PASS:
                contradiction = False
            verdict = checks["verifier"]
            if verdict.detail.get("needs_owner"):
                return stop(REVIEW, "needs_owner")
            actions = tuple(e["action"] for e in trace.escalations)
            if run.observe and failure is None:
                run.observe(current.graph_name, actions)
            reliability = (
                run.lookup(current.graph_name, actions) if run.lookup
                else lookup_reliability(
                    current.graph_name, c.reliability_path, actions, c))
            trace.reliability = reliability
            trace.bar = config.BARS["high" if current.high_risk else "low"]
            # Spec 6.5: a multi-step answer with no tags, below the bar,
            # gets a second attempt by a different method.
            second_due = (multi_step and reliability.sufficient
                          and reliability.rate < trace.bar
                          and checks["calculator"].status == NA
                          and "second_attempt" not in used)
            choice = decide(
                checks, current.high_risk, reliability,
                len(trace.escalations), graph.max_escalations,
                second_due or _stronger_available(current, c))

            if choice == ESCALATE_OR_STOP:
                if failure == "verifier":
                    replan(failure, checks)       # records the stop
                    return stop(REVIEW, "verifier_" +
                                str(verdict.detail.get("code")))
                if len(trace.escalations) >= graph.max_escalations:
                    replan(failure, checks)       # records the stop
                    return stop(failed_status(), "escalation_limit")
                score = None
                # only the small model can gain search (spec 6.5)
                if (failure == "format_not_found" and current.model == "small"
                        and not current.use_retrieval and c.retriever
                        and _evidence_ready(c)):
                    if config.RETRIEVAL_CUTOFF is not None:
                        found = run.retrieve(current.search_text,
                                             current.top_k)
                        score = max((p.score for p in found), default=None)
                decision = replan(failure, checks, score=score)
                if decision.stop:
                    return halt(decision, failure, decision.action, checks)
                used.add(failure)
                log_escalation(failure, decision.action, checks)
                plan = Plan(decision.action, decision.state,
                            decision.instruction, decision.rewrite_query)
                current = plan.state
                if plan.rewrite_query:
                    template, digest = _template("rewrite")
                    rewritten = run.llm(
                        "small", _fill(template, question=run.query.text),
                        digest, node="rewrite", max_key="rewrite").strip()
                    current = dataclasses.replace(
                        current,
                        search_text=rewritten[:500] or run.query.text)
                result = run.attempt(current, plan.instruction)
                if result is None:
                    return stop(failed_status(), "no_new_step")
                _, checks = result
                continue

            if choice == ADD_CHECK:
                if second_due:
                    decision = replan(None, checks,
                                      wanted="different_method_attempt")
                    if decision.stop:
                        return halt(decision, "multi_step_without_tags",
                                    "different_method_attempt", checks)
                    used.add("second_attempt")
                    log_escalation("multi_step_without_tags",
                                   "different_method_attempt", checks)
                    first = _final_value(trace.answer)
                    result = run.attempt(current, _SECOND_METHOD)
                    if result is None:
                        return stop(failed_status(), "no_new_step")
                    _, checks = result
                    if _final_value(trace.answer) != first:
                        # Returning here skips the record at the top of
                        # the loop, so record this attempt's failures now.
                        _record_failures(trace, checks, current.graph_name,
                                         run.attempt_no)
                        return stop(failed_status(), "answers_differ")
                    continue
                reason = ("below_bar" if reliability.sufficient
                          else "insufficient_data")
                if not current.use_retrieval:
                    decision = replan(None, checks,
                                      wanted="add_retrieval_and_nli")
                    if decision.stop:
                        return halt(decision, reason,
                                    "add_retrieval_and_nli", checks)
                    log_escalation(reason, "add_retrieval_and_nli", checks)
                    current = decision.state
                    result = run.attempt(current, decision.instruction)
                    if result is None:
                        return stop(failed_status(), "no_new_step")
                    _, checks = result
                else:
                    decision = replan(None, checks, wanted="add_verifier")
                    if decision.stop:
                        return halt(decision, reason, "add_verifier",
                                    checks)
                    log_escalation(reason, "add_verifier", checks)
                    current = decision.state
                    # Same answer, one more node: the verifier.
                    last = f"ANSWER: {trace.answer}\nSTATEMENT: " \
                           f"{trace.statement}"
                    checks = run.add_verifier(current, checks, last)
                continue

            if choice == ACCEPTED:
                return stop(ACCEPTED, "checks_passed_and_reliable")
            reason = ("below_bar" if reliability.sufficient
                      else "insufficient_data")
            return stop(choice, reason)
    except BudgetExceeded as exc:
        trace.totals["stop_kind"] = _failure_kind(exc)
        return stop(failed_status(), exc.reason)
    except llm_client.LLMBlockedError as exc:
        trace.totals["stop_kind"] = _failure_kind(exc)
        return stop(ERROR, f"llm_blocked:{exc.reason}")
    except llm_client.LLMError as exc:
        trace.totals["stop_kind"] = _failure_kind(exc)
        return stop(ERROR, "llm_error")
    except ComponentError as exc:
        trace.totals["stop_kind"] = _failure_kind(exc)
        return stop(ERROR, str(exc))
    except Exception as exc:  # noqa: BLE001 - fail closed
        trace.totals["stop_kind"] = _failure_kind(exc)
        return stop(ERROR, f"internal_error:{type(exc).__name__}")


def _enforce_high_risk(outcome: Outcome, checks: Mapping,
                       c: Components) -> Outcome:
    """The last gate. A high-risk request ends ACCEPTED only on Safe
    with a real verifier pass; otherwise it goes to a person."""
    state = outcome.state
    if state is None or not state.high_risk:
        return outcome
    if outcome.status != ACCEPTED:
        return Outcome(REVIEW, outcome.reason, state)
    verifier = checks.get("verifier")
    trusted = (verifier is not None and verifier.status == PASS
               and not verifier.detail.get("needs_owner")
               and (verifier.detail.get("kind") == "llm"
                    or c.allow_simulated_verification)
               and not failed_checks(dict(checks)))
    if not trusted:
        return Outcome(REVIEW, "high_risk_not_verified", state)
    return outcome


# ===================================================================
# 12. Traces without secrets
# ===================================================================
def redact(value: Any) -> Any:
    """Remove things that look like credentials from any nested data.
    Best effort: it cannot recognise every possible secret."""
    if isinstance(value, str):
        return llm_client.redact(value)
    if isinstance(value, dict):
        return {redact(k): redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def save_trace(trace: config.Trace, llm: Any) -> bool:
    """Store a redacted copy through llm_client's SQLite trace table."""
    log = getattr(llm, "log_trace", None)
    if log is None:
        return False
    try:
        log(config.Trace(**redact(dataclasses.asdict(trace))))
    except Exception:  # noqa: BLE001 - logging must not crash a request
        return False
    return True


def _count_attempts(trace: config.Trace, llm: Any) -> None:
    """API attempts and retries of this request, from the client's log.
    They include failures, which leave no step. Without a readable log the
    keys stay absent: unknown is not zero."""
    log = getattr(llm, "attempt_log", None)
    if log is None:
        return
    try:
        mine = [a for a in log() if a["request_id"] == trace.request_id]
        retries = sum(a["kind"] == "retry" for a in mine)
    except Exception:  # noqa: BLE001 - counting must not crash a request
        return
    trace.totals.update(attempts=len(mine), retries=retries)


def read_code_version(root: Any) -> dict:
    """{commit, modified, unavailable} for the code in `root`, from Git.
    `modified` is True if a tracked file differs from the commit or there
    is an untracked module or prompt; False only if all of that could be
    checked and found nothing; otherwise None (unknown)."""
    # No GIT_* variable may redirect or reinterpret these commands. This
    # is a copy: the process's own environment is not changed.
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("GIT_")}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
             "-C", str(root), *args], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=5, check=True,
            env=env).stdout.strip()

    def none(why: str) -> dict:
        return {"commit": None, "modified": None, "unavailable": why}

    try:
        # A copy of the code inside some OTHER repository has no commit.
        if Path(git("rev-parse", "--show-toplevel")).resolve() != \
                Path(root).resolve():
            return none("not_a_repository")
        commit = git("rev-parse", "--verify", "HEAD")
    except FileNotFoundError:
        return none("git_not_found")
    except subprocess.CalledProcessError:
        return none("not_a_repository")
    except (OSError, subprocess.SubprocessError):
        return none("git_failed")
    if not re.fullmatch(r"[0-9a-f]{40,64}", commit):
        return none("git_failed")
    def check(*args: str, found: Callable = bool) -> Optional[bool]:
        try:
            return bool(found(git(*args)))
        except (OSError, subprocess.SubprocessError):
            return None                                  # unknown

    # Each check stands alone, so one that fails cannot hide a change
    # that another has found.
    tracked = check("status", "--porcelain", "--untracked-files=no")
    untracked = check("ls-files", "--others", "--", ":(glob)*.py",
                      ":(glob)prompts/**")
    # Files marked "assume unchanged" or "skip worktree" are hidden from
    # status (tags in lower case, or S).
    hidden = check("ls-files", "-v", found=lambda out: any(
        line[:1].islower() or line.startswith("S")
        for line in out.splitlines()))
    if tracked or untracked:
        modified = True
    elif None in (tracked, untracked, hidden) or hidden:
        modified = None
    else:
        modified = False
    return {"commit": commit, "modified": modified, "unavailable": None}


def _source_stamp(root: Any) -> Optional[tuple]:
    """Names, sizes and times of the modules and prompts. None if they
    cannot be read."""
    try:
        found = [*Path(root).glob("*.py"), *Path(root).glob("prompts/**/*")]
        return tuple(sorted(
            (str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in found if p.is_file()))
    except OSError:
        return None


def snapshot_code(root: Any) -> dict:
    """The code version as it is now, plus what is needed to notice later
    edits."""
    stamp = _source_stamp(root)                    # before asking Git
    return {"root": str(root), "stamp": stamp, **read_code_version(root)}


# Where the first snapshot of this PROCESS is kept. Streamlit drops and
# re-imports the project's modules after an edit, while cached objects keep
# running the old code. The built-in sys module is never re-imported.
_STARTUP_STORE = "_neuroroute_startup_code"


def startup_snapshot(root: Any) -> dict:
    """The snapshot taken the first time this process loaded the code in
    `root`. Loading this module again returns the same one."""
    store = sys.__dict__.setdefault(_STARTUP_STORE, {})
    key = str(Path(root).resolve())
    if key not in store:
        store[key] = snapshot_code(root)
    return store[key]


_STARTUP_CODE = startup_snapshot(config.CODE_ROOT)


def _code_diagnostics() -> dict:
    """The process's startup snapshot. Git is not asked again. Once a
    module or prompt has been seen to change, "clean" is never claimed
    again: some of the running code may be older than the files."""
    start = _STARTUP_CODE
    if (start["stamp"] is None
            or _source_stamp(start["root"]) != start["stamp"]):
        start["changed"] = True
    changed = start.get("changed", False)
    modified = start["modified"]
    if changed and modified is False:
        modified = None
    return {"commit": start["commit"], "modified": modified,
            "unavailable": start["unavailable"],
            "changed_since_start": changed}


def _kb_diagnostics(trace: config.Trace, retriever: Any) -> dict:
    """Which knowledge base this request had. The hash is the one the
    retriever checked against its index when it loaded."""
    declared = getattr(retriever, "provenance", None)
    declared = declared if isinstance(declared, dict) else {}
    digest = declared.get("content_sha256")
    digest = digest if isinstance(digest, str) and digest else None
    if retriever is None or declared.get("name") == "UnavailableRetriever":
        status = "unavailable"
    else:
        status = "identified" if digest else "unversioned"
    return {"status": status, "content_sha256": digest,
            "embedding_revision": declared.get("revision"),
            "searched": any(r.kind == "retrieve" and r.status == config.NODE_OK
                            for r in trace.node_runs)}


def _add_diagnostics(trace: config.Trace, components: Components) -> None:
    """Facts for later investigation. Nothing here affects a decision, and
    a part that cannot be read is left out."""
    with contextlib.suppress(Exception):
        trace.diagnostics["code"] = _code_diagnostics()
    with contextlib.suppress(Exception):
        trace.diagnostics["knowledge_base"] = _kb_diagnostics(
            trace, components.retriever)
    take = getattr(components.llm, "take_diagnostics", None)
    if take is not None:
        with contextlib.suppress(Exception):
            trace.diagnostics["model_calls"] = take(trace.request_id)


def _complete_node_runs(trace: config.Trace, outcome: Outcome,
                        execution: Optional[Execution] = None) -> None:
    """Add a not_reached record for every node the graph (or the path
    after escalation) had but that never ran, and keep the node list of
    the path that was finally taken: the nodes the executor walked last,
    not a list re-derived from flags."""
    initial = list(trace.graph.steps) if trace.graph is not None else []
    walked = list(execution.last_nodes) if execution is not None else []
    if walked:
        final_nodes = walked
    else:
        try:
            final_nodes = router.build_nodes(
                state_steps(outcome.state) if outcome.state else [])
        except router.GraphError:
            final_nodes = []
    final = [n.kind for n in final_nodes]
    wanted = config.canonical_steps(dict.fromkeys(initial + final))
    needs = {n.id: list(n.needs) for n in final_nodes}
    seen = {r.node for r in trace.node_runs}
    for kind in wanted:
        if kind not in seen:
            trace.node_runs.append(config.NodeRun(
                node=kind, kind=kind, status=config.NODE_NOT_REACHED,
                escalation=len(trace.escalations),
                needs=needs.get(kind, []), planned=kind in initial,
                reason=outcome.reason))
    trace.totals["final_nodes"] = [
        {"id": n.id, "kind": n.kind, "needs": list(n.needs)}
        for n in final_nodes]


INDEPENDENT_REVIEW = {
    "not_in_pathway": "No reviewer is part of this pathway.",
    "unavailable": "Independent review unavailable: no reviewer is set up.",
    "self_review": ("Independent review unavailable: the only reviewer "
                    "model also wrote the answer."),
    "not_run": "The reviewer was not run.",
    "simulated": ("Simulated reviewer (offline stand-in). This is not "
                  "independent verification."),
    "separate_model": ("Reviewed by a model other than the one that wrote "
                       "the answer. It can still share its mistakes."),
}


def independent_review(trace: config.Trace, verifier: Any) -> str:
    """Which of INDEPENDENT_REVIEW describes this run's review."""
    check = trace.checks.get("verifier")
    if check is None or check.status == NA:
        # A planned review that never happened is not "not planned".
        planned = trace.graph is not None and any(
            n.kind == "verify" for n in trace.graph.nodes)
        return "not_run" if planned else "not_in_pathway"
    code = check.detail.get("code")
    if verifier is None or code == "unavailable":
        return "unavailable"
    if code == "self_review":
        return "self_review"
    if not any(s.node == "verify" and s.detail.get("code") != "no_evidence"
               for s in trace.steps):
        return "not_run"
    if getattr(verifier, "kind", "") == "simulated":
        return "simulated"
    return "separate_model"


def _finish(trace: config.Trace, outcome: Outcome,
            execution: Optional[Execution], components: Components,
            started: float, mode: str,
            events: Optional[EventSink] = None) -> config.Trace:
    """Fill in the status and totals, then save the trace."""
    trace.status = outcome.status
    high = outcome.state is not None and outcome.state.high_risk
    if mode == "normal" and high:
        trace.high_risk_outcome = (
            "verified" if outcome.status == ACCEPTED else "flagged")
    if execution is not None and outcome.state is not None:
        # Never show another path's reliability next to this answer.
        group = reliability_group(
            outcome.state.graph_name,
            tuple(e["action"] for e in trace.escalations))
        if trace.reliability and trace.reliability.group != group:
            trace.reliability = trace.bar = None
        trace.totals["reliability_basis"] = (
            "after_escalation" if trace.escalations else "first_attempt")
        trace.totals["over_time"] = (
            components.clock() - execution.started
            >= execution.graph.max_seconds)
    llm_steps = [s for s in trace.steps if s.model is not None]
    trace.totals.update({
        "mode": mode,
        "reason": outcome.reason,
        "final_graph": (outcome.state.graph_name
                        if outcome.state else None),
        "model_calls": execution.calls if execution else 0,
        "api_calls": sum(not s.cached for s in llm_steps),
        "cached_calls": sum(s.cached for s in llm_steps),
        "verifier_calls": execution.verifier_calls if execution else 0,
        "verifier_kind": getattr(components.verifier, "kind", "none"),
        "independent_review": independent_review(trace, components.verifier),
        "escalations": len(trace.escalations),
        "shadow_usd": sum(s.shadow_usd for s in llm_steps),
        # Calls with no list price: shadow_usd above leaves them out.
        "unpriced_calls": sum("cost" in s.detail for s in llm_steps),
        "ms": (time.perf_counter() - started) * 1000.0})
    if execution is not None:
        _complete_node_runs(trace, outcome, execution)
    # None: the run ended by its own decision, not by being cut short.
    trace.totals.setdefault(
        "stop_kind", config.KIND_ERROR
        if str(outcome.reason).startswith("routing_error:") else None)
    _count_attempts(trace, components.llm)       # before the one save
    _add_diagnostics(trace, components)
    # The closing event is logged before the save, so the stored trace
    # has it, and delivered after, so a watcher hears of a finished save.
    sink = events if events is not None else EventSink()
    with sink.held():
        sink.emit("execution_terminated", status=trace.status,
                  reason=outcome.reason,
                  final_graph=trace.totals["final_graph"],
                  model_calls=trace.totals["model_calls"],
                  api_calls=trace.totals["api_calls"],
                  escalations=trace.totals["escalations"],
                  wall_ms=round(trace.totals["ms"], 3),
                  stop_kind=trace.totals["stop_kind"])
        trace.totals["trace_saved"] = save_trace(trace, components.llm)
    return trace


def _new_trace(query: config.Query) -> config.Trace:
    trace = config.Trace(
        request_id=uuid.uuid4().hex, query=query,
        started_at=datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"))
    trace.totals = {"failures": []}
    return trace


def _announce(events: EventSink, trace: config.Trace) -> None:
    graph = trace.graph
    events.emit("graph_composed", graph=graph.name, mode=graph.composition,
                nodes=[{"id": n.id, "kind": n.kind, "needs": list(n.needs)}
                       for n in graph.nodes],
                order=list(graph.steps), node_count=len(graph.nodes))


# ===================================================================
# Image input (spec 5.2): a prefix stage before routing. What is read
# from a picture is never verified, so an image answer is never ACCEPTED.
# ===================================================================
class ImageReaderUnavailable(RuntimeError):
    """No working image reader on this computer."""


@dataclass(frozen=True)
class ImageRead:
    content: Optional[str]          # None: nothing usable was read
    calls: int = 0                  # model calls spent
    steps: tuple = ()


def _image_content(reply: Any) -> Optional[str]:
    """The text of one reading, or None if it is unusable."""
    if not isinstance(reply, dict) or reply.get("readable") is not True:
        return None
    parts = [reply.get(k) for k in ("extracted_text", "description")]
    text = " ".join(p.strip() for p in parts
                    if isinstance(p, str) and p.strip())
    return " ".join(text.split())[:config.MAX_IMAGE_TEXT] or None


class ModelImageReader:
    """The specified route: one vision-model call returning JSON, asked
    again once if unreadable. Live calls need approval like any other; no
    image has been sent to a real model."""

    kind = "vision_model"
    label = "[Image content, model-extracted, unverified]: "

    def read(self, path: str, llm: Any, request_id: str) -> ImageRead:
        template, digest = _template("vision")
        steps = []
        for instruction in ("", "Your last reply was not valid. Return "
                                "only the JSON object."):
            reply, step = llm.call(
                "vision", _fill(template, instruction=instruction),
                image_path=path, max_tokens=config.MAX_TOKENS["answer"],
                request_id=request_id, prompt_version=digest)
            step.node = "vision_extract"
            steps.append(step)
            parsed = parse_json(reply)
            if parsed is not None:
                return ImageRead(_image_content(parsed), len(steps),
                                 tuple(steps))
        return ImageRead(None, len(steps), tuple(steps))


# Windows' own text recognition. The path arrives in an environment
# variable, so no part of it is ever read as code.
_OCR_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine,Windows.Media.Ocr,ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$task = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
  $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
  $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-For($op, [Type]$type) {
  $t = $task.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(); $t.Result }
$file = Wait-For ([Windows.Storage.StorageFile]::GetFileFromPathAsync($env:NEUROROUTE_IMAGE)) ([Windows.Storage.StorageFile])
$stream = Wait-For ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Wait-For ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Wait-For ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { exit 3 }
$result = Wait-For ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
[Console]::Out.Write((($result.Lines | ForEach-Object { $_.Text }) -join "`n"))
"""


class LocalOCR:
    """Text recognition built into Windows: offline, free, no download. It
    reads printed text only and understands nothing about the picture."""

    kind = "local_ocr"
    label = "[Image content, machine-read, unverified]: "

    def read(self, path: str, llm: Any, request_id: str) -> ImageRead:
        if os.name != "nt":
            raise ImageReaderUnavailable("Windows text recognition only")
        try:
            done = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive",
                 "-Command", _OCR_SCRIPT],
                env={**os.environ,
                     "NEUROROUTE_IMAGE": str(Path(path).resolve())},
                capture_output=True, timeout=config.IMAGE_OCR_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ImageReaderUnavailable(type(exc).__name__) from None
        if done.returncode != 0:
            raise ImageReaderUnavailable(f"exit {done.returncode}")
        text = done.stdout.decode("utf-8", errors="replace")
        return ImageRead(_image_content(
            {"readable": True, "extracted_text": text}))


@contextlib.contextmanager
def temporary_upload(name: str, data: bytes):
    """A path for uploaded bytes, deleted on leaving the block. Only the
    extension is taken from the uploaded name, and only a known one."""
    suffix = Path(name).suffix.lower()
    if suffix.lstrip(".") not in (config.IMAGE_EXTENSIONS
                                  + config.AUDIO_EXTENSIONS):
        suffix = ".bin"
    with tempfile.TemporaryDirectory(prefix="neuroroute-upload-") as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        yield str(path)


def _read_image(query: config.Query, components: Components,
                trace: config.Trace) -> tuple:
    """(query to route, Outcome or None). Records what happened without
    storing the text that was read."""
    reader = components.image_reader
    record = {"reader": reader.kind, "content": "unverified", "chars": 0,
              "calls": 0}
    trace.totals["image"] = record
    started = time.perf_counter()
    try:
        found = reader.read(query.image_path, components.llm,
                            trace.request_id)
    except ImageReaderUnavailable:
        return query, Outcome("UNSUPPORTED_INPUT",
                              "no image reader is available here")
    except Exception as exc:  # noqa: BLE001 - fail closed, type only
        return query, Outcome(ERROR, f"image_error:{type(exc).__name__}")
    trace.steps.extend(found.steps or (config.Step(
        node="vision_extract",
        ms=(time.perf_counter() - started) * 1000.0),))
    record.update(calls=found.calls, chars=len(found.content or ""))
    if found.content is None:
        return query, Outcome("UNREADABLE_IMAGE", "image_not_readable")
    text = f"{(query.text or '').strip()}\n{reader.label}{found.content}"
    return config.Query(query.id, text.strip(),
                        profile=query.profile), None


def _image_decision(routed: Any, text: str, components: Components) -> Any:
    """Check an image request's risk again, with the
    question and the picture's content read as ONE sentence: "can I send
    this?" and what "this" is arrive separately. It can only raise risk."""
    changes: dict = {}
    if routed.decision.risk != "high":
        joined = " ".join(re.sub(r"[.!?]+(?=\s|$)", " ", text).split())
        found = router.risk_gate(joined, components.similarity,
                                 rules_floor=True)
        if found.risk == "high":
            changes.update(risk="high", risk_category=found.category,
                           risk_layer=found.layer, s_pos=found.s_pos,
                           s_neg=found.s_neg)
            routed = dataclasses.replace(routed, risk=found)
    return dataclasses.replace(
        routed, decision=dataclasses.replace(routed.decision, **changes))


class _StopBeforeRouting(Exception):
    """The image stage already settled the outcome."""


def run(query: config.Query, components: Components,
        profile: str = config.DEFAULT_PROFILE,
        table: Optional[Mapping] = None,
        expect: AnswerExpectation = AnswerExpectation(),
        dynamic: bool = True,
        observer: Optional[Callable[[dict], None]] = None) -> config.Trace:
    """Route, compose, execute, check, decide, escalate. Always returns
    a Trace with a terminal status. dynamic=False, or a custom routing
    table, uses the five fixed presets (router.compose).

    observer, if given, is called with one plain dict per event (see
    EVENT_FIELDS) from a separate thread. It only watches: it cannot
    change the run, and an observer that raises or stalls is ignored."""
    started = time.perf_counter()
    trace = _new_trace(query)
    events = EventSink(observer, log=trace.events)
    execution: Optional[Execution] = None
    try:
        asked, image_outcome, is_image = query, None, False
        if (components.image_reader is not None
                and router.usable_image(query)):
            asked, image_outcome = _read_image(query, components, trace)
            is_image = True
        try:
            if image_outcome is not None:
                raise _StopBeforeRouting
            routed = router.route_with_explanation(
                asked, components.reasoning_estimator,
                components.retrieval_estimator, components.similarity,
                rules_floor=True)
            if is_image:
                routed = _image_decision(routed, asked.text, components)
            if dynamic and table is None:
                graph = router.compose_dynamic(routed.decision, asked.text,
                                               profile)
            else:
                graph = router.compose(routed.decision, profile, table)
        except _StopBeforeRouting:
            outcome = image_outcome
        except router.UnsupportedInputError as exc:
            outcome = Outcome("UNSUPPORTED_INPUT", exc.reason)
        except Exception as exc:  # noqa: BLE001 - fail closed
            outcome = Outcome(ERROR, f"routing_error:{type(exc).__name__}")
        else:
            if is_image:
                routed = dataclasses.replace(
                    routed, decision=dataclasses.replace(routed.decision,
                                                         modality="image"))
            trace.decision, trace.graph = routed.decision, graph
            trace.totals["composition"] = {
                "mode": graph.composition,
                "nodes": [{"id": n.id, "kind": n.kind,
                           "needs": list(n.needs)} for n in graph.nodes],
                "order": list(graph.steps)}
            trace.totals["estimate"] = plan_counts(graph)  # never read back
            trace.steps.append(config.Step(node="route",
                                           detail=routed.explain()))
            _announce(events, trace)
            state = State.from_graph(graph, asked.text.strip())
            execution = Execution(components, graph, asked, trace, expect,
                                  events)
            if is_image:        # the reading spends the same call budget
                execution.calls = trace.totals["image"]["calls"]
            outcome = _drive(execution, state,
                             routed.decision.reasoning == "multi")
            if outcome.state is None:
                outcome.state = state
            outcome = _enforce_high_risk(outcome, trace.checks, components)
            if is_image and outcome.status == ACCEPTED:
                outcome.status = REVIEW if state.high_risk else UNVERIFIED
                outcome.reason = "image_content_unverified"

        return _finish(trace, outcome, execution, components, started,
                       "normal", events)
    finally:
        events.close()


def describe_trace(trace: config.Trace) -> str:
    """A short text view of a trace, using display names. It leaves out
    the question and the answer."""
    final = trace.totals.get("final_graph")
    lines = [f"Status: {trace.status} ({trace.totals.get('reason')})"]
    if trace.graph is not None:
        prefix = "Image -> " if trace.totals.get("image") else ""
        lines.append(
            f"Selected: {prefix}{config.display_name(trace.graph.name)}")
    if final:
        lines.append(f"Final path: {config.display_name(final)}")
    if trace.steps:
        lines.append("Steps: " + " > ".join(s.node for s in trace.steps))
    for item in trace.escalations:
        lines.append(f"Escalation {item['n']}: {item['reason']} -> "
                     f"{item['action']}")
    for name, check in trace.checks.items():
        lines.append(f"Check {name}: {check.status}")
    if trace.reliability is not None:
        lines.append(describe_reliability(trace.reliability))
    if trace.high_risk_outcome:
        lines.append(f"High-risk outcome: {trace.high_risk_outcome}")
    return "\n".join(lines)


# ===================================================================
# 13. Evaluation-only baselines. NOT for the application.
# ===================================================================
def run_baseline(query: config.Query, components: Components,
                 graph_name: str,
                 expect: AnswerExpectation = AnswerExpectation()
                 ) -> config.Trace:
    """Run ONE fixed graph once, for baselines and calibration.

    No escalation, no query rewrite, no reliability lookup and no time
    limit, so the steps do not depend on timing or on reliability.json.
    The status is never ACCEPTED. The risk gate still runs: a high-risk
    question always ends in HUMAN_REVIEW, and is recorded as "bypassed"
    when the fixed graph is not the Safe graph.

    Refuses to run unless config.BASELINE_MODE_ENABLED is True."""
    if config.BASELINE_MODE_ENABLED is not True:
        raise RuntimeError("baseline mode is for evaluation only and "
                           "is switched off")
    if graph_name not in config.GRAPH_STEPS or "vision" in graph_name:
        raise ValueError(f"unknown baseline graph: {graph_name!r}")
    started = time.perf_counter()
    trace = _new_trace(query)
    events = EventSink(log=trace.events)
    execution: Optional[Execution] = None
    high = False
    asked, image_outcome, is_image = query, None, False
    if components.image_reader is not None and router.usable_image(query):
        asked, image_outcome = _read_image(query, components, trace)
        is_image = True
    try:
        if image_outcome is not None:
            raise _StopBeforeRouting
        routed = router.route_with_explanation(
            asked, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity,
            rules_floor=True)
        if is_image:
            routed = _image_decision(routed, asked.text, components)
            routed = dataclasses.replace(routed, decision=dataclasses.replace(
                routed.decision, modality="image"))
    except _StopBeforeRouting:
        outcome = image_outcome
    except router.UnsupportedInputError as exc:
        outcome = Outcome("UNSUPPORTED_INPUT", exc.reason)
    except Exception as exc:  # noqa: BLE001 - fail closed
        outcome = Outcome(ERROR, f"routing_error:{type(exc).__name__}")
    else:
        high = routed.decision.risk == "high"
        profile = config.PROFILES[config.DEFAULT_PROFILE]
        graph = config.Graph(
            graph_name, list(config.GRAPH_STEPS[graph_name]),
            profile["top_k"], 0, profile["max_calls"], math.inf,
            "baseline", nodes=router.build_nodes(
                config.GRAPH_STEPS[graph_name]))
        trace.decision, trace.graph = routed.decision, graph
        trace.steps.append(config.Step(node="route",
                                       detail=routed.explain()))
        _announce(events, trace)
        state = State.from_graph(graph, asked.text.strip())
        execution = Execution(components, graph, asked, trace, expect, events)
        if is_image:            # the reading spends the same call budget
            execution.calls = trace.totals["image"]["calls"]
        status = REVIEW if high else UNVERIFIED
        try:
            _, checks = execution.attempt(state)
            _record_failures(trace, checks, state.graph_name,
                             execution.attempt_no)
            reason = ("baseline_check_failed" if failed_checks(checks)
                      else "baseline_checks_passed")
        except BudgetExceeded as exc:
            trace.totals["stop_kind"] = _failure_kind(exc)
            reason = exc.reason
        except llm_client.LLMBlockedError as exc:
            trace.totals["stop_kind"] = _failure_kind(exc)
            status, reason = ERROR, f"llm_blocked:{exc.reason}"
        except llm_client.LLMError as exc:
            trace.totals["stop_kind"] = _failure_kind(exc)
            status, reason = ERROR, "llm_error"
        except Exception as exc:  # noqa: BLE001 - fail closed
            trace.totals["stop_kind"] = _failure_kind(exc)
            status, reason = ERROR, f"internal_error:{type(exc).__name__}"
        if high:
            status = REVIEW
            trace.high_risk_outcome = (
                "flagged" if graph_name == "safe" else "bypassed")
        outcome = Outcome(status, reason, state)
    return _finish(trace, outcome, execution, components, started,
                   "baseline", events)


# ===================================================================
# 14. Calibration collection. NOT for the application.
# ===================================================================
def leave_one_out(outcomes: list, item_id: str, graph: str,
                  actions: tuple = ()) -> config.Reliability:
    """Reliability from (item_id, group, correct) rows, never counting
    the item whose path is being decided."""
    group = reliability_group(graph, actions)
    rows = [correct for other, name, correct in outcomes
            if name == group and other != item_id]
    k, n = sum(bool(c) for c in rows), len(rows)
    if n < config.MIN_GROUP_N:
        return config.Reliability(group=group, k=k, n=n)
    low, high = wilson(k, n)
    return config.Reliability(group=group, k=k, n=n, rate=k / n,
                              wilson_lo=low, wilson_hi=high,
                              sufficient=True)


def run_calibration(query: config.Query, components: Components,
                    first_attempts: list,
                    expect: AnswerExpectation = AnswerExpectation()
                    ) -> tuple[config.Trace, list[dict]]:
    """Follow the normal escalation path for one calibration item and
    record the answer at EVERY stage where all checks pass.

    first_attempts holds graded first-attempt rows (item_id, group,
    correct); the item's own row is left out. The trace is never
    ACCEPTED, and a high-risk item always ends in HUMAN_REVIEW.
    Refuses to run unless config.CALIBRATION_MODE_ENABLED is True."""
    if config.CALIBRATION_MODE_ENABLED is not True:
        raise RuntimeError("calibration mode is switched off")
    started = time.perf_counter()
    trace = _new_trace(query)
    events = EventSink(log=trace.events)
    stages: list[dict] = []
    execution: Optional[Execution] = None
    try:
        routed = router.route_with_explanation(
            query, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity,
            rules_floor=True)
        graph = router.compose(routed.decision, config.DEFAULT_PROFILE)
    except router.UnsupportedInputError as exc:
        outcome = Outcome("UNSUPPORTED_INPUT", exc.reason)
    except Exception as exc:  # noqa: BLE001 - fail closed
        outcome = Outcome(ERROR, f"routing_error:{type(exc).__name__}")
    else:
        trace.decision, trace.graph = routed.decision, graph
        trace.steps.append(config.Step(node="route",
                                       detail=routed.explain()))
        _announce(events, trace)
        state = State.from_graph(graph, query.text.strip())
        execution = Execution(components, graph, query, trace, expect, events)
        execution.lookup = lambda name, actions: leave_one_out(
            first_attempts, query.id, name, actions)
        execution.observe = lambda name, actions: stages.append({
            "item_id": query.id,
            "group": reliability_group(name, actions),
            "escalated": bool(actions),
            "answer": trace.answer, "statement": trace.statement})
        outcome = _drive(execution, state,
                         routed.decision.reasoning == "multi")
        if outcome.state is None:
            outcome.state = state
        if outcome.state.high_risk:
            outcome = Outcome(REVIEW, outcome.reason, outcome.state)
            trace.high_risk_outcome = "flagged"
        elif outcome.status == ACCEPTED:
            outcome = Outcome(UNVERIFIED, "calibration_run", outcome.state)
    return (_finish(trace, outcome, execution, components, started,
                    "calibration", events), stages)


# ===================================================================
# 15. Live demonstration mode (used by app.py --live only)
# ===================================================================
def start_live_session() -> None:
    """Allow live calls in THIS process only. No file is changed."""
    config.LIVE_CALLS_ENABLED = True
    config.APPROVED_LIVE_MODELS = config.LIVE_DEMO_MODELS
    config.DAILY_CALL_CAP = config.LIVE_DEMO_DAILY_CAP
    config.THINKING_LEVEL = config.LIVE_DEMO_THINKING_LEVEL
    config.LIVE_ATTEMPT_LIMITS = {
        config.MODELS[key]: attempts
        for key, attempts in config.LIVE_DEMO_ATTEMPT_LIMITS.items()}
    config.LIVE_ATTEMPT_TOTAL = config.LIVE_DEMO_ATTEMPT_TOTAL


_BLOCKED = {
    llm_client.LIVE_DISABLED: "Live calls are switched off.",
    llm_client.MODEL_NOT_ALLOWED:
        "This step needs a model that is not approved.",
    llm_client.CAP_UNSET: "The daily call cap is not set.",
    llm_client.CAP_REACHED: "The daily call cap is reached.",
    llm_client.EXPERIMENT_CAP: "The approved experimental calls are used up.",
    llm_client.QUOTA_STOPPED:
        "Live calls stopped after a quota, billing or access error.",
}
_HTTP = {400: "Google rejected the request.",
         401: "Google rejected the API key.",
         403: "Google refused access.",
         404: "The model was not found.",
         429: "Rate limit or free quota reached."}


def describe_llm_problem(exc: Exception) -> str:
    """Fixed wording only. Error text is read, never shown."""
    if isinstance(exc, llm_client.LLMBlockedError):
        return _BLOCKED.get(exc.reason, "A safeguard blocked the call.")
    if isinstance(exc, llm_client.LLMBudgetError):
        return "Stopped by this request's time or call limit."
    text = str(exc)
    found = re.search(r"Gemini HTTP (\d{3})", text)
    if found:
        code = int(found.group(1))
        other = ("Google had a server error." if code >= 500
                 else "Gemini refused the request.")
        return f"{_HTTP.get(code, other)} (HTTP {code})"
    for mark, message in (
            ("time limit", "Gemini did not reply in time."),
            ("network error", "The network connection failed."),
            ("GEMINI_API_KEY", "No API key was found in .env."),
            ("not complete", "Gemini's reply was cut off or withheld."),
            ("no text", "Gemini's reply was empty.")):
        if mark in text:
            return message
    return "The model call failed."


class LiveLLM:
    """LLMClient plus a note of what went wrong, for the screen."""

    def __init__(self, inner: Optional[LLM] = None):
        self.inner = inner or llm_client.LLMClient()
        self.problem: Optional[str] = None

    def call(self, model_key: str, prompt: str, **kwargs):
        try:
            return self.inner.call(model_key, prompt, **kwargs)
        except Exception as exc:
            self.problem = describe_llm_problem(exc)
            raise

    def __getattr__(self, name: str):  # attempt_log, log_trace, provenance
        return getattr(self.inner, name)
