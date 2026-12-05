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
import dataclasses
import hashlib
import inspect
import json
import math
import numbers
import operator
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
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
                 folder: Any = None):
        self._loader = loader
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
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if self.load_error is None:
                try:
                    self._model = self._load()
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


def check_nli(statement: Optional[str], passages: list,
              scorer: Optional[NLIScorer]) -> config.CheckResult:
    """Every claim must be entailed and none contradicted. A missing
    scorer, statement or passage is a FAIL, never "n/a", so an unchecked
    answer cannot be accepted. A scorer that fails or returns anything but
    probabilities makes the check "unavailable"."""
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
    try:
        for claim in claims:
            pairs = [_probabilities(scorer(w["text"], claim))
                     for w in windows]
            if any(p is None for p in pairs):
                return fail("unavailable", "the evidence model returned "
                            "invalid output", error="invalid_output")
            against = max(range(len(pairs)), key=lambda i: pairs[i][0])
            support = max(range(len(pairs)), key=lambda i: pairs[i][1])
            contradiction, entailment = pairs[against][0], pairs[support][1]
            scored.append({
                "claim": claim, "contradiction": contradiction,
                "entailment": entailment,
                # From the window that supports the claim best.
                "neutral": pairs[support][2],
                "label": _claim_label(contradiction, entailment),
                # One window supports it and one contradicts it. This
                # does not say which is right, so it still cannot pass.
                "conflicting_evidence": (
                    contradiction >= config.NLI_CONTRA
                    and entailment >= config.NLI_ENTAIL),
                "entailment_window": support,
                "contradiction_window": against})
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
    return _result("nli", PASS, **detail)


# ===================================================================
# 8. One attempt at a graph, with budgets
# ===================================================================
class BudgetExceeded(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason          # budget_calls, budget_time, ...


class ComponentError(Exception):
    """A needed component is missing or failed."""


@dataclass
class State:
    """What the next attempt will use."""
    use_retrieval: bool
    model: str                 # "small" or "large"
    use_verifier: bool
    top_k: int
    high_risk: bool
    search_text: str

    @classmethod
    def from_graph(cls, graph: config.Graph, text: str) -> "State":
        return cls(
            use_retrieval="retrieve" in graph.steps,
            model="large" if "llm_large" in graph.steps else "small",
            use_verifier="verify" in graph.steps, top_k=graph.top_k,
            high_risk=graph.name == "safe", search_text=text)

    @property
    def graph_name(self) -> str:
        """The reliability group of the path actually being run: the
        retrieval and model used for the final answer. High risk is
        always "safe". A verifier added to a low-risk answer does not
        change the group: "safe" was measured on high-risk questions."""
        if self.high_risk:
            return "safe"
        if self.use_retrieval:
            return "grounded_reason" if self.model == "large" else "grounded"
        return "reason" if self.model == "large" else "fast"


def _fill(template: str, **values: str) -> str:
    """Replace {name} placeholders in ONE pass, so braces inside a
    question or passage are never expanded."""
    return re.sub(r"\{(instruction|passages|question|answer)\}",
                  lambda m: values.get(m.group(1), m.group(0)), template)


def _template(name: str) -> tuple[str, str]:
    path = config.PROMPTS_DIR / f"{name}.txt"
    return (path.read_text(encoding="utf-8"),
            llm_client.prompt_file_hash(path))


class Execution:
    """The steps, counters and limits of ONE request."""

    def __init__(self, components: Components, graph: config.Graph,
                 query: config.Query, trace: config.Trace,
                 expect: AnswerExpectation):
        self.c, self.graph, self.query = components, graph, query
        self.trace, self.expect = trace, expect
        self.started = components.clock()
        self.calls = 0
        self.verifier_calls = 0
        self.passages: list = []
        self.sent: set = set()      # prompts already sent
        # Set only by run_calibration (leave-one-out and recording).
        self.lookup: Optional[Callable] = None
        self.observe: Optional[Callable] = None

    # ---------------------------------------------------- budgets
    def _guard(self, model_call: bool = False) -> None:
        if self.c.clock() - self.started >= self.graph.max_seconds:
            raise BudgetExceeded("budget_time")
        if len(self.trace.steps) >= config.MAX_EXECUTION_STEPS:
            raise BudgetExceeded("budget_steps")
        if model_call and self.calls >= self.graph.max_calls:
            raise BudgetExceeded("budget_calls")

    def _api_retries(self) -> int:
        log = getattr(self.c.llm, "attempt_log", None)
        if log is None:
            return 0
        return sum(a["kind"] == "retry" for a in log()
                   if a["request_id"] == self.trace.request_id)

    # ---------------------------------------------------- nodes
    def llm(self, model_key: str, prompt: str, template_hash: str,
            node: str = "llm", max_key: str = "answer") -> str:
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

    def retrieve(self, text: str, k: int) -> list:
        self._guard()
        if self.c.retriever is None:
            raise ComponentError("retriever_unavailable")
        start = time.perf_counter()
        passages = list(self.c.retriever(text, k))[:k]
        self.trace.steps.append(config.Step(
            node="retrieve", ms=(time.perf_counter() - start) * 1000.0,
            detail={"top_k": k, "ids": [p.id for p in passages],
                    "scores": [p.score for p in passages]}))
        return passages

    def _passage_block(self) -> str:
        if not self.passages:
            return "(none)"
        return "\n".join(f"[{p.id}] {p.text}" for p in self.passages)

    def answer(self, state: State, instruction: str = "") -> Optional[str]:
        """Retrieve if needed and ask the model. None means this exact
        call was already made, so it is not repeated."""
        if state.use_retrieval:
            self.passages = self.retrieve(state.search_text, state.top_k)
        else:
            self.passages = []
        template, digest = _template("answer")
        prompt = _fill(template, instruction=instruction,
                       passages=self._passage_block(),
                       question=self.query.text)
        if (state.model, prompt) in self.sent:
            return None
        self.sent.add((state.model, prompt))
        return self.llm(state.model, prompt, digest)

    # ---------------------------------------------------- checks
    def local_checks(self, state: State, answer: str) -> dict:
        expect = dataclasses.replace(
            self.expect,
            statement=self.expect.statement or state.use_retrieval)
        checks = run_local_checks(answer, expect, self.query.text)
        if state.use_retrieval:
            self._guard()
            start = time.perf_counter()
            result = check_nli(parse_template(answer).statement,
                               self.passages, self.c.nli)
            record = {"result": result.status,
                      "code": result.detail.get("code")}
            # Kept on the step too, so an earlier attempt is not lost
            # when its check result is replaced.
            if result.reason:
                record["reason"] = result.reason
            record.update({k: result.detail[k] for k in ("claims", "windows")
                           if k in result.detail})
            self.trace.steps.append(config.Step(
                node="nli", ms=(time.perf_counter() - start) * 1000.0,
                detail=record))
        else:
            result = _result("nli", NA, reason="no retrieval")
        checks["nli"] = result
        checks["verifier"] = _result("verifier", NA, reason="not run")
        return checks

    def verify(self, answer: str) -> config.CheckResult:
        """One review, plus one re-ask if the JSON is unreadable."""
        if self.c.verifier is None:
            return _result("verifier", FAIL, "unavailable",
                           "no verifier is available")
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
        result.detail["kind"] = self.c.verifier.kind
        return result

    def attempt(self, state: State, instruction: str = ""
                ) -> Optional[tuple[str, dict]]:
        """Answer once and run the checks that apply. The verifier runs
        only after every other check passes."""
        answer = self.answer(state, instruction)
        if answer is None:
            return None
        self.trace.checks = {}      # never keep an older answer's checks
        self.trace.answer = parse_template(answer).answer
        self.trace.statement = parse_template(answer).statement
        checks = self.local_checks(state, answer)
        self.trace.checks = checks
        if state.use_verifier and not failed_checks(checks):
            checks["verifier"] = self.verify(answer)
        return answer, checks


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
    if reliability.k / reliability.n >= bar:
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
                 "unavailable": "nli_unavailable"}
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
    if failure in used or failure in ("verifier", "nli_unavailable"):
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
                     graph_name: str) -> None:
    for name, result in checks.items():
        if result.status == FAIL:
            trace.totals["failures"].append({
                "graph": graph_name, "check": name,
                "code": result.detail.get("code"),
                "reason": result.reason})


def _evidence_ready(c: Components) -> bool:
    """A scorer that already failed to load cannot add a check."""
    return c.nli is not None and getattr(c.nli, "load_error", None) is None


def _stronger_available(state: State, c: Components) -> bool:
    if not state.use_retrieval:
        return c.retriever is not None and _evidence_ready(c)
    return not state.use_verifier and c.verifier is not None


def _drive(run: Execution, state: State,
           multi_step: bool) -> Outcome:
    """Attempt, check, decide, escalate, until a status is reached."""
    c, trace, graph = run.c, run.trace, run.graph
    used: set = set()
    contradiction = False
    current = state

    def stop(status: str, reason: str) -> Outcome:
        # An unresolved contradiction always needs a person (spec 6.5).
        if contradiction and status != ACCEPTED:
            return Outcome(REVIEW, reason, current)
        return Outcome(status, reason, current)

    def failed_status() -> str:
        return REVIEW if current.high_risk else UNVERIFIED

    def log_escalation(failure: str, action: str, checks: Mapping) -> None:
        trace.escalations.append({
            "n": len(trace.escalations) + 1, "reason": failure,
            "action": action,
            "checks_before": {k: v.status for k, v in checks.items()}})

    try:
        _, checks = run.attempt(current)
        while True:
            _record_failures(trace, checks, current.graph_name)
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
                    return stop(REVIEW, "verifier_" +
                                str(verdict.detail.get("code")))
                if len(trace.escalations) >= graph.max_escalations:
                    return stop(failed_status(), "escalation_limit")
                score = None
                if failure == "format_not_found" and not (
                        current.use_retrieval) and c.retriever:
                    if config.RETRIEVAL_CUTOFF is not None:
                        found = run.retrieve(current.search_text,
                                             current.top_k)
                        score = max((p.score for p in found), default=None)
                plan = next_escalation(
                    failure, current, checks, used,
                    c.retriever is not None and _evidence_ready(c), score)
                if plan is None:
                    return stop(failed_status(), f"no_step_for_{failure}")
                used.add(failure)
                log_escalation(failure, plan.action, checks)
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
                    used.add("second_attempt")
                    log_escalation("multi_step_without_tags",
                                   "different_method_attempt", checks)
                    first = _final_value(trace.answer)
                    result = run.attempt(current, _SECOND_METHOD)
                    if result is None:
                        return stop(failed_status(), "no_new_step")
                    _, checks = result
                    if _final_value(trace.answer) != first:
                        return stop(failed_status(), "answers_differ")
                    continue
                reason = ("below_bar" if reliability.sufficient
                          else "insufficient_data")
                if not current.use_retrieval:
                    log_escalation(reason, "add_retrieval_and_nli", checks)
                    current = dataclasses.replace(current,
                                                  use_retrieval=True)
                    result = run.attempt(current, "Use only the passages.")
                    if result is None:
                        return stop(failed_status(), "no_new_step")
                    _, checks = result
                else:
                    log_escalation(reason, "add_verifier", checks)
                    current = dataclasses.replace(current,
                                                  use_verifier=True)
                    # Same answer, one more check.
                    last = f"ANSWER: {trace.answer}\nSTATEMENT: " \
                           f"{trace.statement}"
                    checks = dict(checks, verifier=run.verify(last))
                    trace.checks = checks
                continue

            if choice == ACCEPTED:
                return stop(ACCEPTED, "checks_passed_and_reliable")
            reason = ("below_bar" if reliability.sufficient
                      else "insufficient_data")
            return stop(choice, reason)
    except BudgetExceeded as exc:
        return stop(failed_status(), exc.reason)
    except llm_client.LLMBlockedError as exc:
        return stop(ERROR, f"llm_blocked:{exc.reason}")
    except llm_client.LLMError:
        return stop(ERROR, "llm_error")
    except ComponentError as exc:
        return stop(ERROR, str(exc))
    except Exception as exc:  # noqa: BLE001 - fail closed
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


def _finish(trace: config.Trace, outcome: Outcome,
            execution: Optional[Execution], components: Components,
            started: float, mode: str) -> config.Trace:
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
        "escalations": len(trace.escalations),
        "shadow_usd": sum(s.shadow_usd for s in llm_steps),
        "ms": (time.perf_counter() - started) * 1000.0})
    _count_attempts(trace, components.llm)       # before the one save
    trace.totals["trace_saved"] = save_trace(trace, components.llm)
    return trace


def run(query: config.Query, components: Components,
        profile: str = config.DEFAULT_PROFILE,
        table: Optional[Mapping] = None,
        expect: AnswerExpectation = AnswerExpectation()) -> config.Trace:
    """Route, compose, execute, check, decide, escalate. Always returns
    a Trace with a terminal status."""
    started = time.perf_counter()
    trace = config.Trace(request_id=uuid.uuid4().hex, query=query)
    trace.totals = {"failures": []}
    execution: Optional[Execution] = None
    try:
        routed = router.route_with_explanation(
            query, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity)
        graph = router.compose(routed.decision, profile, table)
    except router.UnsupportedInputError as exc:
        outcome = Outcome("UNSUPPORTED_INPUT", exc.reason)
    except Exception as exc:  # noqa: BLE001 - fail closed
        outcome = Outcome(ERROR, f"routing_error:{type(exc).__name__}")
    else:
        trace.decision, trace.graph = routed.decision, graph
        trace.steps.append(config.Step(node="route",
                                       detail=routed.explain()))
        state = State.from_graph(graph, query.text.strip())
        execution = Execution(components, graph, query, trace, expect)
        outcome = _drive(execution, state,
                         routed.decision.reasoning == "multi")
        if outcome.state is None:
            outcome.state = state
        outcome = _enforce_high_risk(outcome, trace.checks, components)

    return _finish(trace, outcome, execution, components, started,
                   "normal")


def describe_trace(trace: config.Trace) -> str:
    """A short text view of a trace, using display names. It leaves out
    the question and the answer."""
    final = trace.totals.get("final_graph")
    lines = [f"Status: {trace.status} ({trace.totals.get('reason')})"]
    if trace.graph is not None:
        lines.append(
            f"Selected: {config.display_name(trace.graph.name)}")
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
    trace = config.Trace(request_id=uuid.uuid4().hex, query=query)
    trace.totals = {"failures": []}
    execution: Optional[Execution] = None
    high = False
    try:
        routed = router.route_with_explanation(
            query, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity)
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
            "baseline")
        trace.decision, trace.graph = routed.decision, graph
        trace.steps.append(config.Step(node="route",
                                       detail=routed.explain()))
        state = State.from_graph(graph, query.text.strip())
        execution = Execution(components, graph, query, trace, expect)
        status = REVIEW if high else UNVERIFIED
        try:
            _, checks = execution.attempt(state)
            _record_failures(trace, checks, state.graph_name)
            reason = ("baseline_check_failed" if failed_checks(checks)
                      else "baseline_checks_passed")
        except BudgetExceeded as exc:
            reason = exc.reason
        except llm_client.LLMBlockedError as exc:
            status, reason = ERROR, f"llm_blocked:{exc.reason}"
        except llm_client.LLMError:
            status, reason = ERROR, "llm_error"
        except Exception as exc:  # noqa: BLE001 - fail closed
            status, reason = ERROR, f"internal_error:{type(exc).__name__}"
        if high:
            status = REVIEW
            trace.high_risk_outcome = (
                "flagged" if graph_name == "safe" else "bypassed")
        outcome = Outcome(status, reason, state)
    return _finish(trace, outcome, execution, components, started,
                   "baseline")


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
    trace = config.Trace(request_id=uuid.uuid4().hex, query=query)
    trace.totals = {"failures": []}
    stages: list[dict] = []
    execution: Optional[Execution] = None
    try:
        routed = router.route_with_explanation(
            query, components.reasoning_estimator,
            components.retrieval_estimator, components.similarity)
        graph = router.compose(routed.decision, config.DEFAULT_PROFILE)
    except router.UnsupportedInputError as exc:
        outcome = Outcome("UNSUPPORTED_INPUT", exc.reason)
    except Exception as exc:  # noqa: BLE001 - fail closed
        outcome = Outcome(ERROR, f"routing_error:{type(exc).__name__}")
    else:
        trace.decision, trace.graph = routed.decision, graph
        trace.steps.append(config.Step(node="route",
                                       detail=routed.explain()))
        state = State.from_graph(graph, query.text.strip())
        execution = Execution(components, graph, query, trace, expect)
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
                    "calibration"), stages)


# ===================================================================
# 15. Live demonstration mode (used by app.py --live only)
# ===================================================================
def start_live_session() -> None:
    """Allow live calls in THIS process only. No file is changed."""
    config.LIVE_CALLS_ENABLED = True
    config.APPROVED_LIVE_MODELS = config.LIVE_DEMO_MODELS
    config.DAILY_CALL_CAP = config.LIVE_DEMO_DAILY_CAP
    config.THINKING_LEVEL = config.LIVE_DEMO_THINKING_LEVEL


_BLOCKED = {
    llm_client.LIVE_DISABLED: "Live calls are switched off.",
    llm_client.MODEL_NOT_ALLOWED:
        "This step needs a model that is not approved.",
    llm_client.CAP_UNSET: "The daily call cap is not set.",
    llm_client.CAP_REACHED: "The daily call cap is reached.",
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
