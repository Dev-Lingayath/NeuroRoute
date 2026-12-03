"""llm_client.py - the ONLY file that is allowed to talk to Gemini.

Beginner note: every model call goes through LLMClient.call(). Before
any API request can happen, the call must pass these safeguards, in
this order:

  0. CACHE FIRST: an identical earlier call is replayed from the
     cache. A replay never touches the network and never counts
     towards the daily cap.
  1. LIVE SWITCH: config.LIVE_CALLS_ENABLED must be True (default
     False).
  2. ALLOW-LIST: the model ID must be in config.APPROVED_LIVE_MODELS
     (default: empty).
  3. DAILY CAP: config.DAILY_CALL_CAP must be set (default None =
     blocked), and today's attempts must be below it. The count lives
     in SQLite and is updated inside one locked transaction, so
     threads and processes cannot slip past it.
  4. THROTTLE: a minimum gap between live attempts, logged separately
     from retries and escalations.

HOW THE SAFEGUARDS ARE ENFORCED (design rule): LLMClient() takes NO
arguments. The switch, the allow-list, the cap, the throttle, the
model IDs, the prices and the database paths are all read from
config.py at the moment of each call. Application code therefore has
no parameter it could use to loosen a safeguard or to point the cap
counter at a fresh database. The three "test seams" near the top of
this file (_make_backend, _now, _sleep) only swap the network backend
and the clock. They sit BEFORE the safeguards, so replacing them can
never switch a safeguard off.

The API key is read only from the environment at the moment of a live
call, is never logged, and is scrubbed from any error text. This file
never opens .env. In Phase 3a the real Gemini backend is deliberately
NOT written yet.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Protocol
from zoneinfo import ZoneInfo

import config

# Reason codes for blocked calls.
LIVE_DISABLED = "LIVE_DISABLED"
MODEL_NOT_ALLOWED = "MODEL_NOT_ALLOWED"
CAP_UNSET = "CAP_UNSET"
CAP_REACHED = "CAP_REACHED"


class LLMError(Exception):
    """Any problem with a model call."""


class LLMBlockedError(LLMError):
    """A safeguard refused the call. Nothing was sent to the API."""

    def __init__(self, reason: str, message: str):
        super().__init__(f"[{reason}] {message}")
        self.reason = reason


class TransientLLMError(LLMError):
    """A retryable failure: HTTP 429, 5xx or a timeout."""


class LLMBudgetError(LLMError):
    """The caller's own limit stopped a retry or a wait."""

    def __init__(self, reason: str):
        super().__init__(f"request limit reached: {reason}")
        self.reason = reason          # budget_calls or budget_time


@dataclass
class BackendResult:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_thinking: int = 0


class Backend(Protocol):
    def generate(self, *, model_id: str, prompt: str,
                 image_path: Optional[str], max_tokens: int,
                 temperature: float,
                 thinking_budget: Optional[int]) -> BackendResult: ...


class GeminiBackend:
    """Placeholder for the real Gemini call. NOT built in Phase 3a.

    It is written only after the author approves the models and checks
    the free-tier limits, and after the google-genai call syntax
    (including the thinking-budget parameter, spec [TO VERIFY]) is
    confirmed from the official docs.
    """

    def generate(self, **_kwargs: Any) -> BackendResult:
        raise LLMError(
            "The live Gemini backend is not implemented yet.")


# -------------------------------------------------------------------
# Test seams. Production uses the real ones below. Tests replace them
# with fakes (using pytest's monkeypatch, which undoes the change after
# each test). They cover ONLY the backend and the clock. They cannot
# loosen a safeguard, because every safeguard is read from config.py
# and is checked after these seams are used.
# -------------------------------------------------------------------
def _make_backend() -> Backend:
    return GeminiBackend()


_now = time.time
_sleep = time.sleep


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
_KEY_SHAPE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


# Shapes that are almost certainly credentials.
_STRONG_SECRETS = tuple(re.compile(p, re.IGNORECASE | re.DOTALL) for p in (
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END[A-Z ]*-----|$)",
    r"\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}",
    r"\bsk-[A-Za-z0-9_\-]{16,}", r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bhf_[A-Za-z0-9]{20,}", r"\bAKIA[0-9A-Z]{16}\b",
    # "password=Abc123": the value must contain a digit.
    r"\b(?:password|passwd|pwd|api[_ \-]?key|secret|token)\b"
    r"[\"']?(?:\s+is\s+|\s*[=:]\s*)[\"']?(?=[^\s\"',;]*\d)[^\s\"',;]{4,}"))
# Looser: also catches ordinary words. Used only for logs and traces.
_LOOSE_SECRET = re.compile(
    r"\b(?:password|passwd|pwd|api[_ \-]?key|secret|token)\b"
    r"[\"']?(?:\s+is\s+|\s*[=:]\s*)[\"']?[^\s\"',;]+", re.IGNORECASE)


def looks_sensitive(text: str) -> bool:
    """True if the text holds the API key or a likely credential."""
    key = os.environ.get("GEMINI_API_KEY")
    if key and key in text:
        return True
    return bool(_KEY_SHAPE.search(text)) or any(
        p.search(text) for p in _STRONG_SECRETS)


def redact(text: str) -> str:
    """Remove the API key (if set) and things that look like
    credentials. Best effort: not every secret can be recognised."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        text = text.replace(key, "[REDACTED]")
    text = _KEY_SHAPE.sub("[REDACTED]", text)
    for pattern in _STRONG_SECRETS + (_LOOSE_SECRET,):
        text = pattern.sub("[REDACTED]", text)
    return text


def pacific_day(epoch_s: float) -> str:
    """The quota day (midnight Pacific rollover) an instant falls in."""
    tz = ZoneInfo(config.RATE_LIMIT_TIMEZONE)
    return datetime.fromtimestamp(epoch_s, tz).strftime("%Y-%m-%d")


def shadow_cost(model_id: str, tin: int, tout: int, tthink: int,
                prices: Optional[dict] = None) -> float:
    """List-price cost in USD. Thinking tokens are billed as output."""
    table = config.PRICES if prices is None else prices
    if model_id not in table:
        raise LLMError(f"No price entry for model '{model_id}'.")
    p = table[model_id]
    return (tin * p["in"] + (tout + tthink) * p["out"]) / 1_000_000


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_file_hash(path: Path) -> str:
    """SHA-256 of a prompt template file. Pass it as prompt_version so
    that editing a template can never replay an answer made with the
    old one."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# How long one caller waits for another caller's database lock before
# giving up. If it gives up, NO API call is made (the cap fails closed).
_BUSY_TIMEOUT_S = 30.0


def _connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: we start transactions ourselves, using
    # BEGIN IMMEDIATE.
    return sqlite3.connect(path, timeout=_BUSY_TIMEOUT_S,
                           isolation_level=None)


_CALLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL, scheduled_ts REAL NOT NULL,
    wait_s REAL NOT NULL, kind TEXT NOT NULL,
    model_id TEXT, request_id TEXT);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL,
    request_id TEXT, model TEXT, prompt_hash TEXT, cached INTEGER,
    tokens_in INTEGER, tokens_out INTEGER, tokens_thinking INTEGER,
    ms REAL, shadow_usd REAL, error TEXT);
CREATE TABLE IF NOT EXISTS traces (
    id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT,
    timestamp REAL, trace_json TEXT);
"""
_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY, model_id TEXT, response_text TEXT,
    tokens_in INTEGER, tokens_out INTEGER, tokens_thinking INTEGER,
    ms REAL, created REAL);
"""


class LLMClient:
    """Cache-first, safeguarded gateway to the language models.

    Takes no arguments on purpose: every setting comes from config.py.
    """

    provenance = {"name": "LLMClient"}     # for record provenance

    def __init__(self) -> None:
        self._backend: Backend = _make_backend()
        self._cache_path = Path(config.CACHE_DB_PATH)
        self._calls_path = Path(config.CALLS_DB_PATH)
        with closing(_connect(self._calls_path)) as conn:
            conn.executescript(_CALLS_SCHEMA)
        with closing(_connect(self._cache_path)) as conn:
            conn.executescript(_CACHE_SCHEMA)

    # ---------------------------------------------------------- call
    def call(self, model_key: str, prompt: str,
             image_path: Optional[str] = None,
             max_tokens: int = config.MAX_TOKENS["answer"],
             request_id: str = "",
             prompt_version: Optional[str] = None,
             max_attempts: Optional[int] = None,
             time_left_s: Optional[float] = None
             ) -> tuple[str, config.Step]:
        """Return (answer_text, Step); replay from cache if possible.

        max_attempts and time_left_s can only TIGHTEN the limits.

        A call whose prompt or reply looks like it holds a credential is
        not cached, so repeating it costs another API call."""
        model_id = config.MODELS[model_key]
        prompt_hash = _sha256(prompt)
        key = self.cache_key(model_key, prompt, image_path, max_tokens,
                             prompt_version)

        hit = self._cache_get(key)                   # safeguard 0
        if hit is not None:
            step = self._make_step(
                model_id, model_key, prompt_version, True,
                hit["tokens_in"], hit["tokens_out"],
                hit["tokens_thinking"], hit["ms"])
            self._log(request_id, model_id, prompt_hash, step, None)
            return hit["text"], step

        try:
            # Safeguards 1-4 are all inside _live_call.
            result, ms = self._live_call(model_id, prompt, image_path,
                                         max_tokens, request_id,
                                         max_attempts, time_left_s)
        except LLMError as exc:
            try:
                self._log(request_id, model_id, prompt_hash,
                          config.Step(node="llm", model=model_id),
                          redact(str(exc)))
            except sqlite3.Error:
                pass  # a failed audit write must never hide the error
            raise
        sensitive = looks_sensitive(prompt) or looks_sensitive(result.text)
        if not sensitive:
            self._cache_put(key, model_id, result, ms)
        step = self._make_step(
            model_id, model_key, prompt_version, False,
            result.tokens_in, result.tokens_out,
            result.tokens_thinking, ms)
        if sensitive:
            step.detail["cache"] = "skipped_sensitive"
        self._log(request_id, model_id, prompt_hash, step, None)
        return result.text, step

    # ----------------------------------------------------- safeguards
    def _require_live_allowed(self, model_id: str) -> None:
        """Safeguards 1 to 3a, read fresh from config.py every time."""
        if not config.LIVE_CALLS_ENABLED:
            raise LLMBlockedError(LIVE_DISABLED,
                                  "Live API calls are switched off.")
        if model_id not in config.APPROVED_LIVE_MODELS:
            raise LLMBlockedError(
                MODEL_NOT_ALLOWED,
                f"Model '{model_id}' is not on the approved list.")
        if config.DAILY_CALL_CAP is None:
            raise LLMBlockedError(CAP_UNSET,
                                  "The daily call cap is not set.")

    def _reserve_attempt(self, kind: str, model_id: str,
                         request_id: str) -> float:
        """Atomically claim one API attempt and schedule it. Returns
        the seconds to wait first. This single locked transaction is
        what makes the cap and the throttle safe against concurrent
        callers."""
        cap = config.DAILY_CALL_CAP
        if cap is None:
            raise LLMBlockedError(CAP_UNSET,
                                  "The daily call cap is not set.")
        interval = config.MIN_REQUEST_INTERVAL_S
        now = _now()
        day = pacific_day(now)
        try:
            with closing(_connect(self._calls_path)) as conn:
                # BEGIN IMMEDIATE takes SQLite's write lock NOW. Any
                # other caller (thread or program) that tries the same
                # waits here until we COMMIT or ROLLBACK. So "count,
                # check, record" below is one uninterrupted step.
                conn.execute("BEGIN IMMEDIATE")
                try:
                    used = conn.execute(
                        "SELECT COUNT(*) FROM api_attempts"
                        " WHERE day = ?", (day,)).fetchone()[0]
                    if used >= cap:
                        raise LLMBlockedError(
                            CAP_REACHED,
                            f"Daily cap of {cap} "
                            "attempts is reached.")
                    last = conn.execute(
                        "SELECT MAX(scheduled_ts) FROM api_attempts"
                    ).fetchone()[0]
                    scheduled = (
                        now if last is None
                        else max(now, last + interval))
                    wait = scheduled - now
                    conn.execute(
                        "INSERT INTO api_attempts (day, scheduled_ts,"
                        " wait_s, kind, model_id, request_id)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (day, scheduled, wait, kind, model_id,
                         request_id))
                    conn.execute("COMMIT")
                except BaseException:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
        except sqlite3.OperationalError as exc:
            # Could not get the lock in time. Fail CLOSED: no call.
            raise LLMError(
                f"Could not claim an API attempt slot ({exc}); "
                "no call was made.") from None
        return wait

    def _live_call(self, model_id: str, prompt: str,
                   image_path: Optional[str], max_tokens: int,
                   request_id: str, max_attempts: Optional[int] = None,
                   time_left_s: Optional[float] = None
                   ) -> tuple[BackendResult, float]:
        deadline = None if time_left_s is None else _now() + time_left_s

        def wait_for(seconds: float) -> None:
            if deadline is not None and _now() + seconds >= deadline:
                raise LLMBudgetError("budget_time")
            _sleep(seconds)

        attempt = 0
        while True:
            if max_attempts is not None and attempt >= max_attempts:
                raise LLMBudgetError("budget_calls")
            # Checked again on EVERY attempt, so switching the
            # safeguards back on stops retries at once.
            self._require_live_allowed(model_id)
            kind = "first" if attempt == 0 else "retry"
            wait = self._reserve_attempt(kind, model_id, request_id)
            if wait > 0:
                wait_for(wait)                       # throttle wait
                self._require_live_allowed(model_id)
            start = time.perf_counter()
            try:
                result = self._backend.generate(
                    model_id=model_id, prompt=prompt,
                    image_path=image_path, max_tokens=max_tokens,
                    temperature=config.TEMPERATURE,
                    thinking_budget=config.THINKING_BUDGET)
            except TransientLLMError as exc:
                delays = tuple(config.RETRY_DELAYS_S)
                if attempt >= len(delays):
                    raise LLMError(
                        f"API failed after {attempt} retries: "
                        f"{redact(str(exc))}") from None
                attempt += 1
                if max_attempts is not None and attempt >= max_attempts:
                    raise LLMBudgetError("budget_calls") from None
                wait_for(delays[attempt - 1])        # retry back-off
                continue
            except LLMError as exc:
                raise LLMError(redact(str(exc))) from None
            except Exception as exc:  # noqa: BLE001
                raise LLMError(
                    f"Backend error {type(exc).__name__}: "
                    f"{redact(str(exc))}") from None
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return result, elapsed_ms

    # -------------------------------------------------------- cache
    def cache_key(self, model_key: str, prompt: str,
                  image_path: Optional[str] = None,
                  max_tokens: int = config.MAX_TOKENS["answer"],
                  prompt_version: Optional[str] = None) -> str:
        """The fingerprint of a call. Two calls share a cached answer
        only if EVERY one of these seven things is identical."""
        image_hash = None
        if image_path:
            image_hash = hashlib.sha256(
                Path(image_path).read_bytes()).hexdigest()
        payload = {
            "model": config.MODELS[model_key],     # 1 model ID
            "prompt_version": prompt_version,      # 2 prompt-file hash
            "prompt": prompt,                      # 3 full prompt text
            "image": image_hash,                   # 4 image hash
            "temperature": config.TEMPERATURE,     # 5 temperature
            "thinking_budget": config.THINKING_BUDGET,  # 6 thinking
            "max_tokens": max_tokens,              # 7 token limit
        }
        return _sha256(json.dumps(payload, sort_keys=True))

    def _cache_get(self, key: str) -> Optional[dict]:
        with closing(_connect(self._cache_path)) as conn:
            row = conn.execute(
                "SELECT response_text, tokens_in, tokens_out,"
                " tokens_thinking, ms FROM cache WHERE key = ?",
                (key,)).fetchone()
        if row is None:
            return None
        return {"text": row[0], "tokens_in": row[1],
                "tokens_out": row[2], "tokens_thinking": row[3],
                "ms": row[4]}

    def _cache_put(self, key: str, model_id: str,
                   result: BackendResult, ms: float) -> None:
        with closing(_connect(self._cache_path)) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO cache"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (key, model_id, result.text, result.tokens_in,
                 result.tokens_out, result.tokens_thinking, ms,
                 _now()))

    # ------------------------------------------------------ logging
    def _make_step(self, model_id: str, model_key: str,
                   prompt_version: Optional[str], cached: bool,
                   tin: int, tout: int, tthink: int,
                   ms: float) -> config.Step:
        cost = shadow_cost(model_id, tin, tout, tthink)
        return config.Step(
            node="llm", model=model_id, prompt_version=prompt_version,
            cached=cached, tokens_in=tin, tokens_out=tout,
            tokens_thinking=tthink, ms=ms, shadow_usd=cost,
            detail={"model_key": model_key})

    def _log(self, request_id: str, model_id: str, prompt_hash: str,
             step: config.Step, error: Optional[str]) -> None:
        self.log_call(config.CallLog(
            request_id=request_id, model=model_id,
            prompt_hash=prompt_hash, cached=step.cached,
            tokens_in=step.tokens_in, tokens_out=step.tokens_out,
            tokens_thinking=step.tokens_thinking, ms=step.ms,
            shadow_usd=step.shadow_usd, error=error,
            timestamp=_now()))

    def log_call(self, entry: config.CallLog) -> None:
        with closing(_connect(self._calls_path)) as conn:
            conn.execute(
                "INSERT INTO calls (timestamp, request_id, model,"
                " prompt_hash, cached, tokens_in, tokens_out,"
                " tokens_thinking, ms, shadow_usd, error)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (entry.timestamp, entry.request_id, entry.model,
                 entry.prompt_hash, int(entry.cached),
                 entry.tokens_in, entry.tokens_out,
                 entry.tokens_thinking, entry.ms, entry.shadow_usd,
                 entry.error))

    def log_trace(self, trace: config.Trace) -> None:
        def encode(obj: Any) -> Any:
            return asdict(obj) if is_dataclass(obj) else str(obj)

        text = json.dumps(asdict(trace), default=encode)
        with closing(_connect(self._calls_path)) as conn:
            conn.execute(
                "INSERT INTO traces (request_id, timestamp,"
                " trace_json) VALUES (?, ?, ?)",
                (trace.request_id, _now(), text))

    # --------------------------------------------------- read-only
    def attempts_today(self) -> int:
        """Live API attempts used in the current Pacific quota day."""
        with closing(_connect(self._calls_path)) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM api_attempts WHERE day = ?",
                (pacific_day(_now()),)).fetchone()[0]

    def attempt_log(self) -> list[dict[str, Any]]:
        """Every attempt: kind (first/retry) and throttle wait, kept
        apart."""
        with closing(_connect(self._calls_path)) as conn:
            rows = conn.execute(
                "SELECT day, scheduled_ts, wait_s, kind, model_id,"
                " request_id FROM api_attempts ORDER BY id"
            ).fetchall()
        keys = ("day", "scheduled_ts", "wait_s", "kind", "model_id",
                "request_id")
        return [dict(zip(keys, row)) for row in rows]
