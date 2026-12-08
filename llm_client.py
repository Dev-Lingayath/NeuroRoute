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
never opens .env. The Gemini backend handles text only; images are
refused. It stays blocked until config.py allows live calls.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import io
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
EXPERIMENT_CAP = "EXPERIMENT_CAP"
QUOTA_STOPPED = "QUOTA_STOPPED"
_HALT = "__halt__"            # marks an experiment stopped by Google
# Rate limit, billing or access: another attempt must not follow.
_QUOTA_ERRORS = ("Gemini HTTP 402", "Gemini HTTP 403", "Gemini HTTP 429")
NOT_RESERVED = "NOT_RESERVED"


class LLMError(Exception):
    """Any problem with a model call."""

    # For diagnostics only; nothing is decided from these.
    request_sent: Optional[bool] = None    # None: cannot be known
    reply_received: bool = False           # a model reply arrived
    stored: Optional[tuple] = None         # (category, storable reason)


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
    model_version: str = ""        # the model that actually answered


class Backend(Protocol):
    def generate(self, *, model_id: str, prompt: str,
                 image_path: Optional[str], max_tokens: int,
                 temperature: float,
                 thinking_budget: Optional[int]) -> BackendResult: ...


# Fixed address, so an environment variable cannot redirect the key.
_GEMINI_URL = "https://generativelanguage.googleapis.com/"
# The longest one attempt may take in total. The same value is the SDK's
# per-operation timeout and the server deadline it sends.
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _read_image_bytes(path: str) -> tuple[bytes, str]:
    """(bytes, type) of an image allowed by spec 5.1, or LLMError. The
    router checks the file first; this is the last guard before sending."""
    file = Path(path)
    kind = _IMAGE_TYPES.get(file.suffix.lower())
    if kind is None:
        raise LLMError("Only png, jpg and webp images can be sent.")
    try:
        data = file.read_bytes()
    except OSError:
        raise LLMError("The image could not be read.") from None
    if not data or len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
        raise LLMError("The image is empty or too large.")
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as picture:
            picture.verify()
            found = picture.format
    except Exception:
        raise LLMError("The file is not a readable image.") from None
    if _IMAGE_TYPES.get(f".{str(found).lower()}") != kind:
        raise LLMError("The file is not a readable image.")
    return data, kind


_HTTP_TIMEOUT_MS = 15_000
# Seconds the caller still has for the attempt being made (None: no
# caller limit). A context variable, so concurrent requests stay apart.
_attempt_seconds: contextvars.ContextVar = contextvars.ContextVar(
    "attempt_seconds", default=None)
# The model of the ONE attempt that LLMClient has just checked and counted.
# GeminiBackend refuses without it and uses it up. This stops accidental
# direct calls; it cannot stop code that sets it on purpose.
_reserved_model: contextvars.ContextVar = contextvars.ContextVar(
    "reserved_model", default=None)


def _async_transport() -> Any:
    """An explicit HTTP transport. It makes the SDK use httpx2 (or httpx)
    instead of aiohttp, which would retry and follow redirects itself."""
    try:
        import httpx2 as library
    except ImportError:
        import httpx as library
    return library.AsyncHTTPTransport()


async def _send(client: Any, deadline: float, request: dict) -> Any:
    """One request that is CANCELLED at the deadline (time.monotonic).
    Cancelling closes the connection; nothing is left running here."""
    try:
        return await asyncio.wait_for(
            client.aio.models.generate_content(**request),
            max(deadline - time.monotonic(), 0.0))
    finally:
        try:
            await client.aio.aclose()
        except Exception:  # noqa: BLE001 - never hide the result
            pass


def _network_errors() -> tuple:
    """Timeout and connection errors of whichever HTTP library the SDK
    uses."""
    found: list = []
    for name in ("httpx", "httpx2"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        found += [module.TimeoutException, module.TransportError]
    return tuple(found)


class GeminiBackend:
    """One text request to the Gemini API.

    The safeguards, the cache and the retries live in LLMClient. This
    makes exactly ONE HTTP attempt, cancelled at its deadline. Its error
    messages are built from status codes and type names only, never from
    a response body.

    It also refuses on its own when live calls are off, the model is not
    allowed, or LLMClient has not reserved this attempt. The daily cap
    and the throttle exist only in LLMClient, so LLMClient.call() is the
    one supported way in."""

    def generate(self, *, model_id: str, prompt: str,
                 image_path: Optional[str], max_tokens: int,
                 temperature: float,
                 thinking_budget: Optional[int]) -> BackendResult:
        # How far this attempt got: the request starts as "not sent".
        progress: dict = {"request_sent": False, "reply_received": False}
        try:
            return self._attempt(
                progress, model_id=model_id, prompt=prompt,
                image_path=image_path, max_tokens=max_tokens,
                temperature=temperature, thinking_budget=thinking_budget)
        except LLMError as exc:
            exc.request_sent = progress["request_sent"]
            exc.reply_received = progress["reply_received"]
            raise

    def _attempt(self, progress: dict, *, model_id: str, prompt: str,
                 image_path: Optional[str], max_tokens: int,
                 temperature: float,
                 thinking_budget: Optional[int]) -> BackendResult:
        if not config.LIVE_CALLS_ENABLED:
            raise LLMBlockedError(LIVE_DISABLED,
                                  "Live API calls are switched off.")
        if model_id not in config.APPROVED_LIVE_MODELS:
            raise LLMBlockedError(
                MODEL_NOT_ALLOWED,
                f"Model '{model_id}' is not on the approved list.")
        if _reserved_model.get() != model_id:
            raise LLMBlockedError(NOT_RESERVED,
                                  "Call the model through LLMClient.call().")
        _reserved_model.set(None)        # one reservation, one request
        image = None if image_path is None else _read_image_bytes(image_path)
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is not set.")

        limit = _HTTP_TIMEOUT_MS / 1000.0
        left = _attempt_seconds.get()
        if left is not None:
            limit = min(limit, left)
        if limit <= 0:
            raise LLMBudgetError("budget_time")
        deadline = time.monotonic() + limit
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass                                    # the normal case
        else:
            raise LLMError("The backend cannot run inside an event loop.")

        client = None
        try:
            from google import genai        # imported only when used
            from google.genai import errors, types

            level = getattr(config, "THINKING_LEVEL", None)
            thinking = None
            if level is not None:
                thinking = types.ThinkingConfig(thinking_level=level)
            elif thinking_budget is not None:
                thinking = types.ThinkingConfig(
                    thinking_budget=thinking_budget)

            client = genai.Client(
                api_key=key, vertexai=False,
                http_options=types.HttpOptions(
                    base_url=_GEMINI_URL, timeout=_HTTP_TIMEOUT_MS,
                    # No hidden requests: a retry or a redirect would
                    # not be counted against the daily cap.
                    retry_options=types.HttpRetryOptions(attempts=1),
                    client_args={"follow_redirects": False},
                    async_client_args={"follow_redirects": False,
                                       "transport": _async_transport()}))
            request = {
                "model": model_id,
                "contents": prompt if image is None else [
                    types.Part.from_bytes(data=image[0], mime_type=image[1]),
                    prompt],
                "config": types.GenerateContentConfig(
                    temperature=temperature, max_output_tokens=max_tokens,
                    candidate_count=1, thinking_config=thinking)}
            try:
                progress["request_sent"] = None     # may leave from here on
                reply = asyncio.run(_send(client, deadline, request))
                progress.update(request_sent=True, reply_received=True)
            except asyncio.TimeoutError:
                raise TransientLLMError(
                    "Gemini request exceeded its time limit") from None
            except errors.APIError as exc:
                progress["request_sent"] = True     # the provider answered
                message = f"Gemini HTTP {int(exc.code or 0)}"
                if exc.code in (408, 429) or (exc.code or 0) >= 500:
                    raise TransientLLMError(message) from None
                raise LLMError(message) from None
            except _network_errors() as exc:
                error = TransientLLMError(
                    f"Gemini network error {type(exc).__name__}")
                error.stored = (
                    "network", f"Gemini network error {_type_name(exc)}")
                raise error from None
            return self._result(reply, types)
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001 - text may hold a body
            error = LLMError(f"Gemini request failed: {type(exc).__name__}")
            error.stored = ("backend_error",
                            f"Gemini request failed: {_type_name(exc)}")
            raise error from None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:  # noqa: BLE001 - never hide the result
                    pass

    @staticmethod
    def _result(reply: Any, types: Any) -> BackendResult:
        """Accept only a complete reply with text."""
        candidates = reply.candidates or []
        reason = candidates[0].finish_reason if candidates else None
        if reason != types.FinishReason.STOP:
            name = getattr(reason, "name", "NO_FINISH_REASON")
            raise LLMError(f"Gemini reply not complete: {name}")
        text = reply.text
        if not text or not text.strip():
            raise LLMError("Gemini reply had no text.")
        usage = reply.usage_metadata
        return BackendResult(
            text=text,
            tokens_in=getattr(usage, "prompt_token_count", None) or 0,
            tokens_out=getattr(usage, "candidates_token_count", None) or 0,
            tokens_thinking=getattr(
                usage, "thoughts_token_count", None) or 0,
            model_version=reply.model_version or "")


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


# ----------------------------------------------- failure diagnostics
# A stored reason is NEVER free error text. It is a message this file
# builds itself (matched in full below), a safeguard code, an exception
# type name, or WITHHELD.
WITHHELD = "message withheld"
_MAX_NOTED_REQUESTS = 100   # unread diagnostics kept in memory
_REASON_CODES = frozenset({
    LIVE_DISABLED, MODEL_NOT_ALLOWED, CAP_UNSET, CAP_REACHED, NOT_RESERVED,
    "budget_calls", "budget_time"})
_NAME = r"[A-Z][A-Za-z]{0,60}"      # an exception type name: letters only
# (whole message, category, text to store instead of the message)
_KNOWN_MESSAGES = tuple((re.compile(p), c, t) for p, c, t in (
    (r"Gemini HTTP ([0-9]{1,3})", "http_{}", None),
    (r"Gemini request exceeded its time limit", "timeout", None),
    (rf"Gemini network error {_NAME}", "network", None),
    (r"Gemini reply not complete: [A-Z_]{1,40}", "incomplete_reply", None),
    (r"Gemini reply had no text\.", "empty_reply", None),
    (rf"Gemini request failed: {_NAME}", "backend_error", None),
    (r"The backend cannot run inside an event loop\.", "client_error", None),
    (r"GEMINI_API_KEY is not set\.", "missing_key", None),
    # no longer raised; still recognised in traces stored earlier
    (r"Image input is not supported in this build\.",
     "unsupported_input", None),
    (r"Only png, jpg and webp images can be sent\.",
     "unsupported_input", None),
    (r"The image could not be read\.", "unsupported_input", None),
    (r"The image is empty or too large\.", "unsupported_input", None),
    (r"The file is not a readable image\.", "unsupported_input", None),
    (r"No price entry for model '[A-Za-z0-9.\-]{1,60}'\.", "no_price", None),
    (r"Could not read the cache; no call was made\.", "local_database", None),
    (r"Could not claim an API attempt slot \(.*\); no call was made\.",
     "local_database",
     "Could not claim an API attempt slot; no call was made."),
))


def describe_message(message: str,
                     transient: bool = False) -> tuple[str, str]:
    """(category, storable reason) for one of this file's fixed LLMError
    messages. An unrecognised message gives WITHHELD."""
    for pattern, category, instead in _KNOWN_MESSAGES:
        found = pattern.fullmatch(message)
        if found:
            return category.format(*found.groups()), instead or message
    return ("transient" if transient else "llm_error"), WITHHELD


def _type_name(exc: BaseException) -> str:
    """An exception's class name: code, not data. Anything that is not a
    plain identifier is withheld."""
    name = type(exc).__name__
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,60}", name)
    return name if plain else WITHHELD


def _failure(exc: BaseException, from_backend: bool = False) -> dict:
    """Category and reason for an exception. One that is not an LLMError
    is kept by type name only."""
    if isinstance(exc, LLMError) and exc.stored is not None:
        category, reason = exc.stored
    elif isinstance(exc, (LLMBlockedError, LLMBudgetError)):
        category = "blocked" if isinstance(exc, LLMBlockedError) else "limit"
        reason = exc.reason if exc.reason in _REASON_CODES else WITHHELD
    elif isinstance(exc, LLMError):
        category, reason = describe_message(
            str(exc), isinstance(exc, TransientLLMError))
    else:
        category = ("backend_error" if from_backend
                    else "local_database" if isinstance(exc, sqlite3.Error)
                    else "local_error")
        reason = _type_name(exc)
    return {"category": category, "reason": reason}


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


def _db_wait(deadline: Optional[float]) -> float:
    """How long to wait for a database lock: never past the deadline."""
    if deadline is None:
        return _BUSY_TIMEOUT_S
    return min(_BUSY_TIMEOUT_S, max(deadline - _now(), 0.0))


def _lock_error(deadline: Optional[float], what: str) -> LLMError:
    """The error for a lock we gave up on. Fail CLOSED: no call."""
    if deadline is not None and deadline - _now() < _BUSY_TIMEOUT_S:
        return LLMBudgetError("budget_time")    # the budget cut it short
    return LLMError(f"Could not {what}; no call was made.")


def _check_time(deadline: Optional[float]) -> None:
    if deadline is not None and _now() >= deadline:
        raise LLMBudgetError("budget_time")


def _connect(path: Path,
             timeout: Optional[float] = None) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None: we start transactions ourselves, using
    # BEGIN IMMEDIATE.
    return sqlite3.connect(
        path, timeout=_BUSY_TIMEOUT_S if timeout is None else timeout,
        isolation_level=None)


_CALLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_attempts (
    experiment TEXT NOT NULL, model_id TEXT NOT NULL, ts REAL NOT NULL);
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

    @property
    def timing_source(self) -> str:
        """Only the Gemini backend gives real model latency. A fake
        backend (tests) never does."""
        if isinstance(self._backend, GeminiBackend):
            return "real"
        name = type(self._backend).__name__.lower()
        return "fake" if "fake" in name else "unknown"

    def __init__(self) -> None:
        self._backend: Backend = _make_backend()
        self._cache_path = Path(config.CACHE_DB_PATH)
        self._calls_path = Path(config.CALLS_DB_PATH)
        self._noted: dict[str, list] = {}   # request_id -> troubled calls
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
        # What went wrong, if anything, for take_diagnostics(). It is
        # settled only here, when the whole call has returned or raised.
        record: dict = {"model": config.MODELS[model_key], "attempts": 0,
                        "sent": 0, "not_sent": 0, "reply_received": False,
                        "failures": []}
        try:
            answer = self._call(model_key, prompt, image_path, max_tokens,
                                request_id, prompt_version, max_attempts,
                                time_left_s, record)
        except Exception as exc:
            self._note(request_id, record, exc)
            raise
        if record["failures"]:                  # succeeded after retries
            self._note(request_id, record, None)
        return answer

    def _call(self, model_key: str, prompt: str, image_path: Optional[str],
              max_tokens: int, request_id: str,
              prompt_version: Optional[str], max_attempts: Optional[int],
              time_left_s: Optional[float],
              record: dict) -> tuple[str, config.Step]:
        model_id = config.MODELS[model_key]
        prompt_hash = _sha256(prompt)
        key = self.cache_key(model_key, prompt, image_path, max_tokens,
                             prompt_version)

        # ONE deadline for the whole call: cache, locks, throttle,
        # every attempt and every back-off.
        deadline = None if time_left_s is None else _now() + time_left_s

        try:
            hit = self._cache_get(key, _db_wait(deadline))    # safeguard 0
        except sqlite3.OperationalError:
            raise _lock_error(deadline, "read the cache") from None
        if hit is not None:
            step = self._make_step(
                model_id, model_key, prompt_version, True,
                hit["tokens_in"], hit["tokens_out"],
                hit["tokens_thinking"], hit["ms"])
            self._log_success(request_id, model_id, prompt_hash, step,
                              deadline)
            return hit["text"], step

        try:
            # Safeguards 1-4 are all inside _live_call.
            result, ms = self._live_call(model_id, prompt, image_path,
                                         max_tokens, request_id,
                                         max_attempts, deadline, record)
        except LLMError as exc:
            try:
                self._log(request_id, model_id, prompt_hash,
                          config.Step(node="llm", model=model_id),
                          redact(str(exc)), _db_wait(deadline))
            except sqlite3.Error:
                pass  # a failed audit write must never hide the error
            raise
        sensitive = looks_sensitive(prompt) or looks_sensitive(result.text)
        cache_locked = False
        if not sensitive:
            try:
                self._cache_put(key, model_id, result, ms,
                                _db_wait(deadline))
            except sqlite3.OperationalError:
                if deadline is None:
                    raise
                cache_locked = True      # keep the reply, in time
        step = self._make_step(
            model_id, model_key, prompt_version, False,
            result.tokens_in, result.tokens_out,
            result.tokens_thinking, ms)
        if sensitive:
            step.detail["cache"] = "skipped_sensitive"
        elif cache_locked:
            step.detail["cache"] = "skipped_locked"
        if result.model_version:
            step.detail["served_model"] = result.model_version
        self._log_success(request_id, model_id, prompt_hash, step,
                          deadline)
        return result.text, step

    # --------------------------------------------------- diagnostics
    def _note(self, request_id: str, record: dict,
              exc: Optional[BaseException]) -> None:
        """Keep how one troubled call ended (exc None: it succeeded). The
        category comes from this exception alone, never from an earlier
        attempt."""
        if not request_id:
            return
        try:
            if exc is None:
                record.update(outcome="succeeded", category=None, reason=None)
            else:
                outcome = ("blocked" if isinstance(exc, LLMBlockedError)
                           else "limit" if isinstance(exc, LLMBudgetError)
                           else "failed")
                record.update(outcome=outcome, **_failure(exc))
            self._noted.setdefault(request_id, []).append(record)
            while len(self._noted) > _MAX_NOTED_REQUESTS:
                self._noted.pop(next(iter(self._noted)), None)
        except Exception:  # noqa: BLE001 - never replace the real outcome
            pass

    def take_diagnostics(self, request_id: str) -> list[dict]:
        """The calls of this request that failed, were refused or needed a
        retry, oldest first. Reading removes them. Calls that worked at
        the first attempt, and cache replays, are not listed."""
        return self._noted.pop(request_id, [])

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
                         request_id: str,
                         deadline: Optional[float] = None) -> float:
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
            with closing(_connect(self._calls_path,
                                  _db_wait(deadline))) as conn:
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
                    slower = config.MIN_REQUEST_INTERVAL_BY_MODEL.get(
                        model_id) if interval else None
                    if slower:
                        mine = conn.execute(
                            "SELECT MAX(scheduled_ts) FROM api_attempts"
                            " WHERE model_id = ?", (model_id,)).fetchone()[0]
                        if mine is not None:
                            scheduled = max(scheduled, mine + slower)
                    self._check_experiment(conn, model_id)
                    wait = scheduled - now
                    # An attempt that could only start too late is not
                    # recorded, so it does not use up the cap.
                    if deadline is not None and max(
                            scheduled, _now()) >= deadline:
                        raise LLMBudgetError("budget_time")
                    conn.execute(
                        "INSERT INTO api_attempts (day, scheduled_ts,"
                        " wait_s, kind, model_id, request_id)"
                        " VALUES (?, ?, ?, ?, ?, ?)",
                        (day, scheduled, wait, kind, model_id,
                         request_id))
                    if config.LIVE_ATTEMPT_LIMITS is not None:
                        conn.execute(
                            "INSERT INTO experiment_attempts VALUES (?,?,?)",
                            (config.LIVE_EXPERIMENT_ID, model_id, now))
                    conn.execute("COMMIT")
                except BaseException:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
        except sqlite3.OperationalError as exc:
            # Could not get the lock in time. Fail CLOSED: no call.
            raise _lock_error(
                deadline, f"claim an API attempt slot ({exc})") from None
        return wait

    @staticmethod
    def _check_experiment(conn: sqlite3.Connection, model_id: str) -> None:
        """The experiment limits, read inside the reserving transaction. A
        model without a limit of its own gets none."""
        limits = config.LIVE_ATTEMPT_LIMITS
        if limits is None:
            return
        used = dict(conn.execute(
            "SELECT model_id, COUNT(*) FROM experiment_attempts"
            " WHERE experiment = ? GROUP BY model_id",
            (config.LIVE_EXPERIMENT_ID,)).fetchall())
        if used.pop(_HALT, 0):
            raise LLMBlockedError(
                QUOTA_STOPPED, "Google reported a quota, billing or access "
                "error, so the experiment is stopped.")
        total = config.LIVE_ATTEMPT_TOTAL
        if used.get(model_id, 0) >= limits.get(model_id, 0) or (
                total is not None and sum(used.values()) >= total):
            raise LLMBlockedError(
                EXPERIMENT_CAP,
                f"The approved attempts for '{model_id}' are used up.")

    def _halt_experiment(self, deadline: Optional[float]) -> None:
        with closing(_connect(self._calls_path, _db_wait(deadline))) as conn:
            conn.execute("INSERT INTO experiment_attempts VALUES (?,?,?)",
                         (config.LIVE_EXPERIMENT_ID, _HALT, _now()))

    def _live_call(self, model_id: str, prompt: str,
                   image_path: Optional[str], max_tokens: int,
                   request_id: str, max_attempts: Optional[int] = None,
                   deadline: Optional[float] = None,
                   record: Optional[dict] = None
                   ) -> tuple[BackendResult, float]:
        if record is None:
            record = {"attempts": 0, "sent": 0, "not_sent": 0,
                      "failures": []}

        def failed(exc: BaseException) -> dict:
            sent = getattr(exc, "request_sent", None)
            if sent is not None:
                record["sent" if sent else "not_sent"] += 1
            if getattr(exc, "reply_received", False):
                record["reply_received"] = True
            noted = _failure(exc, from_backend=True)
            record["failures"].append(
                {"attempt": record["attempts"], **noted, "retried": False})
            return noted

        def carrying(error: LLMError, noted: dict) -> LLMError:
            """The error to raise, keeping what its cause was."""
            error.stored = (noted["category"], noted["reason"])
            return error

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
            _check_time(deadline)
            kind = "first" if attempt == 0 else "retry"
            wait = self._reserve_attempt(kind, model_id, request_id,
                                         deadline)
            if wait > 0:
                wait_for(wait)                       # throttle wait
                self._require_live_allowed(model_id)
            _check_time(deadline)
            start = time.perf_counter()
            token = _attempt_seconds.set(
                None if deadline is None else deadline - _now())
            ticket = _reserved_model.set(model_id)   # counted above
            record["attempts"] += 1
            if record["failures"]:        # the retry really is being made
                record["failures"][-1]["retried"] = True
            try:
                result = self._backend.generate(
                    model_id=model_id, prompt=prompt,
                    image_path=image_path, max_tokens=max_tokens,
                    temperature=config.TEMPERATURE,
                    thinking_budget=config.THINKING_BUDGET)
            except TransientLLMError as exc:
                last = failed(exc)
                if (config.LIVE_ATTEMPT_LIMITS is not None
                        and str(exc).startswith(_QUOTA_ERRORS)):
                    self._halt_experiment(deadline)
                    raise carrying(LLMError(redact(str(exc))), last) from None
                _check_time(deadline)
                delays = tuple(config.RETRY_DELAYS_S)
                if attempt >= len(delays):
                    prefix = f"API failed after {attempt} retries: "
                    raise carrying(
                        LLMError(prefix + redact(str(exc))),
                        {"category": last["category"],
                         "reason": prefix + last["reason"]}) from None
                attempt += 1
                if max_attempts is not None and attempt >= max_attempts:
                    raise LLMBudgetError("budget_calls") from None
                wait_for(delays[attempt - 1])        # retry back-off
                continue
            except (LLMBlockedError, LLMBudgetError) as exc:
                failed(exc)
                raise                            # keep the reason code
            except LLMError as exc:
                noted = failed(exc)
                if (config.LIVE_ATTEMPT_LIMITS is not None
                        and str(exc).startswith(_QUOTA_ERRORS)):
                    self._halt_experiment(deadline)
                raise carrying(LLMError(redact(str(exc))), noted) from None
            except Exception as exc:  # noqa: BLE001
                noted = failed(exc)
                raise carrying(LLMError(
                    f"Backend error {type(exc).__name__}: "
                    f"{redact(str(exc))}"), noted) from None
            finally:                     # success, error or retry
                _reserved_model.reset(ticket)
                _attempt_seconds.reset(token)
            record["sent"] += 1
            record["reply_received"] = True
            _check_time(deadline)       # a late reply is thrown away
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return result, elapsed_ms

    # -------------------------------------------------------- cache
    def cache_key(self, model_key: str, prompt: str,
                  image_path: Optional[str] = None,
                  max_tokens: int = config.MAX_TOKENS["answer"],
                  prompt_version: Optional[str] = None) -> str:
        """The fingerprint of a call. Two calls share a cached answer
        only if EVERY one of these eight things is identical."""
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
            # 8 thinking level (None until config.py defines one)
            "thinking_level": getattr(config, "THINKING_LEVEL", None),
        }
        return _sha256(json.dumps(payload, sort_keys=True))

    def _cache_get(self, key: str,
                   timeout: Optional[float] = None) -> Optional[dict]:
        with closing(_connect(self._cache_path, timeout)) as conn:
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
                   result: BackendResult, ms: float,
                   timeout: Optional[float] = None) -> None:
        with closing(_connect(self._cache_path, timeout)) as conn:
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
        detail = {"model_key": model_key}
        if model_id in config.UNPRICED_MODELS and model_id not in config.PRICES:
            cost, detail["cost"] = 0.0, "unavailable: no list price recorded"
        else:
            cost = shadow_cost(model_id, tin, tout, tthink)
        return config.Step(
            node="llm", model=model_id, prompt_version=prompt_version,
            cached=cached, tokens_in=tin, tokens_out=tout,
            tokens_thinking=tthink, ms=ms, shadow_usd=cost, detail=detail)

    def _log_success(self, request_id: str, model_id: str,
                     prompt_hash: str, step: config.Step,
                     deadline: Optional[float]) -> None:
        """With a deadline, a locked log is noted in the step instead of
        losing a reply that arrived in time."""
        try:
            self._log(request_id, model_id, prompt_hash, step, None,
                      _db_wait(deadline))
        except sqlite3.OperationalError:
            if deadline is None:
                raise
            step.detail["log"] = "skipped_locked"

    def _log(self, request_id: str, model_id: str, prompt_hash: str,
             step: config.Step, error: Optional[str],
             timeout: Optional[float] = None) -> None:
        self.log_call(config.CallLog(
            request_id=request_id, model=model_id,
            prompt_hash=prompt_hash, cached=step.cached,
            tokens_in=step.tokens_in, tokens_out=step.tokens_out,
            tokens_thinking=step.tokens_thinking, ms=step.ms,
            shadow_usd=step.shadow_usd, error=error,
            timestamp=_now()), timeout)

    def log_call(self, entry: config.CallLog,
                 timeout: Optional[float] = None) -> None:
        with closing(_connect(self._calls_path, timeout)) as conn:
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
