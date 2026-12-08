"""tests/conftest.py - shared test helpers (TEST CODE ONLY).

Beginner note: pytest loads this file automatically. It gives every
test:
  * a network block on ordinary and asyncio connections. It does NOT
    block DNS lookups, UDP or child processes;
  * a fake language model (FakeLLMBackend) with scripted answers;
  * a fake clock, so "waiting" tests finish instantly;
  * empty temporary places instead of the real knowledge base, model
    folder, dataset splits and review sheets.
It also stops ChromaDB from reading .env. No real API key is ever used.
The key shown below is made up.

How tests set things up: llm_client.LLMClient() takes no arguments, so
tests change settings by patching config.py values and the three test
seams in llm_client.py, using pytest's monkeypatch. monkeypatch undoes
every change after each test, so nothing leaks into production code.
"""
from __future__ import annotations

import asyncio.proactor_events
import asyncio.selector_events
import json

import hashlib

import socket
import sys
import threading
from pathlib import Path

import pytest

# Make "import config" and "import llm_client" work from tests/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import data_prep  # noqa: E402
import llm_client  # noqa: E402

# Before any test can import ChromaDB itself.
data_prep.protect_env_file()

REAL_KB = Path(config.KB_DIR).resolve()
REAL_MODELS = Path(config.MODELS_DIR).resolve()

FAKE_KEY = "FAKE-TEST-KEY-not-a-real-secret-12345"
TEST_MODELS = {"small": "fake-small", "large": "fake-large"}
TEST_PRICES = {
    "fake-small": {"in": 1.0, "out": 2.0, "currency": "USD",
                   "checked": "test", "source": "test"},
    "fake-large": {"in": 10.0, "out": 20.0, "currency": "USD",
                   "checked": "test", "source": "test"},
}


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    """Any attempt to open a network connection fails the test."""
    def refuse(*_args, **_kwargs):
        raise RuntimeError("Network access is blocked in tests.")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)

    # asyncio on Windows (Proactor) connects without socket.connect, so
    # both event-loop types need their own block. This computer is
    # still allowed.
    for loop_class in (asyncio.proactor_events.BaseProactorEventLoop,
                       asyncio.selector_events.BaseSelectorEventLoop):
        original = loop_class.sock_connect

        async def local_only(self, sock, address, _original=original):
            if address[0] not in ("127.0.0.1", "::1"):
                raise RuntimeError(
                    "Async network access is blocked in tests.")
            return await _original(self, sock, address)

        monkeypatch.setattr(loop_class, "sock_connect", local_only)


@pytest.fixture(autouse=True)
def _no_real_key(monkeypatch):
    """Tests never see a real key, even if one is set on this PC."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _redirect(patch, base: Path) -> None:
    """Point every protected location in config.py under `base`. Nothing
    is created there, so a test that needs a knowledge base, a model or a
    split has to build its own."""
    kb = base / "kb"
    review = base / "review"
    patch.setattr(config, "KB_DIR", kb)
    patch.setattr(config, "KB_MANIFEST_PATH", kb / "manifest.json")
    patch.setattr(config, "MODELS_DIR", base / "models")
    patch.setattr(config, "SPLIT_FILES",
                  {s: base / f"{s}.jsonl" for s in config.SPLIT_FILES})
    patch.setattr(config, "SPLITS_MANIFEST_PATH",
                  base / "splits_manifest.json")
    patch.setattr(config, "REVIEW_DIR", review)
    patch.setattr(config, "REVIEW_SHEETS",
                  {k: review / p.name
                   for k, p in config.REVIEW_SHEETS.items()})


@pytest.fixture(autouse=True, scope="session")
def _isolated_session(tmp_path_factory):
    """Covers shared fixtures, which run before the per-test one below.
    It also refuses to open the real knowledge base by its path."""
    refused: list[str] = []
    real_client = data_prep._chroma_client

    def guarded(kb_path):
        target = Path(kb_path).resolve()
        if target == REAL_KB or REAL_KB in target.parents:
            refused.append(str(target))
            raise RuntimeError("Tests must not open the real kb/.")
        return real_client(kb_path)

    with pytest.MonkeyPatch.context() as patch:
        _redirect(patch, tmp_path_factory.mktemp("isolated-session"))
        patch.setattr(data_prep, "_chroma_client", guarded)
        patch.setenv("HF_HUB_OFFLINE", "1")
        yield refused


@pytest.fixture(autouse=True)
def _isolated_files(monkeypatch, tmp_path_factory, _isolated_session):
    """A fresh empty set of locations for each test, so no test depends
    on another. A refused attempt on the real kb/ fails the test even if
    the code under test caught the error."""
    _redirect(monkeypatch, tmp_path_factory.mktemp("isolated"))

    def forget_cached_resources():
        streamlit = sys.modules.get("streamlit")
        if streamlit is not None:
            streamlit.cache_resource.clear()

    forget_cached_resources()
    before = len(_isolated_session)
    yield
    forget_cached_resources()
    assert len(_isolated_session) == before, (
        "This test tried to open the real knowledge base.")


class FakeLLMBackend:
    """A pretend Gemini. Scripted items are returned in order: a string
    is a reply, an Exception instance is raised. When the script runs
    out it returns the default reply. It counts every call received."""

    def __init__(self, script=None, default="ANSWER: fake reply"):
        self.script = list(script or [])
        self.default = default
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        return len(self.calls)

    def generate(self, *, model_id, prompt, image_path, max_tokens,
                 temperature, thinking_budget):
        with self._lock:
            self.calls.append({"model_id": model_id, "prompt": prompt,
                               "temperature": temperature})
            item = self.script.pop(0) if self.script else self.default
        if isinstance(item, Exception):
            raise item
        return llm_client.BackendResult(
            text=item, tokens_in=len(prompt.split()),
            tokens_out=len(item.split()), tokens_thinking=0)


class FakeClock:
    """A clock that moves only when sleep() is called, so tests never
    really wait."""

    def __init__(self, start: float = 1_800_000_000.0):
        self.t = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self.t

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.t += seconds


@pytest.fixture
def configure(monkeypatch):
    """Change values in config.py for the rest of ONE test only.
    Example: configure(DAILY_CALL_CAP=2)."""
    def _configure(**values):
        for name, value in values.items():
            assert hasattr(config, name), f"no such setting: {name}"
            monkeypatch.setattr(config, name, value)

    return _configure


@pytest.fixture
def sandbox(configure, tmp_path):
    """Point everything at temporary files and fake models. The three
    money safeguards are NOT touched: live calls stay off, the
    allow-list stays empty and the cap stays unset."""
    configure(CACHE_DB_PATH=tmp_path / "cache.db",
              CALLS_DB_PATH=tmp_path / "neuroroute.db",
              MODELS=TEST_MODELS, PRICES=TEST_PRICES,
              MIN_REQUEST_INTERVAL_S=0.0,
              # restored after the test, even if a live session sets them
              LIVE_ATTEMPT_LIMITS=None, LIVE_ATTEMPT_TOTAL=None)


@pytest.fixture
def fake_backend(monkeypatch):
    """Make every new LLMClient use one fake backend."""
    backend = FakeLLMBackend()
    monkeypatch.setattr(llm_client, "_make_backend", lambda: backend)
    return backend


@pytest.fixture
def fake_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(llm_client, "_now", clock.now)
    monkeypatch.setattr(llm_client, "_sleep", clock.sleep)
    return clock


@pytest.fixture
def make_client(sandbox, fake_backend, fake_clock):
    """Build an LLMClient wired to the fake backend, the fake clock and
    temporary databases."""
    def _make():
        return llm_client.LLMClient()

    return _make


@pytest.fixture
def live(configure, sandbox):
    """Switch live calls ON for the fake model, with room for ten
    attempts. Call it like live() or live(DAILY_CALL_CAP=2, ...); any
    config.py setting may be overridden."""
    def _live(**overrides):
        values = dict(LIVE_CALLS_ENABLED=True,
                      APPROVED_LIVE_MODELS=frozenset({"fake-small"}),
                      DAILY_CALL_CAP=10)
        values.update(overrides)
        configure(**values)

    return _live


@pytest.fixture
def records(tmp_path, configure):
    """Write and PIN a SYNTHETIC reliability.json for fake components.
    The pin stands in for the author's own step."""
    calib = tmp_path / "calib.jsonl"
    calib.write_text("synthetic\n", encoding="utf-8")
    configure(SPLIT_FILES={**config.SPLIT_FILES, "calib": calib})

    class Records:
        @staticmethod
        def parts(**overrides):
            """The identities the default fake components declare."""
            from types import SimpleNamespace

            import executor
            from test_executor import Retriever, nli

            base = dict(
                llm=llm_client.LLMClient.__new__(llm_client.LLMClient),
                retriever=Retriever(), nli=nli(),
                verifier=executor.LLMVerifier(),
                reasoning_estimator=None, retrieval_estimator=None,
                similarity=None)
            base.update(overrides)
            return SimpleNamespace(**base)

        @staticmethod
        def pin(path):
            configure(APPROVED_RECORDS_SHA256=hashlib.sha256(
                path.read_bytes()).hexdigest())
            return path

        def __call__(self, path, groups, **overrides):
            import executor

            counts = {g: (v.get("k"), v.get("n"))
                      for g, v in groups.items()}
            data = executor.make_records(
                counts, executor.current_provenance(self.parts(**overrides)),
                {"synthetic": "yes"})
            path.write_text(json.dumps(data), encoding="utf-8")
            return self.pin(path)

    return Records()
