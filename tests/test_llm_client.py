"""tests/test_llm_client.py - proves the five financial safeguards.

Every test uses a fake backend and temporary databases. Most also use
a fake clock. The network is blocked, so a test that tried to reach
Gemini would fail loudly. Questions such as "fake question 1" are
obviously fake.

LLMClient() takes no arguments. Tests change settings by patching
config.py values (the "configure" and "live" fixtures in conftest.py).
"""
import asyncio
import inspect
import json
import socket
import sqlite3
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

import config
import llm_client
from llm_client import LLMBlockedError, LLMError, TransientLLMError

from conftest import FAKE_KEY

_REAL_CONNECT = socket.socket.connect   # saved before conftest blocks it


# ------------------------- production design: no way to override
def test_client_constructor_takes_no_arguments():
    params = inspect.signature(llm_client.LLMClient.__init__).parameters
    assert list(params) == ["self"]


@pytest.mark.parametrize("name", [
    "live_enabled", "allowed_models", "daily_cap", "min_interval_s",
    "cache_path", "calls_path", "backend", "sleep", "now"])
def test_no_safeguard_or_path_can_be_passed_to_the_client(
        sandbox, name):
    with pytest.raises(TypeError):
        llm_client.LLMClient(**{name: True})


def test_production_seams_are_the_real_backend_and_clock():
    assert llm_client._now is time.time
    assert llm_client._sleep is time.sleep
    backend = llm_client._make_backend()
    assert isinstance(backend, llm_client.GeminiBackend)


def test_client_source_has_no_safeguard_parameters():
    source = (config.PROJECT_ROOT / "llm_client.py").read_text(
        encoding="utf-8")
    for forbidden in ("live_enabled", "allowed_models", "daily_cap"):
        assert forbidden not in source


def test_safeguards_are_read_fresh_on_every_call(
        make_client, fake_backend, live, configure):
    live()
    client = make_client()
    client.call("small", "fake question 1")
    configure(LIVE_CALLS_ENABLED=False)  # switched off after creation
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 2")
    assert err.value.reason == llm_client.LIVE_DISABLED
    assert fake_backend.count == 1


def test_switching_off_mid_retry_stops_the_retries(
        make_client, fake_backend, live, configure, monkeypatch):
    live()
    fake_backend.script = [TransientLLMError("503"), "ANSWER: ok"]
    client = make_client()

    def switch_off_while_waiting(_seconds):
        configure(LIVE_CALLS_ENABLED=False)

    monkeypatch.setattr(llm_client, "_sleep", switch_off_while_waiting)
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.LIVE_DISABLED
    assert fake_backend.count == 1  # the retry never happened


# ------------------------------------------------ safeguard 1: switch
def test_default_client_blocks_every_live_call(make_client,
                                               fake_backend):
    client = make_client()  # all safeguards are at their defaults
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.LIVE_DISABLED
    assert fake_backend.count == 0
    assert client.attempts_today() == 0


def test_blocked_when_switch_is_off_even_if_all_else_is_ready(
        make_client, fake_backend, live):
    live(LIVE_CALLS_ENABLED=False)
    client = make_client()
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.LIVE_DISABLED
    assert fake_backend.count == 0


# ---------------------------------------------- safeguard 2: allow-list
def test_blocked_when_model_is_not_allow_listed(
        make_client, fake_backend, live):
    live()  # only "fake-small" is allowed
    client = make_client()
    with pytest.raises(LLMBlockedError) as err:
        client.call("large", "fake question 1")
    assert err.value.reason == llm_client.MODEL_NOT_ALLOWED
    assert fake_backend.count == 0


def test_empty_allow_list_blocks_everything(
        make_client, fake_backend, live):
    live(APPROVED_LIVE_MODELS=frozenset())
    client = make_client()
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.MODEL_NOT_ALLOWED
    assert fake_backend.count == 0


# ----------------------------------------------- safeguard 3: daily cap
def test_blocked_when_cap_is_unset(make_client, fake_backend, live):
    live(DAILY_CALL_CAP=None)
    client = make_client()
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.CAP_UNSET
    assert fake_backend.count == 0


def test_blocked_when_cap_is_reached(make_client, fake_backend, live):
    live(DAILY_CALL_CAP=2)
    client = make_client()
    client.call("small", "fake question 1")
    client.call("small", "fake question 2")
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 3")
    assert err.value.reason == llm_client.CAP_REACHED
    assert fake_backend.count == 2
    assert client.attempts_today() == 2


def test_cap_counts_retries_but_never_exceeds_the_cap(
        make_client, fake_backend, live):
    live(DAILY_CALL_CAP=2)
    fake_backend.script = [TransientLLMError("429"),
                           TransientLLMError("429"),
                           TransientLLMError("429")]
    client = make_client()
    with pytest.raises(LLMBlockedError) as err:
        client.call("small", "fake question 1")
    assert err.value.reason == llm_client.CAP_REACHED
    assert fake_backend.count == 2


def test_cap_resets_after_midnight_pacific(
        make_client, fake_clock, live):
    live(DAILY_CALL_CAP=1)
    tz = ZoneInfo(config.RATE_LIMIT_TIMEZONE)
    fake_clock.t = datetime(
        2026, 12, 2, 23, 59, 0, tzinfo=tz).timestamp()
    client = make_client()
    client.call("small", "fake question 1")
    with pytest.raises(LLMBlockedError):
        client.call("small", "fake question 2")
    fake_clock.t = datetime(
        2026, 12, 3, 0, 1, 0, tzinfo=tz).timestamp()
    client.call("small", "fake question 2")  # a new quota day
    assert client.attempts_today() == 1


# ------------------- safeguard 3 under pressure: simultaneous callers
def test_simultaneous_threads_on_one_client_cannot_pass_the_cap(
        make_client, fake_backend, live):
    live(DAILY_CALL_CAP=5)
    client = make_client()
    barrier = threading.Barrier(25)
    outcomes = []

    def worker(i):
        barrier.wait()  # all 25 threads start at the same instant
        try:
            client.call("small", f"fake question {i}")
            outcomes.append("ok")
        except LLMBlockedError as exc:
            outcomes.append(exc.reason)

    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("ok") == 5
    assert outcomes.count(llm_client.CAP_REACHED) == 20
    assert fake_backend.count == 5
    assert client.attempts_today() == 5


def test_simultaneous_calls_from_many_clients_share_one_cap(
        make_client, fake_backend, live):
    live(DAILY_CALL_CAP=7)
    # Eight separate clients, one shared database, 40 threads
    # released together.
    clients = [make_client() for _ in range(8)]
    barrier = threading.Barrier(40)
    outcomes = []

    def worker(i):
        barrier.wait()
        try:
            clients[i % 8].call("small", f"fake question {i}")
            outcomes.append("ok")
        except LLMBlockedError as exc:
            outcomes.append(exc.reason)

    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("ok") == 7
    assert outcomes.count(llm_client.CAP_REACHED) == 33
    assert fake_backend.count == 7
    assert len(clients[0].attempt_log()) == 7  # one row per claim


def test_simultaneous_clients_get_distinct_throttle_slots(
        make_client, live):
    live(DAILY_CALL_CAP=20, MIN_REQUEST_INTERVAL_S=5.0)
    clients = [make_client() for _ in range(4)]
    barrier = threading.Barrier(12)

    def worker(i):
        barrier.wait()
        clients[i % 4].call("small", f"fake question {i}")

    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    slots = sorted(a["scheduled_ts"] for a in clients[0].attempt_log())
    assert len(slots) == 12
    gaps = [b - a for a, b in zip(slots, slots[1:])]
    assert all(gap >= 5.0 for gap in gaps)  # no shared time slot


CHILD_PROGRAM = textwrap.dedent("""
    import sys
    from pathlib import Path
    root, cache, calls, worker = sys.argv[1:5]
    sys.path.insert(0, root)
    import config
    import llm_client

    class FakeBackend:
        def generate(self, **_kwargs):
            return llm_client.BackendResult(
                text="ANSWER: ok", tokens_in=1, tokens_out=1)

    # Test-only set-up, done inside this throw-away script.
    config.LIVE_CALLS_ENABLED = True
    config.APPROVED_LIVE_MODELS = frozenset({"fake-small"})
    config.DAILY_CALL_CAP = 10
    config.MIN_REQUEST_INTERVAL_S = 0.0
    config.MODELS = {"small": "fake-small"}
    config.PRICES = {"fake-small": {"in": 1, "out": 1}}
    config.CACHE_DB_PATH = Path(cache)
    config.CALLS_DB_PATH = Path(calls)
    llm_client._make_backend = lambda: FakeBackend()

    client = llm_client.LLMClient()
    accepted = 0
    for i in range(6):
        try:
            client.call("small", f"worker {worker} fake question {i}")
            accepted += 1
        except llm_client.LLMBlockedError:
            pass
    print(accepted)
""")


def test_separate_programs_cannot_pass_the_cap_together(tmp_path):
    # Four real operating-system processes, one shared database file.
    child = tmp_path / "child.py"
    child.write_text(CHILD_PROGRAM, encoding="utf-8")
    cache_db = tmp_path / "shared_cache.db"
    calls_db = tmp_path / "shared_calls.db"
    procs = [
        subprocess.Popen(
            [sys.executable, "-I", str(child),
             str(config.PROJECT_ROOT), str(cache_db), str(calls_db),
             str(number)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for number in range(4)
    ]
    results = [p.communicate(timeout=120) for p in procs]
    for proc, (_out, err) in zip(procs, results):
        assert proc.returncode == 0, err
    accepted = sum(int(out.strip()) for out, _err in results)
    assert accepted == 10  # 24 tried, exactly the cap got through
    conn = sqlite3.connect(calls_db)
    rows = conn.execute("SELECT COUNT(*) FROM api_attempts").fetchone()
    conn.close()
    assert rows[0] == 10


def test_if_the_database_stays_locked_no_call_is_made(
        make_client, fake_backend, live, tmp_path, monkeypatch):
    live()
    monkeypatch.setattr(llm_client, "_BUSY_TIMEOUT_S", 0.2)
    client = make_client()
    blocker = sqlite3.connect(tmp_path / "neuroroute.db",
                              isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")  # another caller holds the lock
    try:
        with pytest.raises(LLMError, match="no call was made"):
            client.call("small", "fake question 1")
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    assert fake_backend.count == 0  # it failed closed


# ------------------------------------------------ safeguard 4: cache
def test_identical_call_is_replayed_from_cache(
        make_client, fake_backend, live):
    live()
    client = make_client()
    text1, step1 = client.call("small", "fake question 1")
    text2, step2 = client.call("small", "fake question 1")
    assert text1 == text2
    assert step1.cached is False and step2.cached is True
    assert step2.ms == step1.ms  # the recorded latency is replayed
    assert step2.shadow_usd == step1.shadow_usd
    assert fake_backend.count == 1


def test_cache_hits_do_not_count_as_live_calls(
        make_client, fake_backend, live):
    live(DAILY_CALL_CAP=1)
    client = make_client()
    client.call("small", "fake question 1")
    for _ in range(5):
        client.call("small", "fake question 1")  # replays are allowed
    assert client.attempts_today() == 1
    assert fake_backend.count == 1


def test_cached_replay_works_even_when_live_calls_are_off(
        make_client, fake_backend, live, configure):
    live()
    make_client().call("small", "fake question 1")
    configure(LIVE_CALLS_ENABLED=False)
    offline_client = make_client()
    text, step = offline_client.call("small", "fake question 1")
    assert step.cached is True and text == "ANSWER: fake reply"
    assert fake_backend.count == 1
    with pytest.raises(LLMBlockedError):  # a new question is blocked
        offline_client.call("small", "fake question 2")


def test_cache_key_changes_when_any_one_ingredient_changes(
        make_client, live, configure, tmp_path):
    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    image_a.write_bytes(b"fake image bytes A")
    image_b.write_bytes(b"fake image bytes B")
    live()
    client = make_client()
    q = "fake question 1"
    a = str(image_a)
    key = client.cache_key("small", q, a, 512, "tmpl-1")
    assert key == client.cache_key("small", q, a, 512, "tmpl-1")
    changed = {
        "model ID": client.cache_key("large", q, a, 512, "tmpl-1"),
        "prompt text": client.cache_key(
            "small", "fake question 2", a, 512, "tmpl-1"),
        "prompt-file hash": client.cache_key(
            "small", q, a, 512, "tmpl-2"),
        "image hash": client.cache_key(
            "small", q, str(image_b), 512, "tmpl-1"),
        "no image": client.cache_key("small", q, None, 512, "tmpl-1"),
        "token limit": client.cache_key("small", q, a, 256, "tmpl-1"),
    }
    configure(TEMPERATURE=0.5)
    changed["temperature"] = client.cache_key(
        "small", q, a, 512, "tmpl-1")
    configure(TEMPERATURE=0, THINKING_BUDGET=8)
    changed["thinking budget"] = client.cache_key(
        "small", q, a, 512, "tmpl-1")
    for ingredient, other_key in changed.items():
        assert other_key != key, ingredient
    assert len(set(changed.values())) == len(changed)


def test_a_changed_ingredient_means_a_new_call_not_a_stale_replay(
        make_client, fake_backend, live, configure):
    live()
    client = make_client()
    q = "fake question 1"
    client.call("small", q)
    client.call("small", q)                         # replay
    client.call("small", q, max_tokens=256)         # new call
    client.call("small", q, prompt_version="v2")    # new call
    configure(TEMPERATURE=0.5)
    client.call("small", q)                         # new call
    configure(TEMPERATURE=0, THINKING_BUDGET=8)
    client.call("small", q)                         # new call
    assert fake_backend.count == 5  # the first call plus four changes


def test_prompt_file_hash_follows_the_file_contents(tmp_path):
    template = tmp_path / "answer.txt"
    template.write_text("Answer in the shared template.",
                        encoding="utf-8")
    first = llm_client.prompt_file_hash(template)
    assert first == llm_client.prompt_file_hash(template)
    template.write_text("Answer in a different template.",
                        encoding="utf-8")
    assert llm_client.prompt_file_hash(template) != first


# --------------------------------------------- safeguard 5: interval
def test_requests_are_spaced_by_the_minimum_interval(
        make_client, fake_clock, live):
    live(MIN_REQUEST_INTERVAL_S=5.0)
    client = make_client()
    for i in range(3):
        client.call("small", f"fake question {i}")
    assert fake_clock.sleeps == [5.0, 5.0]  # no real time passes
    waits = [a["wait_s"] for a in client.attempt_log()]
    assert waits == [0.0, 5.0, 5.0]


def test_cache_replays_are_never_throttled(
        make_client, fake_clock, live):
    live(MIN_REQUEST_INTERVAL_S=5.0)
    client = make_client()
    client.call("small", "fake question 1")
    for _ in range(4):
        client.call("small", "fake question 1")
    assert fake_clock.sleeps == []


def test_throttle_wait_is_logged_apart_from_retries(
        make_client, fake_backend, live):
    live(MIN_REQUEST_INTERVAL_S=5.0)
    fake_backend.script = [TransientLLMError("503"), "ANSWER: ok"]
    client = make_client()
    client.call("small", "fake question 1")
    log = client.attempt_log()
    assert [a["kind"] for a in log] == ["first", "retry"]
    assert [a["wait_s"] for a in log] == [0.0, 3.0]  # 2 s then 3 s


# ------------------------------------------------------------ retries
def test_transient_errors_retry_after_2_4_8_seconds(
        make_client, fake_backend, fake_clock, live):
    live()
    fake_backend.script = [TransientLLMError("429"),
                           TransientLLMError("500"), "ANSWER: ok"]
    client = make_client()
    text, _step = client.call("small", "fake question 1")
    assert text == "ANSWER: ok"
    assert fake_clock.sleeps == [2, 4]
    kinds = [a["kind"] for a in client.attempt_log()]
    assert kinds == ["first", "retry", "retry"]
    assert client.attempts_today() == 3  # retries count to the cap


def test_gives_up_after_three_retries(
        make_client, fake_backend, fake_clock, live):
    live()
    fake_backend.script = [TransientLLMError("500")] * 4
    client = make_client()
    with pytest.raises(LLMError):
        client.call("small", "fake question 1")
    assert fake_clock.sleeps == [2, 4, 8]
    assert fake_backend.count == 4


# ------------------------------------------------- secrets and logs
def test_api_key_never_appears_in_errors_logs_or_databases(
        make_client, fake_backend, live, configure, monkeypatch,
        capsys, tmp_path):
    live()
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    fake_backend.script = [
        RuntimeError(f"auth failed for key {FAKE_KEY}")]
    client = make_client()
    with pytest.raises(LLMError) as err:
        client.call("small", "fake question 1")
    assert FAKE_KEY not in str(err.value)
    assert err.value.__cause__ is None
    configure(LIVE_CALLS_ENABLED=False)
    with pytest.raises(LLMBlockedError) as blocked:
        make_client().call("small", "fake question 2")
    assert FAKE_KEY not in str(blocked.value)
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out + captured.err
    for name in ("cache.db", "neuroroute.db"):
        conn = sqlite3.connect(tmp_path / name)
        dump = "\n".join(conn.iterdump())
        conn.close()
        assert FAKE_KEY not in dump


def test_redact_hides_the_key_and_key_shaped_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert FAKE_KEY not in llm_client.redact(f"bad key {FAKE_KEY}")
    shaped = "AIza" + "x" * 30
    assert shaped not in llm_client.redact(f"oops {shaped}")


def test_the_client_source_never_opens_the_env_file():
    source = (config.PROJECT_ROOT / "llm_client.py").read_text(
        encoding="utf-8")
    for forbidden in ("load_dotenv", "dotenv", "open(\".env\"",
                      "'.env'"):
        assert forbidden not in source


# ------------------------------------------------- costs and logging
def test_shadow_cost_counts_thinking_tokens_as_output():
    cost = llm_client.shadow_cost(
        "fake-small", 1_000_000, 500_000, 500_000,
        prices={"fake-small": {"in": 1.0, "out": 2.0}})
    assert cost == pytest.approx(1.0 + 2.0)


def test_unknown_model_price_raises():
    with pytest.raises(LLMError):
        llm_client.shadow_cost("no-such-model", 1, 1, 1, prices={})


def test_every_call_and_trace_is_logged(make_client, live, tmp_path):
    live()
    client = make_client()
    client.call("small", "fake question 1", request_id="r1")
    client.call("small", "fake question 1", request_id="r2")  # replay
    client.log_trace(config.Trace(
        request_id="r1",
        query=config.Query(id="q1", text="fake question 1")))
    conn = sqlite3.connect(tmp_path / "neuroroute.db")
    rows = conn.execute(
        "SELECT request_id, cached FROM calls ORDER BY id").fetchall()
    traces = conn.execute("SELECT request_id FROM traces").fetchall()
    conn.close()
    assert rows == [("r1", 0), ("r2", 1)]
    assert traces == [("r1",)]


def test_default_backend_without_a_key_sends_nothing(live):
    live()  # temporary databases; the REAL backend, no key set
    client = llm_client.LLMClient()
    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        client.call("small", "fake question 1")


# ------------------------------------------------- cache privacy
def cached_rows():
    import sqlite3

    with sqlite3.connect(config.CACHE_DB_PATH) as conn:
        return [r[0] for r in conn.execute("SELECT response_text FROM cache")]


@pytest.mark.parametrize("secret", [
    "AIza" + "A" * 30, "sk-" + "b" * 24, "password=Hunter2xyz",
    "Bearer abcdefgh12345678"])
@pytest.mark.parametrize("where", ["prompt", "reply"])
def test_likely_credentials_are_never_cached(live, make_client,
                                             fake_backend, secret, where):
    live()
    reply = secret if where == "reply" else "fine"
    fake_backend.script[:] = [reply, reply]
    client = make_client()
    prompt = secret if where == "prompt" else "hello"
    for _ in range(2):
        text, step = client.call("small", prompt)
        assert text == reply and not step.cached
        assert step.detail["cache"] == "skipped_sensitive"
    assert fake_backend.count == 2 and cached_rows() == []


def test_ordinary_policy_wording_is_still_cached(live, make_client,
                                                 fake_backend):
    live()
    client = make_client()
    prompt = "The password is never shared. Secret: keep doors shut."
    client.call("small", prompt)
    assert client.call("small", prompt)[1].cached
    assert fake_backend.count == 1 and len(cached_rows()) == 1


def test_error_log_is_redacted(live, make_client, fake_backend):
    import sqlite3

    live()
    fake_backend.script[:] = [RuntimeError("bad token=abc12345 here")]
    with pytest.raises(llm_client.LLMError) as info:
        make_client().call("small", "hi")
    with sqlite3.connect(config.CALLS_DB_PATH) as conn:
        logged = conn.execute("SELECT error FROM calls").fetchone()[0]
    assert "abc12345" not in logged + str(info.value)


# ------------------------------------------------- caller limits
@pytest.mark.parametrize("limits,reason,sent", [
    ({"max_attempts": 0}, "budget_calls", 0),
    ({"max_attempts": 2}, "budget_calls", 2),
    ({"time_left_s": 5}, "budget_time", 2)])   # back-off 2 s, then 4 s
def test_caller_limits_stop_retries(live, make_client, fake_backend,
                                    limits, reason, sent):
    live()
    fake_backend.script[:] = [llm_client.TransientLLMError("429")] * 4
    with pytest.raises(llm_client.LLMBudgetError) as info:
        make_client().call("small", "hi", **limits)
    assert info.value.reason == reason and fake_backend.count == sent


# ------------------------------------------------- Gemini backend
# Two kinds of fake. "sdk" replaces genai.Client. "wire" keeps the REAL
# installed SDK and replaces only the HTTP send, so what the SDK would
# put on the network is checked offline.
SECRET_BODY = "SECRET-BODY-TEXT"


def reply_of(text="ANSWER: Paris", finish="STOP", usage=True,
             version="served-model-1"):
    from google.genai import types

    parts = [] if text is None else [types.Part(text=text)]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(
            content=types.Content(parts=parts), finish_reason=finish)],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=7, candidates_token_count=3,
            thoughts_token_count=2) if usage else None,
        model_version=version)


class FakeSDK:
    def __init__(self):
        self.outcome = reply_of()
        self.created, self.requests, self.seconds = [], [], []
        self.closed = self.aclosed = 0
        self.create_error = self.close_error = None
        self.delay = 0.0                 # real seconds before answering
        self.cancelled = False
        self.during = None               # called while "on the wire"

    def __call__(self, **kwargs):              # genai.Client(...)
        self.created.append(kwargs)
        if self.create_error:
            raise self.create_error
        return self

    @property
    def models(self):
        return self

    @property
    def aio(self):
        return self

    async def generate_content(self, **kwargs):
        self.requests.append(kwargs)
        self.seconds.append(llm_client._attempt_seconds.get())
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if self.during:
            self.during()
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    async def aclose(self):
        self.aclosed += 1
        if self.close_error:
            raise self.close_error

    def close(self):
        self.closed += 1
        if self.close_error:
            raise self.close_error


@pytest.fixture
def loopback(monkeypatch):
    """asyncio on Windows connects to itself. Allow only this computer."""
    def connect(sock, address):
        if address[0] not in ("127.0.0.1", "::1"):
            raise RuntimeError("Network access is blocked in tests.")
        return _REAL_CONNECT(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


def allow_direct_calls(configure):
    configure(LIVE_CALLS_ENABLED=True, APPROVED_LIVE_MODELS=frozenset(
        {"fake-small", "any-model-from-config"}))


@pytest.fixture
def sdk(monkeypatch, configure, loopback):
    from google import genai

    allow_direct_calls(configure)

    fake = FakeSDK()
    monkeypatch.setattr(genai, "Client", fake)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    return fake


def generate(**changes):
    values = dict(model_id="fake-small", prompt="fake question",
                  image_path=None, max_tokens=64, temperature=0,
                  thinking_budget=None)
    values.update(changes)
    # Stand in for LLMClient, which reserves each attempt.
    ticket = llm_client._reserved_model.set(values["model_id"])
    try:
        return llm_client.GeminiBackend().generate(**values)
    finally:
        llm_client._reserved_model.reset(ticket)


def direct_generate():
    """A call that skips LLMClient: no reservation."""
    return llm_client.GeminiBackend().generate(
        model_id="fake-small", prompt="fake question", image_path=None,
        max_tokens=64, temperature=0, thinking_budget=None)


def api_error(code):
    from google.genai import errors

    return errors.APIError(code, {"error": {
        "code": code, "status": "X",
        "message": f"{SECRET_BODY} {FAKE_KEY}"}})


def assert_clean(error):
    shown = str(error)
    assert SECRET_BODY not in shown and FAKE_KEY not in shown
    assert error.__cause__ is None and error.__suppress_context__


@pytest.mark.parametrize("value", [None, ""])
def test_gemini_without_a_key_creates_no_client(sdk, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("GEMINI_API_KEY")
    else:
        monkeypatch.setenv("GEMINI_API_KEY", value)
    with pytest.raises(LLMError, match="not set"):
        generate()
    assert sdk.created == []


@pytest.mark.parametrize("name, data, why", [
    ("absent.png", None, "could not be read"),
    ("empty.png", b"", "empty or too large"),
    ("junk.png", b"not a picture", "not a readable image"),
    ("clip.mp3", b"x", "Only png, jpg and webp")])
def test_gemini_refuses_a_bad_image_before_creating_a_client(
        sdk, tmp_path, name, data, why):
    path = tmp_path / name
    if data is not None:
        path.write_bytes(data)
    with pytest.raises(LLMError, match=why):
        generate(image_path=str(path))
    assert sdk.created == []


def test_gemini_refuses_an_oversized_image(sdk, tmp_path, monkeypatch):
    path = tmp_path / "big.png"
    path.write_bytes(b"x" * 2048)
    monkeypatch.setattr(config, "MAX_IMAGE_MB", 0.001)
    with pytest.raises(LLMError, match="too large"):
        generate(image_path=str(path))
    assert sdk.created == []


def test_an_image_is_sent_as_bytes_beside_the_prompt(sdk, tmp_path):
    from PIL import Image
    path = tmp_path / "note.jpg"
    Image.new("RGB", (8, 8), "white").save(path, "JPEG")
    assert generate(image_path=str(path)).text == "ANSWER: Paris"
    assert len(sdk.created) == 1


def test_gemini_returns_text_tokens_and_served_model(sdk):
    result = generate()
    assert result == llm_client.BackendResult(
        "ANSWER: Paris", 7, 3, 2, "served-model-1")
    assert sdk.closed == 1


def test_gemini_missing_usage_and_version_become_zero_and_blank(sdk):
    sdk.outcome = reply_of(usage=False, version=None)
    assert generate() == llm_client.BackendResult("ANSWER: Paris")


def test_gemini_client_and_request_settings(sdk):
    generate(model_id="any-model-from-config", max_tokens=99,
             temperature=0.25)
    (made,), (sent,) = sdk.created, sdk.requests
    assert made["api_key"] == FAKE_KEY and made["vertexai"] is False
    options = made["http_options"]
    assert options.base_url == "https://generativelanguage.googleapis.com/"
    assert options.timeout == 15_000
    assert options.retry_options.attempts == 1
    assert options.client_args == {"follow_redirects": False}
    assert options.async_client_args["follow_redirects"] is False
    assert type(options.async_client_args["transport"]).__name__ == (
        "AsyncHTTPTransport")
    assert sent["model"] == "any-model-from-config"
    assert sent["contents"] == "fake question"
    settings = sent["config"]
    assert (settings.max_output_tokens, settings.temperature,
            settings.candidate_count) == (99, 0.25, 1)
    assert settings.thinking_config is None and settings.tools is None


def test_gemini_thinking_settings(sdk, monkeypatch):
    generate(thinking_budget=8)
    assert sdk.requests[-1]["config"].thinking_config.thinking_budget == 8
    monkeypatch.setattr(config, "THINKING_LEVEL", "minimal", raising=False)
    generate(thinking_budget=8)                  # the level wins
    thinking = sdk.requests[-1]["config"].thinking_config
    assert thinking.thinking_level.name == "MINIMAL"
    assert thinking.thinking_budget is None


@pytest.mark.parametrize("code", [408, 429, 500, 502, 503, 504])
def test_gemini_temporary_http_errors(sdk, code):
    sdk.outcome = api_error(code)
    with pytest.raises(TransientLLMError, match=str(code)) as info:
        generate()
    assert_clean(info.value)
    assert sdk.closed == 1


@pytest.mark.parametrize("code", [302, 400, 401, 403, 404])
def test_gemini_permanent_http_errors(sdk, code):
    sdk.outcome = api_error(code)
    with pytest.raises(LLMError, match=str(code)) as info:
        generate()
    assert not isinstance(info.value, TransientLLMError)
    assert_clean(info.value)


@pytest.mark.parametrize("library", ["httpx", "httpx2"])
@pytest.mark.parametrize("name", ["ReadTimeout", "ConnectTimeout",
                                  "ConnectError", "RemoteProtocolError"])
def test_gemini_network_errors_are_temporary(sdk, library, name):
    module = pytest.importorskip(library)
    sdk.outcome = getattr(module, name)(SECRET_BODY)
    with pytest.raises(TransientLLMError, match=name) as info:
        generate()
    assert_clean(info.value)


@pytest.mark.parametrize("where", ["create_error", "outcome"])
def test_gemini_unexpected_errors_never_repeat_their_text(sdk, where):
    setattr(sdk, where, ValueError(f"{SECRET_BODY} {FAKE_KEY}"))
    with pytest.raises(LLMError, match="ValueError") as info:
        generate()
    assert_clean(info.value)


@pytest.mark.parametrize("code,kind", [(429, TransientLLMError),
                                       (401, LLMError)])
def test_gemini_close_error_never_hides_the_request_error(sdk, code, kind):
    sdk.outcome = api_error(code)
    sdk.close_error = RuntimeError("close failed")
    with pytest.raises(kind, match=str(code)):
        generate()
    assert sdk.closed == 1 and sdk.aclosed == 1


def test_gemini_close_error_does_not_lose_a_good_reply(sdk):
    sdk.close_error = RuntimeError("close failed")
    assert generate().text == "ANSWER: Paris"


@pytest.mark.parametrize("bad,message", [
    (dict(finish="MAX_TOKENS"), "MAX_TOKENS"),
    (dict(finish="SAFETY"), "SAFETY"),
    (dict(finish=None), "NO_FINISH_REASON"),
    (dict(text=None), "no text"),
    (dict(text="   "), "no text")])
def test_gemini_incomplete_replies_fail_and_are_not_cached(
        live, sdk, bad, message):
    live()
    sdk.outcome = reply_of(**bad)
    with pytest.raises(LLMError, match=message):
        llm_client.LLMClient().call("small", "fake question 1")
    assert cached_rows() == [] and len(sdk.requests) == 1


def test_gemini_no_candidate_fails(sdk):
    from google.genai import types

    sdk.outcome = types.GenerateContentResponse(candidates=[])
    with pytest.raises(LLMError, match="not complete"):
        generate()


def test_gemini_live_off_never_creates_a_client(sandbox, sdk, configure):
    configure(LIVE_CALLS_ENABLED=False)
    with pytest.raises(LLMBlockedError):
        llm_client.LLMClient().call("small", "fake question 1")
    assert sdk.created == []


def test_gemini_goes_through_cache_cap_and_served_model(live, sdk):
    live(DAILY_CALL_CAP=1)
    client = llm_client.LLMClient()
    text, step = client.call("small", "fake question 1")
    assert text == "ANSWER: Paris"
    assert step.detail["served_model"] == "served-model-1"
    assert client.call("small", "fake question 1")[1].cached
    with pytest.raises(LLMBlockedError):
        client.call("small", "fake question 2")
    assert len(sdk.requests) == 1 and client.attempts_today() == 1


def test_gemini_retries_are_counted_one_attempt_each(live, sdk, fake_clock):
    live()
    sdk.outcome = api_error(503)
    client = llm_client.LLMClient()
    with pytest.raises(LLMError, match="after 3 retries"):
        client.call("small", "fake question 1")
    assert len(sdk.requests) == 4 and client.attempts_today() == 4
    assert fake_clock.sleeps == [2, 4, 8]


def test_cache_key_changes_with_the_thinking_level(make_client, monkeypatch):
    client = make_client()
    before = client.cache_key("small", "q")
    monkeypatch.setattr(config, "THINKING_LEVEL", "low", raising=False)
    assert client.cache_key("small", "q") != before


@pytest.fixture
def wire(monkeypatch, configure, loopback):
    """The real SDK; only the HTTP send is replaced."""
    allow_direct_calls(configure)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    for name in ("GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL",
                 "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
        monkeypatch.delenv(name, raising=False)

    class Wire:
        status, error = 200, None
        sent: list = []
        follow: list = []

    state = Wire()
    state.sent, state.follow = [], []

    def patch(module):
        async def send(client, request, **_kwargs):
            state.sent.append(request)
            state.follow.append(client.follow_redirects)
            if state.error:
                raise getattr(module, state.error)("down", request=request)
            body = {"error": {"code": state.status, "status": "X",
                              "message": SECRET_BODY}}
            if state.status == 200:
                body = {"candidates": [{
                    "content": {"parts": [{"text": "ANSWER: Paris"}]},
                    "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 7,
                                      "candidatesTokenCount": 3},
                    "modelVersion": "served-model-1"}
            return module.Response(
                state.status, json=body, request=request,
                headers={"location": "https://elsewhere.invalid/"})

        monkeypatch.setattr(module.AsyncClient, "send", send)

    for library in ("httpx", "httpx2"):
        try:
            patch(__import__(library))
        except ImportError:
            pass
    return state


def test_real_sdk_request_is_what_we_asked_for(wire, monkeypatch):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://evil.invalid/")
    result = generate()
    assert result == llm_client.BackendResult(
        "ANSWER: Paris", 7, 3, 0, "served-model-1")
    (request,), (follow,) = wire.sent, wire.follow
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.url.path.endswith("/models/fake-small:generateContent")
    assert request.headers["x-goog-api-key"] == FAKE_KEY
    assert FAKE_KEY not in str(request.url)
    assert set(request.extensions["timeout"].values()) == {15.0}
    assert follow is False
    body = json.loads(request.content)
    assert body["generationConfig"]["maxOutputTokens"] == 64
    assert body["generationConfig"]["temperature"] == 0


@pytest.mark.parametrize("status,kind", [
    (302, LLMError), (400, LLMError), (429, TransientLLMError),
    (500, TransientLLMError), (503, TransientLLMError)])
def test_real_sdk_sends_once_on_failure(wire, status, kind):
    wire.status = status
    with pytest.raises(kind) as info:
        generate()
    assert type(info.value) is kind and len(wire.sent) == 1
    assert SECRET_BODY not in str(info.value)


@pytest.mark.parametrize("error", ["ReadTimeout", "ConnectError"])
def test_real_sdk_sends_once_on_network_error(wire, error):
    wire.error = error
    with pytest.raises(TransientLLMError, match=error):
        generate()
    assert len(wire.sent) == 1


# ------------------------------------------------- direct-call guard
def test_direct_call_with_live_off_sends_nothing(wire, configure):
    configure(LIVE_CALLS_ENABLED=False)
    with pytest.raises(LLMBlockedError) as info:
        generate()
    assert info.value.reason == llm_client.LIVE_DISABLED
    assert wire.sent == []


def test_direct_call_with_the_shipped_settings_is_refused(sdk, monkeypatch):
    monkeypatch.undo()                     # back to config.py as written
    with pytest.raises(LLMBlockedError):
        generate()
    assert sdk.created == []


def test_direct_call_for_a_model_not_allowed_sends_nothing(wire):
    with pytest.raises(LLMBlockedError) as info:
        generate(model_id="some-other-model")
    assert info.value.reason == llm_client.MODEL_NOT_ALLOWED
    assert wire.sent == []


def test_backend_refuses_inside_an_event_loop(sdk):
    async def inside():
        generate()

    with pytest.raises(LLMError, match="event loop"):
        asyncio.run(inside())
    assert sdk.created == []


# ------------------------------------------------- one time budget
@pytest.mark.parametrize("left", [0, -1])
def test_expired_deadline_starts_no_attempt(live, sdk, left):
    live()
    client = llm_client.LLMClient()
    with pytest.raises(llm_client.LLMBudgetError) as info:
        client.call("small", "fake question 1", time_left_s=left)
    assert info.value.reason == "budget_time"
    assert sdk.created == [] and client.attempts_today() == 0


def test_throttle_past_the_deadline_uses_no_attempt(live, sdk, fake_clock):
    live(MIN_REQUEST_INTERVAL_S=6.0)
    client = llm_client.LLMClient()
    client.call("small", "fake question 1")
    with pytest.raises(llm_client.LLMBudgetError):
        client.call("small", "fake question 2", time_left_s=3)
    assert len(sdk.requests) == 1 and client.attempts_today() == 1


def test_a_slow_request_is_cancelled_at_the_deadline(live, sdk):
    live()
    sdk.delay = 30.0
    client = llm_client.LLMClient()
    start = time.monotonic()
    with pytest.raises(llm_client.LLMBudgetError) as info:
        client.call("small", "fake question 1", time_left_s=0.5)
    assert info.value.reason == "budget_time"
    assert time.monotonic() - start < 3.0
    assert sdk.cancelled and sdk.aclosed == 1 and sdk.closed == 1
    assert len(sdk.requests) == 1 and client.attempts_today() == 1
    assert cached_rows() == []


def test_a_late_reply_is_not_cached(live, sdk, fake_clock):
    live()
    sdk.during = lambda: fake_clock.sleep(30)      # good, but too late
    client = llm_client.LLMClient()
    with pytest.raises(llm_client.LLMBudgetError):
        client.call("small", "fake question 1", time_left_s=20)
    assert cached_rows() == [] and client.attempts_today() == 1


def test_retries_share_one_deadline(live, sdk, fake_clock):
    live()
    sdk.outcome = api_error(503)
    sdk.during = lambda: fake_clock.sleep(7)       # each attempt takes 7 s
    client = llm_client.LLMClient()
    start = fake_clock.now()
    with pytest.raises(llm_client.LLMBudgetError) as info:
        client.call("small", "fake question 1", time_left_s=20)
    assert info.value.reason == "budget_time"
    assert sdk.seconds == [pytest.approx(20), pytest.approx(11)]
    assert len(sdk.requests) == 2 and client.attempts_today() == 2
    assert fake_clock.now() - start <= 20


def test_no_deadline_means_no_caller_limit(live, sdk):
    live()
    llm_client.LLMClient().call("small", "fake question 1")
    assert sdk.seconds == [None]


# ------------------------------------------------- database locks
@pytest.mark.parametrize("which", ["CALLS_DB_PATH", "CACHE_DB_PATH"])
def test_database_lock_wait_is_bounded_by_the_budget(live, sdk, which):
    live()
    client = llm_client.LLMClient()
    holder = sqlite3.connect(getattr(config, which), isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        start = time.monotonic()
        with pytest.raises(llm_client.LLMBudgetError) as info:
            client.call("small", "fake question 1", time_left_s=0.5)
        took = time.monotonic() - start
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert info.value.reason == "budget_time" and took < 3.0
    assert sdk.requests == [] and client.attempts_today() == 0


def test_lock_after_a_timely_reply_keeps_the_reply(live, sdk):
    live()
    client = llm_client.LLMClient()
    holder = sqlite3.connect(config.CACHE_DB_PATH, isolation_level=None)
    sdk.during = lambda: holder.execute("BEGIN EXCLUSIVE")
    try:
        text, step = client.call("small", "fake question 1", time_left_s=2)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert text == "ANSWER: Paris"
    assert step.detail["cache"] == "skipped_locked" and cached_rows() == []


# ------------------------------------------------- real sockets
def local_server(mode):
    """A server on 127.0.0.1 that never finishes its reply."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    seen = {"connections": 0, "hung_up": threading.Event()}

    def serve():
        try:
            connection, _ = listener.accept()
            seen["connections"] += 1
            connection.recv(65536)
            if mode == "trickle":          # bytes keep arriving
                connection.sendall(b"HTTP/1.1 200 OK" + bytes([13, 10])
                                   + b"Content-Length: 500"
                                   + bytes([13, 10, 13, 10]))
                for _ in range(200):
                    time.sleep(0.1)
                    connection.sendall(b" ")
            else:                          # silent
                connection.settimeout(20)
                while connection.recv(1024):
                    pass
                seen["hung_up"].set()
        except OSError:
            seen["hung_up"].set()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return listener, thread, seen


@pytest.mark.parametrize("mode", ["silent", "trickle"])
def test_real_connection_is_closed_at_the_deadline(
        live, monkeypatch, configure, loopback, mode):
    live()
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    listener, server, seen = local_server(mode)
    monkeypatch.setattr(llm_client, "_GEMINI_URL",
                        f"http://127.0.0.1:{listener.getsockname()[1]}/")
    client = llm_client.LLMClient()
    before = threading.active_count()
    start = time.monotonic()
    try:
        with pytest.raises(llm_client.LLMBudgetError):
            client.call("small", "fake question 1", time_left_s=3)
        assert time.monotonic() - start < 6.0
        assert seen["hung_up"].wait(3), "the connection stayed open"
        server.join(3)
        assert seen["connections"] == 1 and client.attempts_today() == 1
        assert threading.active_count() < before       # only server ended
        assert cached_rows() == []
    finally:
        listener.close()


# ------------------------------------------------- one-use reservation
def test_direct_call_with_live_on_is_refused(sdk):
    with pytest.raises(LLMBlockedError) as info:
        direct_generate()
    assert info.value.reason == llm_client.NOT_RESERVED
    assert sdk.created == []


def test_reservation_for_another_model_is_refused(sdk):
    ticket = llm_client._reserved_model.set("any-model-from-config")
    try:
        with pytest.raises(LLMBlockedError):
            direct_generate()
    finally:
        llm_client._reserved_model.reset(ticket)
    assert sdk.created == []


def test_client_call_is_accepted_and_leaves_no_reservation(live, sdk):
    live()
    text, _ = llm_client.LLMClient().call("small", "fake question 1")
    assert text == "ANSWER: Paris" and len(sdk.requests) == 1
    assert llm_client._reserved_model.get() is None
    with pytest.raises(LLMBlockedError):
        direct_generate()
    assert len(sdk.requests) == 1


def test_one_reservation_allows_only_one_request(live, sdk, monkeypatch):
    live()

    class Twice(llm_client.GeminiBackend):
        def generate(self, **kwargs):
            super().generate(**kwargs)
            return super().generate(**kwargs)

    monkeypatch.setattr(llm_client, "_make_backend", Twice)
    client = llm_client.LLMClient()
    with pytest.raises(LLMBlockedError) as info:
        client.call("small", "fake question 1")
    assert info.value.reason == llm_client.NOT_RESERVED
    assert len(sdk.requests) == 1 and client.attempts_today() == 1
    assert llm_client._reserved_model.get() is None


@pytest.mark.parametrize("failure", [
    TransientLLMError("busy"), LLMError("bad"), RuntimeError("boom"),
    KeyboardInterrupt()])
def test_a_failure_leaves_no_reservation(live, make_client, fake_backend,
                                         failure):
    live()
    seen = []

    def generate_and_fail(**_kwargs):        # never uses the reservation
        seen.append(llm_client._reserved_model.get())
        raise failure

    fake_backend.generate = generate_and_fail
    with pytest.raises((LLMError, KeyboardInterrupt)):
        make_client().call("small", "fake question 1")
    assert seen and set(seen) == {"fake-small"}
    assert llm_client._reserved_model.get() is None


def test_a_real_backend_failure_uses_up_the_reservation(live, sdk):
    live()
    sdk.outcome = api_error(400)
    with pytest.raises(LLMError, match="400"):
        llm_client.LLMClient().call("small", "fake question 1")
    assert llm_client._reserved_model.get() is None
    with pytest.raises(LLMBlockedError):
        direct_generate()
    assert len(sdk.requests) == 1


def test_only_llm_client_touches_the_gemini_sdk():
    others = [p for p in config.PROJECT_ROOT.glob("*.py")
              if p.name != "llm_client.py"]
    assert len(others) == 6
    for path in others:
        source = path.read_text(encoding="utf-8")
        for word in ("google.genai", "from google import", "GeminiBackend",
                     "_reserved_model"):
            assert word not in source, f"{path.name}: {word}"


# ------------------------------------------------- the live path
def test_executor_runs_one_request_through_the_real_backend(
        live, wire, tmp_path):
    import executor

    live()
    for expected_cached in (0, 1):
        client = llm_client.LLMClient()
        trace = executor.run(
            config.Query("r", "What is the capital city of France?"),
            executor.Components(
                llm=client, verifier=executor.FakeVerifier(),
                reliability_path=tmp_path / "none.json"))
        assert trace.status == "RETURNED_UNVERIFIED"
        assert trace.graph.name == "fast" and trace.answer == "Paris"
        assert trace.totals["cached_calls"] == expected_cached
        assert trace.totals["trace_saved"]
    assert len(wire.sent) == 1 and client.attempts_today() == 1


def test_the_gemini_key_is_used_even_if_google_api_key_is_set(
        wire, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "FAKE-OTHER-key")
    generate()
    (request,) = wire.sent
    assert request.headers["x-goog-api-key"] == FAKE_KEY


def test_slow_dns_overruns_but_connects_to_nothing_afterwards(
        live, monkeypatch, loopback):
    """A KNOWN LIMIT: a DNS lookup cannot be cancelled, so the call
    returns late. It must still send nothing."""
    live()
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    monkeypatch.setattr(llm_client, "_GEMINI_URL",
                        f"http://slow.invalid:{port}/")
    real_lookup, lookups = socket.getaddrinfo, []

    def slow_lookup(host, *args, **kwargs):
        if host in ("slow.invalid", b"slow.invalid"):
            lookups.append(host)
            time.sleep(6)
            return real_lookup("127.0.0.1", *args, **kwargs)
        return real_lookup(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", slow_lookup)
    client = llm_client.LLMClient()
    start = time.monotonic()
    try:
        with pytest.raises(llm_client.LLMBudgetError):
            client.call("small", "fake question 1", time_left_s=4)
        assert time.monotonic() - start >= 6          # late
        assert len(lookups) == 1
        listener.settimeout(1)
        with pytest.raises(socket.timeout):           # nothing connected
            listener.accept()
        assert cached_rows() == [] and client.attempts_today() == 1
    finally:
        listener.close()


# ------------------------------------------------- async network block
LOOP_CLASSES = [getattr(asyncio, name) for name in
                ("ProactorEventLoop", "SelectorEventLoop")
                if hasattr(asyncio, name)]


@pytest.mark.parametrize("loop_class", LOOP_CLASSES)
@pytest.mark.parametrize("address", ["192.0.2.1", "198.51.100.7"])
def test_async_connections_outside_this_computer_are_blocked(
        loopback, loop_class, address):
    loop = loop_class()
    try:
        with pytest.raises(RuntimeError, match="Async network access"):
            loop.run_until_complete(asyncio.wait_for(
                asyncio.open_connection(address, 9), 2))
    finally:
        loop.close()


@pytest.mark.parametrize("loop_class", LOOP_CLASSES)
def test_async_connections_to_this_computer_still_work(loopback, loop_class):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    async def connect():
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(*listener.getsockname()), 5)
        writer.close()
        await writer.wait_closed()

    loop = loop_class()
    try:
        loop.run_until_complete(connect())
        listener.settimeout(5)
        listener.accept()[0].close()
    finally:
        loop.close()
        listener.close()
