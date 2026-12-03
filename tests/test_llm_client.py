"""tests/test_llm_client.py - proves the five financial safeguards.

Every test uses a fake backend and temporary databases. Most also use
a fake clock. The network is blocked, so a test that tried to reach
Gemini would fail loudly. Questions such as "fake question 1" are
obviously fake.

LLMClient() takes no arguments. Tests change settings by patching
config.py values (the "configure" and "live" fixtures in conftest.py).
"""
import inspect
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


def test_default_backend_placeholder_cannot_call_gemini(live):
    live()  # temporary databases; the REAL backend placeholder is used
    client = llm_client.LLMClient()
    with pytest.raises(LLMError, match="not implemented"):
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
