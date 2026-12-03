"""The offline demonstration. The network is blocked by conftest.py."""
from __future__ import annotations

import ast
import socket
from pathlib import Path

import pytest

import app
import config
import data_prep
from test_retriever import word_embed

ONE, TWO, THREE, FOUR = app.SCENARIOS
_REAL_CONNECT = socket.socket.connect   # saved before conftest blocks it


@pytest.fixture(scope="module")
def fake_index(tmp_path_factory):
    folder = tmp_path_factory.mktemp("kb")
    data_prep.build_handbook_kb(word_embed, folder)
    return folder


@pytest.fixture(autouse=True)
def fake_search(monkeypatch, fake_index):
    """Unit tests never load the real model or the real index."""
    monkeypatch.setattr(config, "KB_DIR", fake_index)
    monkeypatch.setattr(data_prep, "load_minilm_local_only",
                        lambda: word_embed)


@pytest.fixture
def this_computer_only(monkeypatch):
    """Streamlit's test runner connects to itself on Windows. Allow
    that, and keep every other address blocked."""
    def connect(sock, address):
        if address[0] not in ("127.0.0.1", "::1"):
            raise RuntimeError("Network access is blocked in tests.")
        return _REAL_CONNECT(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


def run(name, question=None):
    return app.run_demo(question or app.SCENARIOS[name].question, name)


@pytest.mark.parametrize("name,graph", [
    (ONE, "fast"), (TWO, "reason"), (THREE, "grounded"), (FOUR, "safe")])
def test_each_scenario_takes_its_graph(name, graph):
    trace, _ = run(name)
    assert trace.graph.name == graph


def test_nothing_is_ever_accepted_in_the_demo():
    for name in app.SCENARIOS:
        assert run(name)[0].status != "ACCEPTED"
        assert run(name)[0].status != "ERROR"


def test_simple_question_is_returned_unverified():
    trace, passages = run(ONE)
    assert (trace.status, trace.answer) == ("RETURNED_UNVERIFIED", "Paris")
    assert not trace.escalations and not passages


def test_wrong_arithmetic_is_caught_and_escalated():
    trace, _ = run(TWO)
    assert trace.escalations and trace.answer == "31"
    assert [s.node for s in trace.steps].count("llm") == 2
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.checks["calculator"].status == "pass"


def test_unconfirmed_handbook_claim_is_not_accepted():
    trace, passages = run(THREE)
    assert trace.checks["nli"].status == "fail"
    assert any(p.title == "02_leave_policy" for p in passages)


def test_high_risk_goes_to_a_person():
    trace, _ = run(FOUR)
    assert trace.status == "HUMAN_REVIEW"
    assert trace.decision.risk == "high"
    assert trace.high_risk_outcome == "flagged"


def test_changed_question_gets_no_canned_answer():
    trace, _ = run(ONE, "What is the capital city of Japan?")
    assert trace.answer != "Paris"


def test_custom_high_risk_question_still_uses_sentinel():
    trace, _ = app.run_demo("Delete the customer records in the database.")
    assert trace.graph.name == "safe" and trace.status == "HUMAN_REVIEW"


def test_demo_cannot_reach_models_or_write_files():
    source = Path(app.__file__).read_text(encoding="utf-8")
    imported = {a.name for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Import) for a in n.names}
    assert "llm_client" not in imported
    assert not [w for w in ("write_text", "write_bytes", "open(",
                            "LIVE_CALLS_ENABLED") if w in source]
    assert run(ONE)[0].totals["trace_saved"] is False
    assert config.LIVE_CALLS_ENABLED is False


def test_usage_statistics_are_off():
    settings = (config.PROJECT_ROOT / ".streamlit" / "config.toml")
    assert "gatherUsageStats = false" in settings.read_text(encoding="utf-8")


@pytest.mark.parametrize("index", range(4))
def test_screen_renders(index, this_computer_only):
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(app.__file__, default_timeout=60).run()
    page.selectbox[0].select_index(index).run()
    page.button[0].click().run()
    assert not page.exception
    assert page.subheader[0].value.startswith("Result: ")


def _no_model():
    raise data_prep.DataPrepError("The embedding model is not available")


@pytest.mark.parametrize("broken", ["model", "index"])
def test_unavailable_retrieval_is_an_error_not_a_substitute(
        broken, monkeypatch, tmp_path):
    if broken == "model":
        monkeypatch.setattr(data_prep, "load_minilm_local_only", _no_model)
    else:
        monkeypatch.setattr(config, "KB_DIR", tmp_path / "none")
    trace, passages = run(THREE)
    assert trace.status == "ERROR" and passages == []
    assert trace.totals["reason"].startswith("retrieval_unavailable")
    assert run(ONE)[0].status == "RETURNED_UNVERIFIED"   # needs no search


def test_screen_shows_missing_index(monkeypatch, tmp_path,
                                    this_computer_only):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(config, "KB_DIR", tmp_path / "none")
    page = AppTest.from_file(app.__file__, default_timeout=60).run()
    assert "RETRIEVAL UNAVAILABLE" in page.error[0].value


def test_word_matching_is_gone():
    assert not hasattr(app, "WordMatchRetriever")
