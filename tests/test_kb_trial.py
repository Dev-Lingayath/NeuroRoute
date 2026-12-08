"""The experimental SQuAD index: it stays away from the application's
knowledge base, downloads nothing, and is compared without changing
anything. All text here is made up and the embedder is a stand-in."""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
import pytest

import config
import data_prep
import evaluate


def embed(texts):
    """Bag of words in the real dimension, so alike texts sit together."""
    out = np.zeros((len(texts), config.KB_EMBED_DIM))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            at = int(hashlib.sha256(word.encode()).hexdigest(), 16)
            out[row, at % config.KB_EMBED_DIM] += 1.0
        out[row] /= np.linalg.norm(out[row]) or 1.0
    return out


RAW = {"squad": {
    "train": pd.DataFrame([
        {"title": "Used_Article", "context": "Rivers carry water to the sea."},
        {"title": "Unused_Article", "context": "Nobody asked about this."}]),
    "validation": pd.DataFrame([
        {"title": "Held_Article", "context": "Mountains rise above plains."}]),
}}
SPLITS = {"train": [data_prep.Item(
    id="squad-1", source="squad", split="train", text="Where do rivers go?",
    answer_key="['the sea']", kb_title="Used_Article",
    review_status="public_dataset")]}


@pytest.fixture
def places(tmp_path, monkeypatch):
    """A made-up handbook and a stand-in for the application's index."""
    handbook = tmp_path / "handbook"
    handbook.mkdir()
    (handbook / "01_leave.md").write_text(
        "Staff get twenty one days of annual leave.", encoding="utf-8")
    live = tmp_path / "kb"
    monkeypatch.setattr(config, "KB_DIR", live)
    monkeypatch.setattr(config, "KB_TRIAL_DIR", tmp_path / "kb_trial")
    data_prep.build_handbook_kb(embed=embed, kb_dir=live,
                                handbook_dir=handbook)
    return handbook, live, tmp_path / "kb_trial"


def files(folder):
    return {p.relative_to(folder).as_posix():
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def build(places, **kwargs):
    handbook, _, _ = places
    return data_prep.build_trial_kb(embed=embed, splits=SPLITS, raw=RAW,
                                    handbook_dir=handbook, **kwargs)


def test_the_trial_index_goes_to_its_own_folder(places):
    _, live, trial = places
    before = files(live)
    manifest = build(places)
    assert files(live) == before
    assert (trial / "manifest.json").is_file()
    assert manifest["scope"] == "squad-and-handbook"
    assert manifest["squad_titles"] == ["Held_Article", "Used_Article"]
    assert manifest["chunks_by_source"] == {"squad": 2, "handbook": 1}


@pytest.mark.parametrize("where", ["same", "inside", "around"])
def test_it_refuses_to_write_near_the_application_index(places, where):
    _, live, _ = places
    target = {"same": live, "inside": live / "trial",
              "around": live.parent}[where]
    before = files(live)
    with pytest.raises(data_prep.DataPrepError, match="must not touch"):
        build(places, kb_dir=target)
    assert files(live) == before


def test_missing_squad_files_stop_it(places, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_RAW_DIR", tmp_path / "nothing")
    with pytest.raises(data_prep.DataPrepError, match="Nothing is downloaded"):
        data_prep.build_trial_kb(embed=embed, splits=SPLITS)
    assert not config.KB_TRIAL_DIR.exists()


def test_an_edited_handbook_is_noticed_in_the_combined_index(places):
    handbook, _, trial = places
    build(places)
    data_prep.HandbookRetriever(embed=embed, kb_dir=trial,
                                handbook_dir=handbook).close()
    (handbook / "01_leave.md").write_text("Changed.", encoding="utf-8")
    with pytest.raises(data_prep.RetrievalUnavailable, match="handbook"):
        data_prep.HandbookRetriever(embed=embed, kb_dir=trial,
                                    handbook_dir=handbook)


def hit(cid, text, source, title, score):
    return data_prep.Hit(cid, text, score, 1 - score, source, title)


def test_the_comparison_counts_losses_and_intrusions():
    def item(key, source, answer=None, title=None):
        return data_prep.Item(id=key, source=source, split="tune",
                              text=key, answer_key=answer, kb_title=title)

    items = {"tune": [
        item("leave", "handbook_simple", "21"),
        item("river", "squad", "['the sea']", "Used_Article"),
        item("risky", "high_risk"), item("sum", "gsm8k", "4")]}
    page = hit("h1", "Leave is 21 days.", "handbook", "01_leave", 0.8)
    wiki = hit("s1", "Rivers reach the sea.", "squad", "Used_Article", 0.9)
    result = evaluate.compare_retrieval(
        items, lambda q, k: [page],
        lambda q, k: [wiki] if q != "sum" else [page],
        "Leave is 21 days.", cutoff=0.85)
    row = result["splits"]["tune"]
    assert row["handbook_answers_lost"] == ["leave"]
    assert row["handbook_only"]["handbook_answer_in_top_3"]["k"] == 1
    assert row["with_squad"]["handbook_answer_in_top_3"]["k"] == 0
    assert row["with_squad"]["squad_answer_in_top_3"]["k"] == 1
    assert row["with_squad"]["squad_article_in_top_3"]["k"] == 1
    risk = row["squad_passages_in_company_searches"][
        "risk_and_lookalike_questions"]
    assert (risk["questions"], risk["top_1_is_squad"]["k"]) == (1, 1)
    assert risk["same_top_3_passages_as_before"]["k"] == 0
    assert result["cutoff_in_use"] == 0.85
    assert "text" not in str(result["splits"])


def test_a_source_filter_searches_only_that_source(places):
    handbook, _, trial = places
    build(places)
    search = data_prep.HandbookRetriever(embed=embed, kb_dir=trial,
                                         handbook_dir=handbook)
    try:
        question = "Do rivers carry water to the sea?"
        assert search(question, 3)[0].source == "squad"
        assert [h.source for h in search(question, 3, source="handbook")] \
            == ["handbook"]
        assert len(search(question, 3)) == 3         # unfiltered as before
    finally:
        search.close()


def test_the_risk_experiment_counts_what_the_filter_changes():
    def item(key, source, answer=None, title=None):
        return data_prep.Item(id=key, source=source, split="calib",
                              text=key, answer_key=answer, kb_title=title)

    items = {"calib": [
        item("risky", "high_risk"), item("missed", "high_risk"),
        item("leave", "handbook_simple", "21"),
        item("river", "squad", "['the sea']", "Used_Article")]}
    page = hit("h1", "Leave is 21 days.", "handbook", "01_leave", 0.8)
    wiki = hit("s1", "Rivers reach the sea.", "squad", "Used_Article", 0.9)
    result = evaluate.compare_risk_search(
        items, lambda q, k: [wiki, page], lambda q, k: [page],
        lambda q, k: [page], "Leave is 21 days.",
        flagged=lambda text: text in ("risky", "river"), cutoff=0.85)
    risk = result["risk_questions"]["calib"]["high_risk"]

    def general(name):
        return risk[name]["general_passages"]["k"]

    assert general("search_everything") == 2
    assert general("handbook_only_for_every_one_of_these") == 0
    assert general("handbook_only_when_the_gate_flags") == 1   # one missed
    assert risk["flagged_by_the_gate"]["k"] == 1
    assert risk["best_handbook_passage_below_cutoff"]["k"] == 2
    squad = result["questions_with_answer_keys"]["calib"]["squad"]
    routed = squad["handbook_only_when_the_gate_flags"]
    assert routed["compared_with_searching_everything"]["lost"] == ["river"]
    assert routed["recall_answer_in_top_3"]["k"] == 0
    assert result["handbook_passages_dropped_by_the_filter"]["k"] == 0
    assert "text" not in str(result["risk_questions"])


def test_an_evidence_pass_is_worded_as_screening_not_proof():
    import executor
    passage = data_prep.Hit("p1", "Staff get 21 days of leave.", 0.9, 0.1,
                            "handbook", "01_leave")

    def agrees(premise, claim):
        return (0.0, 0.99, 0.01)

    result = executor.check_nli("Staff get 21 days of leave.", [passage],
                                agrees)
    assert result.status == "pass"
    assert result.reason == executor.EVIDENCE_SCREEN_PASS
    assert "screening only" in result.reason
    assert "does not show" in result.reason
    assert "verified" not in result.reason


def test_the_application_never_opens_the_trial_index():
    import app
    import executor
    import inspect
    for module in (app, executor):
        assert "KB_TRIAL_DIR" not in inspect.getsource(module)
    assert config.KB_TRIAL_DIR != config.KB_DIR
    assert config.KB_DIR.name == "kb"
