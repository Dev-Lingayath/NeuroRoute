"""Handbook-only index and retriever. Fake embeddings only: these tests
check the plumbing, not how good the search is."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

import config
import data_prep as dp
import executor


def word_embed(texts):
    """Bag of hashed words: texts sharing words are close. NOT MiniLM."""
    rows = np.zeros((len(texts), config.KB_EMBED_DIM))
    for row, text in zip(rows, texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            row[int.from_bytes(digest[:4], "big") % len(row)] += 1.0
        row /= np.linalg.norm(row) or 1.0
    return rows


PAGES = {"01_leave": "Annual leave is twenty one days. " * 5,
         "02_travel": "Hotel travel claims need receipts. " * 5}


@pytest.fixture
def pages(tmp_path):
    folder = tmp_path / "hb"
    folder.mkdir()
    for name, text in PAGES.items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def kb(tmp_path, pages):
    folder = tmp_path / "kb"
    dp.build_handbook_kb(word_embed, folder, pages)
    return folder


@pytest.fixture
def opened(kb, pages):
    retriever = dp.HandbookRetriever(word_embed, kb, pages)
    yield retriever
    retriever.close()


def test_manifest_records_model_source_and_chunking(kb, pages):
    manifest = json.loads((kb / "manifest.json").read_text("utf-8"))
    assert manifest["scope"] == "handbook-only"
    assert manifest["embedding_model"] == config.EMBEDDING_MODEL_NAME
    assert manifest["embedding_revision"] == (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    assert (manifest["embedding_dim"], manifest["distance"]) == (384, "cosine")
    assert (manifest["chunk_words"], manifest["overlap_words"]) == (150, 30)
    assert manifest["handbook_version"] == "4.5"
    assert manifest["handbook_sha256"] == dp.handbook_hash(pages)
    assert manifest["handbook_titles"] == sorted(PAGES)
    assert manifest["chunks_by_source"] == {"squad": 0, "handbook": 2}
    assert dp.check_kb(kb) == []


def test_real_handbook_gives_the_existing_115_chunks(tmp_path):
    manifest = dp.build_handbook_kb(word_embed, tmp_path / "kb")
    assert manifest["n_chunks"] == 115
    assert len(manifest["handbook_titles"]) == 13


def test_retrieval_returns_passages_metadata_and_distance(opened):
    hits = opened("annual leave days", 2)
    assert [h.title for h in hits] == ["01_leave", "02_travel"]
    first = hits[0]
    assert (first.id, first.source) == ("handbook:01-leave:0", "handbook")
    assert "Annual leave" in first.text
    assert first.score == pytest.approx(1.0 - first.distance)
    assert 0.0 <= first.distance < hits[1].distance
    assert len(opened("hotel", 1)) == 1
    assert len(opened("hotel", 50)) == 2


def test_executor_uses_the_retriever(opened):
    components = executor.Components(llm=None, retriever=opened)
    identity = executor.component_identities(components)["retriever"]
    assert identity["declared"]["name"] == "HandbookRetriever"
    assert identity["declared"]["embedder"] == "injected"


def test_missing_index_is_an_explicit_error(tmp_path, pages):
    with pytest.raises(dp.RetrievalUnavailable, match="missing"):
        dp.HandbookRetriever(word_embed, tmp_path / "none", pages)
    assert not (tmp_path / "none").exists()


def test_manifest_without_database_is_missing(kb, pages, tmp_path):
    lonely = tmp_path / "clone"        # only the tracked manifest
    lonely.mkdir()
    (lonely / "manifest.json").write_bytes((kb / "manifest.json").read_bytes())
    with pytest.raises(dp.RetrievalUnavailable, match="missing"):
        dp.HandbookRetriever(word_embed, lonely, pages)


@pytest.mark.parametrize("key,value", [
    ("embedding_revision", "other"), ("chunk_words", 99),
    ("content_sha256", "0" * 64)])
def test_changed_manifest_is_refused(kb, pages, key, value):
    file = kb / "manifest.json"
    manifest = json.loads(file.read_text("utf-8"))
    manifest[key] = value
    file.write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(dp.RetrievalUnavailable):
        dp.HandbookRetriever(word_embed, kb, pages)


def test_edited_handbook_makes_the_index_stale(kb, pages):
    (pages / "01_leave.md").write_text("Changed.", encoding="utf-8")
    with pytest.raises(dp.RetrievalUnavailable, match="out of date"):
        dp.HandbookRetriever(word_embed, kb, pages)


def test_missing_model_is_an_explicit_error(kb, pages, tmp_path, configure):
    configure(MODELS_DIR=tmp_path / "no_models")

    def absent():
        raise dp.DataPrepError("The embedding model is not available offline")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dp, "load_minilm_local_only", absent)
        with pytest.raises(dp.RetrievalUnavailable, match="not available"):
            dp.HandbookRetriever(None, kb, pages)


def test_wrong_query_dimension_is_refused(kb, pages):
    retriever = dp.HandbookRetriever(lambda t: np.ones((len(t), 3)), kb, pages)
    with pytest.raises(dp.RetrievalUnavailable, match="shape"):
        retriever("anything", 1)
    retriever.close()


def test_build_needs_an_embedder(tmp_path, pages):
    with pytest.raises(dp.DataPrepError, match="embedding function"):
        dp.build_handbook_kb(None, tmp_path / "kb", pages)
