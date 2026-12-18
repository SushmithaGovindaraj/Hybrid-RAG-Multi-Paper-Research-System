"""Tests for the ChromaDB layer. Uses a real (temporary) ChromaDB and a fake embedder."""

import pytest

import vector_store as vs
from conftest import make_chunk


@pytest.fixture
def store(chroma_path, fake_embeddings):
    chunks = [
        make_chunk("p1", "gnn.pdf", 1, 0, "Graph neural networks aggregate messages from neighbouring nodes.", "Methods"),
        make_chunk("p1", "gnn.pdf", 2, 0, "Training used the Adam optimiser with a learning rate of 0.001.", "Experiments"),
        make_chunk("p2", "svm.pdf", 1, 0, "Support vector machines maximise the margin between classes.", "Introduction"),
        make_chunk("p2", "svm.pdf", 3, 0, "The kernel trick maps inputs into a higher dimensional space.", "Methods"),
    ]
    assert vs.add_chunks(chunks, chroma_path) == 4
    return chroma_path


def test_add_chunks_reports_count(store):
    assert vs.get_chunk_count(store) == 4


def test_adding_nothing_is_a_no_op(chroma_path, fake_embeddings):
    assert vs.add_chunks([], chroma_path) == 0


def test_reindexing_the_same_chunks_does_not_duplicate(store):
    vs.add_chunks([make_chunk("p1", "gnn.pdf", 1, 0, "Graph neural networks aggregate messages.", "Methods")], store)

    assert vs.get_chunk_count(store) == 4


def test_query_returns_most_relevant_chunk_with_metadata(store):
    hits = vs.query("margin between classes", store, top_k=2)

    top = hits[0]
    assert top["filename"] == "svm.pdf" and top["page_number"] == 1
    assert top["section"] == "Introduction"
    assert top["chunk_id"] and top["text"]
    assert 0.0 < top["score"] <= 1.0


def test_query_can_be_restricted_to_one_paper(store):
    hits = vs.query("margin kernel graph", store, paper_ids=["p1"], top_k=10)

    assert {h["paper_id"] for h in hits} == {"p1"}


def test_query_can_be_restricted_to_several_papers(store):
    hits = vs.query("margin kernel graph", store, paper_ids=["p1", "p2"], top_k=10)

    assert {h["paper_id"] for h in hits} == {"p1", "p2"}


def test_top_k_larger_than_store_is_clamped(store):
    assert len(vs.query("anything", store, top_k=50)) == 4


def test_query_on_empty_store_returns_nothing(chroma_path, fake_embeddings):
    assert vs.query("anything", chroma_path) == []


def test_delete_paper_removes_only_its_chunks(store):
    vs.delete_paper("p1", store)

    assert vs.get_chunk_count(store) == 2
    assert {h["paper_id"] for h in vs.query("graph margin", store, top_k=10)} == {"p2"}


def test_get_chunks_returns_all_or_filtered(store):
    assert len(vs.get_chunks(store)) == 4
    assert {c["paper_id"] for c in vs.get_chunks(store, ["p2"])} == {"p2"}


def test_get_chunks_on_empty_store(chroma_path, fake_embeddings):
    assert vs.get_chunks(chroma_path) == []


def test_similarities_matches_query_scores(store):
    hits = vs.query("margin between classes", store, top_k=4)
    sims = vs.similarities("margin between classes", [h["chunk_id"] for h in hits], store)

    for h in hits:
        assert sims[h["chunk_id"]] == pytest.approx(h["score"], abs=1e-3)


def test_similarities_with_no_ids(store):
    assert vs.similarities("anything", [], store) == {}


def test_list_papers(store):
    papers = {p["paper_id"]: p["filename"] for p in vs.list_papers(store)}

    assert papers == {"p1": "gnn.pdf", "p2": "svm.pdf"}
