"""Tests for hybrid retrieval. The vector layer is faked so each test controls both rankings."""

import pytest

import retrieval


class FakeVectorStore:
    """Stands in for the `vector_store` module inside retrieval.py."""

    def __init__(self, chunks, vector_order):
        self._chunks = {c["chunk_id"]: c for c in chunks}
        self._vector_order = vector_order          # chunk ids, best first
        self.calls = []

    def _paper_ok(self, chunk, paper_ids):
        return not paper_ids or chunk["paper_id"] in paper_ids

    def query(self, question, db_path, paper_ids=None, top_k=6):
        self.calls.append(("query", paper_ids, top_k))
        ids = [i for i in self._vector_order if self._paper_ok(self._chunks[i], paper_ids)][:top_k]
        return [{**self._chunks[i], "score": round(0.9 - 0.1 * n, 4)} for n, i in enumerate(ids)]

    def get_chunks(self, db_path, paper_ids=None):
        self.calls.append(("get_chunks", paper_ids))
        return [{**c, "score": 0.0} for c in self._chunks.values() if self._paper_ok(c, paper_ids)]

    def get_chunk_count(self, db_path):
        return len(self._chunks)

    def similarities(self, question, chunk_ids, db_path):
        return {i: 0.25 for i in chunk_ids}


def _chunk(cid, text, paper="p1"):
    return {"chunk_id": cid, "text": text, "paper_id": paper, "filename": f"{paper}.pdf",
            "page_number": 1, "section": "Body", "score": 0.0}


CHUNKS = [
    _chunk("c1", "Message passing aggregates neighbour features in graph networks."),
    _chunk("c2", "The proposed GATv2 layer replaces static attention with dynamic attention."),
    _chunk("c3", "Training converged after fifty epochs on a single GPU."),
    _chunk("c4", "Regularisation with dropout reduced overfitting on small datasets.", paper="p2"),
]


@pytest.fixture
def fake(monkeypatch):
    retrieval.clear_cache()
    store = FakeVectorStore(CHUNKS, vector_order=["c1", "c3", "c4", "c2"])
    monkeypatch.setattr(retrieval, "vs", store)
    yield store
    retrieval.clear_cache()


def test_vector_mode_returns_vector_order(fake):
    hits = retrieval.retrieve("anything", "db", top_k=3, mode="vector")

    assert [h["chunk_id"] for h in hits] == ["c1", "c3", "c4"]
    assert all(h["retrieval"] == "vector" for h in hits)


def test_bm25_mode_finds_exact_term_the_vector_search_ranks_last(fake):
    hits = retrieval.retrieve("GATv2", "db", top_k=2, mode="bm25")

    assert [h["chunk_id"] for h in hits] == ["c2"]
    assert hits[0]["retrieval"] == "bm25"
    assert hits[0]["score"] == 0.25  # cosine similarity filled in for display


def test_hybrid_surfaces_a_keyword_only_match(fake):
    """Vector search ranks c2 fourth; BM25 ranks it first. With top_k=2 only the fusion brings it in."""
    vector_only = retrieval.retrieve("GATv2 attention", "db", top_k=2, mode="vector")
    hybrid = retrieval.retrieve("GATv2 attention", "db", top_k=2, mode="hybrid")

    assert "c2" not in [h["chunk_id"] for h in vector_only]
    assert "c2" in [h["chunk_id"] for h in hybrid]


def test_hybrid_keeps_a_vector_only_match(fake):
    hybrid = retrieval.retrieve("GATv2 attention", "db", top_k=3, mode="hybrid")

    assert "c1" in [h["chunk_id"] for h in hybrid]  # vector's best, no keyword overlap


def test_chunk_found_by_both_retrievers_is_labelled_and_ranked_first(fake):
    hits = retrieval.retrieve("message passing graph networks", "db", top_k=3, mode="hybrid")

    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["retrieval"] == "both"
    assert hits[0]["fusion_score"] is not None


def test_hybrid_with_no_keyword_match_falls_back_to_vector_order(fake):
    hits = retrieval.retrieve("zzzz", "db", top_k=2, mode="hybrid")

    assert [h["chunk_id"] for h in hits] == ["c1", "c3"]


def test_top_k_is_respected(fake):
    assert len(retrieval.retrieve("graph", "db", top_k=1, mode="hybrid")) == 1


def test_paper_filter_is_applied_to_both_retrievers(fake):
    hits = retrieval.retrieve("dropout overfitting graph", "db", paper_ids=["p2"], top_k=5, mode="hybrid")

    assert {h["paper_id"] for h in hits} == {"p2"}


def test_unknown_mode_is_rejected(fake):
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        retrieval.retrieve("x", "db", mode="semantic")


def test_default_mode_is_hybrid(fake):
    hits = retrieval.retrieve("graph", "db", top_k=2)

    assert any(h["fusion_score"] is not None for h in hits)


def test_keyword_index_is_cached_until_cleared(fake):
    retrieval.retrieve("graph", "db", mode="bm25")
    retrieval.retrieve("attention", "db", mode="bm25")
    assert [c for c in fake.calls if c[0] == "get_chunks"] == [("get_chunks", None)]

    retrieval.clear_cache()
    retrieval.retrieve("graph", "db", mode="bm25")
    assert len([c for c in fake.calls if c[0] == "get_chunks"]) == 2
