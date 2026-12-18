"""
Retrieval with three modes:

  vector  – embedding similarity only (ChromaDB)
  bm25    – keyword matching only (BM25)
  hybrid  – both lists merged with reciprocal rank fusion (default)

Hybrid retrieval helps when a question contains exact terms (acronyms, model names,
numbers) that embeddings blur, or when wording differs from the text so that keywords
miss but embeddings still match. The mode can be set with RETRIEVAL_MODE.
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import vector_store as vs
from bm25 import BM25Index
from fusion import reciprocal_rank_fusion

MODES = ("hybrid", "vector", "bm25")
DEFAULT_MODE = os.getenv("RETRIEVAL_MODE", "hybrid")
CANDIDATE_FACTOR = 4   # each retriever contributes top_k * 4 candidates to the fusion
MIN_CANDIDATES = 20

# The keyword index is rebuilt in memory from the stored chunks. Cache it per
# (database, chunk count, paper selection) so repeated questions are cheap.
_BM25_CACHE: Dict[Tuple, Tuple[Dict[str, Dict[str, Any]], List[str], BM25Index]] = {}
_MAX_CACHE_ENTRIES = 8


def clear_cache() -> None:
    """Forget cached keyword indexes (call after papers are added or removed)."""
    _BM25_CACHE.clear()


def _keyword_index(db_path: str, paper_ids: Optional[List[str]]):
    key = (db_path, vs.get_chunk_count(db_path), tuple(sorted(paper_ids or ())))
    if key not in _BM25_CACHE:
        if len(_BM25_CACHE) >= _MAX_CACHE_ENTRIES:
            _BM25_CACHE.clear()
        chunks = vs.get_chunks(db_path, paper_ids)
        by_id = {c["chunk_id"]: c for c in chunks}
        order = [c["chunk_id"] for c in chunks]
        _BM25_CACHE[key] = (by_id, order, BM25Index([c["text"] for c in chunks]))
    return _BM25_CACHE[key]


def _keyword_ranking(question: str, db_path: str, paper_ids: Optional[List[str]], n: int):
    by_id, order, index = _keyword_index(db_path, paper_ids)
    return by_id, [order[i] for i, _ in index.top_n(question, n)]


def retrieve(
    question: str,
    db_path: str,
    paper_ids: Optional[List[str]] = None,
    top_k: int = 6,
    mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Return up to `top_k` chunks for the question.

    Each hit has: chunk_id, text, paper_id, filename, page_number, section, and
      score        – cosine similarity to the question (shown to users),
      fusion_score – the RRF score that decided the order (hybrid mode only),
      retrieval    – "vector", "bm25" or "both": which retriever(s) found it.
    """
    mode = mode or DEFAULT_MODE
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode {mode!r}; choose one of {MODES}.")

    if mode == "vector":
        return [{**h, "fusion_score": None, "retrieval": "vector"}
                for h in vs.query(question, db_path, paper_ids, top_k)]

    candidates = max(top_k * CANDIDATE_FACTOR, MIN_CANDIDATES)

    if mode == "bm25":
        by_id, ranked_ids = _keyword_ranking(question, db_path, paper_ids, top_k)
        sims = vs.similarities(question, ranked_ids, db_path)
        return [{**by_id[cid], "score": sims.get(cid, 0.0), "fusion_score": None, "retrieval": "bm25"}
                for cid in ranked_ids]

    # hybrid
    vector_hits = vs.query(question, db_path, paper_ids, candidates)
    vector_by_id = {h["chunk_id"]: h for h in vector_hits}
    by_id, keyword_ids = _keyword_ranking(question, db_path, paper_ids, candidates)

    fused = reciprocal_rank_fusion([[h["chunk_id"] for h in vector_hits], keyword_ids])[:top_k]

    keyword_only = [cid for cid, _ in fused if cid not in vector_by_id]
    extra_sims = vs.similarities(question, keyword_only, db_path)
    keyword_set = set(keyword_ids)

    hits = []
    for cid, fusion_score in fused:
        in_vector = cid in vector_by_id
        base = vector_by_id[cid] if in_vector else by_id[cid]
        hits.append({
            **base,
            "score": base["score"] if in_vector else extra_sims.get(cid, 0.0),
            "fusion_score": round(fusion_score, 5),
            "retrieval": "both" if in_vector and cid in keyword_set else ("vector" if in_vector else "bm25"),
        })
    return hits
