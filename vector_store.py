"""
Vector store: ChromaDB persistence with sentence-transformers embeddings.

Supports adding and deleting chunks and querying them with metadata filters.
Keyword and hybrid retrieval build on top of this module in `retrieval.py`.
"""

import hashlib
import os
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np
from chromadb.config import Settings

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ── singleton embedding model ────────────────────────────────────────────────
_EMBED_MODEL = None


def get_embed_model():
    """Load the sentence-transformers model once (the import is heavy, so it is lazy)."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        from sentence_transformers import SentenceTransformer

        print("[VectorStore] Loading embedding model…")
        _EMBED_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("[VectorStore] Model ready.")
    return _EMBED_MODEL


def embed(texts: List[str]) -> List[List[float]]:
    model = get_embed_model()
    return model.encode(texts, batch_size=32, show_progress_bar=False).tolist()


# ── ChromaDB client ──────────────────────────────────────────────────────────

_CLIENT = None
_COLLECTION = None
_DB_PATH: str = ""


def _get_collection(db_path: str):
    global _CLIENT, _COLLECTION, _DB_PATH
    if _COLLECTION is None or db_path != _DB_PATH:
        _DB_PATH = db_path
        _CLIENT = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        _COLLECTION = _CLIENT.get_or_create_collection(
            name="research_papers",
            metadata={"hnsw:space": "cosine"},
        )
    return _COLLECTION


def _paper_filter(paper_ids: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    if not paper_ids:
        return None
    if len(paper_ids) == 1:
        return {"paper_id": paper_ids[0]}
    return {"paper_id": {"$in": list(paper_ids)}}


def _chunk_id(chunk: Dict[str, Any]) -> str:
    """Stable id, so re-indexing the same paper overwrites instead of duplicating."""
    raw = f"{chunk['paper_id']}_{chunk['page_number']}_{chunk['chunk_index']}"
    return hashlib.md5(raw.encode(), usedforsecurity=False).hexdigest()


# ── public API ───────────────────────────────────────────────────────────────

def add_chunks(chunks: List[Dict[str, Any]], db_path: str) -> int:
    """Embed and upsert a list of chunk dicts into ChromaDB."""
    if not chunks:
        return 0
    col = _get_collection(db_path)
    texts, ids, metas = [], [], []

    for ch in chunks:
        texts.append(ch["chunk_text"])
        ids.append(_chunk_id(ch))
        metas.append({
            "paper_id":    ch["paper_id"],
            "filename":    ch["filename"],
            "page_number": ch["page_number"],
            "section":     ch["section"],
            "chunk_index": ch["chunk_index"],
        })

    embeddings = embed(texts)
    col.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metas)
    return len(ids)


def delete_paper(paper_id: str, db_path: str):
    """Remove all chunks belonging to a paper."""
    col = _get_collection(db_path)
    col.delete(where={"paper_id": paper_id})


def _hit(chunk_id: str, text: str, meta: Dict[str, Any], score: float) -> Dict[str, Any]:
    return {
        "chunk_id":    chunk_id,
        "text":        text,
        "score":       round(float(score), 4),
        "paper_id":    meta["paper_id"],
        "filename":    meta["filename"],
        "page_number": meta["page_number"],
        "section":     meta["section"],
    }


def query(
    question: str,
    db_path: str,
    paper_ids: Optional[List[str]] = None,
    top_k: int = 6,
) -> List[Dict[str, Any]]:
    """
    Vector search. If paper_ids is given, restrict to those papers.
    `score` is the cosine similarity between question and chunk.
    """
    col = _get_collection(db_path)
    total = col.count()
    if total == 0:
        return []

    results = col.query(
        query_embeddings=[embed([question])[0]],
        n_results=min(top_k, total),
        where=_paper_filter(paper_ids),
        include=["documents", "metadatas", "distances"],
    )

    return [
        _hit(cid, doc, meta, 1 - dist)  # cosine distance -> similarity
        for cid, doc, meta, dist in zip(
            results["ids"][0], results["documents"][0],
            results["metadatas"][0], results["distances"][0],
        )
    ]


def get_chunks(db_path: str, paper_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Return every stored chunk (optionally for some papers); score is 0.0. Used to build the keyword index."""
    col = _get_collection(db_path)
    if col.count() == 0:
        return []
    data = col.get(where=_paper_filter(paper_ids), include=["documents", "metadatas"])
    return [
        _hit(cid, doc, meta, 0.0)
        for cid, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
    ]


def similarities(question: str, chunk_ids: List[str], db_path: str) -> Dict[str, float]:
    """Cosine similarity between the question and specific stored chunks."""
    if not chunk_ids:
        return {}
    col = _get_collection(db_path)
    data = col.get(ids=list(chunk_ids), include=["embeddings"])
    q = np.asarray(embed([question])[0], dtype="float32")
    q_norm = float(np.linalg.norm(q)) or 1.0
    out = {}
    for cid, vec in zip(data["ids"], data["embeddings"]):
        v = np.asarray(vec, dtype="float32")
        denom = (float(np.linalg.norm(v)) or 1.0) * q_norm
        out[cid] = round(float(np.dot(q, v) / denom), 4)
    return out


def list_papers(db_path: str) -> List[Dict[str, str]]:
    """Return unique papers in the store."""
    col = _get_collection(db_path)
    total = col.count()
    if total == 0:
        return []
    sample = col.get(limit=min(total, 5000), include=["metadatas"])
    seen, papers = set(), []
    for meta in sample["metadatas"]:
        pid = meta["paper_id"]
        if pid not in seen:
            seen.add(pid)
            papers.append({"paper_id": pid, "filename": meta["filename"]})
    return papers


def get_chunk_count(db_path: str) -> int:
    return _get_collection(db_path).count()
