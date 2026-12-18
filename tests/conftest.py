"""Shared fixtures. Nothing here needs a network connection, an API key or the embedding model."""

import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# `main` reads its folders from the environment at import time; point them at a temp dir
# so importing it in tests never creates uploads/ or chroma_db/ inside the repository.
_SESSION_TMP = tempfile.mkdtemp(prefix="hybrid-rag-tests-")
os.environ["UPLOAD_DIR"] = os.path.join(_SESSION_TMP, "uploads")
os.environ["CHROMA_DB_DIR"] = os.path.join(_SESSION_TMP, "chroma_db")
os.environ["PAPERS_META_FILE"] = os.path.join(_SESSION_TMP, "papers_meta.json")
os.environ.pop("ANTHROPIC_API_KEY", None)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeEmbedder:
    """Deterministic bag-of-words embedder (hashing trick). Lets tests exercise the real
    ChromaDB code path without downloading a sentence-transformers model."""

    dim = 256

    def encode(self, texts, batch_size=32, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, hash(token) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Replace the sentence-transformers model with FakeEmbedder."""
    import vector_store

    monkeypatch.setattr(vector_store, "_EMBED_MODEL", FakeEmbedder())
    return FakeEmbedder


@pytest.fixture
def chroma_path(tmp_path, monkeypatch):
    """Fresh ChromaDB directory, with the module-level client cache reset."""
    import vector_store

    monkeypatch.setattr(vector_store, "_CLIENT", None)
    monkeypatch.setattr(vector_store, "_COLLECTION", None)
    monkeypatch.setattr(vector_store, "_DB_PATH", "")
    return str(tmp_path / "chroma")


def make_chunk(paper_id, filename, page, index, text, section="Body"):
    return {
        "paper_id": paper_id,
        "filename": filename,
        "page_number": page,
        "section": section,
        "chunk_index": index,
        "chunk_text": text,
    }
