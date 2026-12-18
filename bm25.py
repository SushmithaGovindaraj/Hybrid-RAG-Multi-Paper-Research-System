"""
A small, dependency-free BM25 (Okapi) index for keyword retrieval.

Used next to the vector search: embeddings capture meaning but can miss exact terms
(model names, acronyms, numbers), which BM25 handles well.
"""

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were with".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens with common English stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed list of documents. Document ids are list positions."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_len: List[int] = []
        self._postings: Dict[str, List[Tuple[int, int]]] = {}  # term -> [(doc, term frequency)]

        for doc_id, text in enumerate(documents):
            tokens = tokenize(text)
            self._doc_len.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self._postings.setdefault(term, []).append((doc_id, freq))

        self._n_docs = len(documents)
        self._avg_len = (sum(self._doc_len) / self._n_docs) if self._n_docs else 0.0

    def _idf(self, term: str) -> float:
        df = len(self._postings.get(term, ()))
        # "+1" inside the log keeps the weight positive even for very common terms.
        return math.log(1 + (self._n_docs - df + 0.5) / (df + 0.5))

    def top_n(self, query: str, n: int) -> List[Tuple[int, float]]:
        """Return up to `n` (doc_id, score) pairs, best first. Documents with no match are omitted."""
        scores: Dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, freq in postings:
                length_norm = 1 - self.b + self.b * self._doc_len[doc_id] / self._avg_len
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * freq * (self.k1 + 1) / (
                    freq + self.k1 * length_norm
                )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:n]
