"""Reciprocal rank fusion (RRF) for combining ranked result lists."""

from typing import Dict, Hashable, List, Sequence, Tuple


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Hashable]],
    k: int = 60,
) -> List[Tuple[Hashable, float]]:
    """
    Merge several ranked lists of item ids into one.

    Each list contributes 1 / (k + rank) per item (rank starts at 1). Only ranks are used,
    so scores from different retrievers (cosine similarity, BM25) never need to be put on
    the same scale. Ties keep the order in which items were first seen.
    """
    scores: Dict[Hashable, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])  # sorted() is stable
