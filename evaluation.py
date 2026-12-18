"""
Retrieval evaluation against a golden question set.

Each golden question names the paper and the page(s) that contain the answer. A retrieval
is a hit when one of those pages is among the top-k results. This measures the retriever
only; it says nothing about the quality of the generated answer.
"""

import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

RetrieveFn = Callable[[str, int], List[Dict[str, Any]]]  # (question, k) -> hits


def load_golden_set(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["questions"]


def _first_rank(hits: List[Dict[str, Any]], source: str, pages: List[int]) -> Optional[int]:
    """1-based rank of the first hit on an acceptable page, or None."""
    for rank, hit in enumerate(hits, start=1):
        if hit["filename"] == source and hit["page_number"] in pages:
            return rank
    return None


def _summarise(ranks: List[Optional[int]], ks: Iterable[int]) -> Dict[str, Any]:
    n = len(ranks)
    return {
        "n": n,
        "hit_at": {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in ks},
        "mrr": sum(1.0 / r for r in ranks if r is not None) / n,
    }


def evaluate(
    retrieve: RetrieveFn,
    questions: List[Dict[str, Any]],
    ks: Iterable[int] = (1, 3),
) -> Dict[str, Any]:
    """
    Run every question through `retrieve` and compute hit@k and MRR, overall and per question type.
    Also returns per-question ranks and the median retrieval latency in milliseconds.
    """
    if not questions:
        raise ValueError("The golden set is empty.")

    ks = tuple(sorted(set(ks)))
    depth = max(ks)
    per_question, latencies_ms = [], []

    for q in questions:
        start = time.perf_counter()
        hits = retrieve(q["question"], depth)
        latencies_ms.append((time.perf_counter() - start) * 1000)

        top = hits[0] if hits else None
        per_question.append({
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "expected": f"{q['source']} p.{'/'.join(map(str, q['pages']))}",
            "rank": _first_rank(hits, q["source"], q["pages"]),
            "top_result": f"{top['filename']} p.{top['page_number']}" if top else "-",
        })

    by_type = {
        qtype: _summarise([p["rank"] for p in per_question if p["type"] == qtype], ks)
        for qtype in sorted({p["type"] for p in per_question})
    }
    return {
        **_summarise([p["rank"] for p in per_question], ks),
        "by_type": by_type,
        "per_question": per_question,
        "median_latency_ms": statistics.median(latencies_ms),
    }
