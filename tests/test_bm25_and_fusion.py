"""Tests for the BM25 index and reciprocal rank fusion (pure Python, no models)."""

import pytest

from bm25 import BM25Index, tokenize
from fusion import reciprocal_rank_fusion

DOCS = [
    "Graph neural networks aggregate information from neighbouring nodes.",
    "Support vector machines find a maximum margin hyperplane.",
    "Convolutional networks learn spatial filters for image classification.",
    "The attention mechanism weighs every token against every other token.",
]


# ── tokenizer ────────────────────────────────────────────────────────────────

def test_tokenize_lowercases_and_drops_punctuation_and_stopwords():
    assert tokenize("The Cat, and the DOG!") == ["cat", "dog"]


def test_tokenize_keeps_numbers_and_hyphenated_parts():
    assert tokenize("BERT-base uses 110M parameters") == ["bert", "base", "uses", "110m", "parameters"]


# ── BM25 ─────────────────────────────────────────────────────────────────────

def test_matching_document_ranks_first():
    index = BM25Index(DOCS)

    ranking = index.top_n("maximum margin hyperplane", n=4)

    assert ranking[0][0] == 1


def test_rare_term_outweighs_common_term():
    docs = ["network network network model", "network model rare", "model model model"]
    index = BM25Index(docs)

    ranking = index.top_n("network rare", n=3)

    assert ranking[0][0] == 1  # the only document with the rare term


def test_only_documents_with_matches_are_returned():
    index = BM25Index(DOCS)

    ranking = index.top_n("hyperplane", n=4)

    assert [i for i, _ in ranking] == [1]


def test_unknown_or_empty_query_returns_nothing():
    index = BM25Index(DOCS)

    assert index.top_n("zzzz qqqq", n=3) == []
    assert index.top_n("", n=3) == []
    assert index.top_n("the and of", n=3) == []  # only stopwords


def test_scores_are_non_negative_and_sorted():
    index = BM25Index(DOCS)

    scores = [s for _, s in index.top_n("networks token image", n=4)]

    assert all(s > 0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_empty_corpus_is_allowed():
    assert BM25Index([]).top_n("anything", n=3) == []


def test_longer_documents_are_normalised():
    short = "kernel trick"
    long = "kernel trick " + " ".join(f"filler{i}" for i in range(200))
    index = BM25Index([long, short])

    ranking = index.top_n("kernel trick", n=2)

    assert ranking[0][0] == 1


# ── reciprocal rank fusion ───────────────────────────────────────────────────

def test_item_ranked_well_by_both_lists_wins():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d", "a"]])

    # b: ranks 2 and 1 -> 1/62 + 1/61; a: ranks 1 and 3 -> 1/61 + 1/63
    assert fused[0][0] == "b"
    assert fused[1][0] == "a"


def test_item_in_only_one_list_still_appears():
    fused = dict(reciprocal_rank_fusion([["a"], ["b"]]))

    assert set(fused) == {"a", "b"}
    assert fused["a"] == pytest.approx(fused["b"])


def test_scores_follow_the_rrf_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60))

    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_empty_rankings_give_empty_result():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_ties_are_broken_by_first_appearance():
    fused = reciprocal_rank_fusion([["x", "y"], ["y", "x"]])

    assert [item for item, _ in fused] == ["x", "y"]
