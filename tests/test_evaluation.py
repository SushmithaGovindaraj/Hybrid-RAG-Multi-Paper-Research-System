"""Tests for the evaluation helpers and the shape of the bundled golden set."""

import pytest

from evaluation import evaluate, load_golden_set
from conftest import ROOT

SAMPLE_DIR = ROOT / "data" / "sample_papers"
GOLDEN = ROOT / "eval" / "golden_set.json"


def _hit(filename, page):
    return {"filename": filename, "page_number": page}


def _question(qid, source="a.pdf", pages=(1,), qtype="exact"):
    return {"id": qid, "type": qtype, "question": f"question {qid}", "source": source, "pages": list(pages)}


def test_perfect_retrieval():
    questions = [_question("q1", pages=[2]), _question("q2", "b.pdf", [1])]
    answers = {"question q1": [_hit("a.pdf", 2)], "question q2": [_hit("b.pdf", 1)]}

    result = evaluate(lambda q, k: answers[q][:k], questions, ks=(1, 3))

    assert result["hit_at"] == {1: 1.0, 3: 1.0} and result["mrr"] == 1.0


def test_rank_and_mrr():
    questions = [_question("q1", pages=[2])]
    hits = [_hit("a.pdf", 9), _hit("a.pdf", 8), _hit("a.pdf", 2)]

    result = evaluate(lambda q, k: hits[:k], questions, ks=(1, 3))

    assert result["per_question"][0]["rank"] == 3
    assert result["hit_at"] == {1: 0.0, 3: 1.0}
    assert result["mrr"] == pytest.approx(1 / 3)


def test_any_listed_page_counts():
    questions = [_question("q1", pages=[1, 3])]

    result = evaluate(lambda q, k: [_hit("a.pdf", 3)], questions, ks=(1,))

    assert result["hit_at"][1] == 1.0


def test_right_page_of_the_wrong_paper_is_a_miss():
    questions = [_question("q1", "a.pdf", [1])]

    result = evaluate(lambda q, k: [_hit("b.pdf", 1)], questions, ks=(1,))

    assert result["per_question"][0]["rank"] is None
    assert result["mrr"] == 0.0


def test_results_are_split_by_question_type():
    questions = [_question("a", qtype="exact"), _question("b", qtype="paraphrase")]

    def retrieve(question, k):
        return [_hit("a.pdf", 1)] if question == "question a" else [_hit("a.pdf", 5)]

    result = evaluate(retrieve, questions, ks=(1,))

    assert result["by_type"]["exact"]["hit_at"][1] == 1.0
    assert result["by_type"]["paraphrase"]["hit_at"][1] == 0.0


def test_retriever_is_asked_for_the_deepest_cutoff():
    depths = []

    def retrieve(question, k):
        depths.append(k)
        return []

    evaluate(retrieve, [_question("q1")], ks=(1, 3, 5))

    assert depths == [5]


def test_no_results_does_not_crash():
    result = evaluate(lambda q, k: [], [_question("q1")], ks=(1,))

    assert result["per_question"][0]["top_result"] == "-"


def test_latency_is_reported():
    assert evaluate(lambda q, k: [], [_question("q1")], ks=(1,))["median_latency_ms"] >= 0.0


def test_empty_golden_set_is_rejected():
    with pytest.raises(ValueError):
        evaluate(lambda q, k: [], [])


# ── the bundled golden set ───────────────────────────────────────────────────

def test_golden_set_is_well_formed():
    questions = load_golden_set(GOLDEN)

    assert len(questions) >= 15
    assert len({q["id"] for q in questions}) == len(questions)
    assert {q["type"] for q in questions} == {"exact", "paraphrase", "mixed"}


def test_golden_set_points_at_pages_that_exist():
    import pymupdf

    for q in load_golden_set(GOLDEN):
        pdf = SAMPLE_DIR / q["source"]
        assert pdf.exists(), f"{q['id']}: missing {pdf.name}"
        with pymupdf.open(pdf) as doc:
            assert all(1 <= p <= doc.page_count for p in q["pages"]), f"{q['id']}: page out of range"
