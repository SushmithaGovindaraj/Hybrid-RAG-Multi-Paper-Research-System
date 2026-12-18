"""
Compare vector, keyword (BM25) and hybrid retrieval on the bundled sample papers.

    python scripts/evaluate_retrieval.py            # print a report
    python scripts/evaluate_retrieval.py --save     # also write eval/results.json

Uses the real embedding model (downloaded on first run, about 90 MB) and a temporary
ChromaDB. No API key is needed: only retrieval is evaluated, not the generated answers.
"""

import argparse
import json
import platform
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pdf_processor as pp  # noqa: E402
import retrieval  # noqa: E402
import vector_store as vs  # noqa: E402
from evaluation import evaluate, load_golden_set  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample_papers"
GOLDEN_PATH = ROOT / "eval" / "golden_set.json"
RESULTS_PATH = ROOT / "eval" / "results.json"
KS = (1, 3)
CHUNK_SIZE, OVERLAP = 800, 150


def index_sample_papers(db_path: str) -> int:
    total = 0
    for pdf in sorted(SAMPLE_DIR.glob("*.pdf")):
        pages = pp.extract_pages(str(pdf), pdf.stem, pdf.name)
        total += vs.add_chunks(pp.chunk_pages(pages, CHUNK_SIZE, OVERLAP), db_path)
    return total


def row(label: str, s: dict) -> str:
    hits = " | ".join(f"{s['hit_at'][k]:.2f}" for k in KS)
    return f"| {label} | {s['n']} | {hits} | {s['mrr']:.2f} |"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="write eval/results.json")
    args = parser.parse_args()

    questions = load_golden_set(GOLDEN_PATH)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "chroma")
        n_chunks = index_sample_papers(db_path)
        for mode in retrieval.MODES:
            results[mode] = evaluate(
                lambda q, k, m=mode: retrieval.retrieve(q, db_path, top_k=k, mode=m), questions, ks=KS
            )

    types = sorted({q["type"] for q in questions})
    print(f"\n{len(questions)} questions, {n_chunks} chunks from {len(list(SAMPLE_DIR.glob('*.pdf')))} papers\n")
    print("| Retrieval | Question set | N | hit@1 | hit@3 | MRR |")
    print("|---|---|---|---|---|---|")
    for mode in ("vector", "bm25", "hybrid"):
        r = results[mode]
        print(row(f"{mode} | all", r))
        for t in types:
            print(row(f"{mode} | {t}", r["by_type"][t]))

    print("\nMedian retrieval latency per query (ms): " +
          ", ".join(f"{m} {results[m]['median_latency_ms']:.1f}" for m in ("vector", "bm25", "hybrid")))

    for mode in ("vector", "bm25", "hybrid"):
        misses = [p for p in results[mode]["per_question"] if p["rank"] is None]
        if misses:
            print(f"\n{mode}: not found in top {max(KS)}: " + ", ".join(p["id"] for p in misses))

    if args.save:
        payload = {
            "chunks": n_chunks, "chunk_size": CHUNK_SIZE, "overlap": OVERLAP,
            "embedding_model": vs.EMBEDDING_MODEL_NAME, "python": platform.python_version(),
            "results": results,
        }
        RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
