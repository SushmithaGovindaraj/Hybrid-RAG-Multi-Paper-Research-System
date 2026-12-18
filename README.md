# Hybrid RAG: Multi-Paper Research Assistant

Upload research papers (PDF), then ask questions about one paper or compare several. Retrieval
combines **vector search** (ChromaDB + sentence-transformers) with **BM25 keyword search**,
merged by reciprocal rank fusion. Claude writes the answer from the retrieved passages and the
API returns the file, page and section of every source.

![Web UI with five sample papers indexed](docs/screenshot.png)

*The sample papers are synthetic (see [Sample data](#sample-data)). Answers need an API key; without one, indexing and retrieval still work.*

## How it works

```mermaid
flowchart LR
    A[PDF upload] --> B[PyMuPDF: text per page<br/>+ section heading detection]
    B --> C[Chunks of 800 characters<br/>150 overlap, cut at word boundaries]
    C --> D[(ChromaDB<br/>MiniLM embeddings)]
    Q[Question] --> V[Vector search]
    Q --> K[BM25 over the same chunks]
    D --> V
    D --> K
    V --> F[Reciprocal rank fusion]
    K --> F
    F -->|top-k chunks with file, page, section| G[Claude: answer from sources only]
    G -->|SSE stream| H[Web UI]
```

- **`pdf_processor.py`**: page text, section detection (a heading must be a whole short line, not a sentence that starts with "Results"), word-boundary chunking.
- **`vector_store.py`**: ChromaDB persistence, cosine search, paper filters.
- **`bm25.py`, `fusion.py`, `retrieval.py`**: keyword index, rank fusion, and the three retrieval modes `vector`, `bm25` and `hybrid` (default).
- **`rag_pipeline.py`**: prompts for question answering, comparison and summaries; streaming and non-streaming calls to Claude.
- **`main.py`**: FastAPI app; `/ask/stream` sends the sources first, then the answer as Server-Sent Events.
- **`frontend/`**: plain HTML, CSS and JavaScript.

## Quick start

Python 3.10+.

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then set ANTHROPIC_API_KEY
python main.py                                        # http://127.0.0.1:8000
```

The embedding model (about 90 MB) is downloaded on first start. `ANTHROPIC_MODEL` selects the Claude model.

**Docker:** `docker build -t hybrid-rag . && docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... hybrid-rag`

To try it quickly, upload the PDFs in `data/sample_papers/` through the UI.

The app has no login. Run it locally or behind your own authentication; do not expose it to the internet as is.

## API

| Endpoint | Purpose |
|---|---|
| `POST /upload` | Upload and index a PDF (max `MAX_FILE_SIZE_MB`) |
| `GET /papers`, `DELETE /papers/{id}` | List or remove indexed papers |
| `POST /ask` | Question or comparison; returns answer and citations |
| `POST /ask/stream` | Same, streamed as SSE: `meta` (sources), `chunk`, `done` or `error` |
| `POST /summarize/{id}` | Structured summary of one paper |
| `GET /health` | Papers, chunks, retrieval mode, model |

Interactive docs: `/docs`.

## Sample data

`data/sample_papers/` holds five short **synthetic** papers (invented models, datasets and numbers, three pages each), created by `scripts/make_sample_papers.py`. They let the project be run and evaluated without copyrighted material.

## Evaluation

`python scripts/evaluate_retrieval.py` indexes the sample papers with the real embedding model and runs 20 golden questions (`eval/golden_set.json`) through each retrieval mode. A hit means one of the pages that contain the answer is in the top k. Only retrieval is measured, not Claude's answers, so no API key is needed.

| Retrieval | hit@1 | hit@3 | MRR |
|---|---|---|---|
| vector | 0.80 | **1.00** | 0.90 |
| BM25 | 0.75 | 0.95 | 0.84 |
| hybrid | **0.90** | 0.95 | **0.93** |

By question type (hit@1): exact identifiers and numbers (8 questions) 0.88 / 0.88 / 0.88; paraphrases (8) 0.75 / 0.62 / 0.88; mixed (4) 0.75 / 0.75 / 1.00, in the order vector / BM25 / hybrid. Median retrieval time per query on a CPU container: vector 10 ms, BM25 10 ms, hybrid 30 ms. Full results are in `eval/results.json`.

How to read this:

- Hybrid ranks the right page first more often than either retriever alone (18 of 20 questions against 16 for vector), but it misses one question within the top 3 that plain vector search finds ("What are the shortcomings of the demand forecasting method?").
- **The differences amount to one or two questions, so they are not statistically meaningful.** The corpus is 15 chunks and the questions were written by the same person who wrote the papers. At this size vector search alone already handles exact terms, so the case for adding BM25 is not demonstrated here; a larger, independently written benchmark is the next step.
- BM25 on its own was not better than vector search on any question type in this test, and was weakest on paraphrases, as expected.

## Tests

```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu   # optional: smaller CPU-only build
pip install -r requirements-dev.txt
python -m pytest
```

The tests need no network, API key or model download: embeddings are replaced by a small deterministic fake, ChromaDB runs in a temporary folder, and Claude is faked. They cover chunking and section detection, BM25 and rank fusion, hybrid retrieval, the vector store, prompt and citation building, and the HTTP API (upload validation, filename sanitisation, ask, streaming, errors). GitHub Actions runs them on Python 3.10 and 3.12.

## Configuration

Copy `.env.example` to `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Needed for answers and summaries |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Claude model used for answers |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid`, `vector` or `bm25` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 800 / 150 | Characters per chunk |
| `TOP_K_RESULTS` | 6 | Chunks sent to Claude (the API accepts 1 to 20) |
| `HOST` / `PORT` | `127.0.0.1` / 8000 | Server address |

## Limitations

- **Citations come from the prompt, not from verification.** The sources sent with each answer are exactly what was retrieved, but whether Claude cites them correctly is not checked automatically.
- **The keyword index is rebuilt in memory** from all stored chunks (cached until papers change). That is fine for hundreds of papers; it is not designed for millions of chunks.
- **Page-level text only.** Scanned PDFs (no text layer), tables and figures are not handled; there is no OCR. Section names come from a heading heuristic and can be wrong for unusual layouts.
- **Answer quality is not evaluated**, only retrieval, and only on a small synthetic set.
- Uploading the same PDF twice indexes it twice. Paper metadata is a JSON file, which is not safe for concurrent writers.

## License

MIT
