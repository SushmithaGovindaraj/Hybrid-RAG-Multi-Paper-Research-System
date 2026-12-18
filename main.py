"""
FastAPI backend: Research Paper Assistant.

Endpoints:
  POST   /upload               upload and index a PDF
  GET    /papers               list indexed papers
  DELETE /papers/{paper_id}    remove a paper
  POST   /ask                  Q&A / comparison (non-streaming)
  POST   /ask/stream           Q&A / comparison (Server-Sent Events)
  POST   /summarize/{paper_id} structured paper summary
  GET    /health               health check
"""

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

load_dotenv()

import pdf_processor as pp  # noqa: E402
import rag_pipeline as rp  # noqa: E402
import retrieval  # noqa: E402
import vector_store as vs  # noqa: E402

logger = logging.getLogger("papermind")


# ── lifespan: pre-warm the embedding model so the first upload is fast ────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    print("[startup] Pre-loading embedding model…", flush=True)
    try:
        vs.get_embed_model()
        print("[startup] Embedding model ready.", flush=True)
    except Exception:
        logger.exception("[startup] Could not load the embedding model")
    yield


# ── config ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / os.getenv("UPLOAD_DIR", "uploads")
CHROMA_DIR = str(BASE_DIR / os.getenv("CHROMA_DB_DIR", "chroma_db"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OV = int(os.getenv("CHUNK_OVERLAP", 150))
TOP_K = int(os.getenv("TOP_K_RESULTS", 6))
MAX_MB = int(os.getenv("MAX_FILE_SIZE_MB", 50))
PAPERS_META = BASE_DIR / os.getenv("PAPERS_META_FILE", "papers_meta.json")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", 8000))
CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", f"http://localhost:{PORT},http://127.0.0.1:{PORT}"
).split(",") if o.strip()]

UPLOAD_DIR.mkdir(exist_ok=True)


# ── paper metadata store (persisted as JSON) ──────────────────────────────────
def load_meta() -> dict:
    if PAPERS_META.exists():
        return json.loads(PAPERS_META.read_text(encoding="utf-8"))
    return {}


def save_meta(meta: dict):
    PAPERS_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _safe_filename(name: str) -> str:
    """Keep only the base name and replace anything outside [A-Za-z0-9._-]."""
    base = Path(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    return cleaned or "paper.pdf"


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Research Paper Assistant API",
    description="Hybrid RAG (vector + BM25) over academic papers with source references",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


# ── models ────────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(max_length=2000)
    paper_ids: Optional[List[str]] = None   # None = all papers
    top_k: int = Field(default=6, ge=1, le=20)


# ── endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "papers_indexed": len(load_meta()),
        "total_chunks": vs.get_chunk_count(CHROMA_DIR),
        "retrieval_mode": retrieval.DEFAULT_MODE,
        "model": rp.get_model(),
    }


@app.get("/papers")
async def list_papers():
    return {"papers": list(load_meta().values())}


@app.post("/upload")
async def upload_paper(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are accepted.")

    content = await file.read()
    if len(content) > MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_MB} MB limit.")

    paper_id = str(uuid.uuid4())
    safe_name = _safe_filename(file.filename)
    pdf_path = UPLOAD_DIR / f"{paper_id}_{safe_name}"
    pdf_path.write_bytes(content)

    try:
        # CPU-bound work runs in a thread so the event loop stays responsive
        def process_pdf():
            pdf_meta = pp.get_paper_metadata(str(pdf_path))
            pages = pp.extract_pages(str(pdf_path), paper_id, safe_name)
            chunks = pp.chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OV)
            return pdf_meta, chunks

        try:
            pdf_meta, chunks = await asyncio.to_thread(process_pdf)
        except Exception as exc:  # unreadable or corrupt PDF
            logger.warning("[upload] could not read %s: %s", safe_name, exc)
            raise HTTPException(422, "This file could not be read as a PDF.")

        if not chunks:
            raise HTTPException(422, "Could not extract text from this PDF (scanned PDFs are not supported).")

        num_chunks = await asyncio.to_thread(vs.add_chunks, chunks, CHROMA_DIR)
        retrieval.clear_cache()

        meta = load_meta()
        meta[paper_id] = {
            "paper_id": paper_id,
            "filename": safe_name,
            "title": pdf_meta["title"],
            "author": pdf_meta["author"],
            "page_count": pdf_meta["page_count"],
            "num_chunks": num_chunks,
            "file_path": str(pdf_path),
        }
        save_meta(meta)

        return {
            "paper_id": paper_id,
            "filename": safe_name,
            "title": pdf_meta["title"],
            "page_count": pdf_meta["page_count"],
            "num_chunks": num_chunks,
            "message": f"Indexed {num_chunks} chunks from {pdf_meta['page_count']} pages.",
        }

    except HTTPException:
        pdf_path.unlink(missing_ok=True)
        raise
    except Exception:
        logger.exception("[upload] failed for %s", safe_name)
        pdf_path.unlink(missing_ok=True)
        raise HTTPException(500, "Processing failed. See the server log for details.")


@app.delete("/papers/{paper_id}")
async def delete_paper(paper_id: str):
    meta = load_meta()
    if paper_id not in meta:
        raise HTTPException(404, "Paper not found.")

    info = meta.pop(paper_id)
    save_meta(meta)

    vs.delete_paper(paper_id, CHROMA_DIR)
    retrieval.clear_cache()
    Path(info.get("file_path", "")).unlink(missing_ok=True)

    return {"message": f"Removed '{info['filename']}' from the index."}


def _validate_ask(req: AskRequest) -> dict:
    """Shared checks for /ask and /ask/stream. Returns the paper metadata."""
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    meta = load_meta()
    if not meta:
        raise HTTPException(400, "No papers uploaded yet. Please upload PDFs first.")

    if req.paper_ids:
        invalid = [p for p in req.paper_ids if p not in meta]
        if invalid:
            raise HTTPException(400, f"Unknown paper IDs: {invalid}")
    return meta


@app.post("/ask")
async def ask(req: AskRequest):
    """Non-streaming Q&A (fallback)."""
    _validate_ask(req)
    try:
        return await asyncio.to_thread(
            rp.answer_question,
            question=req.question,
            db_path=CHROMA_DIR,
            paper_ids=req.paper_ids,
            top_k=req.top_k,
        )
    except ValueError as exc:  # e.g. missing API key
        raise HTTPException(503, str(exc))


@app.post("/ask/stream")
async def ask_stream(req: AskRequest):
    """Streaming Q&A via Server-Sent Events."""
    _validate_ask(req)

    async def event_stream():
        try:
            # Retrieval embeds the question (CPU-bound), so run it in a thread
            hits = await asyncio.to_thread(
                retrieval.retrieve, req.question, CHROMA_DIR, req.paper_ids, req.top_k
            )

            if not hits:
                yield _sse({"type": "error", "message": "No relevant content found in the uploaded papers."})
                return

            # Send the sources before the text starts
            is_compare = rp._is_comparison(req.question, req.paper_ids)
            yield _sse({
                "type": "meta",
                "citations": rp._build_citations(hits),
                "sources_used": len(hits),
                "papers_referenced": sorted({h["filename"] for h in hits}),
                "is_comparison": is_compare,
            })

            async for chunk in rp.stream_answer_async(req.question, hits, is_compare):
                yield _sse({"type": "chunk", "text": chunk})

            yield _sse({"type": "done"})

        except ValueError as exc:  # e.g. missing API key: safe to show
            yield _sse({"type": "error", "message": str(exc)})
        except Exception:
            logger.exception("[ask/stream] failed")
            yield _sse({"type": "error", "message": "Something went wrong while answering. See the server log."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/summarize/{paper_id}")
async def summarize(paper_id: str):
    meta = load_meta()
    if paper_id not in meta:
        raise HTTPException(404, "Paper not found.")

    try:
        return await asyncio.to_thread(
            rp.summarize_paper,
            paper_id=paper_id,
            paper_name=meta[paper_id]["title"],
            db_path=CHROMA_DIR,
        )
    except ValueError as exc:
        raise HTTPException(503, str(exc))


# ── helpers ───────────────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=HOST, port=PORT, reload=os.getenv("RELOAD") == "1")
