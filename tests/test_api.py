"""API tests: real FastAPI app, real (temporary) ChromaDB, fake embedder, fake Claude."""

import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

import main
import rag_pipeline as rp


def make_pdf_bytes(*pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


GNN_PDF = make_pdf_bytes(
    "Abstract\nGraph neural networks aggregate messages from neighbouring nodes.",
    "Methods\nThe GATv2 layer uses dynamic attention over neighbours.",
)
SVM_PDF = make_pdf_bytes("Introduction\nSupport vector machines maximise the margin between classes.")


@pytest.fixture
def client(tmp_path, monkeypatch, chroma_path, fake_embeddings):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "PAPERS_META", tmp_path / "papers_meta.json")
    monkeypatch.setattr(main, "CHROMA_DIR", chroma_path)
    (tmp_path / "uploads").mkdir()
    main.retrieval.clear_cache()
    monkeypatch.setattr(rp, "_SYNC_CLIENT", None)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return TestClient(main.app)  # no `with`: skips the lifespan that would load the real model


def upload(client, name, data):
    return client.post("/upload", files={"file": (name, data, "application/pdf")})


def sse_events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


# ── health and frontend ──────────────────────────────────────────────────────

def test_health_on_empty_system(client):
    body = client.get("/health").json()

    assert body["status"] == "ok" and body["papers_indexed"] == 0 and body["total_chunks"] == 0
    assert body["retrieval_mode"] in ("hybrid", "vector", "bm25")


def test_frontend_is_served(client):
    response = client.get("/")

    assert response.status_code == 200 and "<html" in response.text.lower()


# ── upload ───────────────────────────────────────────────────────────────────

def test_upload_indexes_a_pdf(client):
    response = upload(client, "gnn.pdf", GNN_PDF)

    assert response.status_code == 200
    body = response.json()
    assert body["page_count"] == 2 and body["num_chunks"] >= 2
    assert client.get("/health").json()["total_chunks"] == body["num_chunks"]
    assert [p["paper_id"] for p in client.get("/papers").json()["papers"]] == [body["paper_id"]]


def test_non_pdf_is_rejected(client):
    assert upload(client, "notes.txt", b"hello").status_code == 400


def test_corrupt_pdf_gives_422_and_leaves_no_file(client):
    response = upload(client, "broken.pdf", b"this is not a pdf")

    assert response.status_code == 422
    assert list(main.UPLOAD_DIR.iterdir()) == []


def test_pdf_without_text_gives_422(client):
    assert upload(client, "scan.pdf", make_pdf_bytes("")).status_code == 422


def test_oversized_upload_is_rejected(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_MB", 0)

    assert upload(client, "gnn.pdf", GNN_PDF).status_code == 413


@pytest.mark.parametrize("hostile", ["../../evil.pdf", "..\\..\\evil.pdf", "/etc/passwd.pdf", "my paper (v2).pdf"])
def test_uploaded_filenames_cannot_escape_the_upload_folder(client, hostile):
    response = upload(client, hostile, GNN_PDF)

    assert response.status_code == 200
    saved = list(main.UPLOAD_DIR.iterdir())
    assert len(saved) == 1 and saved[0].parent == main.UPLOAD_DIR
    stored_name = response.json()["filename"]
    assert "/" not in stored_name and "\\" not in stored_name and " " not in stored_name


def test_safe_filename_helper():
    assert main._safe_filename("../../a b.pdf") == "a_b.pdf"
    assert main._safe_filename("...pdf") == "pdf"
    assert main._safe_filename("") == "paper.pdf"


# ── delete ───────────────────────────────────────────────────────────────────

def test_delete_removes_paper_chunks_and_file(client):
    paper_id = upload(client, "gnn.pdf", GNN_PDF).json()["paper_id"]
    other_id = upload(client, "svm.pdf", SVM_PDF).json()["paper_id"]

    assert client.delete(f"/papers/{paper_id}").status_code == 200

    assert [p["paper_id"] for p in client.get("/papers").json()["papers"]] == [other_id]
    assert len(list(main.UPLOAD_DIR.iterdir())) == 1
    assert client.get("/health").json()["total_chunks"] == 1


def test_delete_unknown_paper_is_404(client):
    assert client.delete("/papers/nope").status_code == 404


# ── ask ──────────────────────────────────────────────────────────────────────

def test_ask_before_any_upload_is_rejected(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 400


def test_ask_validates_input(client):
    upload(client, "gnn.pdf", GNN_PDF)

    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", json={"question": "x", "paper_ids": ["nope"]}).status_code == 400
    assert client.post("/ask", json={"question": "x", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "x", "top_k": 500}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 5000}).status_code == 422


def test_ask_returns_answer_with_citations(client, monkeypatch):
    upload(client, "gnn.pdf", GNN_PDF)
    upload(client, "svm.pdf", SVM_PDF)
    monkeypatch.setattr(rp, "_generate", lambda prompt: "Answer from fake model.")

    body = client.post("/ask", json={"question": "margin between classes", "top_k": 3}).json()

    assert body["answer"] == "Answer from fake model."
    assert body["citations"] and body["sources_used"] >= 1
    top = max(body["citations"], key=lambda c: c["score"])
    assert top["filename"] == "svm.pdf"


def test_ask_can_be_limited_to_one_paper(client, monkeypatch):
    gnn_id = upload(client, "gnn.pdf", GNN_PDF).json()["paper_id"]
    upload(client, "svm.pdf", SVM_PDF)
    monkeypatch.setattr(rp, "_generate", lambda prompt: "ok")

    body = client.post("/ask", json={"question": "margin classes", "paper_ids": [gnn_id]}).json()

    assert {c["filename"] for c in body["citations"]} == {"gnn.pdf"}


def test_ask_without_api_key_gives_503_with_clear_message(client):
    upload(client, "gnn.pdf", GNN_PDF)

    response = client.post("/ask", json={"question": "graph neural networks"})

    assert response.status_code == 503 and "ANTHROPIC_API_KEY" in response.json()["detail"]


# ── streaming ────────────────────────────────────────────────────────────────

def test_stream_sends_sources_then_text_then_done(client, monkeypatch):
    upload(client, "gnn.pdf", GNN_PDF)

    async def fake_stream(question, hits, is_compare=False):
        for piece in ("Hello ", "world"):
            yield piece

    monkeypatch.setattr(rp, "stream_answer_async", fake_stream)

    events = sse_events(client.post("/ask/stream", json={"question": "graph neural networks"}))

    assert [e["type"] for e in events] == ["meta", "chunk", "chunk", "done"]
    assert events[0]["citations"] and events[0]["papers_referenced"] == ["gnn.pdf"]
    assert "".join(e["text"] for e in events if e["type"] == "chunk") == "Hello world"


def test_stream_without_api_key_reports_error_event(client):
    upload(client, "gnn.pdf", GNN_PDF)

    events = sse_events(client.post("/ask/stream", json={"question": "graph neural networks"}))

    assert events[-1]["type"] == "error" and "ANTHROPIC_API_KEY" in events[-1]["message"]


def test_stream_unexpected_error_does_not_leak_details(client, monkeypatch):
    upload(client, "gnn.pdf", GNN_PDF)

    async def broken_stream(question, hits, is_compare=False):
        raise RuntimeError("secret internal path /srv/keys")
        yield  # pragma: no cover

    monkeypatch.setattr(rp, "stream_answer_async", broken_stream)

    events = sse_events(client.post("/ask/stream", json={"question": "graph neural networks"}))

    assert events[-1]["type"] == "error" and "secret" not in events[-1]["message"]


# ── summarize ────────────────────────────────────────────────────────────────

def test_summarize_unknown_paper_is_404(client):
    assert client.post("/summarize/nope").status_code == 404


def test_summarize_returns_summary(client, monkeypatch):
    paper_id = upload(client, "gnn.pdf", GNN_PDF).json()["paper_id"]
    monkeypatch.setattr(rp, "_generate", lambda prompt: "A summary.")

    body = client.post(f"/summarize/{paper_id}").json()

    assert body["answer"] == "A summary." and body["citations"]
