"""Tests for prompt building, comparison detection, citations and the Claude calls (faked)."""

import asyncio

import pytest

import rag_pipeline as rp


def _hit(n, filename="a.pdf", page=1, section="Methods", score=0.5, text="Some text about methods."):
    return {"chunk_id": f"c{n}", "text": text, "score": score, "paper_id": "p1", "filename": filename,
            "page_number": page, "section": section, "retrieval": "both"}


# ── importability (regression: the module used to raise IndentationError) ────

def test_module_imports_and_exposes_public_api():
    for name in ("answer_question", "summarize_paper", "stream_answer_async", "get_sync_client", "get_async_client"):
        assert callable(getattr(rp, name))


# ── configuration ────────────────────────────────────────────────────────────

def test_model_defaults_and_can_be_overridden(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert rp.get_model() == rp.DEFAULT_MODEL

    monkeypatch.setenv("ANTHROPIC_MODEL", "my-model")
    assert rp.get_model() == "my-model"


@pytest.mark.parametrize("value", ["", "your_anthropic_api_key_here"])
def test_missing_or_placeholder_api_key_is_rejected(monkeypatch, value):
    monkeypatch.setenv("ANTHROPIC_API_KEY", value)

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        rp._get_api_key()


# ── context, prompts, comparison detection ───────────────────────────────────

def test_context_lists_numbered_sources_with_page_and_section():
    context = rp._format_context([_hit(1, "a.pdf", 4, "Methods"), _hit(2, "b.pdf", 9, "Results")])

    assert "[SOURCE 1]" in context and "[SOURCE 2]" in context
    assert "Paper: a.pdf" in context and "Page: 4  |  Section: Methods" in context
    assert "Paper: b.pdf" in context and "Page: 9  |  Section: Results" in context


def test_comparison_questions_use_the_comparison_prompt():
    hits = [_hit(1)]

    assert "STRUCTURED COMPARISON" in rp._build_prompt("compare them", hits, is_compare=True)
    assert "ANSWER (cite sources inline" in rp._build_prompt("what is x", hits, is_compare=False)


@pytest.mark.parametrize("question", [
    "Compare the methods of both papers",
    "What are the differences between the two approaches?",
    "GNN vs CNN for this task",
])
def test_comparison_questions_are_detected_when_several_papers_are_in_scope(question):
    assert rp._is_comparison(question, None) is True
    assert rp._is_comparison(question, ["p1", "p2"]) is True


def test_comparison_needs_more_than_one_paper():
    assert rp._is_comparison("Compare the methods", ["p1"]) is False


@pytest.mark.parametrize("question", [
    "What loss function is used?",
    "Explain the NVS encoder",   # contains the letters 'vs' but is not a comparison
])
def test_ordinary_questions_are_not_comparisons(question):
    assert rp._is_comparison(question, None) is False


# ── citations ────────────────────────────────────────────────────────────────

def test_citations_are_deduplicated_and_sorted_by_score():
    hits = [
        _hit(1, "a.pdf", 1, "Intro", score=0.4),
        _hit(2, "b.pdf", 2, "Methods", score=0.9),
        _hit(3, "a.pdf", 1, "Intro", score=0.3),   # same page and section as the first
    ]

    citations = rp._build_citations(hits)

    assert [c["filename"] for c in citations] == ["b.pdf", "a.pdf"]
    assert [c["source_num"] for c in citations] == [2, 1]   # numbers match [SOURCE N] in the prompt
    assert citations[0]["page"] == 2 and citations[0]["section"] == "Methods"
    assert citations[0]["retrieval"] == "both"


def test_snippet_is_truncated():
    citation = rp._build_citations([_hit(1, text="x" * 500)])[0]

    assert len(citation["snippet"]) == 201 and citation["snippet"].endswith("…")


# ── generation with a fake Claude client ─────────────────────────────────────

class _FakeMessages:
    def __init__(self, reply="The answer [SOURCE 1]."):
        self.reply, self.calls = reply, []

    def create(self, **kwargs):
        self.calls.append(kwargs)

        class _Block:
            text = self.reply

        class _Response:
            content = [_Block()]

        return _Response()


class _FakeClient:
    def __init__(self, messages):
        self.messages = messages


def test_generate_sends_prompt_model_and_token_limit(monkeypatch):
    fake = _FakeMessages()
    monkeypatch.setattr(rp, "get_sync_client", lambda: _FakeClient(fake))
    monkeypatch.setenv("ANTHROPIC_MODEL", "test-model")

    assert rp._generate("hello") == "The answer [SOURCE 1]."
    call = fake.calls[0]
    assert call["model"] == "test-model"
    assert call["max_tokens"] == rp.MAX_ANSWER_TOKENS
    assert call["messages"] == [{"role": "user", "content": "hello"}]


def test_answer_question_returns_answer_and_citations(monkeypatch):
    monkeypatch.setattr(rp.retrieval, "retrieve", lambda *a, **k: [_hit(1, "a.pdf", 3, "Methods", 0.8)])
    monkeypatch.setattr(rp, "_generate", lambda prompt: "Grounded answer.")

    result = rp.answer_question("What is the method?", "db", top_k=3)

    assert result["answer"] == "Grounded answer."
    assert result["sources_used"] == 1
    assert result["papers_referenced"] == ["a.pdf"]
    assert result["is_comparison"] is False


def test_answer_question_without_hits_does_not_call_the_model(monkeypatch):
    monkeypatch.setattr(rp.retrieval, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(rp, "_generate", lambda prompt: pytest.fail("the model must not be called"))

    result = rp.answer_question("anything", "db")

    assert result["sources_used"] == 0 and result["citations"] == []


def test_summarize_paper_restricts_retrieval_to_that_paper(monkeypatch):
    seen = {}

    def fake_retrieve(question, db_path, paper_ids=None, top_k=6, mode=None):
        seen["paper_ids"] = paper_ids
        return [_hit(1)]

    monkeypatch.setattr(rp.retrieval, "retrieve", fake_retrieve)
    monkeypatch.setattr(rp, "_generate", lambda prompt: "Summary " + ("PAPER: My Paper" in prompt and "ok" or "bad"))

    result = rp.summarize_paper("p7", "My Paper", "db")

    assert seen["paper_ids"] == ["p7"]
    assert result["answer"] == "Summary ok"


def test_summarize_paper_without_content(monkeypatch):
    monkeypatch.setattr(rp.retrieval, "retrieve", lambda *a, **k: [])

    assert rp.summarize_paper("p1", "Name", "db")["answer"] == "No content found for this paper."


def test_streaming_yields_text_chunks(monkeypatch):
    class _Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        @property
        def text_stream(self):
            async def gen():
                for piece in ("Hel", "lo ", "world"):
                    yield piece
            return gen()

    class _AsyncMessages:
        kwargs = None

        def stream(self, **kwargs):
            _AsyncMessages.kwargs = kwargs
            return _Stream()

    monkeypatch.setattr(rp, "get_async_client", lambda: _FakeClient(_AsyncMessages()))

    async def collect():
        return [t async for t in rp.stream_answer_async("question", [_hit(1)], is_compare=False)]

    assert asyncio.run(collect()) == ["Hel", "lo ", "world"]
    assert _AsyncMessages.kwargs["max_tokens"] == rp.MAX_ANSWER_TOKENS
