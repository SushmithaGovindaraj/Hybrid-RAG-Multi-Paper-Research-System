"""Tests for PDF extraction, section detection and chunking."""

import pymupdf

import pdf_processor as pp


def _write_pdf(path, pages, title=None):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=10)
    if title:
        doc.set_metadata({"title": title, "author": "A. Author"})
    doc.save(path)
    doc.close()


# ── section detection ────────────────────────────────────────────────────────

def test_detects_plain_and_numbered_headings():
    assert pp._detect_section("Abstract\nWe study things.") == "Abstract"
    assert pp._detect_section("1. Introduction\nText follows.") == "1. Introduction"
    assert pp._detect_section("II. Related Work\nText follows.") == "II. Related Work"


def test_sentence_that_starts_with_a_heading_word_is_not_a_heading():
    """Regression: 'Results show that ...' used to be taken as the section name."""
    text = "Results show that the error rate fell by half after the change.\nMore text."

    assert pp._detect_section(text) == "Body"


def test_word_that_merely_starts_with_a_heading_word_is_not_a_heading():
    assert pp._detect_section("Resulting error rates were lower.") == "Body"
    assert pp._detect_section("Introductions are hard to write well.") == "Body"


def test_text_without_heading_is_body():
    assert pp._detect_section("just some body text\nwith two lines") == "Body"


# ── extraction ───────────────────────────────────────────────────────────────

def test_extract_pages_carries_section_forward(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, ["Introduction\nWe motivate the problem.", "More introduction text on page two.",
                     "Conclusion\nWe summarise."])

    pages = pp.extract_pages(str(pdf), "p1", "paper.pdf")

    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert [p["section"] for p in pages] == ["Introduction", "Introduction", "Conclusion"]
    assert all(p["paper_id"] == "p1" and p["filename"] == "paper.pdf" for p in pages)


def test_extract_pages_skips_blank_pages(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, ["Abstract\nText.", "", "Methods\nMore text."])

    pages = pp.extract_pages(str(pdf), "p1", "paper.pdf")

    assert [p["page_number"] for p in pages] == [1, 3]


def test_clean_removes_hyphenation_and_extra_whitespace():
    assert pp._clean("informa-\ntion   retrieval") == "information retrieval"


# ── chunking ─────────────────────────────────────────────────────────────────

def _words(n):
    """n distinct words of irregular length, so chunk boundaries fall at varied positions."""
    return " ".join("x" * (3 + i % 6) + str(i) for i in range(n))


def _page(text):
    return {"text": text, "page_number": 4, "paper_id": "p1", "filename": "a.pdf", "section": "Methods"}


def test_chunks_keep_page_metadata_and_index():
    chunks = pp.chunk_pages([_page("word " * 500)], chunk_size=200, overlap=40)

    assert len(chunks) > 1
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    assert all(c["page_number"] == 4 and c["section"] == "Methods" for c in chunks)


def test_chunks_are_not_longer_than_chunk_size():
    chunks = pp.chunk_pages([_page("word " * 500)], chunk_size=200, overlap=40)

    assert all(len(c["chunk_text"]) <= 200 for c in chunks)


def test_chunks_do_not_cut_words_in_half():
    text = _words(300)
    chunks = pp.chunk_pages([_page(text)], chunk_size=200, overlap=40)

    words = set(text.split())
    for c in chunks:
        assert set(c["chunk_text"].split()) <= words


def test_consecutive_chunks_overlap():
    text = _words(300)
    chunks = pp.chunk_pages([_page(text)], chunk_size=200, overlap=60)

    tail = chunks[0]["chunk_text"].split()[-1]
    assert tail in chunks[1]["chunk_text"]


def test_short_page_gives_single_chunk():
    chunks = pp.chunk_pages([_page("Short text.")], chunk_size=800, overlap=150)

    assert len(chunks) == 1


def test_whole_text_is_covered():
    text = _words(300)
    chunks = pp.chunk_pages([_page(text)], chunk_size=200, overlap=40)

    covered = set()
    for c in chunks:
        covered |= set(c["chunk_text"].split())
    assert covered == set(text.split())


# ── metadata ─────────────────────────────────────────────────────────────────

def test_metadata_uses_pdf_title_when_present(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, ["Abstract\nText."], title="A Study of Things")

    meta = pp.get_paper_metadata(str(pdf))

    assert meta["title"] == "A Study of Things"
    assert meta["author"] == "A. Author"
    assert meta["page_count"] == 1


def test_metadata_falls_back_to_first_line(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _write_pdf(pdf, ["My Untitled Paper\nSome text."])

    assert pp.get_paper_metadata(str(pdf))["title"] == "My Untitled Paper"
