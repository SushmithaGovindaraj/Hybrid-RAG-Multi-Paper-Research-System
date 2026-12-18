"""
PDF processing: page-level text extraction, section detection and chunking.

Each chunk carries metadata: paper_id, filename, page_number, section, chunk_index, char_start.
"""

import os
import re
from typing import Any, Dict, List

import pymupdf  # PyMuPDF >= 1.24.3

# ── section detection ────────────────────────────────────────────────────────

_SECTION_NAMES = (
    r"abstract|introduction|background|related work|methodology|methods?|"
    r"experiments?|results?|discussion|conclusions?|references?|"
    r"acknowledge?ments?|appendix|limitations?|future work"
)
# Optional "1." / "2.3" / "IV." prefix, then a known section name, and nothing else on the line.
_NAMED_HEADING_RE = re.compile(
    rf"^(?:\d+(?:\.\d+)*\.?\s+|[IVXLCDM]+\.\s+)?(?:{_SECTION_NAMES})\s*:?$",
    re.IGNORECASE,
)
# Generic numbered heading such as "3 Experimental Setup" (short, no sentence punctuation).
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.)\s+[A-Z][A-Za-z\-& ]{2,60}$"
)
_MAX_HEADING_WORDS = 8


def _is_heading(line: str) -> bool:
    """A heading is a whole short line, not a sentence that happens to start with a heading word."""
    if not line or len(line.split()) > _MAX_HEADING_WORDS:
        return False
    return bool(_NAMED_HEADING_RE.match(line) or _NUMBERED_HEADING_RE.match(line))


def _detect_section(text: str) -> str:
    """Return the first section heading found in a block of text, or 'Body'."""
    for line in text.split("\n"):
        line = line.strip()
        if _is_heading(line):
            return line[:80]
    return "Body"


def _clean(text: str) -> str:
    """Light cleanup: collapse whitespace, remove hyphenation artifacts."""
    text = re.sub(r"-\n", "", text)          # dehyphenate
    text = re.sub(r"\n{3,}", "\n\n", text)   # max 2 blank lines
    text = re.sub(r" {2,}", " ", text)       # collapse spaces
    return text.strip()


# ── extraction ───────────────────────────────────────────────────────────────

def extract_pages(pdf_path: str, paper_id: str, filename: str) -> List[Dict[str, Any]]:
    """
    Return a list of page-level dicts:
      { text, page_number, paper_id, filename, section }

    The section is the most recent heading seen on or before the page.
    """
    doc = pymupdf.open(pdf_path)
    pages = []
    current_section = "Abstract"

    for page_num, page in enumerate(doc, start=1):
        cleaned = _clean(page.get_text("text"))
        if not cleaned:
            continue
        detected = _detect_section(cleaned)
        if detected != "Body":
            current_section = detected

        pages.append({
            "text": cleaned,
            "page_number": page_num,
            "paper_id": paper_id,
            "filename": filename,
            "section": current_section,
        })

    doc.close()
    return pages


# ── chunking ─────────────────────────────────────────────────────────────────

def _split_text(text: str, chunk_size: int, overlap: int) -> List[tuple]:
    """Split text into (char_start, chunk) pieces of at most `chunk_size` characters.

    Cuts are moved back to the nearest whitespace so words stay whole, and each chunk
    starts roughly `overlap` characters before the previous one ended.
    """
    pieces = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window_floor = start + int(chunk_size * 0.75)
            cut = max(text.rfind(" ", window_floor, end), text.rfind("\n", window_floor, end))
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append((start, piece))
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        while next_start < end and not text[next_start - 1].isspace():
            next_start += 1  # begin the next chunk at a word boundary
        start = next_start
    return pieces


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> List[Dict[str, Any]]:
    """
    Split each page into overlapping character-based chunks.
    Preserves all page metadata and adds chunk_index and char_start.
    """
    chunks = []
    for page in pages:
        for chunk_idx, (char_start, chunk_text) in enumerate(
            _split_text(page["text"], chunk_size, overlap)
        ):
            chunks.append({
                **page,
                "chunk_text": chunk_text,
                "chunk_index": chunk_idx,
                "char_start": char_start,
            })
    return chunks


# ── metadata ─────────────────────────────────────────────────────────────────

def get_paper_metadata(pdf_path: str) -> Dict[str, Any]:
    """Extract title, author, page count from the PDF; fall back to the first text line."""
    doc = pymupdf.open(pdf_path)
    meta = doc.metadata or {}
    page_count = doc.page_count

    title = (meta.get("title") or "").strip()
    if not title and doc.page_count > 0:
        first_text = doc[0].get_text("text")
        lines = [line.strip() for line in first_text.split("\n") if line.strip()]
        title = lines[0][:120] if lines else os.path.basename(pdf_path)

    doc.close()
    return {
        "title": title or os.path.basename(pdf_path),
        "author": meta.get("author") or "Unknown",
        "page_count": page_count,
        "subject": meta.get("subject", ""),
    }
