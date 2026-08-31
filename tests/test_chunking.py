"""Chunking: character-based sizing, heading detection, and fallback."""

import fitz
import pytest

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE
from fetch_and_index import (
    _extract_sections,
    _split_by_chars,
    chunk_pdf,
    layout_aware_chunk,
    recursive_char_chunk,
)

BODY = (
    "Retrieval augmented generation grounds a language model in retrieved "
    "passages so that its claims can be traced back to a source document. "
)


PAGE_BOTTOM = 720


def make_pdf(path, sections, body_size=11, heading_size=16):
    """Build a PDF whose headings are genuinely larger than its body text.

    Overflowing lines start a new page — text written past the page boundary is
    not extractable, which would silently shrink the fixture.
    """
    doc = fitz.open()
    for heading, body in sections:
        page = doc.new_page()
        y = 72
        page.insert_text((72, y), heading, fontsize=heading_size)
        y += 30
        for line in body:
            if y > PAGE_BOTTOM:
                page = doc.new_page()
                y = 72
            page.insert_text((72, y), line, fontsize=body_size)
            y += 14
    doc.save(str(path))
    doc.close()
    return path


@pytest.fixture
def structured_pdf(tmp_path):
    sections = [
        ("1 Introduction", [BODY[:70] + f" line {i}" for i in range(12)]),
        ("2 Method", [BODY[:70] + f" method {i}" for i in range(12)]),
        ("3 Results", [BODY[:70] + f" result {i}" for i in range(12)]),
        ("4 Conclusion", [BODY[:70] + f" conclusion {i}" for i in range(12)]),
    ]
    return make_pdf(tmp_path / "structured.pdf", sections)


@pytest.fixture
def flat_pdf(tmp_path):
    """Uniform font size everywhere — heading detection cannot work."""
    long_body = [BODY[:70] + f" flat {i}" for i in range(120)]
    return make_pdf(
        tmp_path / "flat.pdf", [("body", long_body)], body_size=11, heading_size=11
    )


# ── _split_by_chars ──────────────────────────────────────────────────

def test_split_returns_single_chunk_when_short():
    text = "short text"
    assert _split_by_chars(text, 1000, 200) == [text]


def test_split_respects_character_budget():
    """The historical bug: sizes were applied as word counts, making layout
    chunks ~6x larger than the recursive splitter's."""
    text = " ".join(f"word{i}" for i in range(4000))
    chunks = _split_by_chars(text, CHUNK_SIZE, CHUNK_OVERLAP)
    assert len(chunks) > 1
    assert all(len(c) <= CHUNK_SIZE for c in chunks)


def test_split_covers_all_words():
    words = [f"w{i}" for i in range(2000)]
    chunks = _split_by_chars(" ".join(words), 300, 60)
    seen = {w for c in chunks for w in c.split()}
    assert seen == set(words)


def test_split_overlaps_consecutive_chunks():
    words = [f"w{i}" for i in range(600)]
    chunks = _split_by_chars(" ".join(words), 300, 100)
    first, second = set(chunks[0].split()), set(chunks[1].split())
    assert first & second, "expected overlapping context between chunks"


def test_split_terminates_on_oversized_single_word():
    monster = "x" * 5000
    chunks = _split_by_chars(f"{monster} tail", 100, 20)
    assert any("tail" in c for c in chunks)


# ── Layout-aware chunking ────────────────────────────────────────────

def test_extract_sections_finds_headings(structured_pdf):
    doc = fitz.open(str(structured_pdf))
    try:
        sections = _extract_sections(doc)
    finally:
        doc.close()

    headings = [s["heading"] for s in sections]
    assert "1 Introduction" in headings
    assert "3 Results" in headings


def test_layout_aware_tags_metadata(structured_pdf):
    chunks = layout_aware_chunk(structured_pdf)
    assert chunks
    for c in chunks:
        assert c["metadata"]["chunk_method"] == "layout_aware"
        assert c["metadata"]["page"] >= 1
        assert len(c["text"]) <= CHUNK_SIZE


def test_layout_aware_rejects_unstructured_document(flat_pdf):
    """Too few sections for a large document means detection failed."""
    with pytest.raises(ValueError):
        layout_aware_chunk(flat_pdf)


def test_chunk_pdf_falls_back_without_raising(flat_pdf):
    chunks = chunk_pdf(flat_pdf)
    assert chunks
    assert {c["metadata"]["chunk_method"] for c in chunks} == {"recursive_char"}


def test_chunk_pdf_prefers_layout_when_available(structured_pdf):
    chunks = chunk_pdf(structured_pdf)
    assert {c["metadata"]["chunk_method"] for c in chunks} == {"layout_aware"}


def test_extract_sections_handles_empty_document(tmp_path):
    """An empty PDF must not raise UnboundLocalError on the page counter."""
    path = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()

    doc = fitz.open(str(path))
    try:
        assert _extract_sections(doc) == []
    finally:
        doc.close()


# ── Recursive fallback ───────────────────────────────────────────────

def test_recursive_chunks_are_bounded_and_paged(flat_pdf):
    chunks = recursive_char_chunk(flat_pdf)
    assert chunks
    for c in chunks:
        assert len(c["text"]) <= CHUNK_SIZE * 1.1
        assert c["metadata"]["page"] >= 1


def test_recursive_page_numbers_are_monotonic(structured_pdf):
    pages = [c["metadata"]["page"] for c in recursive_char_chunk(structured_pdf)]
    assert pages == sorted(pages)
