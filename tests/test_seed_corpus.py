"""Pinned-corpus seeder: title extraction, download resilience, honest skips."""

import fitz
import pytest
import requests

from evaluation import seed_corpus
from evaluation.seed_corpus import DEFAULT_PAPER_IDS, _title_from_pdf, download


class FakeResponse:
    def __init__(self, status_code, content=b"x" * 5000):
        self.status_code = status_code
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(seed_corpus.time, "sleep", lambda *_: None)


@pytest.fixture(autouse=True)
def tmp_pdf_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(seed_corpus, "PDF_DIR", tmp_path)
    return tmp_path


# ── Pinned list ──────────────────────────────────────────────────────

def test_pinned_ids_are_unique():
    assert len(DEFAULT_PAPER_IDS) == len(set(DEFAULT_PAPER_IDS))


def test_pinned_ids_look_like_arxiv_ids():
    import re

    pattern = re.compile(r"^\d{4}\.\d{4,5}$")
    assert all(pattern.match(i) for i in DEFAULT_PAPER_IDS)


# ── Title extraction ─────────────────────────────────────────────────

def _make_pdf(path, title_text, title_size=20, meta_title=None):
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), title_text, fontsize=title_size)
    page.insert_text((72, 200), "Some body text that is smaller.", fontsize=10)
    if meta_title:
        doc.set_metadata({"title": meta_title})
    doc.save(str(path))
    doc.close()
    return path


def test_title_prefers_pdf_metadata(tmp_path):
    path = _make_pdf(tmp_path / "a.pdf", "Rendered Heading", meta_title="Metadata Title")
    title, _ = _title_from_pdf(path, fallback="fb")
    assert title == "Metadata Title"


def test_title_falls_back_to_largest_text_on_page_one(tmp_path):
    path = _make_pdf(tmp_path / "b.pdf", "Dense Passage Retrieval")
    title, _ = _title_from_pdf(path, fallback="fb")
    assert "Dense Passage Retrieval" in title


def test_title_falls_back_to_supplied_default_on_unreadable_pdf(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    title, _ = _title_from_pdf(bad, fallback="arXiv:1234.5678")
    assert title == "arXiv:1234.5678"


def test_title_is_length_capped(tmp_path):
    path = _make_pdf(tmp_path / "c.pdf", "T" * 500, meta_title="M" * 500)
    title, _ = _title_from_pdf(path, fallback="fb")
    assert len(title) <= 300


# ── Download ─────────────────────────────────────────────────────────

def test_download_retries_then_succeeds(monkeypatch, tmp_pdf_dir):
    calls = {"n": 0}

    def flaky(*_a, **_k):
        calls["n"] += 1
        return FakeResponse(429 if calls["n"] == 1 else 200)

    monkeypatch.setattr(seed_corpus.requests, "get", flaky)
    assert download("2005.11401") is not None
    assert calls["n"] == 2


def test_download_returns_none_on_persistent_failure(monkeypatch):
    monkeypatch.setattr(seed_corpus.requests, "get", lambda *a, **k: FakeResponse(404))
    assert download("9999.99999") is None


def test_download_rejects_truncated_pdf(monkeypatch):
    monkeypatch.setattr(
        seed_corpus.requests, "get", lambda *a, **k: FakeResponse(200, b"tiny")
    )
    assert download("2005.11401") is None


def test_download_reuses_existing_file(monkeypatch, tmp_pdf_dir):
    existing = tmp_pdf_dir / "2005.11401.pdf"
    existing.write_bytes(b"x" * 5000)

    def explode(*_a, **_k):
        raise AssertionError("should not re-download")

    monkeypatch.setattr(seed_corpus.requests, "get", explode)
    assert download("2005.11401") == existing


def test_download_sanitises_slashes_in_old_style_ids(monkeypatch, tmp_pdf_dir):
    monkeypatch.setattr(seed_corpus.requests, "get", lambda *a, **k: FakeResponse(200))
    path = download("cs/0701001")
    assert path is not None and "/" not in path.name


# ── Seeding ──────────────────────────────────────────────────────────

def test_seed_skips_failures_without_substituting(monkeypatch, tmp_pdf_dir):
    """A failed ID must be reported, never quietly replaced by another paper."""
    monkeypatch.setattr(seed_corpus, "clear_session", lambda *_: None)
    monkeypatch.setattr(
        seed_corpus, "download", lambda i, **k: None if i == "bad" else _make_pdf(tmp_pdf_dir / f"{i}.pdf", "T")
    )
    monkeypatch.setattr(seed_corpus, "init_qdrant", lambda s: (object(), "papers_s"))
    monkeypatch.setattr(seed_corpus, "chunk_pdf", lambda p: [{"text": "t", "metadata": {}}])
    monkeypatch.setattr(seed_corpus, "store_chunks", lambda *a: None)

    result = seed_corpus.seed("s", ["good1", "bad", "good2"])
    assert result["papers"] == 2
    assert result["failed"] == ["bad"]


def test_seed_reports_nothing_downloaded(monkeypatch):
    monkeypatch.setattr(seed_corpus, "clear_session", lambda *_: None)
    monkeypatch.setattr(seed_corpus, "download", lambda *a, **k: None)
    result = seed_corpus.seed("s", ["a", "b"])
    assert result == {"papers": 0, "chunks": 0, "failed": ["a", "b"]}
