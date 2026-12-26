"""Regression tests for Wave 1 pipeline QA fixes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import fitz
import pytest

import fetch_and_index
from backend import rerank, retrieval
from backend.rerank import (
    CrossEncoderReranker,
    NoopReranker,
    _apply_diversity,
    reset_reranker,
)
from backend.retrieval import _is_missing_collection
from query import build_prompt


# ── 1 & 2. PDF span/line joining and section page tracking ───────────


def test_join_block_lines_preserves_spaces_and_dehyphenates():
    lines = [
        {
            "spans": [
                {"text": "Hello", "size": 11.0, "bbox": (0, 0, 25, 10)},
                {"text": "world", "size": 11.0, "bbox": (30, 0, 55, 10)},
            ]
        },
        {
            "spans": [
                {"text": "inter-", "size": 11.0, "bbox": (0, 12, 30, 22)},
            ]
        },
        {
            "spans": [
                {"text": "national studies", "size": 11.0, "bbox": (0, 24, 70, 34)},
            ]
        },
    ]
    text, max_size = fetch_and_index._join_block_lines(lines)
    assert max_size == 11.0
    assert text == "Hello world international studies"


def test_join_block_lines_without_bbox_inserts_space():
    lines = [
        {"spans": [{"text": "Alpha", "size": 10.0}, {"text": "Beta", "size": 10.0}]}
    ]
    text, _ = fetch_and_index._join_block_lines(lines)
    assert text == "Alpha Beta"


def test_extract_sections_tracks_starting_page_per_section(tmp_path):
    pdf_path = tmp_path / "pages.pdf"
    doc = fitz.open()
    for page_idx, (heading, body) in enumerate(
        [
            ("1 Intro", "Intro text line"),
            ("2 Method", "Method text line"),
            ("3 Results", "Results text line"),
        ],
        start=1,
    ):
        page = doc.new_page()
        page.insert_text((72, 72), heading, fontsize=16)
        for line_idx in range(3):
            page.insert_text(
                (72, 110 + line_idx * 16),
                f"{body} line {line_idx} on page {page_idx}",
                fontsize=11,
            )
    doc.save(str(pdf_path))
    doc.close()

    doc = fitz.open(str(pdf_path))
    try:
        sections = fetch_and_index._extract_sections(doc)
    finally:
        doc.close()

    assert [(s["heading"], s["page"]) for s in sections] == [
        ("1 Intro", 1),
        ("2 Method", 2),
        ("3 Results", 3),
    ]


# ── 3. download_pdf magic bytes & atomic cache validation ────────────


def test_download_pdf_rejects_non_pdf_html_response(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_and_index, "PDF_DIR", tmp_path)

    class FakeResp:
        content = b"<html>" + b"error " * 300 + b"</html>"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(fetch_and_index.requests, "get", lambda *a, **k: FakeResp())
    paper = {"paperId": "2401.00001", "title": "Test Paper", "externalIds": {"ArXiv": "2401.00001"}}
    assert fetch_and_index.download_pdf(paper) is None
    assert list(tmp_path.iterdir()) == []


def test_download_pdf_replaces_corrupt_cached_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_and_index, "PDF_DIR", tmp_path)
    corrupt = tmp_path / "2401.00002_Test.pdf"
    corrupt.write_bytes(b"<html>not a pdf</html>")

    valid_bytes = b"%PDF-1.4\n" + b"x" * 1200

    class FakeResp:
        content = valid_bytes

        def raise_for_status(self):
            pass

    monkeypatch.setattr(fetch_and_index.requests, "get", lambda *a, **k: FakeResp())
    paper = {"paperId": "2401.00002", "title": "Test", "externalIds": {"ArXiv": "2401.00002"}}
    result = fetch_and_index.download_pdf(paper)
    assert result == corrupt
    assert result.read_bytes() == valid_bytes
    assert not list(tmp_path.glob("*.tmp"))


# ── 4. init_qdrant vector dimension mismatch ─────────────────────────


def test_init_qdrant_raises_on_dimension_mismatch(monkeypatch):
    class FakeClient:
        def get_collections(self):
            return SimpleNamespace(collections=[SimpleNamespace(name="papers_s1")])

        def get_collection(self, name):
            assert name == "papers_s1"
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(vectors=SimpleNamespace(size=384))
                )
            )

    monkeypatch.setattr(fetch_and_index, "get_qdrant_client", lambda: FakeClient())
    monkeypatch.setattr(fetch_and_index, "embedding_dim", lambda: 768)

    with pytest.raises(RuntimeError, match="384.*768"):
        fetch_and_index.init_qdrant("s1")


# ── 5. clear_session delegates to delete_session_collection ──────────


def test_clear_session_uses_delete_session_collection(monkeypatch):
    called = []
    monkeypatch.setattr(
        fetch_and_index,
        "delete_session_collection",
        lambda sid: called.append(sid) or True,
    )
    fetch_and_index.clear_session("sess-42")
    assert called == ["sess-42"]


def test_clear_session_propagates_unexpected_errors(monkeypatch):
    def boom(_sid):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(fetch_and_index, "delete_session_collection", boom)
    with pytest.raises(RuntimeError, match="qdrant down"):
        fetch_and_index.clear_session("sess-42")


# ── 6. store_chunks batching & _index_papers accurate count ──────────


def test_store_chunks_batches_embed_and_upsert(tmp_path, monkeypatch):
    embed_batch_sizes = []
    upsert_batch_sizes = []

    def fake_embed(texts):
        embed_batch_sizes.append(len(texts))
        return [[0.1, 0.2] for _ in texts]

    class FakeClient:
        def upsert(self, collection_name, points):
            upsert_batch_sizes.append(len(points))

    monkeypatch.setattr(fetch_and_index, "embed_texts", fake_embed)
    chunks = [
        {"text": f"chunk {i}", "metadata": {"source_section": "S", "page": 1}}
        for i in range(130)
    ]
    stored = fetch_and_index.store_chunks(
        FakeClient(),
        "papers_test",
        {"paperId": "p1", "title": "Paper"},
        tmp_path / "p1.pdf",
        chunks,
    )
    assert stored == 130
    assert embed_batch_sizes == [64, 64, 2]
    assert upsert_batch_sizes == [64, 64, 2]


def test_index_papers_reports_zero_and_error_when_all_store_fail(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4\n" + b"0" * 1200)

    monkeypatch.setattr(fetch_and_index.time, "sleep", lambda *_: None)
    monkeypatch.setattr(fetch_and_index, "download_pdf", lambda p: pdf)
    monkeypatch.setattr(fetch_and_index, "init_qdrant", lambda sid: (object(), "papers_s"))
    monkeypatch.setattr(fetch_and_index, "chunk_pdf", lambda p: [{"text": "t", "metadata": {}}])
    monkeypatch.setattr(fetch_and_index, "store_chunks", lambda *a, **k: 0)

    events = []
    count = fetch_and_index._index_papers(
        [{"paperId": "p1", "title": "T"}],
        "s",
        lambda step, detail: events.append((step, detail)),
        "Indexing",
    )
    assert count == 0
    assert any(step == "error" for step, _ in events)


# ── 7. add_papers_to_collection deduplicates normalized IDs ──────────


def test_add_papers_to_collection_skips_existing_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_and_index, "PDF_DIR", tmp_path)
    monkeypatch.setattr(fetch_and_index, "QDRANT_PATH", tmp_path)
    monkeypatch.setattr(fetch_and_index, "extract_keywords", lambda q: "rag")
    monkeypatch.setattr(
        fetch_and_index,
        "_existing_paper_ids",
        lambda sid: {"2401.11111"},
    )
    monkeypatch.setattr(
        fetch_and_index,
        "fetch_papers",
        lambda kw, progress_callback=None: [
            {"paperId": "2401.11111v2", "title": "Already indexed"},
            {"paperId": "2401.22222v1", "title": "New 1"},
            {"paperId": "2401.22222v3", "title": "Dup New 1"},
            {"paperId": "2401.33333", "title": "New 2"},
        ],
    )

    indexed_batches = []

    def fake_index(papers, sid, progress, label):
        indexed_batches.append([p["paperId"] for p in papers])
        return len(papers)

    monkeypatch.setattr(fetch_and_index, "_index_papers", fake_index)
    fetch_and_index.add_papers_to_collection("rag", "sess1", count=2)
    assert indexed_batches == [["2401.22222v1", "2401.33333"]]


# ── 8. _parse_entry & _arxiv_search hardening ────────────────────────


def test_parse_entry_handles_missing_and_error_entries():
    atom_ns = "http://www.w3.org/2005/Atom"
    error_xml = ET.fromstring(
        f'<entry xmlns="{atom_ns}"><id>http://arxiv.org/api/errors#incorrect_id</id>'
        f"<title>Error</title><summary>Bad id</summary></entry>"
    )
    assert fetch_and_index._parse_entry(error_xml) is None

    empty_id = ET.fromstring(f'<entry xmlns="{atom_ns}"><title>No id</title></entry>')
    assert fetch_and_index._parse_entry(empty_id) is None

    minimal = ET.fromstring(
        f'<entry xmlns="{atom_ns}"><id>http://arxiv.org/abs/2401.99999v1</id>'
        f"<title/><summary/><published/>"
        f"<author><name/></author></entry>"
    )
    parsed = fetch_and_index._parse_entry(minimal)
    assert parsed is not None
    assert parsed["paperId"] == "2401.99999v1"
    assert parsed["title"] == "Untitled"
    assert parsed["authors"] == []


def test_arxiv_search_sanitizes_keywords_and_catches_parse_error(monkeypatch):
    seen_params = []

    def capture(params):
        seen_params.append(params)
        return "<feed xmlns='http://www.w3.org/2005/Atom'/>"

    monkeypatch.setattr(fetch_and_index, "_arxiv_get", capture)
    assert fetch_and_index._arxiv_search("rag: (LLM) AND \"eval\"!", "relevance", "descending", 5) == []
    assert seen_params[0]["search_query"] == "all:rag LLM AND eval"

    monkeypatch.setattr(fetch_and_index, "_arxiv_get", lambda params: "<broken xml")
    with pytest.raises(RuntimeError, match="Invalid XML"):
        fetch_and_index._arxiv_search("rag", "relevance", "descending", 5)


# ── 9. _split_by_chars hard-slices oversized tokens ──────────────────


def test_split_by_chars_hard_slices_oversized_token():
    chunks = fetch_and_index._split_by_chars("a" * 250, 100, 20)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "a" * 250


# ── 10 & 11. Reranker guards & CrossEncoder runtime fallback ─────────


def test_apply_diversity_returns_empty_when_top_n_zero():
    ranked = [{"paper_id": "p1", "rerank_score": 0.9}]
    assert _apply_diversity(ranked, top_n=0, max_per_paper=0) == []
    assert _apply_diversity(ranked, top_n=0, max_per_paper=2) == []


def test_rerank_validates_score_length():
    class BadReranker(NoopReranker):
        name = "bad"

        def score(self, query, chunks):
            return [0.5]

    with pytest.raises(ValueError, match="returned 1 scores for 2 chunks"):
        BadReranker().rerank("q", [{"text": "a"}, {"text": "b"}])


def test_reset_reranker_clears_singleton():
    rerank._reranker = NoopReranker()
    reset_reranker()
    assert rerank._reranker is None


def test_cross_encoder_runtime_error_falls_back_to_lexical():
    class ExplodingModel:
        def predict(self, *args, **kwargs):
            raise RuntimeError("MPS OOM")

    ce = CrossEncoderReranker.__new__(CrossEncoderReranker)
    ce._model = ExplodingModel()
    chunks = [
        {"text": "cross-encoder reranking relevance", "score": 0.2},
        {"text": "unrelated cooking recipe", "score": 0.8},
    ]
    scores = ce.score("cross-encoder reranking", chunks)
    assert len(scores) == 2
    assert scores[0] > scores[1]


# ── 12. _is_missing_collection narrower matching ─────────────────────


def test_is_missing_collection_narrows_generic_404():
    assert _is_missing_collection(RuntimeError("Collection `papers_x` doesn't exist!"))
    assert _is_missing_collection(RuntimeError("404: collection not found"))
    assert not _is_missing_collection(RuntimeError("HTTP 404 from unrelated proxy"))
    assert not _is_missing_collection(RuntimeError("user not found"))

    if retrieval.UnexpectedResponse is not None:
        resp_404 = retrieval.UnexpectedResponse(404, "Not Found", b"", {})
        resp_500 = retrieval.UnexpectedResponse(500, "Server Error", b"", {})
        assert _is_missing_collection(resp_404)
        assert not _is_missing_collection(resp_500)


# ── 13. GROUNDING_MODE validation ────────────────────────────────────


def test_build_prompt_invalid_mode_defaults_to_enrich():
    prompt = build_prompt("q", [{"title": "A", "text": "body"}], mode="bogus")
    assert "do not limit yourself" in prompt.lower()
