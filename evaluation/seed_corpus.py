#!/usr/bin/env python3
"""Index a *pinned* set of arXiv papers, for reproducible evaluation.

`fetch_and_index.py` discovers papers through the ArXiv search API, which is
right for the product but wrong for a benchmark: the result set drifts as new
papers are published and as ArXiv reranks, so two eval runs a week apart measure
different corpora and their scores are not comparable.

This seeder pins the corpus to explicit arXiv IDs and fetches the PDFs directly
from ``arxiv.org/pdf/<id>``. Chunking, embedding and Qdrant storage all go
through the same production functions in ``fetch_and_index``, so what gets
indexed is byte-for-byte what the normal pipeline would produce — only paper
*discovery* is replaced.

It also sidesteps the search API's aggressive per-IP throttle, which is a
separate service from the PDF host.

Titles and years are read from each PDF's own metadata rather than hardcoded,
so nothing here can silently drift out of sync with the actual document.

Usage:
    python -m evaluation.seed_corpus --session default
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import fitz
import requests

from backend.config import PDF_DIR
from fetch_and_index import ARXIV_HEADERS, chunk_pdf, clear_session, init_qdrant, store_chunks

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

PDF_BASE = "https://arxiv.org/pdf"

# A retrieval / RAG / reranking reading list. Pinned so eval runs are
# comparable over time. Any ID that fails to download is skipped and reported —
# the set is never silently substituted.
DEFAULT_PAPER_IDS = [
    "2005.11401",  # Retrieval-Augmented Generation for Knowledge-Intensive NLP
    "1901.04085",  # Passage Re-ranking with BERT
    "2004.04906",  # Dense Passage Retrieval for Open-Domain QA
    "2004.12832",  # ColBERT
    "2112.01488",  # ColBERTv2
    "2112.09118",  # Unsupervised Dense Information Retrieval (Contriever)
    "2104.08663",  # BEIR
    "2002.08909",  # REALM
    "2007.00808",  # ANCE
    "1611.09268",  # MS MARCO
    "2109.10086",  # SPLADE v2
    "2212.10496",  # HyDE: Precise Zero-Shot Dense Retrieval
    "2301.12652",  # REPLUG
    "2302.00083",  # In-Context Retrieval-Augmented Language Models
    "2310.11511",  # Self-RAG
    "2312.10997",  # RAG for LLMs: A Survey
    "2309.15217",  # RAGAS: Automated Evaluation of RAG
    "2210.03629",  # ReAct
    "1810.04805",  # BERT
    "1910.10683",  # T5
    "2201.11903",  # Chain-of-Thought Prompting
    "2307.03172",  # Lost in the Middle
    "2305.14283",  # Query Rewriting for Retrieval-Augmented LLMs
    "2401.18059",  # RAPTOR
]

# Papers deliberately NOT indexed. Questions written from these are provably
# unanswerable from the corpus, which is the only rigorous way to measure
# whether the system abstains or fabricates. Topically adjacent on purpose —
# retrieval will happily return confident-looking near-misses for them.
# Comments record the title actually parsed from each PDF, not a guess.
HELDOUT_PAPER_IDS = [
    "1908.10084",  # Sentence-BERT
    "2004.07202",  # Entities as Experts: Sparse Memory Access with Entity Supervision
    "2205.09073",  # Dialog Inpainting: Turning Documents into Dialogs
    "2212.14024",  # Demonstrate-Search-Predict
]


# The submission stamp arXiv prints up the left margin of page 1. It is set in
# a large font and, being rotated, otherwise wins a naive "biggest text" search.
_ARXIV_STAMP = re.compile(r"arXiv:\s*\d{4}\.\d{4,5}", re.IGNORECASE)


def _looks_like_title(text: str) -> bool:
    text = text.strip()
    return (
        len(text) >= 12
        and " " in text
        and not _ARXIV_STAMP.search(text)
        and sum(c.isalpha() for c in text) / max(len(text), 1) > 0.6
    )


def _title_from_pdf(path: Path, fallback: str) -> tuple[str, str]:
    """Read title (and any year) from the PDF itself, never from a hardcoded map."""
    title, year = "", ""
    try:
        doc = fitz.open(str(path))
        try:
            meta = doc.metadata or {}
            candidate = (meta.get("title") or "").strip()
            if _looks_like_title(candidate):
                title = candidate

            for key in ("creationDate", "modDate"):
                raw = meta.get(key) or ""
                if raw.startswith("D:") and len(raw) >= 6:
                    year = raw[2:6]
                    break

            # Most arXiv PDFs have no usable title metadata. Fall back to the
            # largest *horizontal* text in the top half of page 1.
            if not title and doc.page_count:
                page = doc[0]
                cutoff = page.rect.height * 0.5

                # Work in whole lines, not individual spans. Small-caps titles
                # ("APPROXIMATE NEAREST...") set each word's first letter a few
                # points larger than the rest, so grouping spans by exact font
                # size shreds the title into "PPROXIMATE EAREST" + "A N".
                lines: list[tuple[float, float, str]] = []

                for block in page.get_text("dict")["blocks"]:
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        # dir == (1, 0) is left-to-right; the stamp is rotated.
                        direction = line.get("dir", (1.0, 0.0))
                        if abs(direction[1]) > 0.01:
                            continue

                        text = "".join(s["text"] for s in line.get("spans", [])).strip()
                        if not text or _ARXIV_STAMP.search(text):
                            continue
                        top = line["bbox"][1]
                        if top >= cutoff:
                            continue
                        max_size = max(
                            (round(s["size"], 1) for s in line.get("spans", [])),
                            default=0.0,
                        )
                        lines.append((max_size, top, text))

                # Largest line font first; a title may wrap across several lines
                # set at the same size, so keep them all in reading order.
                for size in sorted({line_size for line_size, _, _ in lines}, reverse=True):
                    group = sorted(
                        (line for line in lines if line[0] == size), key=lambda x: x[1]
                    )
                    joined = " ".join(" ".join(text.split()) for _, _, text in group)
                    if _looks_like_title(joined):
                        title = joined
                        break
        finally:
            doc.close()
    except Exception as e:  # noqa: BLE001
        log.warning("  could not read title from %s: %s", path.name, e)

    return (title or fallback)[:300], year


def download(arxiv_id: str, retries: int = 3) -> Path | None:
    safe = arxiv_id.replace("/", "_")
    path = PDF_DIR / f"{safe}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        log.info("  already have %s", path.name)
        return path

    url = f"{PDF_BASE}/{arxiv_id}"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=90, headers=ARXIV_HEADERS)
            if r.status_code == 429 or r.status_code >= 500:
                wait = 5 * (2**attempt)
                log.warning("  %s -> HTTP %d, waiting %ds", arxiv_id, r.status_code, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            if len(r.content) < 1000:
                log.warning("  %s -> too small (%d bytes)", arxiv_id, len(r.content))
                return None
            path.write_bytes(r.content)
            log.info("  downloaded %s (%.1f MB)", path.name, len(r.content) / 1e6)
            return path
        except requests.RequestException as e:
            log.warning("  %s -> %s", arxiv_id, e)
            if attempt < retries - 1:
                time.sleep(5 * (2**attempt))
    return None


def heldout_chunks(paper_ids: list[str] | None = None, min_chars: int = 400) -> list[dict]:
    """Chunk held-out papers *without* indexing them.

    Used to author questions that provably cannot be answered from the corpus.
    """
    paper_ids = paper_ids or HELDOUT_PAPER_IDS
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    out: list[dict] = []
    for arxiv_id in paper_ids:
        path = download(arxiv_id)
        if not path:
            log.warning("  held-out paper %s unavailable; skipping", arxiv_id)
            continue
        title, _ = _title_from_pdf(path, fallback=f"arXiv:{arxiv_id}")
        try:
            chunks = chunk_pdf(path)
        except Exception as e:  # noqa: BLE001
            log.warning("  could not chunk held-out %s: %s", arxiv_id, e)
            continue
        for chunk in chunks:
            if len(chunk["text"]) >= min_chars:
                out.append(
                    {
                        "paper_id": arxiv_id,
                        "title": title,
                        "section": chunk["metadata"].get("source_section", "Unknown"),
                        "text": chunk["text"],
                    }
                )
        time.sleep(0.5)

    log.info(
        "Held-out pool: %d chunks from %d papers",
        len(out),
        len({c["paper_id"] for c in out}),
    )
    return out


def seed(session_id: str, paper_ids: list[str], clear: bool = True) -> dict:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    if clear:
        clear_session(session_id)

    log.info("Downloading %d pinned papers ...", len(paper_ids))
    downloaded: list[tuple[dict, Path]] = []
    failed: list[str] = []

    for i, arxiv_id in enumerate(paper_ids, 1):
        log.info("[%2d/%d] %s", i, len(paper_ids), arxiv_id)
        path = download(arxiv_id)
        if not path:
            failed.append(arxiv_id)
            continue
        title, year = _title_from_pdf(path, fallback=f"arXiv:{arxiv_id}")
        downloaded.append(
            (
                {
                    "paperId": arxiv_id,
                    "title": title,
                    "year": year,
                    "authors": [],
                    "externalIds": {"ArXiv": arxiv_id},
                },
                path,
            )
        )
        time.sleep(1.0)  # be polite to the PDF host

    if not downloaded:
        log.error("Nothing downloaded — cannot seed.")
        return {"papers": 0, "chunks": 0, "failed": failed}

    log.info("Indexing %d papers ...", len(downloaded))
    client, name = init_qdrant(session_id)

    total_chunks = 0
    for i, (paper, path) in enumerate(downloaded, 1):
        log.info("[%2d/%d] %s", i, len(downloaded), paper["title"][:70])
        try:
            chunks = chunk_pdf(path)
            store_chunks(client, name, paper, path, chunks)
            total_chunks += len(chunks)
        except Exception as e:  # noqa: BLE001
            log.warning("  failed to index %s: %s", path.name, e)

    log.info("=" * 60)
    log.info("Seeded %d papers, %d chunks into %s", len(downloaded), total_chunks, name)
    if failed:
        log.warning("Failed IDs: %s", ", ".join(failed))
    return {"papers": len(downloaded), "chunks": total_chunks, "failed": failed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="default")
    parser.add_argument("--ids", default="", help="Comma-separated arXiv IDs (overrides the pinned list)")
    parser.add_argument("--no-clear", action="store_true", help="Add to the collection instead of rebuilding it")
    args = parser.parse_args()

    ids = [i.strip() for i in args.ids.split(",") if i.strip()] or DEFAULT_PAPER_IDS
    result = seed(args.session, ids, clear=not args.no_clear)
    if not result["papers"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
