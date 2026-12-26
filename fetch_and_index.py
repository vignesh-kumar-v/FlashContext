#!/usr/bin/env python3
"""ArXiv fetcher with layout-aware chunking and Qdrant indexing.

Workflow:
1. Extract search keywords from the query with the LLM.
2. Search the ArXiv API (relevance-weighted, with a slice of recent work).
3. Download the PDFs.
4. Chunk them layout-aware (font-size heading detection), falling back to
   recursive character splitting when heading detection is unreliable.
5. Embed and upsert into a per-session Qdrant collection.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import random
import re
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Optional

import requests

import fitz  # pymupdf
import fitz.utils

fitz.TOOLS.mupdf_warnings(False)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.config import (
    ARXIV_RATE_LIMIT_INTERVAL,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    HEADING_FONT_THRESHOLD,
    KEYWORD_MODEL,
    MIN_CHARS_FOR_LAYOUT_CHECK,
    MIN_CHUNK_CHARS,
    MIN_SECTIONS_FOR_LAYOUT,
    PDF_DIR,
    QDRANT_PATH,
    RECENT_RATIO,
    TOP_RELEVANT_RATIO,
    TOTAL_PAPERS,
    collection_name,
)
from backend.embeddings import embed_texts, embedding_dim
from backend.llm import generate
from backend.retrieval import delete_session_collection, get_qdrant_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# =============================================================================
# Step 1: Keyword extraction
# =============================================================================

def extract_keywords(query: str) -> str:
    prompt = (
        "Extract the 5-10 most important technical search terms from the following research query. "
        "These terms will be used to search for academic papers on ArXiv.\n"
        "Rules:\n"
        "- Return ONLY a space-separated list of keywords\n"
        "- No explanation, no punctuation, no bullet points\n"
        "- Prefer single words or short phrases (1-2 words each)\n"
        "- Focus on the core topic, not peripheral details\n"
        "- Do not repeat keywords\n\n"
        f"Query: {query}\n\nKeywords:"
    )
    keywords = generate(prompt, model=KEYWORD_MODEL, retries=5, timeout=120)
    log.info("Extracted keywords: %s", keywords)
    return keywords


# =============================================================================
# Step 2: ArXiv API
# =============================================================================

ARXIV_BASE = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

# ArXiv asks API clients to identify themselves and throttles aggressively;
# a burst of queries gets a 429 with no body.
ARXIV_HEADERS = {
    "User-Agent": "FlashContext/2.0 (research paper RAG; +https://github.com/vignesh-kumar-v/FlashContext)"
}
ARXIV_MAX_RETRIES = 8
# ArXiv's per-IP throttle recovers intermittently rather than all at once, so
# be patient but bound the wait.
ARXIV_MAX_BACKOFF = 60.0
# Fetch more candidates than needed so dedupe between the two sort orders still
# leaves a full set. 2x is ample; higher just makes the request heavier.
ARXIV_OVERFETCH = 2


def _arxiv_get(params: dict) -> str:
    """GET the ArXiv API, backing off on 429/5xx.

    Honours ``Retry-After`` when present, otherwise doubles the wait starting
    from the standard 3s courtesy interval.
    """
    last_error: Exception | None = None

    for attempt in range(ARXIV_MAX_RETRIES):
        try:
            resp = requests.get(
                ARXIV_BASE, params=params, headers=ARXIV_HEADERS, timeout=30
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = float(retry_after)
                else:
                    # Jitter stops repeated runs from re-colliding in lockstep.
                    wait = min(
                        ARXIV_RATE_LIMIT_INTERVAL * (2**attempt), ARXIV_MAX_BACKOFF
                    ) * random.uniform(0.8, 1.3)
                log.warning(
                    "ArXiv returned %d (attempt %d/%d); waiting %.0fs...",
                    resp.status_code,
                    attempt + 1,
                    ARXIV_MAX_RETRIES,
                    wait,
                )
                last_error = requests.HTTPError(f"{resp.status_code} from ArXiv")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as e:
            last_error = e
            if attempt < ARXIV_MAX_RETRIES - 1:
                wait = ARXIV_RATE_LIMIT_INTERVAL * (2**attempt)
                log.warning("ArXiv request failed: %s. Retrying in %.0fs...", e, wait)
                time.sleep(wait)

    raise RuntimeError(f"ArXiv API unavailable after {ARXIV_MAX_RETRIES} attempts: {last_error}")


def _sanitize_keywords(keywords: str) -> str:
    """Strip characters that can break ArXiv's query syntax."""
    cleaned = re.sub(r"[^\w\s-]", " ", keywords or "")
    return " ".join(cleaned.split())


def _normalize_arxiv_id(paper_id: str) -> str:
    """Strip trailing ArXiv version suffixes (e.g. ``2401.12345v2`` → ``2401.12345``)."""
    return re.sub(r"v\d+$", "", str(paper_id or "").strip(), flags=re.IGNORECASE)


def _parse_entry(entry) -> Optional[dict]:
    id_el = entry.find("atom:id", ATOM_NS)
    if id_el is None or not (id_el.text or "").strip():
        return None
    arxiv_url = id_el.text.strip()
    if "/api/errors" in arxiv_url:
        return None
    arxiv_id = arxiv_url.split("/abs/")[-1].strip()
    if not arxiv_id:
        return None

    title_el = entry.find("atom:title", ATOM_NS)
    title_text = (title_el.text or "") if title_el is not None else ""
    title = " ".join(title_text.split()) or "Untitled"

    summary_el = entry.find("atom:summary", ATOM_NS)
    summary_text = (summary_el.text or "") if summary_el is not None else ""
    abstract = " ".join(summary_text.split())

    published_el = entry.find("atom:published", ATOM_NS)
    published_text = (published_el.text or "") if published_el is not None else ""
    year = published_text[:4]

    authors = []
    for author in entry.findall("atom:author", ATOM_NS):
        name_el = author.find("atom:name", ATOM_NS)
        if name_el is not None and (name_el.text or "").strip():
            authors.append({"name": name_el.text.strip()})

    pdf_link = ""
    for link in entry.findall("atom:link", ATOM_NS):
        if link.get("title") == "pdf":
            pdf_link = link.get("href") or ""
            break

    return {
        "paperId": arxiv_id,
        "title": title,
        "abstract": abstract,
        "year": year,
        "externalIds": {"ArXiv": arxiv_id},
        "openAccessPdf": {"url": pdf_link} if pdf_link else None,
        "publicationDate": published_text,
        "authors": authors,
        "citationCount": 0,
    }


def _arxiv_search(
    keywords: str, sort_by: str, sort_order: str, limit: int, progress_callback=None
) -> list[dict]:
    clean_keywords = _sanitize_keywords(keywords)
    if not clean_keywords:
        return []

    papers: list[dict] = []
    start = 0
    batch_size = min(limit, 100)

    while len(papers) < limit:
        if progress_callback:
            progress_callback(
                "fetching_papers",
                f"Searching ArXiv (fetched {len(papers)}/{limit} papers)...",
            )
        params = {
            "search_query": f"all:{clean_keywords}",
            "start": start,
            "max_results": batch_size,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        try:
            root = ET.fromstring(_arxiv_get(params))
        except ET.ParseError as e:
            raise RuntimeError(f"Invalid XML returned by ArXiv API: {e}") from e

        entries = root.findall("atom:entry", ATOM_NS)
        if not entries:
            break

        for entry in entries:
            parsed = _parse_entry(entry)
            if parsed is not None:
                papers.append(parsed)

        start += len(entries)
        if len(entries) < batch_size:
            break
        time.sleep(ARXIV_RATE_LIMIT_INTERVAL)

    return papers[:limit]


def fetch_papers(keywords: str, progress_callback=None) -> list[dict]:
    """Blend relevance-ranked and recency-ranked results, deduplicated by ID."""
    top_n = math.ceil(TOTAL_PAPERS * TOP_RELEVANT_RATIO)
    recent_n = math.ceil(TOTAL_PAPERS * RECENT_RATIO)

    if progress_callback:
        progress_callback("fetching_papers", "Searching for most relevant papers...")
    relevant = _arxiv_search(
        keywords,
        "relevance",
        "descending",
        top_n * ARXIV_OVERFETCH,
        progress_callback,
    )

    if progress_callback:
        progress_callback("fetching_papers", "Searching for recent papers...")
    time.sleep(ARXIV_RATE_LIMIT_INTERVAL)
    try:
        recent = _arxiv_search(
            keywords,
            "submittedDate",
            "descending",
            recent_n * ARXIV_OVERFETCH,
            progress_callback,
        )
    except RuntimeError as e:
        # The recency slice is a nice-to-have. Losing it should not throw away
        # relevance results we already paid for.
        log.warning("Recency search failed (%s); continuing with relevance only", e)
        recent = []

    seen: set[str] = set()
    final: list[dict] = []

    for paper in relevant:
        if len(final) >= top_n:
            break
        pid = paper.get("paperId")
        if pid and pid not in seen:
            seen.add(pid)
            final.append(paper)

    recent_added = 0
    for paper in recent:
        if recent_added >= recent_n:
            break
        pid = paper.get("paperId")
        if pid and pid not in seen:
            seen.add(pid)
            final.append(paper)
            recent_added += 1

    log.info(
        "ArXiv papers: %d (relevant: %d, recent: %d)",
        len(final),
        len(final) - recent_added,
        recent_added,
    )
    return final


# =============================================================================
# Step 3: PDF download
# =============================================================================

def _is_valid_pdf(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return fh.read(5) == b"%PDF-"
    except OSError:
        return False


def download_pdf(paper: dict) -> Optional[Path]:
    paper_id = paper.get("paperId", "unknown")
    title = paper.get("title", "untitled")
    safe_title = "".join(c if c.isalnum() or c in " _-" else "_" for c in title)[:80]
    safe_id = paper_id.replace("/", "_")
    filepath = PDF_DIR / f"{safe_id}_{safe_title}.pdf"

    if filepath.exists():
        if _is_valid_pdf(filepath):
            log.info("  Already downloaded: %s", filepath.name)
            return filepath
        log.warning("  Removing corrupt cached PDF: %s", filepath.name)
        filepath.unlink(missing_ok=True)

    arxiv_id = (paper.get("externalIds") or {}).get("ArXiv")
    if not arxiv_id:
        log.warning("  No ArXiv ID for: %s", title[:80])
        return None

    pdf_meta = paper.get("openAccessPdf") or {}
    url = pdf_meta.get("url") if isinstance(pdf_meta, dict) else ""
    if not url:
        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    log.info("  Downloading ArXiv PDF: %s", url)
    tmp_path: Optional[Path] = None
    try:
        r = requests.get(url, timeout=60, headers=ARXIV_HEADERS)
        r.raise_for_status()
        content = r.content
        if len(content) < 1000:
            log.warning("  ArXiv PDF too small (%d bytes), skipping", len(content))
            return None
        if not content.startswith(b"%PDF-"):
            log.warning("  ArXiv response is not a valid PDF (bad magic bytes), skipping")
            return None
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=PDF_DIR, suffix=".tmp", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
        os.replace(tmp_path, filepath)
        tmp_path = None
        log.info("  Saved: %s", filepath.name)
        return filepath
    except Exception as e:  # noqa: BLE001
        log.warning("  ArXiv PDF failed: %s", e)
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


# =============================================================================
# Step 4: Chunking
# =============================================================================

def _detect_body_font_size(page: fitz.Page) -> float:
    """The most common span size on the page is the body text size."""
    sizes = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sizes.append(round(span["size"], 1))
    if not sizes:
        return 11.0
    return Counter(sizes).most_common(1)[0][0]


def _join_block_lines(lines: list[dict]) -> tuple[str, float]:
    """Join PyMuPDF spans/lines preserving word boundaries and de-hyphenating."""
    joined_lines: list[str] = []
    block_max_size = 0.0

    for line in lines:
        line_text = ""
        prev_x1: Optional[float] = None
        for span in line.get("spans", []):
            block_max_size = max(block_max_size, span.get("size", 0.0))
            raw = span.get("text") or ""
            if not raw:
                continue
            bbox = span.get("bbox")
            needs_space = False
            if line_text and not line_text[-1].isspace() and not raw[0].isspace():
                if bbox and prev_x1 is not None:
                    needs_space = (bbox[0] - prev_x1) > 1.0
                else:
                    needs_space = True
            if needs_space:
                line_text += " "
            line_text += raw
            if bbox:
                prev_x1 = bbox[2]

        line_text = line_text.strip()
        if line_text:
            joined_lines.append(line_text)

    if not joined_lines:
        return "", block_max_size

    combined = joined_lines[0]
    for nxt in joined_lines[1:]:
        if (
            len(combined) >= 2
            and combined.endswith("-")
            and combined[-2].isalpha()
            and nxt[0].isalpha()
        ):
            combined = combined[:-1] + nxt
        else:
            combined += " " + nxt
    return combined.strip(), block_max_size


def _extract_sections(doc: fitz.Document) -> list[dict]:
    sections: list[dict] = []
    current_heading = "Preamble"
    current_text: list[str] = []
    current_page = 1

    for page_num, page in enumerate(doc, start=1):
        heading_threshold = _detect_body_font_size(page) * HEADING_FONT_THRESHOLD

        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue

            block_text, block_max_size = _join_block_lines(block.get("lines", []))
            if not block_text:
                continue

            is_heading = (
                block_max_size >= heading_threshold
                and len(block_text.split()) <= 15
                and len(block_text) < 150
            )

            if is_heading:
                if current_text:
                    sections.append(
                        {
                            "heading": current_heading,
                            "text": " ".join(current_text),
                            "page": current_page,
                        }
                    )
                current_heading = block_text
                current_text = []
                current_page = page_num
            else:
                current_text.append(block_text)

    if current_text:
        sections.append(
            {
                "heading": current_heading,
                "text": " ".join(current_text),
                "page": current_page,
            }
        )

    return sections


def _split_by_chars(text: str, size: int, overlap: int) -> list[str]:
    """Split on whitespace boundaries into ~``size``-character windows.

    Chunk sizes are measured in characters throughout the codebase so that both
    chunking strategies produce comparably sized chunks and stay well inside the
    embedding model's input window.
    """
    if len(text) <= size:
        return [text]

    stride = max(size - overlap, 1)
    words: list[str] = []
    for raw_word in text.split():
        if len(raw_word) <= size:
            words.append(raw_word)
        else:
            words.extend(raw_word[i : i + size] for i in range(0, len(raw_word), size))
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added = len(word) + (1 if current else 0)
        if current_len + added > size and current:
            chunks.append(" ".join(current))
            # Re-seed the next window with the tail of this one for overlap.
            carry: list[str] = []
            carry_len = 0
            for w in reversed(current):
                if carry_len + len(w) + 1 > size - stride:
                    break
                carry.insert(0, w)
                carry_len += len(w) + 1
            current = carry
            current_len = carry_len
            added = len(word) + (1 if current else 0)
        current.append(word)
        current_len += added

    if current:
        chunks.append(" ".join(current))
    return chunks


def layout_aware_chunk(pdf_path: Path) -> list[dict]:
    doc = fitz.open(str(pdf_path))
    try:
        sections = _extract_sections(doc)
    finally:
        doc.close()

    total_chars = sum(len(s["text"]) for s in sections)
    if not sections:
        raise ValueError("No sections extracted from PDF")

    if len(sections) < MIN_SECTIONS_FOR_LAYOUT and total_chars > MIN_CHARS_FOR_LAYOUT_CHECK:
        raise ValueError(
            f"Only {len(sections)} section(s) for {total_chars} chars — "
            "heading detection likely failed"
        )

    chunks = []
    for sec in sections:
        for piece in _split_by_chars(sec["text"], CHUNK_SIZE, CHUNK_OVERLAP):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "text": piece,
                    "metadata": {
                        "source_section": sec["heading"],
                        "page": sec["page"],
                        "chunk_method": "layout_aware",
                    },
                }
            )
    if not chunks:
        raise ValueError("Layout-aware chunking produced no usable chunks")
    return chunks


def recursive_char_chunk(pdf_path: Path) -> list[dict]:
    doc = fitz.open(str(pdf_path))
    try:
        full_text = ""
        page_offsets = []
        for page in doc:
            page_offsets.append(len(full_text))
            full_text += page.get_text() + "\n"
    finally:
        doc.close()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    cursor = 0
    for chunk_text in splitter.split_text(full_text):
        if len(chunk_text) < MIN_CHUNK_CHARS:
            continue
        # Search forward from the last match so repeated text maps to the right page.
        probe = chunk_text[:80]
        found = full_text.find(probe, cursor)
        char_pos = found if found != -1 else cursor
        cursor = max(cursor, char_pos)

        est_page = 1
        for pi, off in enumerate(page_offsets):
            if char_pos >= off:
                est_page = pi + 1

        chunks.append(
            {
                "text": chunk_text,
                "metadata": {
                    "source_section": f"Unknown / Page {est_page}",
                    "page": est_page,
                    "chunk_method": "recursive_char",
                },
            }
        )
    return chunks


def chunk_pdf(pdf_path: Path) -> list[dict]:
    try:
        chunks = layout_aware_chunk(pdf_path)
        log.info("  Layout-aware: %d chunks", len(chunks))
        return chunks
    except Exception as e:  # noqa: BLE001
        log.warning("  Layout-aware failed: %s", e)
        log.info("  Falling back to recursive character chunking...")
        chunks = recursive_char_chunk(pdf_path)
        log.info("  Recursive: %d chunks", len(chunks))
        return chunks


# =============================================================================
# Step 5: Qdrant storage
# =============================================================================

UPSERT_BATCH_SIZE = 64


def _collection_vector_size(info) -> Optional[int]:
    vectors = getattr(getattr(getattr(info, "config", None), "params", None), "vectors", None)
    if vectors is None:
        return None
    if hasattr(vectors, "size") and isinstance(vectors.size, int):
        return vectors.size
    if isinstance(vectors, dict) and vectors:
        first = next(iter(vectors.values()))
        if hasattr(first, "size") and isinstance(first.size, int):
            return first.size
    return None


def init_qdrant(session_id: str) -> tuple[QdrantClient, str]:
    client = get_qdrant_client()
    name = collection_name(session_id)

    existing = {c.name for c in client.get_collections().collections}
    dim = embedding_dim()
    if name not in existing:
        log.info("Embedding dimension: %d", dim)
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        log.info("Created collection: %s", name)
    else:
        info = client.get_collection(name)
        actual_dim = _collection_vector_size(info)
        if actual_dim is not None and actual_dim != dim:
            raise RuntimeError(
                f"Qdrant collection '{name}' vector dimension mismatch: "
                f"collection has {actual_dim}, current embedding model produces {dim}. "
                "Clear the session or switch back to the original embedding model."
            )

    return client, name


def clear_session(session_id: str):
    """Delete a session's Qdrant collection."""
    name = collection_name(session_id)
    if delete_session_collection(session_id):
        log.info("Cleared collection: %s", name)


def store_chunks(
    client: QdrantClient,
    name: str,
    paper: dict,
    pdf_path: Path,
    chunks: list[dict],
) -> int:
    if not chunks:
        return 0

    paper_id = paper.get("paperId") or hashlib.md5(pdf_path.name.encode()).hexdigest()
    title = paper.get("title", pdf_path.stem)
    year = paper.get("year") or ""
    authors = ", ".join(a.get("name", "") for a in (paper.get("authors") or [])[:3])

    embeddings: list = []
    for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
        batch_chunks = chunks[start : start + UPSERT_BATCH_SIZE]
        batch_texts = [c["text"] for c in batch_chunks]
        try:
            batch_embs = embed_texts(batch_texts)
            if len(batch_embs) != len(batch_chunks):
                raise ValueError(
                    f"Expected {len(batch_chunks)} embeddings, got {len(batch_embs)}"
                )
            embeddings.extend(batch_embs)
        except Exception as e:  # noqa: BLE001
            log.warning("  Batch embedding failed (%s), falling back to per-chunk...", e)
            for offset, chunk in enumerate(batch_chunks):
                try:
                    embeddings.append(embed_texts([chunk["text"]])[0])
                except Exception as e2:  # noqa: BLE001
                    log.warning(
                        "  Skipping chunk %d: embedding failed: %s", start + offset, e2
                    )
                    embeddings.append(None)

    points = []
    skipped = 0
    for i, chunk in enumerate(chunks):
        if i >= len(embeddings) or embeddings[i] is None:
            skipped += 1
            continue
        points.append(
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{paper_id}_{i}")),
                vector=embeddings[i],
                payload={
                    "paper_id": paper_id,
                    "title": title,
                    "year": year,
                    "authors": authors,
                    "chunk_index": i,
                    "text": chunk["text"],
                    **chunk["metadata"],
                },
            )
        )

    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        client.upsert(
            collection_name=name,
            points=points[start : start + UPSERT_BATCH_SIZE],
        )
    log.info("  Stored %d chunks%s", len(points), f" ({skipped} skipped)" if skipped else "")
    return len(points)


# =============================================================================
# Pipeline
# =============================================================================

def _existing_paper_ids(session_id: str) -> set[str]:
    """Return normalized paper IDs already stored in a session's collection."""
    client = get_qdrant_client()
    name = collection_name(session_id)
    existing = {c.name for c in client.get_collections().collections}
    if name not in existing:
        return set()

    ids: set[str] = set()
    offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=name,
            limit=256,
            offset=offset,
            with_payload=["paper_id"],
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            pid = payload.get("paper_id")
            if pid:
                ids.add(_normalize_arxiv_id(pid))
        if next_offset is None or not points:
            break
        offset = next_offset
    return ids


def _index_papers(
    papers: list[dict], session_id: str, progress: callable, label: str
) -> int:
    progress("downloading_pdfs", f"Downloading PDFs (0/{len(papers)})...")
    downloaded = []
    for i, paper in enumerate(papers):
        log.info(
            "[%2d/%d] (%s) %s",
            i + 1,
            len(papers),
            paper.get("year", "?"),
            paper.get("title", "Unknown")[:80],
        )
        path = download_pdf(paper)
        if path:
            downloaded.append((paper, path))
        progress("downloading_pdfs", f"Downloading PDFs ({len(downloaded)}/{len(papers)})...")
        time.sleep(0.5)

    if not downloaded:
        progress("error", "No PDFs downloaded!")
        return 0

    progress("initializing_qdrant", "Initializing vector database...")
    client, name = init_qdrant(session_id)

    progress("chunking_storing", f"{label} (0/{len(downloaded)})...")
    indexed = 0
    for i, (paper, pdf_path) in enumerate(downloaded):
        log.info("[%2d/%d] %s", i + 1, len(downloaded), pdf_path.name)
        try:
            stored = store_chunks(client, name, paper, pdf_path, chunk_pdf(pdf_path))
            if stored > 0:
                indexed += 1
        except Exception as e:  # noqa: BLE001
            log.warning("  Failed to index %s: %s", pdf_path.name, e)
        progress("chunking_storing", f"{label} ({i + 1}/{len(downloaded)})...")
        time.sleep(0.3)

    if indexed == 0:
        progress("error", "Downloaded PDFs could not be indexed!")

    return indexed


def _progress_fn(progress_callback, prefix: str = "Progress"):
    def _progress(step, detail=""):
        log.info("%s: %s - %s", prefix, step, detail)
        if progress_callback:
            progress_callback(step, detail)

    return _progress


def run_pipeline(query: str, session_id: str = "default", progress_callback=None):
    """Full rebuild: clears the session's collection, then indexes fresh papers."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    progress = _progress_fn(progress_callback)
    clear_session(session_id)

    progress("extracting_keywords", "Extracting keywords from your query...")
    keywords = extract_keywords(query)
    progress("extracting_keywords", f"Keywords: {keywords}")

    progress("fetching_papers", "Searching ArXiv for relevant papers...")
    papers = fetch_papers(keywords, progress_callback=progress_callback)
    if not papers:
        progress("error", "No papers found!")
        return
    progress("fetching_papers", f"Found {len(papers)} papers on ArXiv")

    count = _index_papers(papers, session_id, progress, "Chunking and embedding papers")
    if not count:
        return

    progress("done", f"All done! {count} papers indexed.")
    log.info("=" * 60)
    log.info("Done! %d papers processed and stored in Qdrant.", count)
    log.info("PDFs saved to: %s", PDF_DIR)


def add_papers_to_collection(
    query: str, session_id: str, count: int = 3, progress_callback=None
):
    """Incremental top-up: adds papers without clearing the collection."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)

    progress = _progress_fn(progress_callback, prefix="Background refresh")

    progress("extracting_keywords", "Extracting keywords for background refresh...")
    keywords = extract_keywords(query)

    progress("fetching_papers", f"Searching ArXiv for {count} new papers...")
    papers = fetch_papers(keywords, progress_callback=progress_callback)
    if not papers:
        progress("error", "No papers found for background refresh!")
        return

    existing_ids = _existing_paper_ids(session_id)
    new_papers: list[dict] = []
    seen: set[str] = set(existing_ids)
    for paper in papers:
        norm_id = _normalize_arxiv_id(paper.get("paperId", ""))
        if not norm_id or norm_id in seen:
            continue
        seen.add(norm_id)
        new_papers.append(paper)
        if len(new_papers) >= count:
            break

    if not new_papers:
        progress("done", "No new papers found beyond what is already indexed.")
        return

    added = _index_papers(
        new_papers, session_id, progress, "Chunking and embedding new papers"
    )
    if added:
        progress("done", f"Background refresh complete! Added {added} new papers.")


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Enter your research query: ").strip()
    if not q:
        print("No query provided.")
        sys.exit(1)
    run_pipeline(q)
