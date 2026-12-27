"""Two-stage retrieval: vector recall → cross-encoder precision.

This is the single entry point every caller uses (the Celery query task, the
CLI, and the eval harness), so the ablation in ``eval/`` measures exactly the
code path that serves users.
"""

from __future__ import annotations

import logging
import threading

from qdrant_client import QdrantClient
try:
    from qdrant_client.http.exceptions import UnexpectedResponse
except ImportError:  # pragma: no cover
    UnexpectedResponse = None

from backend.config import (
    COLLECTION_PREFIX,
    MAX_CHUNKS_PER_PAPER,
    QDRANT_PATH,
    QDRANT_URL,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    TOPIC_SHIFT_THRESHOLD,
    collection_name,
    validate_session_id,
)
from backend.embeddings import embed_query
from backend.rerank import Reranker, get_reranker

log = logging.getLogger(__name__)


_client_lock = threading.Lock()
_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Process-wide Qdrant client.

    On-disk Qdrant takes an exclusive file lock, so constructing a second
    client while the first is alive raises "already accessed by another
    instance". Every caller shares one client instead. (Local mode is
    therefore single-process — run the Qdrant service and set ``QDRANT_URL``
    when the API and worker run separately, as docker-compose does.)
    """
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                if QDRANT_URL:
                    _client = QdrantClient(url=QDRANT_URL)
                else:
                    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
                    _client = QdrantClient(path=str(QDRANT_PATH))
    return _client


def reset_qdrant_client() -> None:
    """Close and drop the cached client — used by tests."""
    global _client
    with _client_lock:
        if _client is not None:
            try:
                _client.close()
            except Exception:  # noqa: BLE001
                pass
            _client = None


class CollectionMissing(RuntimeError):
    """The session has no indexed corpus yet."""


def _is_missing_collection(error: Exception) -> bool:
    if UnexpectedResponse is not None and isinstance(error, UnexpectedResponse):
        return getattr(error, "status_code", None) == 404
    text = str(error).lower()
    return (
        "doesn't exist" in text
        or "does not exist" in text
        or ("collection" in text and "not found" in text)
        or ("404" in text and "collection" in text)
    )


def vector_search(
    query: str,
    session_id: str = "default",
    top_k: int = RETRIEVE_TOP_K,
    client: QdrantClient | None = None,
) -> list[dict]:
    """Stage 1 — bi-encoder recall from Qdrant."""
    client = client or get_qdrant_client()
    emb = embed_query(query)
    try:
        results = client.query_points(
            collection_name(session_id), query=emb, limit=top_k, with_payload=True
        )
    except Exception as e:  # noqa: BLE001
        # Surface the one case users actually hit as something readable rather
        # than a raw Qdrant byte-dump.
        if _is_missing_collection(e):
            raise CollectionMissing(
                "No papers are indexed for this session yet. "
                "Send a research topic first to build the knowledge base."
            ) from e
        raise

    chunks = []
    for point in results.points:
        payload = point.payload or {}
        chunks.append(
            {
                "score": point.score,
                "paper_id": payload.get("paper_id", ""),
                "title": payload.get("title", "Unknown"),
                "section": payload.get("source_section", "Unknown"),
                "page": payload.get("page"),
                "year": payload.get("year", ""),
                "authors": payload.get("authors", ""),
                "text": payload.get("text", ""),
            }
        )
    return chunks


def retrieve(
    query: str,
    session_id: str = "default",
    top_k: int = RETRIEVE_TOP_K,
    top_n: int = RERANK_TOP_N,
    reranker: Reranker | None = None,
    max_per_paper: int = MAX_CHUNKS_PER_PAPER,
    client: QdrantClient | None = None,
) -> list[dict]:
    """Full retrieval: recall ``top_k`` by vector, return best ``top_n`` reranked."""
    candidates = vector_search(query, session_id=session_id, top_k=top_k, client=client)
    if not candidates:
        return []

    reranker = reranker or get_reranker()
    selected = reranker.rerank(query, candidates, top_n=top_n, max_per_paper=max_per_paper)

    if log.isEnabledFor(logging.INFO):
        moved = sum(1 for i, c in enumerate(selected) if c.get("vector_rank") != i)
        log.info(
            "Retrieved %d candidates → %d after %s rerank (%d position changes)",
            len(candidates),
            len(selected),
            reranker.name,
            moved,
        )
    return selected


def detect_topic_shift(
    chunks: list[dict], threshold: float = TOPIC_SHIFT_THRESHOLD
) -> bool:
    """True when the question looks like it has drifted off the indexed corpus.

    This deliberately reads the **vector** score, not the rerank score. The two
    answer different questions: cosine similarity says "does this corpus cover
    the topic at all", while the cross-encoder says "which of these candidates
    is best" — and its sigmoid-squashed logits are calibrated per query, so a
    genuinely relevant top hit can still score below 0.25. Thresholding the
    rerank score would fire a background refresh on nearly every query.
    """
    if not chunks:
        return True
    top = [
        float(c.get("vector_score", c.get("score", 0.0))) for c in chunks[:3]
    ]
    return (sum(top) / len(top)) < threshold


def format_sources(chunks: list[dict]) -> list[dict]:
    """Shape retrieval output for the API/UI, exposing both stage scores."""
    sources = []
    for chunk in chunks:
        sources.append(
            {
                "title": chunk.get("title", "Unknown"),
                "section": chunk.get("section", "Unknown"),
                "page": chunk.get("page"),
                "score": float(chunk.get("score", 0.0)),
                "vector_score": float(
                    chunk.get("vector_score", chunk.get("score", 0.0))
                ),
                "rerank_score": (
                    float(chunk["rerank_score"]) if "rerank_score" in chunk else None
                ),
                "vector_rank": chunk.get("vector_rank"),
                "reranker": chunk.get("reranker"),
            }
        )
    return sources


def list_session_collections(client: QdrantClient | None = None) -> list[dict]:
    """List indexed session collections present in Qdrant.

    Returns a sorted list of dicts: ``[{"session_id": str, "points_count": int | None}]``.
    """
    qdrant = client or get_qdrant_client()
    prefix = f"{COLLECTION_PREFIX}_"
    response = qdrant.get_collections()
    sessions: list[dict] = []

    for col in getattr(response, "collections", []):
        name = getattr(col, "name", "")
        if not name.startswith(prefix):
            continue
        raw_id = name[len(prefix) :]
        try:
            session_id = validate_session_id(raw_id)
        except ValueError:
            continue

        points_count: int | None = None
        sample_title: str | None = None
        if hasattr(qdrant, "get_collection"):
            try:
                info = qdrant.get_collection(name)
                count = getattr(info, "points_count", None)
                if isinstance(count, int):
                    points_count = count
            except Exception:  # noqa: BLE001
                points_count = None
        if hasattr(qdrant, "scroll"):
            try:
                records, _ = qdrant.scroll(
                    collection_name=name, limit=1, with_payload=True, with_vectors=False
                )
                if records:
                    payload = getattr(records[0], "payload", None) or {}
                    title = payload.get("title")
                    if isinstance(title, str) and title.strip():
                        sample_title = title.strip()
            except Exception:  # noqa: BLE001
                sample_title = None

        sessions.append(
            {
                "session_id": session_id,
                "points_count": points_count,
                "title": sample_title,
            }
        )

    sessions.sort(key=lambda item: item["session_id"])
    return sessions


def delete_session_collection(
    session_id: str, client: QdrantClient | None = None
) -> bool:
    """Delete a session's Qdrant collection if it exists.

    Returns ``True`` if a collection was deleted, ``False`` if it was missing.
    """
    qdrant = client or get_qdrant_client()
    name = collection_name(session_id)
    try:
        if hasattr(qdrant, "collection_exists") and not qdrant.collection_exists(name):
            return False
        qdrant.delete_collection(name)
        log.info("Deleted collection: %s", name)
        return True
    except Exception as e:  # noqa: BLE001
        if _is_missing_collection(e):
            return False
        raise
