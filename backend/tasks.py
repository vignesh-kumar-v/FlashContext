import json
import logging
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import redis

from backend.celery_app import celery_app
from backend.config import REDIS_BROKER_URL
from backend.retrieval import CollectionMissing, detect_topic_shift, format_sources
from fetch_and_index import add_papers_to_collection, run_pipeline
from query import build_prompt, generate_response_stream, search_qdrant

log = logging.getLogger(__name__)

_redis_lock = threading.Lock()
_redis_pool: redis.ConnectionPool | None = None
_redis_client: redis.Redis | None = None


def _get_redis() -> redis.Redis:
    global _redis_pool, _redis_client
    if _redis_client is None:
        with _redis_lock:
            if _redis_client is None:
                _redis_pool = redis.ConnectionPool.from_url(REDIS_BROKER_URL)
                _redis_client = redis.Redis(connection_pool=_redis_pool)
    return _redis_client


def _publish(r, channel_id: str, payload: dict):
    r.publish(f"stream:{channel_id}", json.dumps(payload))


def _fail(r, channel_id: str, query: str, error: str) -> dict:
    _publish(
        r,
        channel_id,
        {"done": True, "answer": None, "sources": [], "error": error},
    )
    return {
        "status": "error",
        "query": query,
        "answer": None,
        "sources": [],
        "error": error,
    }


@celery_app.task(bind=True, name="backend.tasks.run_scraping_job")
def run_scraping_job(self, query: str, session_id: str = "default"):
    def on_progress(step, detail):
        self.update_state(state="PROGRESS", meta={"step": step, "detail": detail})

    run_pipeline(query, session_id=session_id, progress_callback=on_progress)
    return {"status": "completed", "query": query, "session_id": session_id}


@celery_app.task(bind=True, name="backend.tasks.run_rag_query")
def run_rag_query(self, query: str, session_id: str = "default"):
    r = _get_redis()
    channel_id = self.request.id or session_id

    def progress(step: str, detail: str):
        # Mirrored to both transports: Celery state for the REST pollers, and
        # Redis pub/sub because that is the only channel the streaming
        # WebSocket path listens on.
        self.update_state(state="PROGRESS", meta={"step": step, "detail": detail})
        _publish(r, channel_id, {"progress": {"step": step, "detail": detail}})

    progress("searching_qdrant", "Searching knowledge base...")
    try:
        chunks = search_qdrant(query, session_id=session_id)
    except CollectionMissing as e:
        log.info("Query against un-indexed session %r", session_id)
        return _fail(r, channel_id, query, str(e))
    except Exception as e:  # noqa: BLE001
        log.exception("Retrieval failed")
        return _fail(r, channel_id, query, f"Failed to search the knowledge base: {e}")

    if not chunks:
        _publish(
            r,
            channel_id,
            {
                "done": True,
                "answer": None,
                "sources": [],
                "error": "No relevant chunks found",
            },
        )
        return {"status": "no_results", "query": query, "answer": None, "sources": []}

    sources = format_sources(chunks)
    reranker = chunks[0].get("reranker", "none")
    progress("reranking", f"Reranked {len(chunks)} sources ({reranker})")

    progress("generating_response", "Generating answer...")
    prompt = build_prompt(query, chunks)

    full_response = ""
    try:
        for token in generate_response_stream(prompt):
            full_response += token
            _publish(r, channel_id, {"token": token})
    except Exception as e:  # noqa: BLE001
        log.exception("Generation failed")
        return _fail(r, channel_id, query, f"Generation failed: {e}")

    _publish(r, channel_id, {"done": True, "answer": full_response, "sources": sources})

    if detect_topic_shift(chunks):
        log.info("Topic shift detected — scheduling background refresh")
        background_refresh.delay(query, session_id=session_id)

    return {
        "status": "completed",
        "query": query,
        "answer": full_response,
        "sources": sources,
    }


@celery_app.task(bind=True, name="backend.tasks.background_refresh")
def background_refresh(self, query: str, session_id: str = "default"):
    def on_progress(step, detail):
        self.update_state(state="PROGRESS", meta={"step": step, "detail": detail})

    add_papers_to_collection(
        query, session_id=session_id, count=3, progress_callback=on_progress
    )
    return {"status": "completed", "query": query, "session_id": session_id}
