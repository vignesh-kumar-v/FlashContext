#!/usr/bin/env python3
"""RAG query path: retrieve → rerank → generate.

Retrieval and reranking live in ``backend.retrieval`` / ``backend.rerank``; this
module owns prompting and generation, and keeps a CLI for quick local checks.

Workflow:
1. Embed the query (same model used at index time).
2. Vector-search Qdrant for RETRIEVE_TOP_K candidates.
3. Cross-encoder rerank down to RERANK_TOP_N, capped per paper for diversity.
4. Build a prompt in the configured grounding mode.
5. Generate via Ollama (streaming or not).
"""

from __future__ import annotations

import logging
import os
import sys

from backend.config import (
    LLM_MODEL,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
    collection_name,
)
from backend.llm import generate, generate_stream
from backend.retrieval import (
    detect_topic_shift,
    format_sources,
    get_qdrant_client,
    retrieve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# "enrich" — answer freely, context is supplementary (the product default).
# "strict" — answer only from context, cite sources, admit gaps. This is the
#            mode where "hallucination rate" is a well-defined measurement, so
#            the eval harness uses it.
_VALID_GROUNDING_MODES = frozenset({"strict", "enrich"})


def _normalize_grounding_mode(mode: str | None) -> str:
    candidate = (GROUNDING_MODE if mode is None else mode).strip().lower()
    if candidate not in _VALID_GROUNDING_MODES:
        log.warning("Invalid grounding mode %r; defaulting to 'enrich'.", candidate)
        return "enrich"
    return candidate


_raw_mode = os.getenv("GROUNDING_MODE", "enrich").strip().lower()
if _raw_mode not in _VALID_GROUNDING_MODES:
    log.warning("Invalid GROUNDING_MODE %r; defaulting to 'enrich'.", _raw_mode)
    GROUNDING_MODE = "enrich"
else:
    GROUNDING_MODE = _raw_mode

__all__ = [
    "search_qdrant",
    "retrieve",
    "build_prompt",
    "generate_response",
    "generate_response_stream",
    "detect_topic_shift",
    "format_sources",
]


def search_qdrant(
    query: str,
    session_id: str = "default",
    top_k: int = RETRIEVE_TOP_K,
    top_n: int = RERANK_TOP_N,
    **kwargs,
) -> list[dict]:
    """Retrieve reranked chunks. Kept as the name the Celery tasks import."""
    return retrieve(query, session_id=session_id, top_k=top_k, top_n=top_n, **kwargs)


def _format_context(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks):
        header = f"[Source {i + 1}] {c.get('title', 'Unknown')}"
        if c.get("year"):
            header += f" ({c['year']})"
        parts.append(
            f"{header}\n"
            f"Section: {c.get('section', 'Unknown')}\n"
            f"Content: {c.get('text', '')}"
        )
    return "\n\n".join(parts)


_ENRICH_INSTRUCTIONS = (
    "You are a helpful research assistant. Answer the user's question using your "
    "own knowledge and expertise. The provided context below contains relevant "
    "research papers — use it to enrich your answer when it helps, but do not "
    "limit yourself to it. If the user asks for code, write it. If they ask for "
    "explanations, provide them. Be thorough and helpful.\n\n"
    "When a claim does come from the context, cite it inline as [1], [2], etc., "
    "matching the source numbers below.\n\n"
    "IMPORTANT: Never start your answer with phrases like 'Based on the provided "
    "context' or 'According to the context'. Just answer directly and naturally."
)

_STRICT_INSTRUCTIONS = (
    "You are a precise research assistant. Answer the user's question using ONLY "
    "the context below. Every factual claim you make must be supported by the "
    "context, and you must cite the supporting source inline as [1], [2], etc.\n\n"
    "If the context does not contain enough information to answer, say exactly "
    "what is missing rather than filling the gap from memory. Do not speculate "
    "and do not introduce facts, numbers, or citations that are not in the "
    "context.\n\n"
    "IMPORTANT: Never start your answer with phrases like 'Based on the provided "
    "context' or 'According to the context'. Just answer directly and naturally."
)


def build_prompt(query: str, chunks: list[dict], mode: str | None = None) -> str:
    resolved_mode = _normalize_grounding_mode(mode)
    instructions = _STRICT_INSTRUCTIONS if resolved_mode == "strict" else _ENRICH_INSTRUCTIONS
    return (
        f"{instructions}\n\n"
        f"Context:\n{_format_context(chunks)}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def generate_response(prompt: str, model: str = LLM_MODEL) -> str:
    return generate(prompt, model=model)


def generate_response_stream(prompt: str, model: str = LLM_MODEL):
    yield from generate_stream(prompt, model=model)


def _qdrant_has_data(session_id: str = "default") -> bool:
    try:
        info = get_qdrant_client().get_collection(collection_name(session_id))
        return (info.points_count or 0) > 0
    except Exception:  # noqa: BLE001
        return False


def main():
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Enter your query: ").strip()
    if not query:
        print("No query provided.")
        sys.exit(1)

    log.info("Query: %s", query)

    if not _qdrant_has_data():
        log.info("First query — populating DB with relevant papers (this takes a moment)...")
        from fetch_and_index import run_pipeline

        run_pipeline(query)
    else:
        log.info("DB already populated — searching directly...")

    log.info("Retrieving (top_k=%d) and reranking (top_n=%d)...", RETRIEVE_TOP_K, RERANK_TOP_N)
    chunks = search_qdrant(query)
    if not chunks:
        print("No relevant chunks found in the database.")
        sys.exit(1)

    log.info("Kept %d chunks after reranking:", len(chunks))
    for i, c in enumerate(chunks):
        moved = c.get("vector_rank")
        arrow = f" (was #{moved + 1} by vector)" if moved is not None else ""
        log.info("  [%d] %s — rerank %.4f%s", i + 1, c["title"][:60], c["score"], arrow)

    log.info("Building prompt (%s mode) and generating response...", GROUNDING_MODE)
    response = generate_response(build_prompt(query, chunks))

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(response)
    print("=" * 60)

    print("\nSources:")
    for i, c in enumerate(chunks):
        print(
            f"  [{i + 1}] {c['title']} "
            f"(rerank: {c['score']:.4f}, vector: {c.get('vector_score', 0):.4f})"
        )


if __name__ == "__main__":
    main()
