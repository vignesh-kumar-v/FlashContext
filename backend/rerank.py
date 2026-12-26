"""Cross-encoder reranking.

Bi-encoder vector search (what Qdrant does) embeds the query and the chunk
*independently*, so it can only ever measure how close two summaries of meaning
land in vector space. It is fast enough to scan a whole collection but it is
blunt: it happily ranks a chunk that merely shares vocabulary with the question
above the chunk that actually answers it.

A cross-encoder scores the ``(query, chunk)`` pair *jointly* — both strings go
through the transformer together, so attention runs across the pair and the
model can judge genuine relevance rather than embedding proximity. That is far
too slow to run over an entire collection, but it is exactly right for
re-ordering a shortlist.

So retrieval is two-stage:

1. **Recall** — vector search pulls back ``RETRIEVE_TOP_K`` (default 30)
   candidates. Cheap, and tuned to not *miss* the right chunk.
2. **Precision** — the cross-encoder rescores those 30 and keeps the best
   ``RERANK_TOP_N`` (default 5). Expensive per pair, but 30 pairs is nothing.

The LLM then sees five chunks chosen for real relevance instead of five chosen
for vector proximity, which is where most of the answer-quality win comes from.

Three implementations are available, tried in order of quality:

* :class:`CrossEncoderReranker` — the real thing (sentence-transformers).
* :class:`LexicalReranker` — a dependency-free BM25-style fallback so the app
  still improves on raw vector order when torch is not installed.
* :class:`NoopReranker` — passthrough, used as the control arm in the eval
  ablation.
"""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter

from backend.config import (
    MAX_CHUNKS_PER_PAPER,
    RERANK_BATCH_SIZE,
    RERANK_DEVICE,
    RERANK_ENABLED,
    RERANK_MAX_CHARS,
    RERANK_MODEL,
    RERANK_TOP_N,
)

log = logging.getLogger(__name__)

_lock = threading.Lock()
_reranker: "Reranker | None" = None

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Words too common in academic prose to carry a relevance signal.
_STOPWORDS = frozenset(
    """
    a an and are as at be by for from has have how in is it its of on or that the
    to was were what when where which who why will with this these those they them
    we you your our can could should would may might must do does did not no nor
    but if then than so such into over under about between during above below
    paper papers work works method methods approach approaches result results
    using used use show shows shown propose proposed based
    """.split()
)


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class Reranker:
    """Reorders retrieval candidates by true query relevance."""

    name = "base"
    available = False

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        raise NotImplementedError

    def rerank(
        self,
        query: str,
        chunks: list[dict],
        top_n: int = RERANK_TOP_N,
        max_per_paper: int = MAX_CHUNKS_PER_PAPER,
    ) -> list[dict]:
        """Score, sort, diversify, truncate.

        The returned chunks keep their original ``score`` (vector similarity)
        and gain ``rerank_score`` plus ``vector_rank``/``rerank_rank`` so the UI
        and the eval harness can show what reranking actually changed.
        """
        if not chunks:
            return []

        scores = self.score(query, chunks)
        if len(scores) != len(chunks):
            raise ValueError(
                f"Reranker '{self.name}' returned {len(scores)} scores for {len(chunks)} chunks"
            )

        ranked = []
        for vector_rank, (chunk, rerank_score) in enumerate(zip(chunks, scores)):
            enriched = dict(chunk)
            enriched["vector_score"] = chunk.get("score", 0.0)
            enriched["vector_rank"] = vector_rank
            enriched["rerank_score"] = float(rerank_score)
            enriched["reranker"] = self.name
            ranked.append(enriched)

        ranked.sort(key=lambda c: c["rerank_score"], reverse=True)
        selected = _apply_diversity(ranked, top_n, max_per_paper)

        for rerank_rank, chunk in enumerate(selected):
            chunk["rerank_rank"] = rerank_rank
            # `score` stays the primary relevance signal for downstream code.
            chunk["score"] = chunk["rerank_score"]

        return selected


class CrossEncoderReranker(Reranker):
    """sentence-transformers cross-encoder (default: ms-marco MiniLM-L6)."""

    name = "cross-encoder"
    available = True

    def __init__(self, model_name: str = RERANK_MODEL, device: str = RERANK_DEVICE):
        from sentence_transformers import CrossEncoder

        kwargs = {}
        if device and device != "auto":
            kwargs["device"] = device
        log.info("Loading cross-encoder %s ...", model_name)
        self.model_name = model_name
        self._model = CrossEncoder(model_name, max_length=512, **kwargs)

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        try:
            pairs = [(query, (c.get("text") or "")[:RERANK_MAX_CHARS]) for c in chunks]
            raw = self._model.predict(
                pairs, batch_size=RERANK_BATCH_SIZE, show_progress_bar=False
            )
            # ms-marco cross-encoders emit unbounded logits; squash to (0, 1) so the
            # numbers stay comparable with cosine scores and readable in the UI.
            return [_sigmoid(float(s)) for s in raw]
        except Exception as e:  # noqa: BLE001
            log.warning(
                "Cross-encoder scoring failed at runtime (%s); falling back to lexical reranking.",
                e,
            )
            return LexicalReranker().score(query, chunks)


class LexicalReranker(Reranker):
    """BM25-style lexical rescoring blended with the vector score.

    Not as good as a cross-encoder, but it needs no model, no torch and no
    network — so the two-stage pipeline still helps when the real reranker
    cannot load.
    """

    name = "lexical"
    available = True

    K1 = 1.5
    B = 0.75
    # How much of the final score comes from the vector stage.
    VECTOR_WEIGHT = 0.4

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        query_terms = set(_tokenize(query))
        if not query_terms:
            return [float(c.get("score", 0.0)) for c in chunks]

        docs = [_tokenize((c.get("text") or "")[:RERANK_MAX_CHARS]) for c in chunks]
        lengths = [len(d) or 1 for d in docs]
        avg_len = sum(lengths) / len(lengths)

        doc_freq: Counter[str] = Counter()
        for doc in docs:
            for term in set(doc) & query_terms:
                doc_freq[term] += 1

        n_docs = len(docs)
        bm25 = []
        for doc, length in zip(docs, lengths):
            counts = Counter(doc)
            total = 0.0
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = doc_freq.get(term, 0)
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                norm = tf * (self.K1 + 1) / (
                    tf + self.K1 * (1 - self.B + self.B * length / avg_len)
                )
                total += idf * norm
            bm25.append(total)

        top = max(bm25) or 1.0
        return [
            self.VECTOR_WEIGHT * float(chunk.get("score", 0.0))
            + (1 - self.VECTOR_WEIGHT) * (raw / top)
            for chunk, raw in zip(chunks, bm25)
        ]


class NoopReranker(Reranker):
    """Keeps vector order. The control arm for the reranking ablation."""

    name = "none"
    available = True

    def score(self, query: str, chunks: list[dict]) -> list[float]:
        return [float(c.get("score", 0.0)) for c in chunks]


def _apply_diversity(
    ranked: list[dict], top_n: int, max_per_paper: int
) -> list[dict]:
    """Cap how many chunks any single paper contributes.

    Without this, five near-duplicate chunks from one paper can crowd out every
    other source, which both narrows the answer and makes the citation list
    look broken.
    """
    if top_n <= 0:
        return []
    if max_per_paper <= 0:
        return ranked[:top_n]

    selected: list[dict] = []
    overflow: list[dict] = []
    per_paper: Counter[str] = Counter()

    for chunk in ranked:
        key = str(chunk.get("paper_id") or chunk.get("title") or id(chunk))
        if per_paper[key] < max_per_paper:
            per_paper[key] += 1
            selected.append(chunk)
            if len(selected) == top_n:
                return selected
        else:
            overflow.append(chunk)

    # Backfill if diversity left us short of top_n.
    for chunk in overflow:
        if len(selected) == top_n:
            break
        selected.append(chunk)
    return selected


def build_reranker(kind: str | None = None) -> Reranker:
    """Construct a reranker, degrading gracefully if the model cannot load.

    ``kind`` is ``"cross-encoder"``, ``"lexical"``, ``"none"``, or ``None`` to
    follow the ``RERANK_ENABLED`` config flag.
    """
    if kind is None:
        kind = "cross-encoder" if RERANK_ENABLED else "none"

    if kind == "none":
        return NoopReranker()
    if kind == "lexical":
        return LexicalReranker()

    try:
        return CrossEncoderReranker()
    except Exception as e:  # noqa: BLE001 - any load failure should degrade, not crash
        log.warning(
            "Cross-encoder unavailable (%s); falling back to lexical reranking. "
            "Install sentence-transformers for the full-quality path.",
            e,
        )
        return LexicalReranker()


def get_reranker() -> Reranker:
    """Process-wide singleton so the model loads once per worker."""
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                _reranker = build_reranker()
                log.info("Reranker: %s", _reranker.name)
    return _reranker


def reset_reranker() -> None:
    global _reranker
    with _lock:
        _reranker = None
