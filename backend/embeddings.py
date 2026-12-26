"""Pluggable embedding backends.

The indexing pipeline and the query path must embed with the *same* model or
cosine similarity is meaningless, so both go through this module.

Three providers are supported:

* ``hf``     — Hugging Face Inference API (no local model, needs ``HF_TOKEN``)
* ``ollama`` — Ollama ``/api/embed`` endpoint (uses ``OLLAMA_BASE``)
* ``local``  — sentence-transformers running in-process (no token, no network
  after the first download, and much faster for bulk indexing)

``EMBEDDING_PROVIDER=auto`` (the default) picks ``hf`` when a token is present
and otherwise falls back to ``local``, so the app runs out of the box either
way.
"""

from __future__ import annotations

import logging
import os
import threading
import time

from backend.config import (
    EMBED_MAX_CHARS,
    EMBED_MODEL,
    EMBED_RETRIES,
    EMBEDDING_PROVIDER,
    OLLAMA_BASE,
)

log = logging.getLogger(__name__)

_lock = threading.Lock()
_provider = None


class EmbeddingProvider:
    """Base class: subclasses only implement :meth:`_embed`."""

    name = "base"

    def __init__(self, model: str = EMBED_MODEL):
        self.model = model
        self._dim: int | None = None
        self._dim_lock = threading.Lock()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed(self, texts: list[str], retries: int = EMBED_RETRIES) -> list[list[float]]:
        """Embed a batch, retrying with exponential backoff on transient errors."""
        if not texts:
            return []
        texts = [(t or " ")[:EMBED_MAX_CHARS] for t in texts]

        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                vectors = self._embed(texts)
                if len(vectors) != len(texts):
                    raise ValueError(
                        f"Expected {len(texts)} vectors, got {len(vectors)}"
                    )
                return vectors
            except Exception as e:  # noqa: BLE001 - retried and re-raised below
                last_error = e
                if attempt < retries - 1:
                    wait = 2**attempt
                    log.warning(
                        "Embedding attempt %d/%d failed: %s. Retrying in %ss...",
                        attempt + 1,
                        retries,
                        e,
                        wait,
                    )
                    time.sleep(wait)
        raise last_error  # type: ignore[misc]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    @property
    def dim(self) -> int:
        """Vector width, discovered once with a probe embedding."""
        if self._dim is None:
            with self._dim_lock:
                if self._dim is None:
                    self._dim = len(self.embed_one("dimension probe"))
        return self._dim


class HFInferenceEmbeddings(EmbeddingProvider):
    """Hugging Face Inference API — no local weights, needs a token."""

    name = "hf"

    def __init__(self, model: str = EMBED_MODEL):
        super().__init__(model)
        from huggingface_hub import InferenceClient

        token = os.getenv("HF_TOKEN")
        if not token:
            raise ValueError(
                "HF_TOKEN is not set. Add it to .env, or set "
                "EMBEDDING_PROVIDER=local to embed without a token."
            )
        self._client = InferenceClient(token=token)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        result = self._client.feature_extraction(texts, model=self.model)
        return _normalise_hf_result(result, len(texts))


class OllamaEmbeddings(EmbeddingProvider):
    """Ollama's ``/api/embed`` endpoint (reuses ``OLLAMA_BASE``)."""

    name = "ollama"

    def __init__(self, model: str = EMBED_MODEL, base_url: str = OLLAMA_BASE):
        super().__init__(model)
        import requests

        self._base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._orig_post = requests.api.post
        if "/" in self.model:
            log.warning(
                "OllamaEmbeddings model %r looks like a Hugging Face ID (contains '/'). "
                "Ollama model names usually do not contain '/'.",
                self.model,
            )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        import requests

        post = (
            requests.post
            if requests.post is not self._orig_post
            else self._session.post
        )
        resp = post(
            f"{self._base_url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=(10, 120),
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise ValueError(f"Unexpected Ollama embedding response: {resp.json()!r}")
        return embeddings


class LocalEmbeddings(EmbeddingProvider):
    """sentence-transformers in-process. No token, no per-call network."""

    name = "local"

    def __init__(self, model: str = EMBED_MODEL):
        super().__init__(model)
        from sentence_transformers import SentenceTransformer

        log.info("Loading local embedding model %s ...", model)
        self._model = SentenceTransformer(model)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        return [v.tolist() for v in vectors]


def _normalise_hf_result(result, expected: int) -> list[list[float]]:
    """Coerce the several shapes the HF API returns into list[list[float]]."""
    if hasattr(result, "tolist"):
        result = result.tolist()
    if not isinstance(result, list) or not result:
        raise ValueError(f"Unexpected embedding format: {type(result)}")

    # Single vector returned for a single input.
    if isinstance(result[0], (int, float)):
        if expected != 1:
            raise ValueError("Got a single vector for a multi-text batch")
        return [result]  # type: ignore[list-item]

    if isinstance(result[0], list):
        if not result[0]:
            raise ValueError("Unexpected empty embedding vector")
        if isinstance(result[0][0], (int, float)):
            return result

        # Token-level output [batch][tokens][dim] → mean-pool over tokens.
        if isinstance(result[0][0], list):
            if not result[0][0]:
                raise ValueError("Unexpected empty token embedding")
            pooled = []
            for seq in result:
                if (
                    not isinstance(seq, list)
                    or not seq
                    or not isinstance(seq[0], list)
                    or not seq[0]
                ):
                    raise ValueError(
                        "Unexpected empty token sequence in embedding output"
                    )
                width = len(seq[0])
                sums = [0.0] * width
                for token in seq:
                    for i, value in enumerate(token):
                        sums[i] += value
                pooled.append([s / len(seq) for s in sums])
            return pooled

    raise ValueError(f"Unexpected embedding format: {type(result)}")


def _build_provider() -> EmbeddingProvider:
    choice = EMBEDDING_PROVIDER
    if choice == "hf":
        return HFInferenceEmbeddings()
    if choice == "ollama":
        return OllamaEmbeddings()
    if choice == "local":
        return LocalEmbeddings()
    if choice != "auto":
        log.warning("Unknown EMBEDDING_PROVIDER=%r, falling back to auto", choice)

    if os.getenv("HF_TOKEN"):
        try:
            return HFInferenceEmbeddings()
        except Exception as e:  # noqa: BLE001
            log.warning("HF embeddings unavailable (%s), falling back to local", e)
    return LocalEmbeddings()


def get_provider() -> EmbeddingProvider:
    """Process-wide singleton, built on first use."""
    global _provider
    if _provider is None:
        with _lock:
            if _provider is None:
                _provider = _build_provider()
                log.info(
                    "Embedding provider: %s (%s)", _provider.name, _provider.model
                )
    return _provider


def reset_provider() -> None:
    """Drop the cached provider — used by tests and by config reloads."""
    global _provider
    with _lock:
        _provider = None


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_provider().embed(texts)


def embed_query(text: str) -> list[float]:
    return get_provider().embed_one(text)


def embedding_dim() -> int:
    return get_provider().dim
