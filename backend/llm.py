"""Thin Ollama client shared by the pipeline, the API and the eval harness."""

from __future__ import annotations

import json
import logging
import time
from typing import Iterator

import requests

from backend.config import LLM_MODEL, LLM_TIMEOUT, OLLAMA_BASE

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


def generate(
    prompt: str,
    model: str = LLM_MODEL,
    timeout: int = LLM_TIMEOUT,
    retries: int = 3,
    **options,
) -> str:
    """Generate a full completion, retrying transient failures."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    if options:
        payload["options"] = options

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            # (connect, read) — a bare total timeout does not fire on a
            # connection that dribbles bytes, which is exactly how a wedged
            # Ollama stalls a worker indefinitely.
            resp = requests.post(
                f"{OLLAMA_BASE}/api/generate",
                json=payload,
                timeout=(10, timeout),
            )
            resp.raise_for_status()
            return resp.json()["response"].strip()
        except Exception as e:  # noqa: BLE001
            last_error = e
            if attempt < retries - 1:
                wait = 2**attempt
                log.warning(
                    "LLM attempt %d/%d failed: %s. Retrying in %ss...",
                    attempt + 1,
                    retries,
                    e,
                    wait,
                )
                time.sleep(wait)
    raise LLMError(f"Ollama generation failed after {retries} attempts: {last_error}")


def generate_stream(
    prompt: str, model: str = LLM_MODEL, timeout: int = LLM_TIMEOUT, **options
) -> Iterator[str]:
    """Yield tokens as Ollama produces them."""
    payload = {"model": model, "prompt": prompt, "stream": True}
    if options:
        payload["options"] = options

    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/generate", json=payload, timeout=timeout, stream=True
        )
        resp.raise_for_status()
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"Ollama streaming request failed: {e}") from e

    for line in resp.iter_lines():
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        token = data.get("response", "")
        if token:
            yield token
        if data.get("done"):
            break


def is_available(timeout: int = 3) -> bool:
    """Cheap reachability probe, used by the eval harness for a clear error."""
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=timeout)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False
