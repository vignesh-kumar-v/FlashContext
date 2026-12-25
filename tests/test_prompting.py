"""Prompt construction and the embedding provider's response normalisation."""

import pytest

from backend.embeddings import OllamaEmbeddings, _normalise_hf_result
from query import build_prompt

CHUNKS = [
    {"title": "Paper A", "section": "Method", "text": "Alpha content.", "year": "2024"},
    {"title": "Paper B", "section": "Results", "text": "Beta content.", "year": ""},
]


def test_prompt_numbers_sources_for_citation():
    prompt = build_prompt("What is alpha?", CHUNKS)
    assert "[Source 1] Paper A (2024)" in prompt
    assert "[Source 2] Paper B" in prompt
    assert "Alpha content." in prompt
    assert "What is alpha?" in prompt


def test_strict_mode_forbids_outside_knowledge():
    prompt = build_prompt("q", CHUNKS, mode="strict")
    assert "ONLY" in prompt
    assert "do not speculate" in prompt.lower()


def test_enrich_mode_allows_outside_knowledge():
    prompt = build_prompt("q", CHUNKS, mode="enrich")
    assert "do not limit yourself" in prompt.lower()


@pytest.mark.parametrize("mode", ["strict", "enrich"])
def test_both_modes_request_inline_citations(mode):
    assert "[1]" in build_prompt("q", CHUNKS, mode=mode)


@pytest.mark.parametrize("mode", ["strict", "enrich"])
def test_both_modes_ban_the_context_preamble(mode):
    assert "Based on the provided" in build_prompt("q", CHUNKS, mode=mode)


def test_prompt_handles_empty_context():
    assert "Question: q" in build_prompt("q", [])


# ── HF response shapes ───────────────────────────────────────────────

def test_normalise_single_vector():
    assert _normalise_hf_result([0.1, 0.2], expected=1) == [[0.1, 0.2]]


def test_normalise_batch_of_vectors():
    raw = [[0.1, 0.2], [0.3, 0.4]]
    assert _normalise_hf_result(raw, expected=2) == raw


def test_normalise_mean_pools_token_level_output():
    # [batch=1][tokens=2][dim=2] → mean over the token axis.
    raw = [[[0.0, 2.0], [2.0, 4.0]]]
    assert _normalise_hf_result(raw, expected=1) == [[1.0, 3.0]]


def test_normalise_rejects_single_vector_for_batch():
    with pytest.raises(ValueError):
        _normalise_hf_result([0.1, 0.2], expected=2)


def test_normalise_rejects_empty():
    with pytest.raises(ValueError):
        _normalise_hf_result([], expected=1)


# ── Ollama embedding provider ────────────────────────────────────────

def test_ollama_embeddings_calls_embed_endpoint(monkeypatch):
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}

    def fake_post(url, json, timeout):
        calls.append((url, json, timeout))
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    provider = OllamaEmbeddings(model="embeddinggemma-2:latest", base_url="http://localhost:11434/")
    vectors = provider.embed(["a", "b"], retries=1)

    assert vectors == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    assert calls[0][0] == "http://localhost:11434/api/embed"
    assert calls[0][1] == {"model": "embeddinggemma-2:latest", "input": ["a", "b"]}


def test_ollama_embeddings_rejects_missing_embeddings(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"model": "embeddinggemma-2:latest"}

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: FakeResponse())
    provider = OllamaEmbeddings(model="embeddinggemma-2:latest", base_url="http://localhost:11434")
    with pytest.raises(ValueError):
        provider.embed(["a"], retries=1)
