"""Retrieval pipeline: two-stage wiring, topic shift, source formatting."""

import pytest

from backend import retrieval
from backend.rerank import NoopReranker
from backend.retrieval import detect_topic_shift, format_sources, retrieve


class FakePoint:
    def __init__(self, score, payload):
        self.score = score
        self.payload = payload


class FakeResults:
    def __init__(self, points):
        self.points = points


class FakeQdrant:
    """Records the limit it was asked for so we can assert stage-1 recall."""

    def __init__(self, points):
        self._points = points
        self.last_limit = None
        self.last_collection = None

    def query_points(self, collection_name, query, limit, with_payload):
        self.last_limit = limit
        self.last_collection = collection_name
        return FakeResults(self._points[:limit])


def payload(title, text, paper_id="p"):
    return {
        "paper_id": paper_id,
        "title": title,
        "text": text,
        "source_section": "Method",
        "page": 3,
        "year": "2024",
        "authors": "A. Author",
    }


@pytest.fixture
def client():
    return FakeQdrant(
        [
            FakePoint(0.61, payload("Irrelevant Paper", "about diffusion", "p1")),
            FakePoint(0.58, payload("Relevant Paper", "about reranking", "p2")),
            FakePoint(0.55, payload("Other Paper", "about optimizers", "p3")),
        ]
    )


@pytest.fixture(autouse=True)
def stub_embedding(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_query", lambda text: [0.1, 0.2, 0.3])


class PreferTitle(NoopReranker):
    name = "test"

    def __init__(self, title):
        self.title = title

    def score(self, query, chunks):
        return [1.0 if c["title"] == self.title else 0.1 for c in chunks]


def test_retrieve_recalls_top_k_then_trims_to_top_n(client):
    out = retrieve("q", top_k=3, top_n=2, reranker=NoopReranker(), client=client)
    assert client.last_limit == 3, "stage 1 must fetch the full candidate pool"
    assert len(out) == 2, "stage 2 must trim to top_n"


def test_retrieve_applies_reranker_ordering(client):
    out = retrieve(
        "q", top_k=3, top_n=3, reranker=PreferTitle("Relevant Paper"), client=client
    )
    assert out[0]["title"] == "Relevant Paper"
    assert out[0]["vector_rank"] == 1  # was second by vector score


def test_retrieve_uses_session_scoped_collection(client):
    retrieve("q", session_id="abc123", reranker=NoopReranker(), client=client)
    assert client.last_collection == "papers_abc123"


def test_retrieve_handles_empty_collection():
    assert retrieve("q", reranker=NoopReranker(), client=FakeQdrant([])) == []


def test_retrieve_carries_payload_fields(client):
    out = retrieve("q", top_n=1, reranker=NoopReranker(), client=client)
    assert out[0]["section"] == "Method"
    assert out[0]["page"] == 3
    assert out[0]["year"] == "2024"


# ── Topic shift ──────────────────────────────────────────────────────

def test_topic_shift_true_when_scores_weak():
    assert detect_topic_shift([{"score": 0.1}, {"score": 0.05}, {"score": 0.02}])


def test_topic_shift_false_when_scores_strong():
    assert not detect_topic_shift([{"score": 0.9}, {"score": 0.8}, {"score": 0.7}])


def test_topic_shift_true_when_nothing_retrieved():
    assert detect_topic_shift([])


def test_topic_shift_respects_threshold():
    chunks = [{"score": 0.4}] * 3
    assert not detect_topic_shift(chunks, threshold=0.25)
    assert detect_topic_shift(chunks, threshold=0.5)


def test_topic_shift_uses_only_top_three():
    chunks = [{"score": 0.9}, {"score": 0.9}, {"score": 0.9}, {"score": 0.0}]
    assert not detect_topic_shift(chunks)


def test_topic_shift_reads_vector_score_not_rerank_score():
    """Cross-encoder logits are calibrated per query and often sit well below
    the cosine-tuned threshold, so a strong vector match must not be mistaken
    for a topic shift."""
    chunks = [{"score": 0.03, "vector_score": 0.72}] * 3
    assert not detect_topic_shift(chunks)

    chunks = [{"score": 0.98, "vector_score": 0.05}] * 3
    assert detect_topic_shift(chunks)


# ── Source formatting ────────────────────────────────────────────────

def test_format_sources_exposes_both_stage_scores(client):
    chunks = retrieve(
        "q", top_n=2, reranker=PreferTitle("Relevant Paper"), client=client
    )
    sources = format_sources(chunks)
    top = sources[0]
    assert top["title"] == "Relevant Paper"
    assert top["rerank_score"] == pytest.approx(1.0)
    assert top["vector_score"] == pytest.approx(0.58)
    assert top["vector_rank"] == 1
    assert top["reranker"] == "test"


def test_format_sources_is_json_serialisable(client):
    import json

    chunks = retrieve("q", reranker=NoopReranker(), client=client)
    json.dumps(format_sources(chunks))  # must not raise


def test_format_sources_tolerates_unreranked_chunks():
    sources = format_sources([{"title": "T", "score": 0.5}])
    assert sources[0]["rerank_score"] is None
    assert sources[0]["vector_score"] == 0.5


# ── Missing collection ───────────────────────────────────────────────

class MissingCollectionQdrant:
    def query_points(self, *args, **kwargs):
        raise RuntimeError(
            "Unexpected Response: 404 (Not Found) Raw response content: "
            "b'{\"status\":{\"error\":\"Not found: Collection `papers_x` doesn\\'t exist!\"}}'"
        )


class BrokenQdrant:
    def query_points(self, *args, **kwargs):
        raise RuntimeError("connection refused")


def test_missing_collection_raises_readable_error():
    from backend.retrieval import CollectionMissing

    with pytest.raises(CollectionMissing) as exc:
        retrieve("q", reranker=NoopReranker(), client=MissingCollectionQdrant())

    message = str(exc.value)
    assert "No papers are indexed for this session yet" in message
    # The raw Qdrant byte-dump must not reach the user.
    assert "b'{" not in message and "404" not in message


def test_other_qdrant_errors_are_not_swallowed():
    with pytest.raises(RuntimeError, match="connection refused"):
        retrieve("q", reranker=NoopReranker(), client=BrokenQdrant())
