"""Reranking behaviour: ordering, diversity, score plumbing, degradation."""

import pytest

from backend.rerank import (
    CrossEncoderReranker,
    LexicalReranker,
    NoopReranker,
    _apply_diversity,
    _sigmoid,
    build_reranker,
)


def chunk(paper_id, title, text, score):
    return {"paper_id": paper_id, "title": title, "text": text, "score": score}


@pytest.fixture
def candidates():
    # Vector search has ranked an irrelevant chunk first; a good reranker
    # should demote it.
    return [
        chunk("p1", "Diffusion Models",
              "Denoising diffusion models generate images by reversing a noising process.", 0.61),
        chunk("p2", "Passage Re-ranking with BERT",
              "We re-rank candidate passages by feeding query and passage jointly into BERT, "
              "so cross-attention judges relevance directly.", 0.44),
        chunk("p3", "Dense Passage Retrieval",
              "A bi-encoder embeds questions and passages separately for fast nearest "
              "neighbour search.", 0.58),
        chunk("p2", "Passage Re-ranking with BERT",
              "Cross-encoders are too slow for a full corpus scan, so they rerank a shortlist.", 0.42),
        chunk("p4", "Adam Optimizer",
              "Adam computes adaptive learning rates from gradient moment estimates.", 0.55),
    ]


class FakeReranker(NoopReranker):
    """Scores by position in a fixed preference list — deterministic ordering."""

    name = "fake"

    def __init__(self, preferred_titles):
        self.preferred = preferred_titles

    def score(self, query, chunks):
        return [
            1.0 - (self.preferred.index(c["title"]) / 10)
            if c["title"] in self.preferred
            else 0.0
            for c in chunks
        ]


def test_sigmoid_maps_logits_into_unit_interval():
    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert 0.0 < _sigmoid(-40.0) < 0.001
    assert 0.999 < _sigmoid(40.0) <= 1.0


def test_noop_preserves_vector_order(candidates):
    out = NoopReranker().rerank("anything", candidates, top_n=3, max_per_paper=5)
    assert [c["title"] for c in out] == [
        "Diffusion Models",
        "Dense Passage Retrieval",
        "Adam Optimizer",
    ]


def test_rerank_records_both_stage_scores(candidates):
    out = FakeReranker(["Adam Optimizer"]).rerank(
        "q", candidates, top_n=2, max_per_paper=5
    )
    top = out[0]
    assert top["title"] == "Adam Optimizer"
    assert top["vector_score"] == 0.55
    assert top["vector_rank"] == 4  # was last by vector score
    assert top["rerank_rank"] == 0
    # Downstream code reads `score`, which must become the rerank score.
    assert top["score"] == top["rerank_score"]


def test_rerank_returns_empty_for_no_candidates():
    assert NoopReranker().rerank("q", [], top_n=5) == []


def test_diversity_caps_chunks_per_paper(candidates):
    out = FakeReranker(
        ["Passage Re-ranking with BERT", "Dense Passage Retrieval"]
    ).rerank("q", candidates, top_n=3, max_per_paper=1)
    titles = [c["title"] for c in out]
    assert titles.count("Passage Re-ranking with BERT") == 1


def test_diversity_backfills_to_reach_top_n():
    ranked = [
        {"paper_id": "p1", "rerank_score": 0.9},
        {"paper_id": "p1", "rerank_score": 0.8},
        {"paper_id": "p1", "rerank_score": 0.7},
    ]
    # Only one paper available, so the cap must not starve the result set.
    assert len(_apply_diversity(ranked, top_n=3, max_per_paper=1)) == 3


def test_diversity_disabled_when_cap_is_zero():
    ranked = [{"paper_id": "p1", "rerank_score": s} for s in (0.9, 0.8, 0.7)]
    assert len(_apply_diversity(ranked, top_n=2, max_per_paper=0)) == 2


def test_lexical_reranker_promotes_term_overlap(candidates):
    out = LexicalReranker().rerank(
        "cross-encoder passage reranking relevance",
        candidates,
        top_n=2,
        max_per_paper=2,
    )
    assert "Passage Re-ranking with BERT" in [c["title"] for c in out]


def test_lexical_reranker_falls_back_on_empty_query(candidates):
    # A query of pure stopwords carries no lexical signal; keep vector order.
    out = LexicalReranker().rerank("the and of", candidates, top_n=1, max_per_paper=5)
    assert out[0]["title"] == "Diffusion Models"


def test_build_reranker_degrades_when_model_unavailable(monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("no model")

    monkeypatch.setattr(CrossEncoderReranker, "__init__", explode)
    assert build_reranker("cross-encoder").name == "lexical"


def test_build_reranker_honours_explicit_kinds():
    assert build_reranker("none").name == "none"
    assert build_reranker("lexical").name == "lexical"


@pytest.mark.slow
def test_cross_encoder_demotes_off_topic_chunks(candidates):
    """The real model must push topically-unrelated chunks out of the top-3.

    Vector similarity ranks "Diffusion Models" first and "Adam Optimizer" third
    here despite neither being about retrieval — exactly the failure mode a
    cross-encoder is meant to fix. Which *relevant* paper lands at #1 varies
    with phrasing, so that is deliberately not asserted.
    """
    pytest.importorskip("sentence_transformers")
    out = CrossEncoderReranker().rerank(
        "How does a cross-encoder improve retrieval over bi-encoder search?",
        candidates,
        top_n=3,
        max_per_paper=2,
    )
    titles = [c["title"] for c in out]
    assert "Diffusion Models" not in titles
    assert "Adam Optimizer" not in titles
    assert "Passage Re-ranking with BERT" in titles
    assert all(0.0 <= c["rerank_score"] <= 1.0 for c in out)
    # Scores must be a genuine reordering, not a passthrough of vector scores.
    assert [c["vector_rank"] for c in out] != [0, 1, 2]
