"""End-to-end eval harness: arm execution, aggregation, report rendering.

Retrieval and generation are stubbed so the whole scoring and reporting path
runs deterministically without Ollama or Qdrant.
"""

import json

import pytest

from evaluation import run_eval
from evaluation.dataset import EvalItem, load_dataset, save_dataset
from evaluation.metrics import Judge
from evaluation.run_eval import build_report, run_arm

CONTEXT = [
    "BM25 reaches an MRR@10 of 0.187 on the MS MARCO passage task.",
    "Cross-encoder reranking raises MRR@10 to 0.365.",
]

ITEMS = [
    EvalItem(
        question="What MRR@10 does BM25 reach on MS MARCO?",
        ground_truth="BM25 reaches an MRR@10 of 0.187.",
        source_paper="Passage Re-ranking with BERT",
        kind="factual",
    ),
    EvalItem(
        question="What does cross-encoder reranking achieve?",
        ground_truth="Reranking raises MRR@10 to 0.365.",
        source_paper="Passage Re-ranking with BERT",
        kind="factual",
    ),
]


def scripted_judge(supported_fraction):
    """Judge that marks a fixed share of the two extracted claims supported."""

    def reply(prompt):
        if "atomic factual claims" in prompt:
            return '["claim one", "claim two"]'
        if "verifying whether" in prompt:
            first = 1
            second = 1 if supported_fraction == 1.0 else 0
            return json.dumps(
                [
                    {"claim_index": 0, "verdict": first},
                    {"claim_index": 1, "verdict": second},
                ]
            )
        if "useful for producing" in prompt:
            return '{"verdict": 1}'
        if "write" in prompt:
            return '["What MRR@10 does BM25 reach on MS MARCO?"]'
        return "[]"

    return Judge(generate_fn=reply, cache_path=None)


@pytest.fixture(autouse=True)
def stub_pipeline(monkeypatch):
    """Stub retrieval + generation so arms differ only in their reranker."""

    def fake_retrieve(question, session_id, top_k, top_n, reranker, max_per_paper):
        chunks = [
            {"title": "Passage Re-ranking with BERT", "text": t, "score": 0.5, "paper_id": "p1"}
            for t in CONTEXT
        ]
        return reranker.rerank(question, chunks, top_n=top_n, max_per_paper=max_per_paper)

    monkeypatch.setattr(run_eval, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_eval, "generate", lambda prompt, **kw: "BM25 reaches 0.187.")
    monkeypatch.setattr(
        run_eval, "embed_texts", lambda texts: [[1.0, 0.0] for _ in texts]
    )


def test_run_arm_reports_hallucination_rate():
    result = run_arm(
        "none", ITEMS, "s", scripted_judge(0.5), top_k=10, top_n=2, workers=1, backend="native"
    )
    summary = result["summary"]
    assert summary["faithfulness"]["mean"] == pytest.approx(0.5)
    assert summary["hallucination_rate"] == pytest.approx(0.5)
    assert summary["faithfulness"]["n"] == 2
    assert summary["errors"] == 0


def test_run_arm_records_resolved_reranker():
    result = run_arm(
        "lexical", ITEMS, "s", scripted_judge(1.0), top_k=10, top_n=2, workers=1, backend="native"
    )
    assert result["summary"]["reranker_resolved"] == "lexical"
    assert result["summary"]["hallucination_rate"] == pytest.approx(0.0)


def test_run_arm_scores_in_parallel_consistently():
    serial = run_arm("none", ITEMS, "s", scripted_judge(0.5), 10, 2, 1, "native")
    parallel = run_arm("none", ITEMS, "s", scripted_judge(0.5), 10, 2, 4, "native")
    assert (
        serial["summary"]["faithfulness"]["mean"]
        == parallel["summary"]["faithfulness"]["mean"]
    )


def test_generation_failure_is_recorded_not_raised(monkeypatch):
    def boom(prompt, **kw):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(run_eval, "generate", boom)
    result = run_arm("none", ITEMS, "s", scripted_judge(1.0), 10, 2, 1, "native")

    # The run completes and surfaces the failures rather than aborting.
    assert result["summary"]["errors"] == len(ITEMS)
    assert all("ollama down" in r["error"] for r in result["rows"])
    assert all(r["answer"] == "" for r in result["rows"])
    # An empty answer is unscorable, not a perfect score.
    assert result["summary"]["faithfulness"]["mean"] is None
    assert result["summary"]["faithfulness"]["skipped"] == len(ITEMS)


# ── Report rendering ─────────────────────────────────────────────────

META = {
    "timestamp": "2026-01-01T00-00-00Z",
    "dataset": "eval_set.json",
    "session": "default",
    "n_items": 50,
    "n_papers": 12,
    "llm_model": "glm-5.2:cloud",
    "embed_model": "all-MiniLM-L6-v2",
    "rerank_model": "ms-marco-MiniLM-L-6-v2",
    "top_k": 30,
    "top_n": 5,
    "backend": "native",
}


@pytest.fixture
def two_arm_results():
    reranked = run_arm("lexical", ITEMS, "s", scripted_judge(1.0), 10, 2, 1, "native")
    baseline = run_arm("none", ITEMS, "s", scripted_judge(0.5), 10, 2, 1, "native")
    return [reranked, baseline]


def test_report_states_the_headline_number(two_arm_results):
    report = build_report(two_arm_results, META)
    assert "hallucination rate of **0.0%**" in report
    assert "100.0% of generated claims" in report


def test_report_includes_ablation_delta(two_arm_results):
    report = build_report(two_arm_results, META)
    assert "Reranking cut the hallucination rate from **50.0%** to **0.0%**" in report
    assert "-50.0 pp" in report


def test_report_lists_every_arm(two_arm_results):
    report = build_report(two_arm_results, META)
    assert "Lexical (BM25) rerank" in report
    assert "Vector search only (baseline)" in report


def test_report_handles_missing_metrics_gracefully():
    empty = run_arm("none", [], "s", scripted_judge(1.0), 10, 2, 1, "native")
    report = build_report([empty], {**META, "n_items": 0})
    assert "n/a" in report


# ── Dataset round-trip ───────────────────────────────────────────────

def test_dataset_round_trip(tmp_path):
    path = tmp_path / "set.json"
    save_dataset(ITEMS, path, session="default")
    loaded = load_dataset(path)
    assert [i.question for i in loaded] == [i.question for i in ITEMS]
    assert loaded[0].ground_truth == ITEMS[0].ground_truth


def test_dataset_ignores_unknown_fields(tmp_path):
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"items": [{"question": "q?", "legacy_field": 1}]}))
    assert load_dataset(path)[0].question == "q?"


def test_missing_dataset_explains_how_to_build_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate_eval_set"):
        load_dataset(tmp_path / "nope.json")


def test_shipped_example_dataset_is_valid():
    from evaluation.dataset import DATASET_DIR

    items = load_dataset(DATASET_DIR / "example_eval_set.json")
    assert len(items) == 3
    assert all(i.question and i.ground_truth for i in items)


def test_generation_prompt_carries_section_metadata(monkeypatch):
    """The eval must prompt exactly as production does — title *and* section."""
    captured = {}

    def fake_retrieve(question, session_id, top_k, top_n, reranker, max_per_paper):
        return [
            {
                "title": "ColBERT",
                "section": "Method",
                "year": "2020",
                "text": "Late interaction scores query and document token embeddings.",
                "score": 0.9,
                "paper_id": "p1",
            }
        ]

    def fake_generate(prompt, **kw):
        captured["prompt"] = prompt
        return "answer"

    monkeypatch.setattr(run_eval, "retrieve", fake_retrieve)
    monkeypatch.setattr(run_eval, "generate", fake_generate)

    row = run_eval.retrieve_for(ITEMS[0], "s", NoopRerankerForTest(), 10, 1)
    run_eval.generate_for(row, ITEMS[0])

    assert "ColBERT" in captured["prompt"]
    assert "Section: Method" in captured["prompt"]
    assert "(2020)" in captured["prompt"]


class NoopRerankerForTest:
    name = "none"

    def rerank(self, query, chunks, top_n, max_per_paper):
        out = []
        for i, c in enumerate(chunks[:top_n]):
            e = dict(c)
            e.update(vector_rank=i, vector_score=c.get("score", 0), rerank_score=c.get("score", 0))
            out.append(e)
        return out
