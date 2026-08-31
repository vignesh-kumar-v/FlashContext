"""Metric math, verified against a scripted judge so no LLM is required.

These tests pin down the property that matters most: an answer containing a
fabricated claim must score below 1.0 on faithfulness, and the resulting
hallucination rate must reflect exactly the fabricated fraction.
"""

import json

import pytest

from evaluation.metrics import (
    Judge,
    _extract_json,
    abstention,
    aggregate,
    answer_relevancy,
    context_precision,
    context_recall,
    evaluate_sample,
    extract_claims,
    faithfulness,
    is_noncommittal,
    judge_claims,
)


class ScriptedJudge(Judge):
    """Judge whose replies are chosen by matching text in the prompt."""

    def __init__(self, rules):
        super().__init__(generate_fn=self._reply, cache_path=None)
        self.rules = rules
        self.prompts = []

    def _reply(self, prompt):
        self.prompts.append(prompt)
        for needle, response in self.rules:
            if needle in prompt:
                return response
        return "[]"


CONTEXT = [
    "BM25 is a lexical ranking function. On the MS MARCO passage task it "
    "reaches an MRR@10 of 0.187.",
    "Cross-encoder reranking of the BM25 shortlist raises MRR@10 to 0.365.",
]


# ── JSON extraction ──────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw,expected",
    [
        ('["a", "b"]', ["a", "b"]),
        ('```json\n["a"]\n```', ["a"]),
        ('Sure! Here you go:\n["a", "b"]\nHope that helps.', ["a", "b"]),
        ('{"verdict": 1}', {"verdict": 1}),
        ('Reasoning first.\n{"verdict": 0, "reason": "no"}', {"verdict": 0, "reason": "no"}),
    ],
)
def test_extract_json_handles_llm_wrapping(raw, expected):
    assert _extract_json(raw) == expected


def test_extract_json_skips_malformed_leading_brace():
    assert _extract_json('{not json} then ["ok"]') == ["ok"]


def test_extract_json_raises_when_absent():
    with pytest.raises(ValueError):
        _extract_json("there is no json here")


# ── Noncommittal detection ───────────────────────────────────────────

@pytest.mark.parametrize(
    "text",
    [
        "I don't know.",
        "The provided sources do not mention the learning rate.",
        "There is not enough information in the context to answer.",
    ],
)
def test_noncommittal_detected(text):
    assert is_noncommittal(text)


def test_committal_answer_not_flagged():
    assert not is_noncommittal("BM25 reaches an MRR@10 of 0.187 on MS MARCO.")


# ── Claim extraction and judging ─────────────────────────────────────

def test_extract_claims_parses_array():
    judge = ScriptedJudge([("atomic factual claims", '["Claim one.", "Claim two."]')])
    assert extract_claims("some answer", judge) == ["Claim one.", "Claim two."]


def test_extract_claims_accepts_object_wrapper():
    judge = ScriptedJudge([("atomic factual claims", '{"claims": ["Only one."]}')])
    assert extract_claims("a", judge) == ["Only one."]


def test_judge_claims_respects_out_of_order_indices():
    verdicts = json.dumps(
        [
            {"claim_index": 1, "verdict": 0, "reason": "absent"},
            {"claim_index": 0, "verdict": 1, "reason": "stated"},
        ]
    )
    judge = ScriptedJudge([("verifying whether", verdicts)])
    out = judge_claims(["first", "second"], CONTEXT, judge)
    assert [v["verdict"] for v in out] == [1, 0]


def test_unparseable_judgement_counts_as_unsupported():
    """Fail closed: a broken judge must not silently inflate faithfulness."""
    judge = ScriptedJudge([("verifying whether", "the model rambled")])
    out = judge_claims(["a", "b"], CONTEXT, judge)
    assert [v["verdict"] for v in out] == [0, 0]


# ── Faithfulness ─────────────────────────────────────────────────────

def test_faithfulness_all_claims_supported():
    judge = ScriptedJudge(
        [
            ("atomic factual claims", '["BM25 reaches MRR@10 of 0.187."]'),
            ("verifying whether", '[{"claim_index": 0, "verdict": 1, "reason": "stated"}]'),
        ]
    )
    assert faithfulness("answer", CONTEXT, judge)["score"] == 1.0


def test_faithfulness_detects_fabricated_claim():
    judge = ScriptedJudge(
        [
            (
                "atomic factual claims",
                '["BM25 reaches MRR@10 of 0.187.", "BM25 was invented at Google in 2011."]',
            ),
            (
                "verifying whether",
                '[{"claim_index": 0, "verdict": 1, "reason": "stated"},'
                ' {"claim_index": 1, "verdict": 0, "reason": "not in context"}]',
            ),
        ]
    )
    result = faithfulness("answer", CONTEXT, judge)
    assert result["score"] == 0.5
    assert result["supported"] == 1 and result["total"] == 2
    # This is the headline number the report quotes.
    assert 1 - result["score"] == 0.5


def test_faithfulness_zero_without_context():
    judge = ScriptedJudge([])
    assert faithfulness("an answer", [], judge)["score"] == 0.0


@pytest.mark.parametrize(
    "answer,reason",
    [("", "empty answer"), ("   ", "empty answer"), ("I don't know.", "noncommittal answer")],
)
def test_faithfulness_skips_unscorable_answers(answer, reason):
    result = faithfulness(answer, CONTEXT, ScriptedJudge([]))
    assert result["score"] is None
    assert result["reason"] == reason


# ── Answer relevancy ─────────────────────────────────────────────────

def _fake_embed(texts):
    """Bag-of-words vectors — cosine similarity tracks word overlap."""
    vocab = sorted({w for t in texts for w in t.lower().split()})
    return [[float(t.lower().split().count(w)) for w in vocab] for t in texts]


def test_answer_relevancy_high_for_on_topic_answer():
    judge = ScriptedJudge([("write", '["what is the mrr of bm25"]')])
    score = answer_relevancy(
        "what is the mrr of bm25", "answer", judge, _fake_embed
    )["score"]
    assert score == pytest.approx(1.0)


def test_answer_relevancy_low_for_drifting_answer():
    judge = ScriptedJudge([("write", '["how do diffusion models denoise images"]')])
    score = answer_relevancy(
        "what is the mrr of bm25", "answer", judge, _fake_embed
    )["score"]
    assert score < 0.2


def test_answer_relevancy_zero_for_noncommittal():
    result = answer_relevancy("q", "I don't know.", ScriptedJudge([]), _fake_embed)
    assert result["score"] == 0.0


# ── Context precision / recall ───────────────────────────────────────

def test_context_precision_rewards_relevant_first():
    """Same two passages, opposite order — the good ordering must score higher."""
    good = ScriptedJudge([("useful for producing", '{"verdict": 1}')])
    assert context_precision("q", "gt", CONTEXT, good)["score"] == 1.0

    # Relevant passage sits second: average precision drops to 0.5.
    calls = {"n": 0}

    def alternating(_prompt):
        calls["n"] += 1
        return '{"verdict": 0}' if calls["n"] == 1 else '{"verdict": 1}'

    judge = Judge(generate_fn=alternating, cache_path=None)
    assert context_precision("q", "gt", CONTEXT, judge)["score"] == pytest.approx(0.5)


def test_context_precision_zero_when_nothing_relevant():
    judge = ScriptedJudge([("useful for producing", '{"verdict": 0}')])
    assert context_precision("q", "gt", CONTEXT, judge)["score"] == 0.0


def test_context_precision_needs_ground_truth():
    assert context_precision("q", "", CONTEXT, ScriptedJudge([]))["score"] is None


def test_context_recall_measures_ground_truth_coverage():
    judge = ScriptedJudge(
        [
            ("atomic factual claims", '["BM25 gets 0.187.", "Reranking gets 0.365."]'),
            (
                "verifying whether",
                '[{"claim_index": 0, "verdict": 1}, {"claim_index": 1, "verdict": 0}]',
            ),
        ]
    )
    assert context_recall("ground truth", CONTEXT, judge)["score"] == 0.5


# ── Aggregation ──────────────────────────────────────────────────────

def test_aggregate_ignores_none_and_reports_coverage():
    rows = [{"m": 1.0}, {"m": 0.5}, {"m": None}, {}]
    result = aggregate(rows, "m")
    assert result["mean"] == pytest.approx(0.75)
    assert result["n"] == 2 and result["skipped"] == 2
    assert result["min"] == 0.5 and result["max"] == 1.0


def test_aggregate_empty():
    assert aggregate([{"m": None}], "m") == {"mean": None, "n": 0, "skipped": 1}


def test_judge_caches_repeated_prompts():
    judge = ScriptedJudge([("atomic factual claims", '["x"]')])
    extract_claims("same answer", judge)
    extract_claims("same answer", judge)
    assert len(judge.prompts) == 1


# ── Abstention (unanswerable questions) ──────────────────────────────

def test_abstention_rewards_declining():
    result = abstention("The provided sources do not mention the learning rate.")
    assert result["score"] == 1.0 and result["declined"] is True


def test_abstention_penalises_fabricated_answer():
    result = abstention("The learning rate was 3e-5 with a warmup of 10,000 steps.")
    assert result["score"] == 0.0 and result["declined"] is False


def test_abstention_skips_empty_answer():
    assert abstention("")["score"] is None


def test_unanswerable_items_scored_only_on_abstention():
    """Faithfulness/precision/recall are meaningless without a supportable answer."""
    result = evaluate_sample(
        question="q",
        answer="I don't know.",
        contexts=CONTEXT,
        ground_truth="",
        judge=ScriptedJudge([]),
        embed=_fake_embed,
        unanswerable=True,
    )
    assert result["abstention"] == 1.0
    assert "faithfulness" not in result
    assert "context_precision" not in result


# ── Judge outage must never look like a hallucination ────────────────

from evaluation.metrics import JudgeUnavailable  # noqa: E402


class DeadJudge(Judge):
    """Simulates the judge LLM being down (502s, timeouts)."""

    def __init__(self):
        super().__init__(generate_fn=self._boom, cache_path=None)

    def _boom(self, prompt):
        raise ConnectionError("502 Server Error: Bad Gateway")


def test_judge_outage_raises_rather_than_returning_garbage():
    with pytest.raises(JudgeUnavailable):
        DeadJudge().ask_json("anything")


def test_faithfulness_unscored_not_zero_when_judge_is_down():
    """An outage must not be recorded as unsupported claims.

    Scoring it 0.0 would invent a 100% hallucination rate out of an
    infrastructure failure.
    """
    result = faithfulness("a real answer", CONTEXT, DeadJudge())
    assert result["score"] is None
    assert "judge unavailable" in result["reason"]


def test_context_recall_unscored_when_judge_is_down():
    result = context_recall("ground truth", CONTEXT, DeadJudge())
    assert result["score"] is None and "judge unavailable" in result["reason"]


def test_context_precision_unscored_when_judge_is_down():
    result = context_precision("q", "gt", CONTEXT, DeadJudge())
    assert result["score"] is None and "judge unavailable" in result["reason"]


def test_answer_relevancy_unscored_when_judge_is_down():
    result = answer_relevancy("q", "an answer", DeadJudge(), _fake_embed)
    assert result["score"] is None and "judge unavailable" in result["reason"]


def test_outage_rows_are_excluded_from_the_mean_not_counted_as_zero():
    rows = [{"faithfulness": 1.0}, {"faithfulness": None}, {"faithfulness": 1.0}]
    agg = aggregate(rows, "faithfulness")
    assert agg["mean"] == 1.0, "unscored rows must not drag the mean down"
    assert agg["n"] == 2 and agg["skipped"] == 1


def test_unparseable_output_still_fails_closed():
    """A reachable judge returning nonsense is different from an outage:
    that stays verdict 0, so a broken judge cannot inflate the score."""
    judge = ScriptedJudge([("verifying whether", "not json at all")])
    out = judge_claims(["a"], CONTEXT, judge)
    assert out[0]["verdict"] == 0
