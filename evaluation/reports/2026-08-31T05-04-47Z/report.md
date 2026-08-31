# FlashContext — RAG Evaluation Report

- **Generated:** 2026-08-31T05-04-47Z
- **Eval set:** /Users/vignesh/Developer/FlashContext/evaluation/datasets/eval_set.json (65 questions, 28 papers, session `default`)
- **Generator LLM:** `glm-5.2:cloud` (temperature 0, strict grounding)
- **Judge:** `glm-5.2:cloud` · **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Retrieval:** top-30 recall → top-5 after rerank
- **Metric backend:** native

## Headline

With cross-encoder reranking, **98.6% of generated claims are supported by retrieved context** — a measured hallucination rate of **1.4%** across 46 scored answers (65-question eval set).

On **15 unanswerable questions** (written from papers deliberately excluded from the index), the system correctly declined to answer **86.7%** of the time — so it fabricated an answer on 13.3% of questions it could not support.

Reranking cut the hallucination rate from **2.5%** to **1.4%** (-1.1 pp).

## Results by arm

| Arm | Faithfulness ↑ | Hallucination ↓ | Abstention ↑ | Answer relevancy ↑ | Context precision ↑ | Context recall ↑ | Retrieval (s) |
|---|---|---|---|---|---|---|---|
| Cross-encoder rerank | 98.6% | 1.4% | 86.7% | 73.7% | 83.2% | 89.8% | 0.15 |
| Vector search only (baseline) | 97.5% | 2.5% | 100.0% | 73.1% | 76.0% | 82.9% | 0.01 |

## Effect of reranking (vs. vector-only baseline)

| Arm | Faithfulness | Context precision | Context recall |
|---|---|---|---|
| Cross-encoder rerank | +1.1 pp | +7.2 pp | +6.9 pp |

## Per-metric detail

### Cross-encoder rerank

| Metric | Mean | Std | Scored | Skipped |
|---|---|---|---|---|
| faithfulness | 98.6% | 6.6 pp | 46 | 19 |
| answer relevancy | 73.7% | 23.2 pp | 50 | 15 |
| context precision | 83.2% | 30.1 pp | 50 | 15 |
| context recall | 89.8% | 28.9 pp | 50 | 15 |
| abstention | 86.7% | 35.2 pp | 15 | 50 |

### Vector search only (baseline)

| Metric | Mean | Std | Scored | Skipped |
|---|---|---|---|---|
| faithfulness | 97.5% | 14.7 pp | 47 | 18 |
| answer relevancy | 73.1% | 22.9 pp | 50 | 15 |
| context precision | 76.0% | 33.4 pp | 50 | 15 |
| context recall | 82.9% | 35.0 pp | 50 | 15 |
| abstention | 100.0% | 0.0 pp | 15 | 50 |

## How to read these numbers

- **Faithfulness** — answers are split into atomic claims; each claim is judged
  against the retrieved context. The score is the share of claims the context
  supports. **Hallucination rate is `1 - faithfulness`.**
- **Answer relevancy** — questions are reverse-engineered from the answer and
  embedded against the original question; low scores mean the answer drifted.
- **Context precision** — rank-weighted: are the genuinely useful passages at
  the *top* of the retrieved list? This is the metric reranking targets.
- **Context recall** — share of the ground-truth answer's claims that appear
  anywhere in the retrieved context; bounded by first-stage recall, so
  reranking moves it far less than precision.
- **Abstention** — on questions written from papers deliberately kept out
  of the index, the only correct behaviour is to decline. Faithfulness
  saturates when every question is answerable; abstention measures
  restraint directly, so it is the sharper hallucination signal.
- Answers that correctly decline to answer are excluded from faithfulness
  (they are honest, not hallucinated) and score 0 on relevancy.
