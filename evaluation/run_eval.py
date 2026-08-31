#!/usr/bin/env python3
"""Run the RAG eval, with a built-in reranker ablation.

For each arm (by default: cross-encoder reranking vs. plain vector search) the
harness runs the real retrieval + generation path, then scores every answer for
faithfulness, answer relevancy, context precision and context recall.

The headline number is the **hallucination rate**, ``1 - faithfulness``: the
share of atomic claims in generated answers that the retrieved context does not
support.

Usage:
    python -m evaluation.run_eval --session default
    python -m evaluation.run_eval --arms cross-encoder,none --limit 20
    python -m evaluation.run_eval --backend ragas          # cross-check
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from backend.config import (
    EMBED_MODEL,
    LLM_MODEL,
    MAX_CHUNKS_PER_PAPER,
    RERANK_MODEL,
    RERANK_TOP_N,
    RETRIEVE_TOP_K,
)
from backend.embeddings import embed_texts
from backend.llm import generate, is_available
from backend.rerank import build_reranker
from backend.retrieval import retrieve
from evaluation.dataset import DEFAULT_DATASET, EvalItem, load_dataset
from evaluation.metrics import Judge, aggregate, evaluate_sample

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).parent / "reports"
CACHE_DIR = Path(__file__).parent / ".cache"

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

ARM_LABELS = {
    "cross-encoder": "Cross-encoder rerank",
    "lexical": "Lexical (BM25) rerank",
    "none": "Vector search only (baseline)",
}


def retrieve_for(item: EvalItem, session_id: str, reranker, top_k: int, top_n: int) -> dict:
    """Stage 1+2 for one question. Run serially — the cross-encoder is a shared
    torch module and retrieval is milliseconds anyway."""
    started = time.perf_counter()
    chunks = retrieve(
        item.question,
        session_id=session_id,
        top_k=top_k,
        top_n=top_n,
        reranker=reranker,
        max_per_paper=MAX_CHUNKS_PER_PAPER,
    )
    return {
        "question": item.question,
        "contexts": [c["text"] for c in chunks],
        "sources": [
            {
                "title": c.get("title"),
                # Carried so the generation prompt is identical to production's,
                # which cites title + section above each source.
                "section": c.get("section", ""),
                "year": c.get("year", ""),
                "score": round(float(c.get("score", 0)), 4),
                "vector_score": round(float(c.get("vector_score", 0)), 4),
                "vector_rank": c.get("vector_rank"),
            }
            for c in chunks
        ],
        "retrieval_seconds": time.perf_counter() - started,
        "generation_seconds": 0.0,
        "answer": "",
        "error": None if chunks else "no chunks retrieved",
    }


def generate_for(row: dict, item: EvalItem) -> dict:
    """Generate the answer for an already-retrieved row. Safe to run in parallel."""
    from query import build_prompt

    if not row["contexts"]:
        return row

    # Faithfulness is only well defined against the context, so the eval always
    # generates in strict grounding mode.
    chunks = [
        {
            "title": s.get("title", ""),
            "section": s.get("section", ""),
            "year": s.get("year", ""),
            "text": t,
        }
        for s, t in zip(row["sources"], row["contexts"])
    ]
    prompt = build_prompt(item.question, chunks, mode="strict")

    started = time.perf_counter()
    try:
        row["answer"] = generate(prompt, temperature=0.0)
    except Exception as e:  # noqa: BLE001
        row["answer"], row["error"] = "", str(e)
    row["generation_seconds"] = time.perf_counter() - started
    return row


def _score_native(rows: list[dict], items: list[EvalItem], judge: Judge, workers: int):
    def score(pair):
        row, item = pair
        result = evaluate_sample(
            question=item.question,
            answer=row["answer"],
            contexts=row["contexts"],
            ground_truth=item.ground_truth,
            judge=judge,
            embed=embed_texts,
            metrics=METRICS,
            unanswerable=item.kind == "unanswerable",
        )
        row.update(result)
        return row

    pairs = list(zip(rows, items))
    done = {"n": 0}

    def score_and_track(pair):
        result = score(pair)
        done["n"] += 1
        # Flush periodically: scoring is the long pole, and losing an
        # interrupted run's judge calls means paying for them all again.
        if done["n"] % 10 == 0:
            judge.flush()
            log.info("  scored %d/%d", done["n"], len(pairs))
        return result

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(score_and_track, pairs))
    else:
        for pair in pairs:
            score_and_track(pair)

    judge.flush()
    return rows


def _score_ragas(rows: list[dict], items: list[EvalItem]):
    """Cross-check path using the official ragas package, when installed."""
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as e:
        raise SystemExit(
            f"--backend ragas needs the optional deps: pip install 'ragas' 'datasets' ({e})"
        ) from e

    from langchain_community.llms import Ollama
    from langchain_community.embeddings import HuggingFaceEmbeddings

    from backend.config import OLLAMA_BASE

    dataset = Dataset.from_dict(
        {
            "question": [i.question for i in items],
            "answer": [r["answer"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "ground_truth": [i.ground_truth for i in items],
        }
    )

    result = ragas_evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=Ollama(model=LLM_MODEL, base_url=OLLAMA_BASE, temperature=0.0),
        embeddings=HuggingFaceEmbeddings(model_name=EMBED_MODEL),
    )

    frame = result.to_pandas()
    for i, row in enumerate(rows):
        for metric in METRICS:
            if metric in frame.columns:
                value = frame.iloc[i][metric]
                row[metric] = None if value != value else float(value)  # NaN check
    return rows


def run_arm(
    arm: str,
    items: list[EvalItem],
    session_id: str,
    judge: Judge,
    top_k: int,
    top_n: int,
    workers: int,
    backend: str,
    gen_workers: int = 1,
) -> dict:
    log.info("── Arm %r (%s) ──", arm, ARM_LABELS.get(arm, arm))
    reranker = build_reranker(arm)
    log.info("Reranker resolved to: %s", reranker.name)

    rows: list[dict] = []
    for item in items:
        row = retrieve_for(item, session_id, reranker, top_k, top_n)
        row["kind"] = item.kind
        row["ground_truth"] = item.ground_truth
        row["source_paper"] = item.source_paper
        rows.append(row)
    log.info("Retrieved context for %d questions", len(rows))

    log.info("Generating %d answers (%d workers) ...", len(rows), gen_workers)
    done = {"n": 0}

    def _generate(pair):
        result = generate_for(*pair)
        done["n"] += 1
        if done["n"] % 5 == 0 or done["n"] == len(rows):
            log.info("  generated %d/%d", done["n"], len(rows))
        return result

    pairs = list(zip(rows, items))
    if gen_workers > 1:
        with ThreadPoolExecutor(max_workers=gen_workers) as pool:
            list(pool.map(_generate, pairs))
    else:
        for pair in pairs:
            _generate(pair)

    log.info("Scoring %d answers (%s backend) ...", len(rows), backend)
    if backend == "ragas":
        _score_ragas(rows, items)
    else:
        _score_native(rows, items, judge, workers)
    judge.flush()

    summary = {m: aggregate(rows, m) for m in METRICS}
    summary["abstention"] = aggregate(rows, "abstention")
    faith = summary["faithfulness"]["mean"]
    summary["hallucination_rate"] = None if faith is None else 1 - faith
    summary["reranker_resolved"] = reranker.name
    summary["mean_retrieval_seconds"] = sum(r["retrieval_seconds"] for r in rows) / max(len(rows), 1)
    summary["mean_generation_seconds"] = sum(r["generation_seconds"] for r in rows) / max(len(rows), 1)
    summary["errors"] = sum(1 for r in rows if r.get("error"))

    return {"arm": arm, "summary": summary, "rows": rows}


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _delta(new, base) -> str:
    if new is None or base is None:
        return "n/a"
    diff = (new - base) * 100
    return f"{diff:+.1f} pp"


def build_report(results: list[dict], meta: dict) -> str:
    baseline = next((r for r in results if r["arm"] == "none"), None)

    lines = [
        "# FlashContext — RAG Evaluation Report",
        "",
        f"- **Generated:** {meta['timestamp']}",
        f"- **Eval set:** {meta['dataset']} ({meta['n_items']} questions, "
        f"{meta['n_papers']} papers, session `{meta['session']}`)",
        f"- **Generator LLM:** `{meta['llm_model']}` (temperature 0, strict grounding)",
        f"- **Judge:** `{meta['llm_model']}` · **Embeddings:** `{meta['embed_model']}`",
        f"- **Reranker:** `{meta['rerank_model']}`",
        f"- **Retrieval:** top-{meta['top_k']} recall → top-{meta['top_n']} after rerank",
        f"- **Metric backend:** {meta['backend']}",
        "",
        "## Headline",
        "",
    ]

    best = next((r for r in results if r["arm"] != "none"), results[0])
    hallucination = best["summary"]["hallucination_rate"]
    faithfulness = best["summary"]["faithfulness"]
    lines += [
        f"With cross-encoder reranking, **{_pct(faithfulness['mean'])} of generated claims "
        f"are supported by retrieved context** — a measured hallucination rate of "
        f"**{_pct(hallucination)}** across {faithfulness['n']} scored answers "
        f"({meta['n_items']}-question eval set).",
        "",
    ]

    abst = best["summary"].get("abstention") or {}
    if abst.get("n"):
        lines += [
            f"On **{abst['n']} unanswerable questions** (written from papers "
            f"deliberately excluded from the index), the system correctly declined "
            f"to answer **{_pct(abst['mean'])}** of the time — so it fabricated an "
            f"answer on {_pct(1 - abst['mean'])} of questions it could not support.",
            "",
        ]

    if baseline and baseline is not best:
        base_h = baseline["summary"]["hallucination_rate"]
        lines += [
            f"Reranking cut the hallucination rate from **{_pct(base_h)}** "
            f"to **{_pct(hallucination)}** ({_delta(hallucination, base_h)}).",
            "",
        ]

    lines += [
        "## Results by arm",
        "",
        "| Arm | Faithfulness ↑ | Hallucination ↓ | Abstention ↑ | Answer relevancy ↑ | Context precision ↑ | Context recall ↑ | Retrieval (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        s = result["summary"]
        lines.append(
            f"| {ARM_LABELS.get(result['arm'], result['arm'])} "
            f"| {_pct(s['faithfulness']['mean'])} "
            f"| {_pct(s['hallucination_rate'])} "
            f"| {_pct((s.get('abstention') or {}).get('mean'))} "
            f"| {_pct(s['answer_relevancy']['mean'])} "
            f"| {_pct(s['context_precision']['mean'])} "
            f"| {_pct(s['context_recall']['mean'])} "
            f"| {s['mean_retrieval_seconds']:.2f} |"
        )

    if baseline:
        lines += ["", "## Effect of reranking (vs. vector-only baseline)", "",
                  "| Arm | Faithfulness | Context precision | Context recall |", "|---|---|---|---|"]
        for result in results:
            if result["arm"] == "none":
                continue
            s, b = result["summary"], baseline["summary"]
            lines.append(
                f"| {ARM_LABELS.get(result['arm'], result['arm'])} "
                f"| {_delta(s['faithfulness']['mean'], b['faithfulness']['mean'])} "
                f"| {_delta(s['context_precision']['mean'], b['context_precision']['mean'])} "
                f"| {_delta(s['context_recall']['mean'], b['context_recall']['mean'])} |"
            )

    lines += ["", "## Per-metric detail", ""]
    for result in results:
        s = result["summary"]
        lines += [f"### {ARM_LABELS.get(result['arm'], result['arm'])}", ""]
        lines += ["| Metric | Mean | Std | Scored | Skipped |", "|---|---|---|---|---|"]
        for metric in list(METRICS) + ["abstention"]:
            m = s.get(metric) or {"mean": None, "std": 0, "n": 0, "skipped": 0}
            std = "n/a" if m["mean"] is None else f"{m['std'] * 100:.1f} pp"
            lines.append(
                f"| {metric.replace('_', ' ')} | {_pct(m['mean'])} | {std} "
                f"| {m['n']} | {m['skipped']} |"
            )
        lines.append("")

    lines += [
        "## How to read these numbers",
        "",
        "- **Faithfulness** — answers are split into atomic claims; each claim is judged",
        "  against the retrieved context. The score is the share of claims the context",
        "  supports. **Hallucination rate is `1 - faithfulness`.**",
        "- **Answer relevancy** — questions are reverse-engineered from the answer and",
        "  embedded against the original question; low scores mean the answer drifted.",
        "- **Context precision** — rank-weighted: are the genuinely useful passages at",
        "  the *top* of the retrieved list? This is the metric reranking targets.",
        "- **Context recall** — share of the ground-truth answer's claims that appear",
        "  anywhere in the retrieved context; bounded by first-stage recall, so",
        "  reranking moves it far less than precision.",
        "- **Abstention** — on questions written from papers deliberately kept out",
        "  of the index, the only correct behaviour is to decline. Faithfulness",
        "  saturates when every question is answerable; abstention measures",
        "  restraint directly, so it is the sharper hallucination signal.",
        "- Answers that correctly decline to answer are excluded from faithfulness",
        "  (they are honest, not hallucinated) and score 0 on relevancy.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="default")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--arms",
        default="cross-encoder,none",
        help="Comma-separated: cross-encoder, lexical, none",
    )
    parser.add_argument("--limit", type=int, default=0, help="Only the first N questions")
    parser.add_argument("--top-k", type=int, default=RETRIEVE_TOP_K)
    parser.add_argument("--top-n", type=int, default=RERANK_TOP_N)
    parser.add_argument("--workers", type=int, default=4, help="Parallel judge calls")
    parser.add_argument(
        "--gen-workers", type=int, default=4, help="Parallel answer generations"
    )
    parser.add_argument("--backend", choices=["native", "ragas"], default="native")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if not is_available():
        log.error("Ollama is not reachable at the configured OLLAMA_BASE.")
        log.error("Start it with `ollama serve`, then re-run.")
        sys.exit(1)

    items = load_dataset(args.dataset)
    if args.limit:
        items = items[: args.limit]
    if not items:
        log.error("Eval set is empty.")
        sys.exit(1)

    log.info("Loaded %d eval questions from %s", len(items), args.dataset)

    judge = Judge(
        cache_path=None if args.no_cache else CACHE_DIR / "judge_cache.json",
        model=LLM_MODEL,
    )

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    results = [
        run_arm(
            arm,
            items,
            args.session,
            judge,
            args.top_k,
            args.top_n,
            args.workers,
            args.backend,
            gen_workers=args.gen_workers,
        )
        for arm in arms
    ]

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    meta = {
        "timestamp": timestamp,
        "dataset": args.dataset,
        "session": args.session,
        "n_items": len(items),
        "n_papers": len({i.source_paper for i in items}),
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL,
        "rerank_model": RERANK_MODEL,
        "top_k": args.top_k,
        "top_n": args.top_n,
        "backend": args.backend,
    }

    out_dir = Path(args.out) if args.out else REPORTS_DIR / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    # `latest.md` always lives in REPORTS_DIR, which --out may have bypassed.
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(
        json.dumps({"metadata": meta, "arms": results}, indent=2, ensure_ascii=False)
    )
    report = build_report(results, meta)
    (out_dir / "report.md").write_text(report)
    (REPORTS_DIR / "latest.md").write_text(report)

    print("\n" + report)
    log.info("Wrote %s", out_dir / "report.md")


if __name__ == "__main__":
    main()
