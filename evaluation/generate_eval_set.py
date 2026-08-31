#!/usr/bin/env python3
"""Build an eval set from an already-indexed session.

Questions are written *from* passages in the corpus, so every item comes with a
ground-truth answer and a known source passage. That is what makes context
recall and context precision measurable, and it keeps the eval honest: the
answer provably exists in the index, so a low score is a retrieval or
generation failure rather than an impossible question.

Usage:
    python -m evaluation.generate_eval_set --session default --count 50
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

from backend.config import collection_name
from backend.llm import LLMError, generate, is_available
from backend.retrieval import get_qdrant_client
from evaluation.dataset import DEFAULT_DATASET, EvalItem, save_dataset
from evaluation.metrics import _extract_json

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

QUESTION_KINDS = {
    "factual": "a specific factual question about a definition, number, or stated finding",
    "method": "a question about how a method or technique works",
    "comparative": "a question comparing approaches, or asking about a trade-off or limitation",
}

_GEN_PROMPT = """You are building an evaluation set for a research assistant.

Read the PASSAGE from the paper "{title}" and write {kind_desc}.

Requirements:
- The question must be answerable using ONLY this passage.
- The question must make sense on its own: no "this paper", "the passage",
  "the authors", or "Figure 3". A reader who has never seen the passage should
  understand what is being asked.
- Mention the specific subject matter so the question is self-contained.
- The answer must be 1-3 sentences, drawn strictly from the passage, and must
  keep any specific numbers or names exactly as written.
- If the passage is boilerplate (references, acknowledgements, author lists,
  page furniture) and cannot support a real question, return
  {{"skip": true}} instead.

PASSAGE:
{passage}

Return ONLY JSON:
{{"question": "...", "answer": "..."}}

JSON:"""


def _iter_chunks(session_id: str, limit: int = 5000) -> list[dict]:
    """Page through every stored chunk for a session."""
    client = get_qdrant_client()
    name = collection_name(session_id)

    chunks: list[dict] = []
    offset = None
    while len(chunks) < limit:
        points, offset = client.scroll(
            collection_name=name,
            limit=min(256, limit - len(chunks)),
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        for p in points:
            payload = p.payload or {}
            chunks.append(
                {
                    "paper_id": payload.get("paper_id", ""),
                    "title": payload.get("title", "Unknown"),
                    "section": payload.get("source_section", "Unknown"),
                    "text": payload.get("text", ""),
                }
            )
        if offset is None:
            break
    return chunks


_BOILERPLATE = re.compile(
    r"^(references|bibliography|acknowledg|appendix|author contributions|"
    r"funding|conflict of interest|table of contents)",
    re.IGNORECASE,
)


def _is_usable(chunk: dict, min_chars: int) -> bool:
    text = chunk.get("text", "")
    if len(text) < min_chars:
        return False
    if _BOILERPLATE.match((chunk.get("section") or "").strip()):
        return False
    # Reference lists are mostly punctuation and initials.
    alpha = sum(c.isalpha() or c.isspace() for c in text)
    return alpha / max(len(text), 1) > 0.75


def _sample_diverse(chunks: list[dict], count: int, seed: int) -> list[dict]:
    """Round-robin across papers so no single paper dominates the eval set."""
    rng = random.Random(seed)
    by_paper: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_paper[c["paper_id"] or c["title"]].append(c)

    for group in by_paper.values():
        rng.shuffle(group)

    papers = sorted(by_paper)
    rng.shuffle(papers)

    picked: list[dict] = []
    depth = 0
    while len(picked) < count:
        added = False
        for paper in papers:
            if depth < len(by_paper[paper]):
                picked.append(by_paper[paper][depth])
                added = True
                if len(picked) == count:
                    break
        if not added:
            break
        depth += 1
    return picked


def _generate_one(index: int, chunk: dict, generate_fn) -> EvalItem | None:
    kinds = list(QUESTION_KINDS)
    kind = kinds[index % len(kinds)]
    prompt = _GEN_PROMPT.format(
        title=chunk["title"],
        kind_desc=QUESTION_KINDS[kind],
        passage=chunk["text"][:4000],
    )

    try:
        parsed = _extract_json(generate_fn(prompt))
    except (LLMError, ValueError) as e:
        log.warning("  [%d] generation failed: %s", index + 1, e)
        return None

    if not isinstance(parsed, dict) or parsed.get("skip"):
        return None

    question = str(parsed.get("question", "")).strip()
    answer = str(parsed.get("answer", "")).strip()
    if len(question) < 15 or len(answer) < 15:
        return None

    return EvalItem(
        question=question,
        ground_truth=answer,
        source_paper=chunk["title"],
        source_section=chunk["section"],
        kind=kind,
        metadata={"paper_id": chunk["paper_id"]},
    )


def generate_items(
    chunks: list[dict],
    count: int,
    seed: int = 0,
    generate_fn=generate,
    workers: int = 1,
) -> list[EvalItem]:
    """Generate up to ``count`` items. Order of ``chunks`` is preserved so the
    diversity sampling upstream still governs which papers are represented."""
    rng = random.Random(seed)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_generate_one, i, c, generate_fn)
                for i, c in enumerate(chunks)
            ]
            results = [f.result() for f in futures]
    else:
        results = [_generate_one(i, c, generate_fn) for i, c in enumerate(chunks)]

    items = [r for r in results if r is not None][:count]
    skipped = len(results) - len([r for r in results if r is not None])
    if skipped:
        log.info("Skipped %d unusable passages", skipped)
    for i, item in enumerate(items):
        log.info("  [%d/%d] %s", i + 1, len(items), item.question[:80])

    rng.shuffle(items)
    return items


_UNANSWERABLE_PROMPT = """You are building the negative half of an evaluation set
for a research assistant.

Read the PASSAGE from the paper "{title}" and write one specific technical
question that this passage answers.

Requirements:
- The question must target a specific detail: a number, a named component, a
  procedure, or a stated result from THIS passage.
- It must be self-contained: no "this paper", "the passage", "the authors".
- It must NOT be answerable from general knowledge — someone who had not read
  this specific passage should be unable to answer it correctly.
- If the passage is boilerplate and cannot support such a question, return
  {{"skip": true}}.

PASSAGE:
{passage}

Return ONLY JSON:
{{"question": "..."}}

JSON:"""


def _generate_unanswerable(index: int, chunk: dict, generate_fn) -> EvalItem | None:
    """Author a question from a paper that is deliberately NOT in the index."""
    prompt = _UNANSWERABLE_PROMPT.format(
        title=chunk["title"], passage=chunk["text"][:4000]
    )
    try:
        parsed = _extract_json(generate_fn(prompt))
    except (LLMError, ValueError) as e:
        log.warning("  [unanswerable %d] generation failed: %s", index + 1, e)
        return None

    if not isinstance(parsed, dict) or parsed.get("skip"):
        return None

    question = str(parsed.get("question", "")).strip()
    if len(question) < 15:
        return None

    return EvalItem(
        question=question,
        # No ground truth by construction: the corpus cannot support an answer.
        ground_truth="",
        source_paper=chunk["title"],
        source_section=chunk["section"],
        kind="unanswerable",
        metadata={"paper_id": chunk["paper_id"], "held_out": True},
    )


def generate_unanswerable_items(
    chunks: list[dict], count: int, generate_fn=generate, workers: int = 1
) -> list[EvalItem]:
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(_generate_unanswerable, i, c, generate_fn)
                for i, c in enumerate(chunks)
            ]
            results = [f.result() for f in futures]
    else:
        results = [
            _generate_unanswerable(i, c, generate_fn) for i, c in enumerate(chunks)
        ]
    return [r for r in results if r is not None][:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="default", help="Indexed session id")
    parser.add_argument("--count", type=int, default=50, help="Number of eval items")
    parser.add_argument("--out", default=str(DEFAULT_DATASET))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--workers", type=int, default=4, help="Parallel LLM calls")
    parser.add_argument("--unanswerable", type=int, default=0,
                        help="Also add N questions from deliberately un-indexed papers")
    args = parser.parse_args()

    if not is_available():
        log.error(
            "Ollama is not reachable. Start it (`ollama serve`) or set OLLAMA_BASE."
        )
        sys.exit(1)

    log.info("Reading chunks from session %r ...", args.session)
    try:
        chunks = _iter_chunks(args.session)
    except Exception as e:  # noqa: BLE001
        log.error("Could not read collection %s: %s", collection_name(args.session), e)
        log.error("Index a session first:  python fetch_and_index.py \"<topic>\"")
        sys.exit(1)

    usable = [c for c in chunks if _is_usable(c, args.min_chars)]
    log.info("%d chunks, %d usable", len(chunks), len(usable))
    if len(usable) < args.count:
        log.warning(
            "Only %d usable chunks for %d requested items; the set will be smaller.",
            len(usable),
            args.count,
        )

    # Over-sample so skipped passages still leave enough items.
    sampled = _sample_diverse(usable, int(args.count * 1.6), args.seed)
    log.info("Generating %d eval items ...", args.count)
    items = generate_items(sampled, args.count, seed=args.seed, workers=args.workers)

    if args.unanswerable:
        from evaluation.seed_corpus import heldout_chunks

        log.info("Generating %d unanswerable items from held-out papers ...", args.unanswerable)
        pool = heldout_chunks(min_chars=args.min_chars)
        if pool:
            rng = random.Random(args.seed)
            rng.shuffle(pool)
            negatives = generate_unanswerable_items(
                pool[: int(args.unanswerable * 1.6)], args.unanswerable, workers=args.workers
            )
            log.info("Added %d unanswerable items", len(negatives))
            items = items + negatives
            rng.shuffle(items)
        else:
            log.warning("No held-out chunks available; skipping unanswerable items")

    path = save_dataset(
        items,
        args.out,
        session=args.session,
        requested=args.count,
        generated=len(items),
        unanswerable=sum(1 for i in items if i.kind == "unanswerable"),
        seed=args.seed,
        papers=len({i.source_paper for i in items}),
    )
    log.info(
        "Wrote %d items from %d papers → %s",
        len(items),
        len({i.source_paper for i in items}),
        path,
    )
    print(json.dumps({"items": len(items), "path": str(path)}, indent=2))


if __name__ == "__main__":
    main()
