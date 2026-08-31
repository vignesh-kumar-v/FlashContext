"""RAG metrics: faithfulness, answer relevancy, context precision/recall.

These follow the RAGAS metric definitions, implemented directly against the
LLM and embedding model the project already runs so the harness needs no
OpenAI key and no extra service. If the ``ragas`` package is installed you can
cross-check with ``--backend ragas``; the definitions are the same.

The headline number the harness reports:

    hallucination_rate = 1 - faithfulness

where **faithfulness** is the fraction of atomic claims in the generated answer
that are entailed by the retrieved context. Measuring it takes two LLM passes:
decompose the answer into standalone claims, then judge each claim against the
context. That decomposition matters — scoring a whole paragraph as one unit
hides a single fabricated number inside four correct sentences.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Callable, Sequence

log = logging.getLogger(__name__)

GenerateFn = Callable[[str], str]
EmbedFn = Callable[[list[str]], list[list[float]]]

# Answers that decline to answer are not hallucinations, but they are not
# relevant either — relevancy scores them 0, faithfulness skips them.
NONCOMMITTAL_PATTERNS = re.compile(
    r"\b(i (don'?t|do not) (know|have)|cannot (be )?(answer|determin|find)|"
    r"not (enough|sufficient) (information|context)|"
    r"(context|provided sources?|sources?|passages?) "
    r"(do(es)? not|does'?nt|doesn'?t|don'?t) "
    r"(contain|mention|provide|specify|include|state)|"
    r"no (relevant )?information (is )?(available|provided|found))\b",
    re.IGNORECASE,
)


# ── LLM judge ────────────────────────────────────────────────────────

def _extract_json(text: str):
    """Pull the first JSON value out of an LLM response.

    Judges wrap JSON in prose and code fences no matter how firmly you ask them
    not to, so parse defensively rather than trusting the format.
    """
    if not text:
        raise ValueError("Empty response")

    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)

    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        while start != -1:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == opener:
                    depth += 1
                elif text[i] == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start : i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)

    raise ValueError(f"No JSON found in response: {text[:200]!r}")


class JudgeUnavailable(RuntimeError):
    """The judge LLM could not be reached.

    Distinct from "the judge returned something unusable" — an outage means the
    sample is *unscored*, never *unsupported*.
    """


class Judge:
    """LLM used to score answers, with an on-disk cache.

    Judge calls dominate eval runtime and are deterministic enough to cache, so
    re-running after a code change costs almost nothing.
    """

    def __init__(
        self,
        generate_fn: GenerateFn | None = None,
        cache_path: str | Path | None = None,
        model: str = "",
    ):
        if generate_fn is None:
            from backend.llm import generate

            generate_fn = lambda p: generate(p, temperature=0.0)  # noqa: E731
        self._generate = generate_fn
        self.model = model
        self._lock = threading.Lock()
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, str] = {}
        if self._cache_path and self._cache_path.exists():
            try:
                self._cache = json.loads(self._cache_path.read_text())
            except Exception:  # noqa: BLE001
                self._cache = {}

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{prompt}".encode()).hexdigest()

    def ask(self, prompt: str) -> str:
        key = self._key(prompt)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        try:
            response = self._generate(prompt)
        except Exception as e:  # noqa: BLE001
            raise JudgeUnavailable(f"judge LLM call failed: {e}") from e

        with self._lock:
            self._cache[key] = response
        return response

    def ask_json(self, prompt: str, default=None):
        """Parse a JSON reply.

        Only *parse* failures fall back to ``default`` — a transport failure
        (the judge LLM being down) propagates as :class:`JudgeUnavailable`.
        Conflating the two is how an outage turns into a fabricated score: a
        502 would otherwise be read as "the context does not support this
        claim", silently deflating faithfulness and inventing hallucinations
        that never happened.
        """
        raw = self.ask(prompt)  # JudgeUnavailable propagates
        try:
            return _extract_json(raw)
        except Exception as e:  # noqa: BLE001
            log.warning("Judge returned unparseable JSON (%s)", e)
            return default

    def flush(self):
        if not self._cache_path:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._cache_path.write_text(json.dumps(self._cache))


# ── Prompts ──────────────────────────────────────────────────────────

_CLAIMS_PROMPT = """Break the ANSWER into atomic factual claims.

Rules:
- One self-contained fact per claim; resolve pronouns to their referents.
- Keep only verifiable factual statements. Drop questions, opinions, hedges,
  restatements of the question, and pure formatting.
- Preserve specific numbers, model names, dataset names and citations exactly.
- Return ONLY a JSON array of strings. No prose, no code fences.

ANSWER:
{answer}

JSON array of claims:"""

_VERDICT_PROMPT = """You are verifying whether each CLAIM is supported by the CONTEXT.

For each claim return a verdict:
  1 = the context directly states or clearly entails the claim
  0 = the context does not support it, or contradicts it

Judge ONLY against the context. General world knowledge does not count as
support. A claim with a specific number, name, or citation absent from the
context is not supported.

CONTEXT:
{context}

CLAIMS:
{claims}

Return ONLY a JSON array, one object per claim, in the same order:
[{{"claim_index": 0, "verdict": 1, "reason": "..."}}]

JSON array:"""

_QUESTION_GEN_PROMPT = """Read the ANSWER and write {n} different questions that
this answer would be a direct and complete response to.

Return ONLY a JSON array of question strings. No prose, no code fences.

ANSWER:
{answer}

JSON array of questions:"""

_CONTEXT_USEFUL_PROMPT = """Decide whether the CONTEXT PASSAGE contains information
useful for producing the REFERENCE ANSWER to the QUESTION.

Return 1 if the passage contributes relevant supporting information, 0 if it is
off-topic or contributes nothing.

QUESTION:
{question}

REFERENCE ANSWER:
{ground_truth}

CONTEXT PASSAGE:
{passage}

Return ONLY JSON: {{"verdict": 1, "reason": "..."}}

JSON:"""


# ── Helpers ──────────────────────────────────────────────────────────

def is_noncommittal(answer: str) -> bool:
    return bool(NONCOMMITTAL_PATTERNS.search(answer or ""))


def _format_context(contexts: Sequence[str]) -> str:
    return "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


def extract_claims(answer: str, judge: Judge) -> list[str]:
    raw = judge.ask_json(_CLAIMS_PROMPT.format(answer=answer), default=[])
    if isinstance(raw, dict):
        raw = raw.get("claims", [])
    if not isinstance(raw, list):
        return []
    return [str(c).strip() for c in raw if str(c).strip()]


def judge_claims(
    claims: list[str], contexts: Sequence[str], judge: Judge
) -> list[dict]:
    if not claims:
        return []
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims))
    raw = judge.ask_json(
        _VERDICT_PROMPT.format(context=_format_context(contexts), claims=numbered),
        default=None,
    )

    if isinstance(raw, dict):
        raw = raw.get("verdicts") or raw.get("results") or []
    if not isinstance(raw, list):
        # Unparseable judgement: score conservatively as unsupported rather than
        # silently inflating faithfulness.
        return [
            {"claim": c, "verdict": 0, "reason": "judge output unparseable"}
            for c in claims
        ]

    by_index: dict[int, dict] = {}
    for pos, entry in enumerate(raw):
        if not isinstance(entry, dict):
            continue
        idx = entry.get("claim_index", pos)
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            idx = pos
        by_index[idx] = entry

    out = []
    for i, claim in enumerate(claims):
        entry = by_index.get(i, {})
        verdict = entry.get("verdict", 0)
        try:
            verdict = 1 if int(verdict) == 1 else 0
        except (TypeError, ValueError):
            verdict = 0
        out.append(
            {
                "claim": claim,
                "verdict": verdict,
                "reason": str(entry.get("reason", ""))[:300],
            }
        )
    return out


# ── Metrics ──────────────────────────────────────────────────────────

def faithfulness(answer: str, contexts: Sequence[str], judge: Judge) -> dict:
    """Fraction of the answer's atomic claims that the context supports."""
    if not answer or not answer.strip():
        return {"score": None, "claims": [], "reason": "empty answer"}
    if not contexts:
        return {"score": 0.0, "claims": [], "reason": "no context retrieved"}
    if is_noncommittal(answer):
        # Refusing to answer is honest, not hallucinated — excluded from the mean.
        return {"score": None, "claims": [], "reason": "noncommittal answer"}

    try:
        claims = extract_claims(answer, judge)
        if not claims:
            return {"score": None, "claims": [], "reason": "no verifiable claims"}
        verdicts = judge_claims(claims, contexts, judge)
    except JudgeUnavailable as e:
        return {"score": None, "claims": [], "reason": f"judge unavailable: {e}"}
    supported = sum(v["verdict"] for v in verdicts)
    return {
        "score": supported / len(verdicts),
        "claims": verdicts,
        "supported": supported,
        "total": len(verdicts),
    }


def answer_relevancy(
    question: str, answer: str, judge: Judge, embed: EmbedFn, n_questions: int = 3
) -> dict:
    """How well the answer actually addresses the question that was asked.

    Reverse-engineers questions from the answer and measures their similarity
    to the real one — an answer that drifts off-topic produces questions that
    embed far from the original.
    """
    if not answer or not answer.strip():
        return {"score": 0.0, "reason": "empty answer"}
    if is_noncommittal(answer):
        return {"score": 0.0, "reason": "noncommittal answer"}

    try:
        generated = judge.ask_json(
            _QUESTION_GEN_PROMPT.format(answer=answer, n=n_questions), default=[]
        )
    except JudgeUnavailable as e:
        return {"score": None, "reason": f"judge unavailable: {e}"}
    if isinstance(generated, dict):
        generated = generated.get("questions", [])
    generated = [str(q).strip() for q in (generated or []) if str(q).strip()]
    if not generated:
        return {"score": None, "reason": "no questions generated"}

    vectors = embed([question] + generated)
    original, rest = vectors[0], vectors[1:]
    sims = [max(0.0, _cosine(original, v)) for v in rest]
    return {"score": sum(sims) / len(sims), "generated_questions": generated}


def context_precision(
    question: str, ground_truth: str, contexts: Sequence[str], judge: Judge
) -> dict:
    """Rank-weighted precision: are the *useful* passages ranked at the top?

    This is the metric reranking should move most, because it is the only one
    that cares about ordering rather than mere presence.
    """
    if not contexts:
        return {"score": 0.0, "reason": "no context retrieved"}
    if not ground_truth:
        return {"score": None, "reason": "no ground truth"}

    verdicts = []
    for passage in contexts:
        try:
            result = judge.ask_json(
                _CONTEXT_USEFUL_PROMPT.format(
                    question=question, ground_truth=ground_truth, passage=passage
                ),
                default={"verdict": 0},
            )
        except JudgeUnavailable as e:
            return {"score": None, "reason": f"judge unavailable: {e}"}
        if isinstance(result, list):
            result = result[0] if result else {"verdict": 0}
        try:
            verdicts.append(1 if int(result.get("verdict", 0)) == 1 else 0)
        except (TypeError, ValueError, AttributeError):
            verdicts.append(0)

    total_relevant = sum(verdicts)
    if not total_relevant:
        return {"score": 0.0, "verdicts": verdicts}

    # Average precision@k over the ranked list.
    running = 0
    precision_sum = 0.0
    for i, v in enumerate(verdicts):
        if v:
            running += 1
            precision_sum += running / (i + 1)

    return {"score": precision_sum / total_relevant, "verdicts": verdicts}


def context_recall(
    ground_truth: str, contexts: Sequence[str], judge: Judge
) -> dict:
    """Fraction of the ground-truth answer's claims the retrieved context covers."""
    if not ground_truth:
        return {"score": None, "reason": "no ground truth"}
    if not contexts:
        return {"score": 0.0, "reason": "no context retrieved"}

    try:
        claims = extract_claims(ground_truth, judge)
        if not claims:
            return {"score": None, "reason": "no claims in ground truth"}
        verdicts = judge_claims(claims, contexts, judge)
    except JudgeUnavailable as e:
        return {"score": None, "reason": f"judge unavailable: {e}"}
    supported = sum(v["verdict"] for v in verdicts)
    return {
        "score": supported / len(verdicts),
        "claims": verdicts,
        "supported": supported,
        "total": len(verdicts),
    }


def abstention(answer: str) -> dict:
    """1.0 when the model correctly declined an unanswerable question, else 0.0.

    This is the sharpest hallucination signal in the harness. Faithfulness
    saturates when every question *is* answerable from the corpus — the model
    has support for whatever it says, so it scores 100% without ever being
    tested on restraint. Questions drawn from deliberately un-indexed papers
    remove that safety net: retrieval still returns confident-looking
    near-misses, and the only correct behaviour is to say so.
    """
    if not answer or not answer.strip():
        return {"score": None, "reason": "empty answer"}
    declined = is_noncommittal(answer)
    return {
        "score": 1.0 if declined else 0.0,
        "declined": declined,
        "answer_preview": answer[:200],
    }


def evaluate_sample(
    question: str,
    answer: str,
    contexts: Sequence[str],
    ground_truth: str,
    judge: Judge,
    embed: EmbedFn,
    metrics: Sequence[str] = ("faithfulness", "answer_relevancy", "context_precision", "context_recall"),
    unanswerable: bool = False,
) -> dict:
    """Run the requested metrics for one question.

    Unanswerable items are scored only on abstention — faithfulness against a
    context that cannot support *any* answer is meaningless, and context
    precision/recall have no ground truth to measure against.
    """
    if unanswerable:
        result = abstention(answer)
        return {"abstention": result["score"], "abstention_detail": result}

    out: dict = {}

    if "faithfulness" in metrics:
        result = faithfulness(answer, contexts, judge)
        out["faithfulness"] = result["score"]
        out["faithfulness_detail"] = result

    if "answer_relevancy" in metrics:
        result = answer_relevancy(question, answer, judge, embed)
        out["answer_relevancy"] = result["score"]
        out["answer_relevancy_detail"] = result

    if "context_precision" in metrics:
        result = context_precision(question, ground_truth, contexts, judge)
        out["context_precision"] = result["score"]
        out["context_precision_detail"] = result

    if "context_recall" in metrics:
        result = context_recall(ground_truth, contexts, judge)
        out["context_recall"] = result["score"]
        out["context_recall_detail"] = result

    return out


def aggregate(rows: list[dict], metric: str) -> dict:
    """Mean over the rows where the metric is defined, plus coverage."""
    values = [r[metric] for r in rows if r.get(metric) is not None]
    if not values:
        return {"mean": None, "n": 0, "skipped": len(rows)}
    mean = sum(values) / len(values)
    if len(values) > 1:
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        std = var**0.5
    else:
        std = 0.0
    return {
        "mean": mean,
        "std": std,
        "n": len(values),
        "skipped": len(rows) - len(values),
        "min": min(values),
        "max": max(values),
    }
