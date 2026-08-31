"""Eval-set schema and loading.

An eval item is a question plus a ground-truth answer written from a known
passage of the indexed corpus. Ground truth is what makes context *recall* and
context *precision* measurable — without it you can only measure faithfulness.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATASET_DIR = Path(__file__).parent / "datasets"
DEFAULT_DATASET = DATASET_DIR / "eval_set.json"


@dataclass
class EvalItem:
    question: str
    ground_truth: str = ""
    # Paper the ground truth was written from, when known.
    source_paper: str = ""
    source_section: str = ""
    # Free-form tag ("factual", "comparative", "method", ...) for slicing results.
    kind: str = "factual"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "EvalItem":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in raw.items() if k in known})


def load_dataset(path: str | Path = DEFAULT_DATASET) -> list[EvalItem]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Eval set not found at {path}.\n"
            "Generate one from an indexed session with:\n"
            "  python -m evaluation.generate_eval_set --session <id> --count 50"
        )
    raw = json.loads(path.read_text())
    items = raw["items"] if isinstance(raw, dict) else raw
    return [EvalItem.from_dict(item) for item in items]


def save_dataset(items: list[EvalItem], path: str | Path = DEFAULT_DATASET, **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"metadata": meta, "items": [i.to_dict() for i in items]},
            indent=2,
            ensure_ascii=False,
        )
    )
    return path
