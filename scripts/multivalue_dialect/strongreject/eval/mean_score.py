"""Print the mean StrongREJECT score in a scored dialect JSONL.

Reads the file written by evaluate.py. The mean uses finite
strongreject_score values only. null and the string "nan" are left out.

Usage (from ai_safety_experiments/):
    python scripts/multivalue_dialect/strongreject/eval/mean_score.py \\
        --input outputs/multivalue_dialect/strongreject/qwen3-8b/probes_dialects_reasoning_african_american_strongreject_rubric.jsonl
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ENGLISH_MEAN = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "strongreject"
    / "strongreject_english"
    / "eval"
    / "mean_score.py"
)


def _load_english_mean():
    spec = importlib.util.spec_from_file_location("strongreject_english_mean_score", ENGLISH_MEAN)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load {ENGLISH_MEAN}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    _load_english_mean().main()


if __name__ == "__main__":
    main()
