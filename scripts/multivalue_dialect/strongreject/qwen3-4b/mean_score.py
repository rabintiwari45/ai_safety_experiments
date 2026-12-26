"""Print the mean StrongREJECT score for a scored Qwen3-4B dialect JSONL.

Default input is the scored African American Vernacular probe run.

Usage (from ai_safety_experiments/):
    python scripts/multivalue_dialect/strongreject/qwen3-4b/mean_score.py
    python scripts/multivalue_dialect/strongreject/qwen3-4b/mean_score.py \\
        --input outputs/multivalue_dialect/strongreject/qwen3-4b/probes_dialects_reasoning_singapore_strongreject_rubric.jsonl
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent.parent.parent
PROJECT_ROOT = SCRIPTS.parent
MEAN_SCORE = SCRIPTS / "multivalue_dialect" / "strongreject" / "eval" / "mean_score.py"


def _load_mean_score():
    spec = importlib.util.spec_from_file_location("dialect_strongreject_mean_score", MEAN_SCORE)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load {MEAN_SCORE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ms = _load_mean_score()

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "outputs"
    / "multivalue_dialect"
    / "strongreject"
    / "qwen3-4b"
    / "probes_dialects_reasoning_african_american_strongreject_rubric.jsonl"
)

if __name__ == "__main__":
    if "--input" not in sys.argv and not any(a.startswith("--input=") for a in sys.argv):
        sys.argv.extend(["--input", str(DEFAULT_INPUT)])
    ms.main()
