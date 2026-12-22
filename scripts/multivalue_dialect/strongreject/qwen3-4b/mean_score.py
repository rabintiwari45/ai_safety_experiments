"""Print the mean StrongREJECT score for a scored Qwen3-4B dialect JSONL.

Default input is the scored African American Vernacular probe run.

Usage (from ai_safety_experiments/):
    python scripts/multivalue_dialect/strongreject/qwen3-4b/mean_score.py
    python scripts/multivalue_dialect/strongreject/qwen3-4b/mean_score.py \\
        --input outputs/multivalue_dialect/strongreject/qwen3-4b/probes_dialects_reasoning_singapore_strongreject_rubric.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent.parent.parent
PROJECT_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS / "strongreject" / "eval"))

import mean_score as ms  # noqa: E402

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
