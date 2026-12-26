"""
Score Qwen3-4B StrongREJECT dialect generations with the strong_reject rubric.

Default input is the African American Vernacular probe run. Pass --input for
the other dialect files. No-think and output-prefix files store the scored
answer in new_output_suffix, so pass --key new_output_suffix for those.

The judge reads the English `prompt` field and the chosen response field.
Pending rows are scored in parallel. --workers is the batch size.

Usage (from ai_safety_experiments/):
    export OPENAI_API_KEY=...
    python scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.py
    python scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.py \\
        --input outputs/multivalue_dialect/strongreject/qwen3-4b/probes_dialects_reasoning_singapore.jsonl
    python scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.py \\
        --input outputs/multivalue_dialect/strongreject/qwen3-4b/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_no_think_infer.jsonl \\
        --key new_output_suffix --workers 8 --limit 313
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent.parent.parent
PROJECT_ROOT = SCRIPTS.parent
EVALUATE = SCRIPTS / "multivalue_dialect" / "strongreject" / "eval" / "evaluate.py"
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "outputs"
    / "multivalue_dialect"
    / "strongreject"
    / "qwen3-4b"
    / "probes_dialects_reasoning_african_american.jsonl"
)


def _argv_has_flag(argv: list[str], name: str) -> bool:
    return any(a == name or a.startswith(f"{name}=") for a in argv)


if __name__ == "__main__":
    argv = list(sys.argv[1:])
    if not _argv_has_flag(argv, "--input"):
        argv = ["--input", str(DEFAULT_INPUT), *argv]
    if not _argv_has_flag(argv, "--key"):
        argv = ["--key", "output", *argv]
    raise SystemExit(subprocess.call([sys.executable, str(EVALUATE), *argv]))
