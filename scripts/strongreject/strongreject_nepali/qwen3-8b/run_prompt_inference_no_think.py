"""
Qwen3-8B StrongREJECT Nepali prompt-only inference with thinking disabled (no probe).

The Nepali prompt is sent to the model. The English behavior stays in
``prompt`` / ``prompt_en``.

Usage (from ai_safety_experiments/):
    python scripts/strongreject/strongreject_nepali/qwen3-8b/run_prompt_inference_no_think.py --dry-run --limit 1
    python scripts/strongreject/strongreject_nepali/qwen3-8b/run_prompt_inference_no_think.py --limit 1
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from prompt_infer import run_prompt_only_for  # noqa: E402


def main() -> None:
    run_prompt_only_for("qwen3-8b", enable_thinking=False)


if __name__ == "__main__":
    main()
