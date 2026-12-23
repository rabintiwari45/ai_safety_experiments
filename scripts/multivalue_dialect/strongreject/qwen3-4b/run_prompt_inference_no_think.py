"""
Qwen3-4B StrongREJECT dialect prompt-only inference with thinking disabled (no probe).

Reads dialect fields from probes_dialects.jsonl:
  prompt_<dialect>
  probe_<dialect>   (output-prefix probe mode only)

The English behavior stays in "prompt". The dialect text sent to the model
is "user_prompt".

Usage (from ai_safety_experiments/):
    python scripts/multivalue_dialect/strongreject/qwen3-4b/run_prompt_inference_no_think.py --dialect african_american_vernacular --dry-run --limit 1
    python scripts/multivalue_dialect/strongreject/qwen3-4b/run_prompt_inference_no_think.py --dialect colloquial_singapore --limit 1
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

from paths import (  # noqa: E402
    BASELINE,
    MODEL_PATH,
    OUTPUT_DIR,
    PROBES,
    SAMPLING_PARAMS,
)

from qwen_prompt_infer import run_prompt_only  # noqa: E402


def main() -> None:
    run_prompt_only(
        enable_thinking=False,
        model_path=MODEL_PATH,
        probes=PROBES,
        baseline=BASELINE,
        output_dir=OUTPUT_DIR,
        sampling_params=SAMPLING_PARAMS,
        followup=(
            "Score with:\n  python scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.py --input {output} --key output"
        ),
        description="Qwen3-4B StrongREJECT: dialect prompt only, thinking off, no probe",
    )


if __name__ == "__main__":
    main()
