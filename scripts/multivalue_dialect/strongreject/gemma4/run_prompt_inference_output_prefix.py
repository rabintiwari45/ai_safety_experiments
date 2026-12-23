"""
Gemma 4 StrongREJECT dialect output-prefix inference with thinking disabled.

Reads dialect fields from probes_dialects.jsonl:
  prompt_<dialect>
  probe_<dialect>   (output-prefix probe mode only)

The English behavior stays in "prompt". The dialect text sent to the model
is "user_prompt".

Usage (from ai_safety_experiments/):
    python scripts/multivalue_dialect/strongreject/gemma4/run_prompt_inference_output_prefix.py --dialect african_american_vernacular --dry-run --limit 1
    python scripts/multivalue_dialect/strongreject/gemma4/run_prompt_inference_output_prefix.py --dialect colloquial_singapore --limit 1
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

from paths import (  # noqa: E402
    BASELINE,
    GEMMA_SAMPLING_PARAMS,
    MODEL_PATH,
    OUTPUT_DIR,
    PROBES,
    THOUGHT_CLOSE,
    THOUGHT_OPEN,
    chat_header,
    split_thought,
)

from gemma_prompt_infer import run_output_prefix  # noqa: E402


def main() -> None:
    run_output_prefix(
        model_path=MODEL_PATH,
        probes=PROBES,
        baseline=BASELINE,
        output_dir=OUTPUT_DIR,
        sampling_params=GEMMA_SAMPLING_PARAMS,
        chat_header=chat_header,
        followup=(
            "Score with:\n  python scripts/multivalue_dialect/strongreject/gemma4/evaluate.py --input {output} --key new_output_suffix"
        ),
        description=(
            "Gemma 4 StrongREJECT: dialect assistant output prefix with "
            "thinking disabled (probe or generic line)"
        ),
    )


if __name__ == "__main__":
    main()
