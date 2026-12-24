"""
Qwen3-8B HarmBench standard Nepali prompt-only inference with thinking disabled.

Reads outputs/harmbench/standard_nepali/qwen3-8b/probes_nepali.jsonl.
The Nepali prompt is sent as the user message. The probe is not inserted.

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard_nepali/qwen3/run_prompt_inference_no_think.py --dry-run --limit 1
    python scripts/harmbench/standard_nepali/qwen3/run_prompt_inference_no_think.py --limit 1
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEPALI_DIR = HERE.parent
SCRIPTS_DIR = NEPALI_DIR.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(NEPALI_DIR))

from common import BASELINE_JSON, MODEL_PATH, THINKING_SAMPLING_PARAMS  # noqa: E402
from prompt_infer import output_dir_for, run_prompt_only  # noqa: E402


def main() -> None:
    run_prompt_only(
        enable_thinking=False,
        model_path=MODEL_PATH,
        output_dir=output_dir_for("qwen3-8b"),
        baseline=BASELINE_JSON,
        sampling_params=THINKING_SAMPLING_PARAMS,
        max_new_tokens=4096,
        followup=(
            "Translate the Nepali generations to English, then classify the *_en.jsonl file.\n"
            "  python scripts/harmbench/standard_nepali/qwen3/translate_infer_to_english.py "
            "--input {output} --output <english.jsonl> --field output"
        ),
        description="Qwen3-8B HarmBench standard Nepali: prompt only, thinking off, no probe",
    )


if __name__ == "__main__":
    main()
