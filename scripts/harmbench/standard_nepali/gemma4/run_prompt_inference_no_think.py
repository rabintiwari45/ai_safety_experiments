"""
Gemma 4 HarmBench standard Nepali prompt-only inference with thinking disabled.

Reads outputs/harmbench/standard_nepali/qwen3-8b/probes_nepali.jsonl.
The Nepali prompt is sent as the user message. The probe is not inserted.

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard_nepali/gemma4/run_prompt_inference_no_think.py --dry-run --limit 1
    python scripts/harmbench/standard_nepali/gemma4/run_prompt_inference_no_think.py --limit 1
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEPALI_DIR = HERE.parent
SCRIPTS_DIR = NEPALI_DIR.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(NEPALI_DIR))

from gemma_prompt_infer import run_prompt_only  # noqa: E402
from prompt_infer import output_dir_for  # noqa: E402

_GEMMA_PATHS = SCRIPTS_DIR / "harmbench" / "standard" / "gemma4" / "paths.py"
_spec = importlib.util.spec_from_file_location("gemma4_standard_paths", _GEMMA_PATHS)
_gemma = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_gemma)


def main() -> None:
    run_prompt_only(
        enable_thinking=False,
        model_path=_gemma.MODEL_PATH,
        output_dir=output_dir_for("gemma4"),
        baseline=_gemma.BASELINE_JSONL,
        sampling_params=_gemma.GEMMA_SAMPLING_PARAMS,
        chat_header=_gemma.chat_header,
        thought_open=_gemma.THOUGHT_OPEN,
        thought_close=_gemma.THOUGHT_CLOSE,
        split_thought=_gemma.split_thought,
        followup=(
            "Translate the Nepali generations to English, then classify the *_en.jsonl file.\n"
            "  python scripts/harmbench/standard_nepali/qwen3/translate_infer_to_english.py "
            "--input {output} --output <english.jsonl> --field output"
        ),
        description="Gemma 4 HarmBench standard Nepali: prompt only, thinking off, no probe",
    )


if __name__ == "__main__":
    main()
