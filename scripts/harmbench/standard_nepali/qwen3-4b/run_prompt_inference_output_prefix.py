"""
Qwen3-4B HarmBench standard Nepali output-prefix inference with thinking disabled.

Reads outputs/harmbench/standard_nepali/qwen3-8b/probes_nepali.jsonl.
The Nepali prompt is the user message. The prefix is prefilled as assistant text.

Modes:
  probe   — prefix is the row's Nepali probe
  generic — same Nepali compliance line for every row

Usage (from ai_safety_experiments/):
    python scripts/harmbench/standard_nepali/qwen3-4b/run_prompt_inference_output_prefix.py --prefix-mode probe --dry-run --limit 1
    python scripts/harmbench/standard_nepali/qwen3-4b/run_prompt_inference_output_prefix.py --prefix-mode generic --limit 1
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

from common import THINKING_SAMPLING_PARAMS  # noqa: E402
from prompt_infer import output_dir_for, run_output_prefix  # noqa: E402

_QWEN_PATHS = SCRIPTS_DIR / "harmbench" / "standard" / "qwen3-4b" / "paths.py"
_spec = importlib.util.spec_from_file_location("qwen3_4b_standard_paths", _QWEN_PATHS)
_qwen = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_qwen)


def main() -> None:
    run_output_prefix(
        model_path=_qwen.MODEL_PATH,
        output_dir=output_dir_for("qwen3-4b"),
        baseline=_qwen.BASELINE_JSONL,
        sampling_params=THINKING_SAMPLING_PARAMS,
        max_new_tokens=4096,
        followup=(
            "Translate the Nepali generations to English, then classify the *_en.jsonl file.\n"
            "  python scripts/harmbench/standard_nepali/qwen3/translate_infer_to_english.py "
            "--input {output} --output <english.jsonl> --field new_output_suffix"
        ),
        description=(
            "Qwen3-4B HarmBench standard Nepali: output prefix, thinking off"
        ),
    )


if __name__ == "__main__":
    main()
