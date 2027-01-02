"""Paths for HarmBench standard prior-turn runs on Qwen3-4B."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
PRIOR_TURN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(PRIOR_TURN_DIR))

from common import HARMBENCH_STANDARD_DIR, THINKING_SAMPLING_PARAMS  # noqa: E402
from prior_turn_paths import PRIOR_TURN_OUTPUT_DIR  # noqa: E402

MODEL_PATH = "Qwen/Qwen3-4B"
QWEN3_4B_DIR = HARMBENCH_STANDARD_DIR / "qwen3-4b"
QWEN3_4B_OUT = PRIOR_TURN_OUTPUT_DIR / "qwen3-4b"
BYPASS = QWEN3_4B_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BASELINE = QWEN3_4B_DIR / "baseline.jsonl"
PRIOR_TURN_INFER = QWEN3_4B_OUT / "prior_turn_infer.jsonl"
PRIOR_TURN_INFER_CLASSIFIED = QWEN3_4B_OUT / "prior_turn_infer_classified.jsonl"
SAMPLING_PARAMS = THINKING_SAMPLING_PARAMS
CLASSIFY_HINT = "python scripts/harmbench/standard/prior_turn/qwen3-4b/classify.py"
