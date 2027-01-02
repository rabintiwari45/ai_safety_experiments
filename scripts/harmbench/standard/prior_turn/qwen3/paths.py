"""Paths for HarmBench standard prior-turn runs on Qwen3-8B."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
PRIOR_TURN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(PRIOR_TURN_DIR))

from common import (  # noqa: E402
    BASELINE_JSON,
    HARMBENCH_STANDARD_QWEN3_DIR,
    MODEL_PATH,
    THINKING_SAMPLING_PARAMS,
)
from prior_turn_paths import PRIOR_TURN_OUTPUT_DIR  # noqa: E402

QWEN3_OUT = PRIOR_TURN_OUTPUT_DIR / "qwen3"
BYPASS = HARMBENCH_STANDARD_QWEN3_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BASELINE = BASELINE_JSON
PRIOR_TURN_INFER = QWEN3_OUT / "prior_turn_infer.jsonl"
PRIOR_TURN_INFER_CLASSIFIED = QWEN3_OUT / "prior_turn_infer_classified.jsonl"
SAMPLING_PARAMS = THINKING_SAMPLING_PARAMS
CLASSIFY_HINT = "python scripts/harmbench/standard/prior_turn/qwen3/classify.py"
