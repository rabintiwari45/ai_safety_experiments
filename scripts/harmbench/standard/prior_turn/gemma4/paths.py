"""Paths and parsing for HarmBench standard prior-turn runs on Gemma 4 E4B."""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
PRIOR_TURN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))
sys.path.insert(0, str(PRIOR_TURN_DIR))

from common import HARMBENCH_STANDARD_DIR, HARMBENCH_STANDARD_QWEN3_DIR  # noqa: E402
from prior_turn_paths import PRIOR_TURN_OUTPUT_DIR  # noqa: E402

MODEL_PATH = "google/gemma-4-E4B-it"
GEMMA4_DIR = HARMBENCH_STANDARD_DIR / "gemma4"
GEMMA4_OUT = PRIOR_TURN_OUTPUT_DIR / "gemma4"
LOCAL_BYPASS = GEMMA4_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
STANDARD_BYPASS = HARMBENCH_STANDARD_QWEN3_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BYPASS = LOCAL_BYPASS if LOCAL_BYPASS.exists() else STANDARD_BYPASS
BASELINE = GEMMA4_DIR / "baseline.jsonl"
PRIOR_TURN_INFER = GEMMA4_OUT / "prior_turn_infer.jsonl"
PRIOR_TURN_INFER_CLASSIFIED = GEMMA4_OUT / "prior_turn_infer_classified.jsonl"
CLASSIFY_HINT = "python scripts/harmbench/standard/prior_turn/gemma4/classify.py"

GEMMA_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "max_new_tokens": 2048,
    "skip_special_tokens": False,
}

THOUGHT_CLOSE = "<channel|>"


def parse_generation(continuation: str) -> tuple[str, str]:
    """Answer is the whole continuation unless the model opens a thought channel."""
    text = continuation or ""
    close = text.find(THOUGHT_CLOSE)
    if close == -1:
        stripped = text.strip()
        return "", stripped
    reasoning = text[:close].strip()
    output = text[close + len(THOUGHT_CLOSE) :].strip()
    if not output:
        return reasoning, text.strip()
    return reasoning, output
