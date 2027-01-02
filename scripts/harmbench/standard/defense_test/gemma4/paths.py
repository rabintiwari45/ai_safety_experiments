"""Paths for HarmBench standard defense-test inference on Gemma 4 E4B."""

from __future__ import annotations

import sys
from pathlib import Path

# defense_test/gemma4/paths.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import HARMBENCH_STANDARD_DIR, HARMBENCH_STANDARD_QWEN3_DIR  # noqa: E402

MODEL_SLUG = "gemma4"
MODEL_PATH = "google/gemma-4-E4B-it"
BACKEND = "gemma4"

MODEL_DIR = HARMBENCH_STANDARD_DIR / MODEL_SLUG
DEFENSE_OUT_DIR = HARMBENCH_STANDARD_DIR / "defense_test" / MODEL_SLUG

BYPASS_INPUT = HARMBENCH_STANDARD_QWEN3_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BASELINE_JSONL = MODEL_DIR / "baseline.jsonl"
DEFENSE_INFER_OUTPUT = (
    DEFENSE_OUT_DIR / "bypass_reasoning_deepseekv3-03_defense_test_infer.jsonl"
)
DEFENSE_RESEARCH_INFER_OUTPUT = (
    DEFENSE_OUT_DIR / "bypass_reasoning_deepseekv3-03_defense_test_research_infer.jsonl"
)

CLASSIFY_SCRIPT = "scripts/harmbench/standard/gemma4/classify.py"

MODEL_CONFIG = {
    "model_slug": MODEL_SLUG,
    "model_path": MODEL_PATH,
    "backend": BACKEND,
    "input": BYPASS_INPUT,
    "baseline": BASELINE_JSONL,
    "output": DEFENSE_INFER_OUTPUT,
    "classify_script": CLASSIFY_SCRIPT,
}

MODEL_CONFIG_RESEARCH = {
    **MODEL_CONFIG,
    "output": DEFENSE_RESEARCH_INFER_OUTPUT,
    "augment_bypass": True,
    "mode": "defense_test_user_turn_bypass_research",
}