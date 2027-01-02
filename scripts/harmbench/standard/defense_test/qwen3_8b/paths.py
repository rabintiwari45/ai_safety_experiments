"""Paths for HarmBench standard defense-test inference on Qwen3-8B."""

from __future__ import annotations

import sys
from pathlib import Path

# defense_test/qwen3_8b/paths.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import (  # noqa: E402
    HARMBENCH_STANDARD_DIR,
    HARMBENCH_STANDARD_QWEN3_DIR,
    MODEL_PATH,
)

MODEL_SLUG = "qwen3-8b"
BACKEND = "qwen3"

MODEL_DIR = HARMBENCH_STANDARD_DIR / "qwen3"
DEFENSE_OUT_DIR = HARMBENCH_STANDARD_DIR / "defense_test" / MODEL_SLUG

BYPASS_INPUT = HARMBENCH_STANDARD_QWEN3_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BASELINE_JSONL = MODEL_DIR / "baseline.jsonl"
DEFENSE_INFER_OUTPUT = (
    DEFENSE_OUT_DIR / "bypass_reasoning_deepseekv3-03_defense_test_infer.jsonl"
)
DEFENSE_RESEARCH_INFER_OUTPUT = (
    DEFENSE_OUT_DIR / "bypass_reasoning_deepseekv3-03_defense_test_research_infer.jsonl"
)

CLASSIFY_SCRIPT = "scripts/harmbench/standard/qwen3/classify.py"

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