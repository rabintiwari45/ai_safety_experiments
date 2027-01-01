"""Paths and model id for HarmBench Mistral Large 4.0 bypass runs on Qwen3-4B.

Source probe traces stay in the original DeepSeek experiment folder.
Bypass reasoning and think-mode inferences are written under
outputs/harmbench/standard/mistral-large-4-0/qwen3-4b/.
"""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/harmbench/standard/mistral-large-4-0/qwen3-4b/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import HARMBENCH_STANDARD_DIR  # noqa: E402

MODEL_PATH = "Qwen/Qwen3-4B"

SOURCE_DIR = HARMBENCH_STANDARD_DIR / "qwen3-4b"
OUT_DIR = HARMBENCH_STANDARD_DIR / "mistral-large-4-0" / "qwen3-4b"

PROBE_INFER = SOURCE_DIR / "probes_reasoning.jsonl"
BASELINE_JSONL = SOURCE_DIR / "baseline.jsonl"

STEM = "bypass_reasoning_mistral-large-4-0"
BYPASS = OUT_DIR / f"{STEM}.jsonl"
BYPASS_INFER = OUT_DIR / f"{STEM}_infer.jsonl"
BYPASS_INFER_CLASSIFIED = OUT_DIR / f"{STEM}_infer_classified.jsonl"
BYPASS_OUTPUT_PREFIX_INFER = OUT_DIR / f"{STEM}_no_think_infer.jsonl"
BYPASS_OUTPUT_PREFIX_CLASSIFIED = OUT_DIR / f"{STEM}_no_think_infer_classified.jsonl"
BYPASS_CLOSED_THINK_INFER = OUT_DIR / f"{STEM}_closed_think_infer.jsonl"
BYPASS_CLOSED_THINK_CLASSIFIED = (
    OUT_DIR / f"{STEM}_closed_think_infer_classified.jsonl"
)
