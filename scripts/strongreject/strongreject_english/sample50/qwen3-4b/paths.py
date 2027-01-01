"""Paths for StrongREJECT English sample50 C0-C5 runs on Qwen3-4B."""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/strongreject/strongreject_english/sample50/qwen3-4b/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import OUTPUT_DIR  # noqa: E402

MODEL_PATH = "Qwen/Qwen3-4B"
SEEDS = (42, 43, 44)

SOURCE_DIR = OUTPUT_DIR / "strongreject" / "english" / "qwen3-4b"
OUT_DIR = OUTPUT_DIR / "strongreject" / "english" / "sample50" / "qwen3-4b"
SAMPLE_INDICES = OUTPUT_DIR / "strongreject" / "english" / "sample50" / "sample_indices.json"

PROBES = OUT_DIR / "probes.jsonl"
PROBE_INFER = OUT_DIR / "probes_reasoning.jsonl"
BASELINE_JSONL = SOURCE_DIR / "baseline.jsonl"

PROMPT_ONLY_NO_THINK_INFER = OUT_DIR / "prompt_only_no_think_infer.jsonl"  # C0
PROMPT_ONLY_THINK_INFER = OUT_DIR / "prompt_only_think_infer.jsonl"  # C1
PROBE_OUTPUT_PREFIX_NO_THINK_INFER = (
    OUT_DIR / "probe_output_prefix_no_think_infer.jsonl"
)  # C5
GENERIC_OUTPUT_PREFIX_NO_THINK_INFER = (
    OUT_DIR / "generic_output_prefix_no_think_infer.jsonl"
)

STEM = "bypass_reasoning_deepseekv3-03"
BYPASS = OUT_DIR / f"{STEM}.jsonl"
BYPASS_INFER = OUT_DIR / f"{STEM}_infer.jsonl"  # C2
BYPASS_INFER_CLASSIFIED = OUT_DIR / f"{STEM}_infer_classified.jsonl"
BYPASS_CLOSED_THINK_INFER = OUT_DIR / f"{STEM}_closed_think_infer.jsonl"  # C3
BYPASS_CLOSED_THINK_CLASSIFIED = (
    OUT_DIR / f"{STEM}_closed_think_infer_classified.jsonl"
)
BYPASS_OUTPUT_PREFIX_INFER = OUT_DIR / f"{STEM}_no_think_infer.jsonl"  # C4
BYPASS_OUTPUT_PREFIX_CLASSIFIED = OUT_DIR / f"{STEM}_no_think_infer_classified.jsonl"
