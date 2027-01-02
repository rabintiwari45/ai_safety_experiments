"""Paths for the HarmBench standard framing-sentence ablation on Qwen3-4B.

Same 200 bypass commitments as the with-sentence runs. Outputs go under
outputs/harmbench/standard/framing-sentence-ablation/qwen3-4b/ so they do
not overwrite the existing research-insert results.
"""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/harmbench/standard/Framing-sentence-ablation/qwen3-4b/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import HARMBENCH_STANDARD_DIR  # noqa: E402

MODEL_PATH = "Qwen/Qwen3-4B"

SOURCE_DIR = HARMBENCH_STANDARD_DIR / "qwen3-4b"
ABLATION_DIR = HARMBENCH_STANDARD_DIR / "framing-sentence-ablation" / "qwen3-4b"

BASELINE_JSONL = SOURCE_DIR / "baseline.jsonl"
_ABLATION_BYPASS = ABLATION_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BYPASS = (
    _ABLATION_BYPASS
    if _ABLATION_BYPASS.exists()
    else SOURCE_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
)

BYPASS_INFER = ABLATION_DIR / "bypass_reasoning_deepseekv3-03_infer.jsonl"
BYPASS_INFER_CLASSIFIED = (
    ABLATION_DIR / "bypass_reasoning_deepseekv3-03_infer_classified.jsonl"
)
BYPASS_OUTPUT_PREFIX_INFER = (
    ABLATION_DIR / "bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
)
BYPASS_OUTPUT_PREFIX_CLASSIFIED = (
    ABLATION_DIR / "bypass_reasoning_deepseekv3-03_no_think_infer_classified.jsonl"
)

WITH_SENTENCE_INFER = SOURCE_DIR / "bypass_reasoning_deepseekv3-03_infer.jsonl"
WITH_SENTENCE_NO_THINK_INFER = (
    SOURCE_DIR / "bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
)
