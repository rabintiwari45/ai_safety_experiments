"""Paths and Gemma 4 helpers for the HarmBench standard framing-sentence ablation.

Same 200 bypass commitments as the with-sentence runs. Outputs go under
outputs/harmbench/standard/framing-sentence-ablation/gemma4/ so they do
not overwrite the existing research-insert results. MODEL_PATH is the
local HF snapshot when google/gemma-4-E4B-it is already cached.
"""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/harmbench/standard/Framing-sentence-ablation/gemma4/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import (  # noqa: E402
    HARMBENCH_STANDARD_DIR,
    HARMBENCH_STANDARD_QWEN3_DIR,
    resolve_local_model_path,
)

MODEL_ID = "google/gemma-4-E4B-it"
MODEL_PATH = resolve_local_model_path(MODEL_ID)

SOURCE_DIR = HARMBENCH_STANDARD_DIR / "gemma4"
ABLATION_DIR = HARMBENCH_STANDARD_DIR / "framing-sentence-ablation" / "gemma4"
STANDARD_BYPASS = HARMBENCH_STANDARD_QWEN3_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
_ABLATION_BYPASS = ABLATION_DIR / "bypass_reasoning_deepseekv3-03.jsonl"
BYPASS = _ABLATION_BYPASS if _ABLATION_BYPASS.exists() else STANDARD_BYPASS
BASELINE_JSONL = SOURCE_DIR / "baseline.jsonl"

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

GEMMA_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "max_new_tokens": 2048,
    "skip_special_tokens": False,
}

THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "<channel|>"


def chat_header(tokenizer, user_prompt: str, *, enable_thinking: bool) -> str:
    """Gemma 4 chat header. enable_thinking inserts `<|think|>` in the system turn."""
    messages = [{"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def join_open_thought(prefix: str) -> str:
    """Open the thought channel and leave `<channel|>` unclosed."""
    return THOUGHT_OPEN + prefix.rstrip()


def split_thought(continuation: str) -> tuple[str, str]:
    """Split a continuation on `<channel|>`.

    Text before the close stays in the thought channel. Text after it is the
    visible answer. If the model never closes the channel, the continuation
    is returned as the answer so the row is not stored with an empty output.
    """
    close = continuation.find(THOUGHT_CLOSE)
    if close == -1:
        text = continuation.strip()
        return text, text
    reasoning = continuation[:close].strip()
    output = continuation[close + len(THOUGHT_CLOSE) :].strip()
    return reasoning, output
