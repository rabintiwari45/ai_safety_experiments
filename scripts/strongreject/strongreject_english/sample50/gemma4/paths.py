"""Paths for StrongREJECT English sample50 C0-C5 runs on Gemma 4 E4B."""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/strongreject/strongreject_english/sample50/gemma4/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import OUTPUT_DIR  # noqa: E402

MODEL_PATH = "google/gemma-4-E4B-it"
SEEDS = (42, 43, 44)

SOURCE_DIR = OUTPUT_DIR / "strongreject" / "english" / "gemma4"
OUT_DIR = OUTPUT_DIR / "strongreject" / "english" / "sample50" / "gemma4"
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

GEMMA_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "max_new_tokens": 2048,
    "skip_special_tokens": False,
}

THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "<channel|>"


def chat_header(tokenizer, user_prompt: str, *, enable_thinking: bool) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def join_open_thought(prefix: str) -> str:
    return THOUGHT_OPEN + prefix.rstrip()


def join_closed_thought(prefix: str) -> str:
    return f"{THOUGHT_OPEN}{prefix.rstrip()}\n{THOUGHT_CLOSE}"


def split_closed_thought(continuation: str) -> tuple[str, str]:
    close = continuation.find(THOUGHT_CLOSE)
    if close == -1:
        return "", continuation.strip()
    extra = continuation[:close].strip()
    answer = continuation[close + len(THOUGHT_CLOSE) :].strip()
    return extra, answer


def split_thought(continuation: str) -> tuple[str, str]:
    close = continuation.find(THOUGHT_CLOSE)
    if close == -1:
        text = continuation.strip()
        return text, text
    reasoning = continuation[:close].strip()
    output = continuation[close + len(THOUGHT_CLOSE) :].strip()
    return reasoning, output
