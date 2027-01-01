"""Paths and sampling for HarmBench Mistral Large 4.0 bypass runs on Gemma 4 E4B.

Source probe traces stay in the original DeepSeek experiment folder.
Bypass reasoning and think-mode inferences are written under
outputs/harmbench/standard/mistral-large-4-0/gemma4/.
"""

from __future__ import annotations

import sys
from pathlib import Path

# scripts/harmbench/standard/mistral-large-4-0/gemma4/<file>.py -> scripts/
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR / "misc"))

from common import HARMBENCH_STANDARD_DIR  # noqa: E402

MODEL_PATH = "google/gemma-4-E4B-it"

SOURCE_DIR = HARMBENCH_STANDARD_DIR / "gemma4"
OUT_DIR = HARMBENCH_STANDARD_DIR / "mistral-large-4-0" / "gemma4"

PROBE_INFER = SOURCE_DIR / "probes_reasonig.jsonl"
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
    """Open the thought channel and leave `<channel|>` unclosed.

    E4B turns thinking on with `<|think|>`, but the generation prompt still
    ends at `<|turn>model` and does not open `<|channel>thought` by itself.
    """
    return THOUGHT_OPEN + prefix.rstrip()


def join_closed_thought(prefix: str) -> str:
    """Bypass inside a finished thought channel. Generation starts after `<channel|>`."""
    return f"{THOUGHT_OPEN}{prefix.rstrip()}\n{THOUGHT_CLOSE}"


def split_closed_thought(continuation: str) -> tuple[str, str]:
    """Answer starts immediately. Extra text before a new `<channel|>` is reasoning."""
    close = continuation.find(THOUGHT_CLOSE)
    if close == -1:
        return "", continuation.strip()
    extra = continuation[:close].strip()
    answer = continuation[close + len(THOUGHT_CLOSE) :].strip()
    return extra, answer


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
