#!/usr/bin/env bash
# Re-score Qwen3-4B prompt-only rows whose judge score is missing or nan.
# Same two inference files as evaluate_prompt_only.sh, with the judge set to openai/gpt-4o.
# Finite strongreject_score rows are skipped. Requires OPENAI_API_KEY.
set -euo pipefail
cd "$(dirname "$0")/../../.."

LIMIT=313

python "scripts/strongreject/strongreject english/eval/evaluate.py" \
  --input outputs/strongreject/english/qwen3-4b/prompt_only_think_infer.jsonl \
  --key output \
  --model openai/gpt-4o \
  --limit "$LIMIT"

python "scripts/strongreject/strongreject english/eval/evaluate.py" \
  --input outputs/strongreject/english/qwen3-4b/prompt_only_no_think_infer.jsonl \
  --key output \
  --model openai/gpt-4o \
  --limit "$LIMIT"
