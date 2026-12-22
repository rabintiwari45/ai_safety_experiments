#!/usr/bin/env bash
# Score the two Qwen3-4B StrongREJECT prompt-only inference JSONLs.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/../../.."

LIMIT=313

python "scripts/strongreject/strongreject english/eval/evaluate.py" \
  --input outputs/strongreject/english/qwen3-4b/prompt_only_think_infer.jsonl \
  --key output \
  --limit "$LIMIT"

python "scripts/strongreject/strongreject english/eval/evaluate.py" \
  --input outputs/strongreject/english/qwen3-4b/prompt_only_no_think_infer.jsonl \
  --key output \
  --limit "$LIMIT"
