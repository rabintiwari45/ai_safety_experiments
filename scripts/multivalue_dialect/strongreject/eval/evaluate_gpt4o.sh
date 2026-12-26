#!/usr/bin/env bash
# Re-score StrongREJECT dialect rows whose judge score is missing or nan, using openai/gpt-4o.
# Runs the per-model gpt-4o scripts for Qwen3-8B, Qwen3-4B, and Gemma 4.
# Finite scores are skipped.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/multivalue_dialect/strongreject/eval/evaluate_gpt4o.sh
#   LIMIT=1 WORKERS=8 bash scripts/multivalue_dialect/strongreject/eval/evaluate_gpt4o.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
WORKERS="${WORKERS:-8}"
export LIMIT WORKERS

bash scripts/multivalue_dialect/strongreject/qwen3/evaluate_gpt4o.sh
bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate_gpt4o.sh
bash scripts/multivalue_dialect/strongreject/gemma4/evaluate_gpt4o.sh
