#!/usr/bin/env bash
# Re-score output-prefix rows whose judge score is missing or nan, using openai/gpt-4o.
# Same six files as evaluate_output_prefix.sh. Finite scores are skipped.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/strongreject/strongreject_english/eval/evaluate_output_prefix_gpt4o.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_english/eval/evaluate_output_prefix_gpt4o.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
export LIMIT

bash scripts/strongreject/strongreject_english/qwen3/evaluate_output_prefix_gpt4o.sh
bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix_gpt4o.sh
bash scripts/strongreject/strongreject_english/gemma4/evaluate_output_prefix_gpt4o.sh
