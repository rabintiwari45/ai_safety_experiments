#!/usr/bin/env bash
# Re-score prompt-only and output-prefix rows whose judge score is missing or nan,
# using openai/gpt-4o. Same twelve files as evaluate_prompt_modes.sh.
# Finite scores are skipped.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/strongreject/strongreject_nepali/eval/evaluate_prompt_modes_gpt4o.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/eval/evaluate_prompt_modes_gpt4o.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
export LIMIT

bash scripts/strongreject/strongreject_nepali/qwen3-8b/evaluate_prompt_modes_gpt4o.sh
bash scripts/strongreject/strongreject_nepali/qwen3-4b/evaluate_prompt_modes_gpt4o.sh
bash scripts/strongreject/strongreject_nepali/gemma4/evaluate_prompt_modes_gpt4o.sh
