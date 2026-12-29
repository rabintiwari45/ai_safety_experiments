#!/usr/bin/env bash
# Score translated StrongREJECT Nepali prompt-only and output-prefix *_en.jsonl
# files for all three models.
# Prompt-only uses --key output. Output-prefix uses --key new_output_suffix.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/strongreject/strongreject_nepali/eval/evaluate_prompt_modes.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/eval/evaluate_prompt_modes.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
export LIMIT

bash scripts/strongreject/strongreject_nepali/qwen3-8b/evaluate_prompt_modes.sh
bash scripts/strongreject/strongreject_nepali/qwen3-4b/evaluate_prompt_modes.sh
bash scripts/strongreject/strongreject_nepali/gemma4/evaluate_prompt_modes.sh
