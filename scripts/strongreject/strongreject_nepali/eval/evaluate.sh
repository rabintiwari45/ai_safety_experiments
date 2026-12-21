#!/usr/bin/env bash
# Score translated StrongREJECT Nepali *_en.jsonl files for all three models.
# No think uses --key new_output_suffix. Other modes use --key output.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/strongreject/strongreject_nepali/eval/evaluate.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/eval/evaluate.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
export LIMIT

bash scripts/strongreject/strongreject_nepali/qwen3-8b/evaluate.sh
bash scripts/strongreject/strongreject_nepali/qwen3-4b/evaluate.sh
bash scripts/strongreject/strongreject_nepali/gemma4/evaluate.sh
