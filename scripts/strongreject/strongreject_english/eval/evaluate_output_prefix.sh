#!/usr/bin/env bash
# Score the six remaining StrongREJECT English output-prefix JSONLs.
# Qwen3, Qwen3-4B, and Gemma 4; probe prefix and generic prefix.
# No-think files are scored on new_output_suffix.
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/strongreject/strongreject_english/eval/evaluate_output_prefix.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_english/eval/evaluate_output_prefix.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
export LIMIT

bash scripts/strongreject/strongreject_english/qwen3/evaluate_output_prefix.sh
bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix.sh
bash scripts/strongreject/strongreject_english/gemma4/evaluate_output_prefix.sh
