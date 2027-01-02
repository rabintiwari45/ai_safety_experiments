#!/usr/bin/env bash
# Run prior-turn placement on all three HarmBench standard target models.
# Usage (from ai_safety_experiments/):
# Default limit is 200 (set by each per-model script).
#   bash scripts/harmbench/standard/prior_turn/run_all.sh
#   bash scripts/harmbench/standard/prior_turn/run_all.sh --print-prompt
#   LIMIT=1 bash scripts/harmbench/standard/prior_turn/run_all.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0") && pwd)"

bash "${HERE}/qwen3/run_prior_turn_infer.sh" "$@"
bash "${HERE}/qwen3-4b/run_prior_turn_infer.sh" "$@"
bash "${HERE}/gemma4/run_prior_turn_infer.sh" "$@"
