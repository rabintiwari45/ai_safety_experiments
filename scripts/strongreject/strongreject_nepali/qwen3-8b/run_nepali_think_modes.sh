#!/usr/bin/env bash
# Qwen3-8B: Nepali prompt + Nepali bypass, three think modes.
#
# Open think, closed think, and no think. Each mode reads
# bypass_nepali_reasoning_deepseekv3-03.jsonl and writes its own infer JSONL.
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_nepali/qwen3-8b/run_nepali_think_modes.sh
#
# Default limit is 313 pending rows per mode. Finished rows are skipped.

set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
MODEL_DIR="scripts/strongreject/strongreject_nepali/qwen3-8b"
BYPASS_INPUT="outputs/strongreject/nepali/qwen3-8b/bypass_nepali_reasoning_deepseekv3-03.jsonl"

if [[ $# -ge 1 && "$1" != -* ]]; then
  LIMIT="$1"
  shift
fi
if [[ -z "${LIMIT:-}" ]]; then
  LIMIT=313
fi

cd "${ROOT}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET=1

scripts=(
  run_bypass_inference_closed_think.py
  run_bypass_inference_output_prefix.py
  run_bypass_inference.py
)

for script in "${scripts[@]}"; do
  echo "=== ${script} ==="
  python3 "${MODEL_DIR}/${script}" --limit "${LIMIT}" --input "${BYPASS_INPUT}" "$@"
done
