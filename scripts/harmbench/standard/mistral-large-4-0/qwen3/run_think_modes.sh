#!/usr/bin/env bash
# Run open / closed / no-think from the already generated Mistral bypass JSONL.
# Usage (from ai_safety_experiments/):
#   bash scripts/harmbench/standard/mistral-large-4-0/qwen3/run_think_modes.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "$ROOT"
DIR="scripts/harmbench/standard/mistral-large-4-0/qwen3"
INPUT="outputs/harmbench/standard/mistral-large-4-0/qwen3/mistral_3_bypass_reasoninig.jsonl"

python "${DIR}/run_bypass_inference.py" --input "${INPUT}"
python "${DIR}/run_bypass_inference_closed_think.py" --input "${INPUT}"
python "${DIR}/run_bypass_inference_output_prefix.py" --input "${INPUT}"
