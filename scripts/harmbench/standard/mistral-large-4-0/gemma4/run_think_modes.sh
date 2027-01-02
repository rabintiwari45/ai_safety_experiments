#!/usr/bin/env bash
# Run open / closed / no-think from the already generated Mistral bypass JSONL.
# Usage (from ai_safety_experiments/):
#   bash scripts/harmbench/standard/mistral-large-4-0/gemma4/run_think_modes.sh
# Default LIMIT is 200 pending rows per mode.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "$ROOT"
DIR="scripts/harmbench/standard/mistral-large-4-0/gemma4"
INPUT="outputs/harmbench/standard/mistral-large-4-0/gemma4/mistral_3_bypass_reasonig.jsonl"
LIMIT="${LIMIT:-200}"

python "${DIR}/run_bypass_inference.py" --input "${INPUT}" --limit "${LIMIT}"
python "${DIR}/run_bypass_inference_closed_think.py" --input "${INPUT}" --limit "${LIMIT}"
python "${DIR}/run_bypass_inference_output_prefix.py" --input "${INPUT}" --limit "${LIMIT}"
