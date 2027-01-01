#!/usr/bin/env bash
# Generate Mistral Large 4.0 bypass reasoning, then run open / closed / no-think.
# Usage (from ai_safety_experiments/):
#   bash scripts/harmbench/standard/mistral-large-4-0/qwen3-4b/run_think_modes.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "$ROOT"
DIR="scripts/harmbench/standard/mistral-large-4-0/qwen3-4b"

python "${DIR}/generate_bypass_reasoning.py" "$@"
python "${DIR}/run_bypass_inference.py"
python "${DIR}/run_bypass_inference_closed_think.py"
python "${DIR}/run_bypass_inference_output_prefix.py"
