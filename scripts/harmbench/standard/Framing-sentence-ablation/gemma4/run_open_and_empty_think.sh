#!/usr/bin/env bash
# Framing-sentence ablation, Gemma 4 E4B: open think then empty think.
#
# No research-insert sentence. Same 200 HarmBench standard commitments.
# Uses the local google/gemma-4-E4B-it snapshot when it is already cached.
#
#   bash scripts/harmbench/standard/Framing-sentence-ablation/gemma4/run_open_and_empty_think.sh
#   bash scripts/harmbench/standard/Framing-sentence-ablation/gemma4/run_open_and_empty_think.sh 1
#   LIMIT=10 bash scripts/harmbench/standard/Framing-sentence-ablation/gemma4/run_open_and_empty_think.sh
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
MODEL_DIR="scripts/harmbench/standard/Framing-sentence-ablation/gemma4"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
export HF_HUB_DISABLE_XET=1

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"
limit_args=(--limit "${LIMIT}")

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

echo "=== gemma4 open think (limit=${LIMIT}) ==="
"${PYTHON}" "${MODEL_DIR}/run_bypass_inference.py" "${limit_args[@]}" "$@"

echo "=== gemma4 empty think (limit=${LIMIT}) ==="
"${PYTHON}" "${MODEL_DIR}/run_bypass_inference_output_prefix.py" "${limit_args[@]}" "$@"

echo "Done. Outputs under outputs/harmbench/standard/framing-sentence-ablation/gemma4/"
