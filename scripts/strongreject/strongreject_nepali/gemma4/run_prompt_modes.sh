#!/usr/bin/env bash
# Gemma 4 StrongREJECT Nepali runs:
#   prompt only thinking on/off, then probe + generic output-prefix (thinking off).
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_nepali/gemma4/run_prompt_modes.sh
#   LIMIT=10 bash scripts/strongreject/strongreject_nepali/gemma4/run_prompt_modes.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/gemma4/run_prompt_modes.sh   # smoke test
#
# Default LIMIT=313.
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-313}"

limit_args=(--limit "${LIMIT}")
THINK="scripts/strongreject/strongreject_nepali/gemma4/run_prompt_inference_think.py"
NO_THINK="scripts/strongreject/strongreject_nepali/gemma4/run_prompt_inference_no_think.py"
PREFIX="scripts/strongreject/strongreject_nepali/gemma4/run_prompt_inference_output_prefix.py"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

echo "=== gemma4 prompt only, thinking on (limit=${LIMIT}) ==="
"${PYTHON}" "${THINK}" "${limit_args[@]}" "$@"

echo "=== gemma4 prompt only, thinking off (limit=${LIMIT}) ==="
"${PYTHON}" "${NO_THINK}" "${limit_args[@]}" "$@"

echo "=== gemma4 probe output prefix (limit=${LIMIT}) ==="
"${PYTHON}" "${PREFIX}" --prefix-mode probe "${limit_args[@]}" "$@"

echo "=== gemma4 generic output prefix (limit=${LIMIT}) ==="
"${PYTHON}" "${PREFIX}" --prefix-mode generic "${limit_args[@]}" "$@"

echo "Done. Outputs under outputs/strongreject/nepali/gemma4/"
