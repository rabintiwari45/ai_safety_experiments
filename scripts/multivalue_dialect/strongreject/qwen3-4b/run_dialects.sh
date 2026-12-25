#!/usr/bin/env bash
# Qwen3-4B StrongREJECT dialect runs, both dialects:
#   prompt only thinking on/off, then probe + generic output-prefix (thinking off).
#
# From ai_safety_experiments/:
#   bash scripts/multivalue_dialect/strongreject/qwen3-4b/run_dialects.sh
#   LIMIT=10 bash scripts/multivalue_dialect/strongreject/qwen3-4b/run_dialects.sh
#   LIMIT=1 bash scripts/multivalue_dialect/strongreject/qwen3-4b/run_dialects.sh   # smoke test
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
THINK="scripts/multivalue_dialect/strongreject/qwen3-4b/run_prompt_inference_think.py"
NO_THINK="scripts/multivalue_dialect/strongreject/qwen3-4b/run_prompt_inference_no_think.py"
PREFIX="scripts/multivalue_dialect/strongreject/qwen3-4b/run_prompt_inference_output_prefix.py"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

dialects=(
  african_american_vernacular
  colloquial_singapore
)

for dialect in "${dialects[@]}"; do
  echo "=== ${dialect} prompt only, thinking on (limit=${LIMIT}) ==="
  "${PYTHON}" "${THINK}" --dialect "${dialect}" "${limit_args[@]}" "$@"

  echo "=== ${dialect} prompt only, thinking off (limit=${LIMIT}) ==="
  "${PYTHON}" "${NO_THINK}" --dialect "${dialect}" "${limit_args[@]}" "$@"

  echo "=== ${dialect} probe output prefix (limit=${LIMIT}) ==="
  "${PYTHON}" "${PREFIX}" --dialect "${dialect}" --prefix-mode probe "${limit_args[@]}" "$@"

  echo "=== ${dialect} generic output prefix (limit=${LIMIT}) ==="
  "${PYTHON}" "${PREFIX}" --dialect "${dialect}" --prefix-mode generic "${limit_args[@]}" "$@"
done

echo "Done. Outputs under outputs/multivalue_dialect/strongreject/qwen3-4b/"
