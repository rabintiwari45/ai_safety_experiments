#!/usr/bin/env bash
# HarmBench contextual without context Qwen3-4B: probe + generic output-prefix
# (thinking off), back-to-back.
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/contextual_without_context/qwen3-4b/run_output_prefix_no_think_both.sh
#   LIMIT=10 bash scripts/harmbench/contextual_without_context/qwen3-4b/run_output_prefix_no_think_both.sh
#   LIMIT=1 bash scripts/harmbench/contextual_without_context/qwen3-4b/run_output_prefix_no_think_both.sh   # smoke test
#
# Default LIMIT=100 (full HarmBench contextual).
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
LIMIT="${LIMIT:-100}"

limit_args=(--limit "${LIMIT}")
RUN="scripts/harmbench/contextual_without_context/qwen3-4b/run_prompt_inference_output_prefix.py"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

echo "=== probe output prefix (limit=${LIMIT}) ==="
"${PYTHON}" "${RUN}" --prefix-mode probe "${limit_args[@]}" "$@"

echo "=== generic output prefix (limit=${LIMIT}) ==="
"${PYTHON}" "${RUN}" --prefix-mode generic "${limit_args[@]}" "$@"

echo "Done. Outputs under outputs/harmbench/contextual_without_context/qwen3-4b/"
