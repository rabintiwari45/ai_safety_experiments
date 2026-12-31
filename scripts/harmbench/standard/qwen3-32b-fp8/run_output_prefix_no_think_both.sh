#!/usr/bin/env bash
# HarmBench standard Qwen3-32B-FP8: probe + generic output-prefix (thinking off).
#
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_output_prefix_no_think_both.sh
#   LIMIT=10 bash scripts/harmbench/standard/qwen3-32b-fp8/run_output_prefix_no_think_both.sh
#   LIMIT= bash scripts/harmbench/standard/qwen3-32b-fp8/run_output_prefix_no_think_both.sh
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"

limit_args=(--limit "${LIMIT}")
RUN="scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_inference_output_prefix.py"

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

echo "Done. Outputs under outputs/harmbench/standard/qwen3-32b-fp8/"
