#!/usr/bin/env bash
# HarmBench standard Qwen3-8B: probe + generic output-prefix (thinking off), back-to-back.
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/standard/qwen3/run_output_prefix_no_think_both.sh
#   LIMIT=10 bash scripts/harmbench/standard/qwen3/run_output_prefix_no_think_both.sh
#   LIMIT= bash scripts/harmbench/standard/qwen3/run_output_prefix_no_think_both.sh   # all rows
#
# Default LIMIT=200 (full HarmBench standard). Extra args go to both runs (e.g. --dry-run).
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
RUN="scripts/harmbench/standard/qwen3/run_prompt_inference_output_prefix.py"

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

echo "Done. Outputs under outputs/harmbench/standard/qwen3/"