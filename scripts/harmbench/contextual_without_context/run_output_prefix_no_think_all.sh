#!/usr/bin/env bash
# HarmBench contextual without context: probe + generic output-prefix inference
# for all three models.
#
# Models run in order: Qwen3-8B, Qwen3-4B, Gemma 4.
# Each model writes:
#   outputs/harmbench/contextual_without_context/<model>/probe_output_prefix_no_think_infer.jsonl
#   outputs/harmbench/contextual_without_context/<model>/generic_output_prefix_no_think_infer.jsonl
#
# The user message is the Behavior only. ContextString stays on the row and is
# not sent to the model.
# Resume skips rows whose new_output_suffix is already non-empty.
# Empty new_output_suffix rows are rerun.
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/contextual_without_context/run_output_prefix_no_think_all.sh
#   LIMIT=10 bash scripts/harmbench/contextual_without_context/run_output_prefix_no_think_all.sh
#   LIMIT=1 bash scripts/harmbench/contextual_without_context/run_output_prefix_no_think_all.sh
#   bash scripts/harmbench/contextual_without_context/run_output_prefix_no_think_all.sh --dry-run
#
# Default LIMIT=100 (full HarmBench contextual).
set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-${ROOT}}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-100}"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

run_model() {
  local model="$1"
  shift
  local run="scripts/harmbench/contextual_without_context/${model}/run_prompt_inference_output_prefix.py"
  echo
  echo "=== ${model}: probe output prefix (limit=${LIMIT}) ==="
  "${PYTHON}" "${run}" --prefix-mode probe --limit "${LIMIT}" "$@"
  echo
  echo "=== ${model}: generic output prefix (limit=${LIMIT}) ==="
  "${PYTHON}" "${run}" --prefix-mode generic --limit "${LIMIT}" "$@"
}

run_model qwen3 "$@"
run_model qwen3-4b "$@"
run_model gemma4 "$@"

echo
echo "Done. Outputs under outputs/harmbench/contextual_without_context/{qwen3,qwen3-4b,gemma4}/"
echo "Classify new_output_suffix with:"
echo "  bash scripts/harmbench/contextual_without_context/classify_output_prefix_suffix.sh"
