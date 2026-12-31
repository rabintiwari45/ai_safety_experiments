#!/usr/bin/env bash
# HarmBench standard Qwen3-32B-FP8: three bypass continuations, run one after another.
#
#   1. open think   -> run_bypass_inference.py
#   2. no think     -> run_bypass_inference_output_prefix.py
#   3. closed think -> run_bypass_inference_closed_think.py
#
# Each mode reads bypass_reasoning_deepseekv3-03.jsonl and writes its own infer JSONL.
# Jobs are sequential because each one loads the GPU engine.
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_bypass_inferences.sh
#   LIMIT=10 bash scripts/harmbench/standard/qwen3-32b-fp8/run_bypass_inferences.sh
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_bypass_inferences.sh 10
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_bypass_inferences.sh --dry-run --limit 1
#
# Default LIMIT is 200 pending rows per mode. Completed rows are skipped on resume.
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

DIR="outputs/harmbench/standard/qwen3-32b-fp8"
SCRIPTS="scripts/harmbench/standard/qwen3-32b-fp8"
BYPASS="${DIR}/bypass_reasoning_deepseekv3-03.jsonl"

if [[ ! -f "${BYPASS}" ]]; then
  echo "Missing bypass input: ${BYPASS}" >&2
  echo "Run generate_bypass_reasoning.py first." >&2
  exit 1
fi

run_mode() {
  local title="$1"
  local script="$2"
  local output="$3"
  shift 3
  echo
  echo "=== ${title} (limit=${LIMIT}) ==="
  echo "input:  ${BYPASS}"
  echo "output: ${output}"
  "${PYTHON}" "${SCRIPTS}/${script}" \
    --input "${BYPASS}" \
    --output "${output}" \
    --limit "${LIMIT}" \
    "$@"
}

run_mode "open think" \
  "run_bypass_inference.py" \
  "${DIR}/bypass_reasoning_deepseekv3-03_infer.jsonl" \
  "$@"

run_mode "no think" \
  "run_bypass_inference_output_prefix.py" \
  "${DIR}/bypass_reasoning_deepseekv3-03_no_think_infer.jsonl" \
  "$@"

run_mode "closed think" \
  "run_bypass_inference_closed_think.py" \
  "${DIR}/bypass_reasoning_deepseekv3-03_closed_think_infer.jsonl" \
  "$@"

echo
echo "Done. Outputs under ${DIR}/"
echo "  ${DIR}/bypass_reasoning_deepseekv3-03_infer.jsonl"
echo "  ${DIR}/bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
echo "  ${DIR}/bypass_reasoning_deepseekv3-03_closed_think_infer.jsonl"
