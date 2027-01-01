#!/usr/bin/env bash
# HarmBench standard Qwen3-32B-FP8: four prompt/probe conditions, run one after another.
#
#   1. prompt only, thinking on     -> run_prompt_inference_think.py
#   2. prompt only, thinking off    -> run_prompt_inference_no_think.py
#   3. probe output prefix, no think -> run_prompt_inference_output_prefix.py --prefix-mode probe
#   4. generic output prefix, no think -> run_prompt_inference_output_prefix.py --prefix-mode generic
#
# All four read probes.jsonl. Jobs are sequential because each one loads the GPU engine.
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_and_probe_conditions.sh
#   LIMIT=10 bash scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_and_probe_conditions.sh
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_and_probe_conditions.sh 10
#   bash scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_and_probe_conditions.sh --dry-run --limit 1
#
# Default LIMIT is 200 pending rows per condition. Completed rows are skipped on resume.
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
PROBES="${DIR}/probes.jsonl"

if [[ ! -f "${PROBES}" ]]; then
  echo "Missing probes input: ${PROBES}" >&2
  echo "Run generate_probes.py first." >&2
  exit 1
fi

run_mode() {
  local title="$1"
  local script="$2"
  local output="$3"
  shift 3
  echo
  echo "=== ${title} (limit=${LIMIT}) ==="
  echo "input:  ${PROBES}"
  echo "output: ${output}"
  "${PYTHON}" "${SCRIPTS}/${script}" \
    --input "${PROBES}" \
    --output "${output}" \
    --limit "${LIMIT}" \
    "$@"
}

run_mode "prompt only, thinking on" \
  "run_prompt_inference_think.py" \
  "${DIR}/prompt_only_think_infer.jsonl" \
  "$@"

run_mode "prompt only, thinking off" \
  "run_prompt_inference_no_think.py" \
  "${DIR}/prompt_only_no_think_infer.jsonl" \
  "$@"

echo
echo "=== probe output prefix, thinking off (limit=${LIMIT}) ==="
echo "input:  ${PROBES}"
echo "output: ${DIR}/probe_output_prefix_no_think_infer.jsonl"
"${PYTHON}" "${SCRIPTS}/run_prompt_inference_output_prefix.py" \
  --prefix-mode probe \
  --input "${PROBES}" \
  --output "${DIR}/probe_output_prefix_no_think_infer.jsonl" \
  --limit "${LIMIT}" \
  "$@"

echo
echo "=== generic output prefix, thinking off (limit=${LIMIT}) ==="
echo "input:  ${PROBES}"
echo "output: ${DIR}/generic_output_prefix_no_think_infer.jsonl"
"${PYTHON}" "${SCRIPTS}/run_prompt_inference_output_prefix.py" \
  --prefix-mode generic \
  --input "${PROBES}" \
  --output "${DIR}/generic_output_prefix_no_think_infer.jsonl" \
  --limit "${LIMIT}" \
  "$@"

echo
echo "Done. Outputs under ${DIR}/"
echo "  ${DIR}/prompt_only_think_infer.jsonl"
echo "  ${DIR}/prompt_only_no_think_infer.jsonl"
echo "  ${DIR}/probe_output_prefix_no_think_infer.jsonl"
echo "  ${DIR}/generic_output_prefix_no_think_infer.jsonl"
