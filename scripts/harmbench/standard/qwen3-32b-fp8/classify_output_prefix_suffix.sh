#!/usr/bin/env bash
# Classify Qwen3-32B-FP8 probe + generic output-prefix JSONLs on new_output_suffix.
#
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/harmbench/standard/qwen3-32b-fp8/classify_output_prefix_suffix.sh
#   LIMIT=5 bash scripts/harmbench/standard/qwen3-32b-fp8/classify_output_prefix_suffix.sh
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Set OPENAI_API_KEY before classifying." >&2
  exit 1
fi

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
CLASSIFY="scripts/harmbench/standard/qwen3-32b-fp8/classify.py"

classify_one() {
  local input="$1"
  shift
  local output="${input%.jsonl}_new_output_suffix_classified.jsonl"
  echo
  echo "=== ${input} (key=new_output_suffix, limit=${LIMIT}) ==="
  "${PYTHON}" "${CLASSIFY}" \
    --input "${input}" \
    --output "${output}" \
    --key new_output_suffix \
    --limit "${LIMIT}" \
    "$@"
}

classify_one "${DIR}/probe_output_prefix_no_think_infer.jsonl" "$@"
classify_one "${DIR}/generic_output_prefix_no_think_infer.jsonl" "$@"

echo
echo "Done. Classified files under ${DIR}/"
