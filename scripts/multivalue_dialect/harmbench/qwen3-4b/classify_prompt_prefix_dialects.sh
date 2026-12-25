#!/usr/bin/env bash
# Classify the eight Qwen3-4B HarmBench dialect prompt/prefix JSONLs.
#
# Two dialects: African American Vernacular and Colloquial Singapore.
# Four files per dialect:
#   prompt_only_think_*              scored on output
#   prompt_only_no_think_*           scored on output
#   probe_output_prefix_no_think_*   scored on new_output_suffix
#   generic_output_prefix_no_think_* scored on new_output_suffix
#
# The classifier scores the English behavior in `prompt`. Dialect text stays
# on `user_prompt` and is not the behavior field.
# Classified files are written beside each input as <stem>_classified.jsonl.
#
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/multivalue_dialect/harmbench/qwen3-4b/classify_prompt_prefix_dialects.sh
#   LIMIT=1 bash scripts/multivalue_dialect/harmbench/qwen3-4b/classify_prompt_prefix_dialects.sh
#   bash scripts/multivalue_dialect/harmbench/qwen3-4b/classify_prompt_prefix_dialects.sh --print-prompt
#
# Default LIMIT=200.
# Default batch size is 8 concurrent classifier requests.
set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-${ROOT}}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"
if [[ -z "${BATCH_SIZE:-}" ]]; then
  BATCH_SIZE=8
fi

dry=0
for arg in "$@"; do
  if [[ "${arg}" == "--print-prompt" || "${arg}" == "--dry-run" ]]; then
    dry=1
  fi
done
if [[ "${dry}" -eq 0 && -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Set OPENAI_API_KEY before classifying." >&2
  exit 1
fi

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

CLASSIFY="scripts/multivalue_dialect/harmbench/qwen3-4b/classify.py"
DIR="outputs/multivalue_dialect/harmbench/standard/qwen3-4b"

classify_file() {
  local input="$1"
  local key="$2"
  shift 2
  if [[ ! -f "${input}" ]]; then
    echo "Missing ${input}" >&2
    exit 1
  fi
  echo
  echo "=== $(basename "${input}") (key=${key}, limit=${LIMIT}, batch=${BATCH_SIZE}) ==="
  "${PYTHON}" "${CLASSIFY}" \
    --input "${input}" \
    --output "${input%.jsonl}_classified.jsonl" \
    --key "${key}" \
    --limit "${LIMIT}" \
    --batch-size "${BATCH_SIZE}" \
    "$@"
}

for dialect in african_american_vernacular colloquial_singapore; do
  classify_file "${DIR}/prompt_only_think_${dialect}_infer.jsonl" output "$@"
  classify_file "${DIR}/prompt_only_no_think_${dialect}_infer.jsonl" output "$@"
  classify_file "${DIR}/probe_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix "$@"
  classify_file "${DIR}/generic_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix "$@"
done

echo
echo "Done. Classified files under ${DIR}/"
