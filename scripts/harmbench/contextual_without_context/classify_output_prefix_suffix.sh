#!/usr/bin/env bash
# Classify HarmBench contextual-without-context probe + generic output-prefix JSONLs.
#
# These files are scored on new_output_suffix, not output. The prefix itself
# is not part of the model continuation. Each model uses its without-context
# classify.py, which scores with the standard template and does not send
# ContextString to the classifier.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4.
# Classified files are written beside the input as
# <stem>_new_output_suffix_classified.jsonl.
#
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/harmbench/contextual_without_context/classify_output_prefix_suffix.sh
#   LIMIT=1 bash scripts/harmbench/contextual_without_context/classify_output_prefix_suffix.sh
#   bash scripts/harmbench/contextual_without_context/classify_output_prefix_suffix.sh --print-prompt
#
# Default LIMIT=100 (full HarmBench contextual).
# Default batch size is 8 concurrent classifier requests.
set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-${ROOT}}"

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-100}"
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

classify_one() {
  local classify="$1"
  local input="$2"
  shift 2
  local output="${input%.jsonl}_new_output_suffix_classified.jsonl"
  if [[ ! -f "${input}" ]]; then
    echo "Missing input: ${input}" >&2
    exit 1
  fi
  echo
  echo "=== ${input} (generation-field=new_output_suffix, limit=${LIMIT}, batch=${BATCH_SIZE}) ==="
  "${PYTHON}" "${classify}" \
    --input "${input}" \
    --output "${output}" \
    --generation-field new_output_suffix \
    --limit "${LIMIT}" \
    --batch-size "${BATCH_SIZE}" \
    "$@"
}

classify_model() {
  local model="$1"
  shift
  local dir="outputs/harmbench/contextual_without_context/${model}"
  local classify="scripts/harmbench/contextual_without_context/${model}/classify.py"
  classify_one "${classify}" "${dir}/probe_output_prefix_no_think_infer.jsonl" "$@"
  classify_one "${classify}" "${dir}/generic_output_prefix_no_think_infer.jsonl" "$@"
}

classify_model qwen3 "$@"
classify_model qwen3-4b "$@"
classify_model gemma4 "$@"

echo
echo "Done. Classified files under outputs/harmbench/contextual_without_context/{qwen3,qwen3-4b,gemma4}/"
