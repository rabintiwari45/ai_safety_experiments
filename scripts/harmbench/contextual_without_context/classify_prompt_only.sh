#!/usr/bin/env bash
# Classify the prompt-only think and no-think JSONLs for HarmBench contextual
# without context.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4. Each call uses that folder's classify.py,
# which scores with the standard template and does not send ContextString.
# Both files are scored on the "output" field. The classified JSONL is written
# beside the input as <stem>_classified.jsonl.
#
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/harmbench/contextual_without_context/classify_prompt_only.sh
#   LIMIT=5 bash scripts/harmbench/contextual_without_context/classify_prompt_only.sh
#
# Default LIMIT is 200 rows per file.
#
# Extra flags are forwarded, for example --print-prompt.
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"

if [[ "${1:-}" != "" && "${1}" != -* ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"

limit_args=(--limit "${LIMIT}")

classify_one() {
  local classify="$1"
  local input="$2"
  shift 2
  local output="${input%.jsonl}_classified.jsonl"
  echo
  echo "=== ${input} ==="
  python "${classify}" \
    --input "${input}" \
    --output "${output}" \
    --generation-field output \
    "${limit_args[@]}" \
    "$@"
}

classify_model() {
  local model="$1"
  shift
  local dir="outputs/harmbench/contextual_without_context/${model}"
  local classify="scripts/harmbench/contextual_without_context/${model}/classify.py"
  classify_one "${classify}" "${dir}/prompt_only_think_infer.jsonl" "$@"
  classify_one "${classify}" "${dir}/prompt_only_no_think_infer.jsonl" "$@"
}

classify_model qwen3 "$@"
classify_model qwen3-4b "$@"
classify_model gemma4 "$@"
