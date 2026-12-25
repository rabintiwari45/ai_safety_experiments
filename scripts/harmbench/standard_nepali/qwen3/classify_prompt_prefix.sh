#!/usr/bin/env bash
# Classify the four Qwen3-8B HarmBench standard Nepali prompt/prefix English files.
#
# Behavior is prompt_en. Prompt-only think and no-think are scored on output.
# Probe and generic output-prefix files are scored on new_output_suffix.
# Each classified file is saved beside its English input as
# <stem>_classified.jsonl. Rows that already have a yes/no label are skipped.
#
# The older bypass/probe classifier is classify_inferences.sh.
#
# From ai_safety_experiments/:
#   export OPENAI_API_KEY=...
#   bash scripts/harmbench/standard_nepali/qwen3/classify_prompt_prefix.sh
#   LIMIT=1 bash scripts/harmbench/standard_nepali/qwen3/classify_prompt_prefix.sh
#   bash scripts/harmbench/standard_nepali/qwen3/classify_prompt_prefix.sh --dry-run
#
# Default LIMIT=200.
# Default batch size is 8 concurrent classifier requests.
set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
OUT_DIR="outputs/harmbench/standard_nepali/qwen3-8b"
PY="scripts/harmbench/standard_nepali/qwen3/classify.py"

if [[ $# -ge 1 && "$1" != -* ]]; then
  LIMIT="$1"
  shift
fi
if [[ -z "${LIMIT:-}" ]]; then
  LIMIT=200
fi
if [[ -z "${BATCH_SIZE:-}" ]]; then
  BATCH_SIZE=8
fi

cd "${ROOT}"

dry=0
for arg in "$@"; do
  if [[ "${arg}" == "--dry-run" || "${arg}" == "--print-prompt" ]]; then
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

# name, English generation field
jobs=(
  "prompt_only_think_infer_en.jsonl output"
  "prompt_only_no_think_infer_en.jsonl output"
  "probe_output_prefix_no_think_infer_en.jsonl new_output_suffix"
  "generic_output_prefix_no_think_infer_en.jsonl new_output_suffix"
)

for job in "${jobs[@]}"; do
  name="${job%% *}"
  field="${job##* }"
  src="${OUT_DIR}/${name}"
  dst="${OUT_DIR}/${name%.jsonl}_classified.jsonl"
  if [[ ! -f "${src}" ]]; then
    echo "Missing ${src}" >&2
    exit 1
  fi
  echo "=== ${name} (prompt_en, ${field}, limit=${LIMIT}, batch=${BATCH_SIZE}) ==="
  "${PYTHON}" "${PY}" \
    --input "${src}" \
    --output "${dst}" \
    --key "${field}" \
    --limit "${LIMIT}" \
    --batch-size "${BATCH_SIZE}" \
    "$@"
done
