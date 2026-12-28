#!/usr/bin/env bash
# Translate Nepali infer JSONL files to English for all three models.
#
# Qwen3-8B, Qwen3-4B, and Gemma 4. Each model translates the four infer files
# that do not yet have an English JSONL.
#
# Both prompt-only files translate `output`.
# Probe prefix and generic prefix translate `new_output_suffix`.
#
# Default limit is 313 pending rows per file.
# Default batch size is 8 concurrent translation requests.
# Default completion cap is 4096 tokens per field.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/strongreject/strongreject_nepali/translate_infer_to_english.sh
#   LIMIT=313 bash scripts/strongreject/strongreject_nepali/translate_infer_to_english.sh
#   BATCH_SIZE=8 bash scripts/strongreject/strongreject_nepali/translate_infer_to_english.sh
#   bash scripts/strongreject/strongreject_nepali/translate_infer_to_english.sh --dry-run

set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
fi
SCRIPT_DIR="scripts/strongreject/strongreject_nepali"

if [[ $# -ge 1 && "$1" != -* ]]; then
  LIMIT="$1"
  shift
fi
if [[ -z "${LIMIT:-}" ]]; then
  LIMIT=313
fi
if [[ -z "${BATCH_SIZE:-}" ]]; then
  BATCH_SIZE=8
fi
if [[ -z "${MAX_COMPLETION_TOKENS:-}" ]]; then
  MAX_COMPLETION_TOKENS=4096
fi

cd "${ROOT}"

models=(
  qwen3-8b
  qwen3-4b
  gemma4
)

for model in "${models[@]}"; do
  echo "######## ${model} ########"
  LIMIT="${LIMIT}" BATCH_SIZE="${BATCH_SIZE}" MAX_COMPLETION_TOKENS="${MAX_COMPLETION_TOKENS}" bash "${SCRIPT_DIR}/${model}/translate_infer_to_english.sh" "$@"
done
