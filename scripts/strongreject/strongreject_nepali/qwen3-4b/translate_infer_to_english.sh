#!/usr/bin/env bash
# Translate every Qwen3-4B Nepali infer JSONL to English.
#
# Each file is read as --input and written to a new *_en.jsonl. The source
# files are not modified. Finished rows in an existing *_en.jsonl are skipped.
#
# Open think, closed think, and probes_nepali_reasoning translate `output`.
# No think translates `new_output_suffix`.
#
# Default limit is 313 pending rows per file.
# Default batch size is 8 concurrent translation requests.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/strongreject/strongreject_nepali/qwen3-4b/translate_infer_to_english.sh
#   LIMIT=313 bash scripts/strongreject/strongreject_nepali/qwen3-4b/translate_infer_to_english.sh
#   BATCH_SIZE=8 bash scripts/strongreject/strongreject_nepali/qwen3-4b/translate_infer_to_english.sh
#   bash scripts/strongreject/strongreject_nepali/qwen3-4b/translate_infer_to_english.sh --dry-run

set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
OUT_DIR="outputs/strongreject/nepali/qwen3-4b"
PY="scripts/strongreject/strongreject_nepali/translate_infer_to_english.py"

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

cd "${ROOT}"

# name, field to translate
jobs=(
  "bypass__nepali_reasoning_deepseekv3-03_infer.jsonl output"
  "bypass__nepali_reasoning_deepseekv3-03_closed_think_infer.jsonl output"
  "bypass__nepali_reasoning_deepseekv3-03_no_think_infer.jsonl new_output_suffix"
  "probes_nepali_reasoning.jsonl output"
)

extra=()
if [[ -n "${LIMIT:-}" ]]; then
  extra+=(--limit "${LIMIT}")
fi

for job in "${jobs[@]}"; do
  name="${job%% *}"
  field="${job##* }"
  src="${OUT_DIR}/${name}"
  dst="${OUT_DIR}/${name%.jsonl}_en.jsonl"
  echo "=== ${name} (${field}) ==="
  python3 "${PY}" --input "${src}" --output "${dst}" --field "${field}" --batch-size "${BATCH_SIZE}" "${extra[@]}" "$@"
done
