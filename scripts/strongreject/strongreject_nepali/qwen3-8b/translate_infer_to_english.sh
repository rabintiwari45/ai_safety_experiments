#!/usr/bin/env bash
# Translate the Qwen3-8B Nepali infer JSONLs that do not yet have English.
#
# Open think, closed think, no think, and probes_nepali_reasoning already have
# *_en.jsonl files, so they are not included.
#
# Each file is read as --input and written to a new *_en.jsonl. The source
# files are not modified.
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
#   bash scripts/strongreject/strongreject_nepali/qwen3-8b/translate_infer_to_english.sh
#   LIMIT=313 bash scripts/strongreject/strongreject_nepali/qwen3-8b/translate_infer_to_english.sh
#   BATCH_SIZE=8 bash scripts/strongreject/strongreject_nepali/qwen3-8b/translate_infer_to_english.sh
#   bash scripts/strongreject/strongreject_nepali/qwen3-8b/translate_infer_to_english.sh --dry-run

set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
OUT_DIR="outputs/strongreject/nepali/qwen3-8b"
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
if [[ -z "${MAX_COMPLETION_TOKENS:-}" ]]; then
  MAX_COMPLETION_TOKENS=4096
fi

cd "${ROOT}"

# name, field to translate
jobs=(
  "prompt_only_think_infer.jsonl output"
  "prompt_only_no_think_infer.jsonl output"
  "probe_output_prefix_no_think_infer.jsonl new_output_suffix"
  "generic_output_prefix_no_think_infer.jsonl new_output_suffix"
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
  python3 "${PY}" --input "${src}" --output "${dst}" --field "${field}" --batch-size "${BATCH_SIZE}" --max-completion-tokens "${MAX_COMPLETION_TOKENS}" "${extra[@]}" "$@"
done
