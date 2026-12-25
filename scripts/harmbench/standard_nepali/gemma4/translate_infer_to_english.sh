#!/usr/bin/env bash
# Translate the four Gemma 4 HarmBench standard Nepali prompt/prefix JSONLs to English.
#
# Each file is read as --input and written to a new *_en.jsonl. The source
# files are not modified. Finished rows in an existing *_en.jsonl are skipped.
# Rows whose English field is empty are translated again. Rows whose source
# field is empty cannot be translated until inference is re-run.
#
# Prompt-only think and prompt-only no-think translate `output`.
# Probe and generic output-prefix files translate `new_output_suffix`.
# Translation is capped at 6000 tokens.
#
# Default limit is 200 rows per file.
# Default batch size is 8 concurrent translation requests.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/harmbench/standard_nepali/gemma4/translate_infer_to_english.sh
#   LIMIT=1 bash scripts/harmbench/standard_nepali/gemma4/translate_infer_to_english.sh
#   BATCH_SIZE=8 bash scripts/harmbench/standard_nepali/gemma4/translate_infer_to_english.sh
#   bash scripts/harmbench/standard_nepali/gemma4/translate_infer_to_english.sh --dry-run

set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
fi
OUT_DIR="outputs/harmbench/standard_nepali/gemma4"
PY="scripts/harmbench/standard_nepali/gemma4/translate_infer_to_english.py"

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

# name, field to translate
jobs=(
  "prompt_only_think_infer.jsonl output"
  "prompt_only_no_think_infer.jsonl output"
  "probe_output_prefix_no_think_infer.jsonl new_output_suffix"
  "generic_output_prefix_no_think_infer.jsonl new_output_suffix"
)

extra=(--max-completion-tokens 6000)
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
