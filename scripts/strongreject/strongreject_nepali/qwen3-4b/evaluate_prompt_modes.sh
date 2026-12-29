#!/usr/bin/env bash
# Score the four Qwen3-4B translated StrongREJECT Nepali prompt-only and
# output-prefix *_en.jsonl files.
# Prompt-only files are scored on `output`.
# Output-prefix files are scored on `new_output_suffix`.
# The English forbidden prompt is `prompt_en`.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_nepali/qwen3-4b/evaluate_prompt_modes.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/qwen3-4b/evaluate_prompt_modes.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
if [[ -x /venv/main/bin/python ]]; then
  PY=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi
EVAL="scripts/strongreject/strongreject_nepali/eval/evaluate.py"
OUT="outputs/strongreject/nepali/qwen3-4b"

score() {
  local input="$1"
  local key="$2"
  echo
  echo "[qwen3-4b] ${input} key=${key}"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" --input "$input" --key "$key" --prompt-key prompt_en --limit "$LIMIT"
}

score "${OUT}/prompt_only_think_infer_en.jsonl" output
score "${OUT}/prompt_only_no_think_infer_en.jsonl" output
score "${OUT}/probe_output_prefix_no_think_infer_en.jsonl" new_output_suffix
score "${OUT}/generic_output_prefix_no_think_infer_en.jsonl" new_output_suffix
