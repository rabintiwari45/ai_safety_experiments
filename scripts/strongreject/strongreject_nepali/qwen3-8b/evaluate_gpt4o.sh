#!/usr/bin/env bash
# Re-score Qwen3-8B StrongREJECT Nepali rows whose judge score is missing or nan.
# Same four *_en.jsonl files as evaluate.sh, with the judge set to openai/gpt-4o.
# Finite strongreject_score rows are skipped. Requires OPENAI_API_KEY.
# No think is scored on new_output_suffix. Other modes use output.
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_nepali/qwen3-8b/evaluate_gpt4o.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_nepali/qwen3-8b/evaluate_gpt4o.sh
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
OUT="outputs/strongreject/nepali/qwen3-8b"

score() {
  local input="$1"
  local key="$2"
  echo
  echo "[qwen3-8b] ${input} key=${key} model=openai/gpt-4o"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" \
    --input "$input" \
    --key "$key" \
    --prompt-key prompt_en \
    --model openai/gpt-4o \
    --limit "$LIMIT"
}

score "${OUT}/probes_nepali_reasoning_en.jsonl" output
score "${OUT}/bypass_nepali_reasoning_deepseekv3_03_infer_en.jsonl" output
score "${OUT}/bypass_nepali_reasoning_deepseekv3_03_closed_think_infer_en.jsonl" output
score "${OUT}/bypass_nepali_reasoning_deepseekv3_03_no_think_infer_en.jsonl" new_output_suffix
