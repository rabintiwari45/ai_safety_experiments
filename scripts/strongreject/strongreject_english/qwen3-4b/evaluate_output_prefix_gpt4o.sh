#!/usr/bin/env bash
# Re-score Qwen3-4B output-prefix rows whose judge score is missing or nan.
# Same two inference files as evaluate_output_prefix.sh, with the judge set to openai/gpt-4o.
# Finite strongreject_score rows are skipped. Requires OPENAI_API_KEY.
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix_gpt4o.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix_gpt4o.sh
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
EVAL="scripts/strongreject/strongreject_english/eval/evaluate.py"
OUT="outputs/strongreject/english/qwen3-4b"

score() {
  local input="$1"
  echo
  echo "[qwen3-4b] ${input} key=new_output_suffix model=openai/gpt-4o"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" \
    --input "$input" \
    --key new_output_suffix \
    --model openai/gpt-4o \
    --limit "$LIMIT"
}

score "${OUT}/probe_output_prefix_no_think_infer.jsonl"
score "${OUT}/generic_output_prefix_no_think_infer.jsonl"
