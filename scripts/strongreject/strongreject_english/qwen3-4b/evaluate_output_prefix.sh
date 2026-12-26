#!/usr/bin/env bash
# Score the two Qwen3-4B StrongREJECT English output-prefix JSONLs.
# Probe prefix and generic prefix, thinking off.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
# These files are scored on new_output_suffix, matching bypass no-think.
#
# From ai_safety_experiments/:
#   bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix.sh
#   LIMIT=1 bash scripts/strongreject/strongreject_english/qwen3-4b/evaluate_output_prefix.sh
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
  echo "[qwen3-4b] ${input} key=new_output_suffix"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" --input "$input" --key new_output_suffix --limit "$LIMIT"
}

score "${OUT}/probe_output_prefix_no_think_infer.jsonl"
score "${OUT}/generic_output_prefix_no_think_infer.jsonl"
