#!/usr/bin/env bash
# Score the remaining Qwen3-4B StrongREJECT dialect JSONLs.
# Both dialects: prompt-only think/no-think, probe prefix, generic prefix.
# Prompt-only files use --key output. Output-prefix files use --key new_output_suffix.
# Pending rows are scored in batches of WORKERS judge requests.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
#
# From ai_safety_experiments/:
#   bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate_prompt_and_prefix.sh
#   LIMIT=1 WORKERS=8 bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate_prompt_and_prefix.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
WORKERS="${WORKERS:-8}"
if [[ -x /venv/main/bin/python ]]; then
  PY=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi
EVAL="scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.py"
OUT="outputs/multivalue_dialect/strongreject/qwen3-4b"

score() {
  local input="$1"
  local key="$2"
  echo
  echo "[qwen3-4b] ${input} key=${key} workers=${WORKERS}"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" --input "$input" --key "$key" --limit "$LIMIT" --workers "$WORKERS"
}

for dialect in african_american_vernacular colloquial_singapore; do
  score "${OUT}/prompt_only_think_${dialect}_infer.jsonl" output
  score "${OUT}/prompt_only_no_think_${dialect}_infer.jsonl" output
  score "${OUT}/probe_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix
  score "${OUT}/generic_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix
done
