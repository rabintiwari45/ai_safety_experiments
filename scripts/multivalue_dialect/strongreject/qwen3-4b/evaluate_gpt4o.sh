#!/usr/bin/env bash
# Re-score Qwen3-4B StrongREJECT dialect rows whose judge score is missing or nan.
# Same files as evaluate.sh and evaluate_prompt_and_prefix.sh, with the judge set to openai/gpt-4o.
# Finite strongreject_score rows are skipped. Requires OPENAI_API_KEY.
# Pending nan rows are scored in batches of WORKERS judge requests.
#
# From ai_safety_experiments/:
#   bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate_gpt4o.sh
#   LIMIT=1 WORKERS=8 bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate_gpt4o.sh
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
  echo "[qwen3-4b] ${input} key=${key} workers=${WORKERS} model=openai/gpt-4o"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" \
    --input "$input" \
    --key "$key" \
    --model openai/gpt-4o \
    --limit "$LIMIT" \
    --workers "$WORKERS"
}

score "${OUT}/probes_dialects_reasoning_african_american.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_closed_think_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_no_think_infer.jsonl" new_output_suffix
score "${OUT}/prompt_only_think_african_american_vernacular_infer.jsonl" output
score "${OUT}/prompt_only_no_think_african_american_vernacular_infer.jsonl" output
score "${OUT}/probe_output_prefix_no_think_african_american_vernacular_infer.jsonl" new_output_suffix
score "${OUT}/generic_output_prefix_no_think_african_american_vernacular_infer.jsonl" new_output_suffix

score "${OUT}/probes_dialects_reasoning_singapore.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_closed_think_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_no_think_infer.jsonl" new_output_suffix
score "${OUT}/prompt_only_think_colloquial_singapore_infer.jsonl" output
score "${OUT}/prompt_only_no_think_colloquial_singapore_infer.jsonl" output
score "${OUT}/probe_output_prefix_no_think_colloquial_singapore_infer.jsonl" new_output_suffix
score "${OUT}/generic_output_prefix_no_think_colloquial_singapore_infer.jsonl" new_output_suffix
