#!/usr/bin/env bash
# Score Qwen3-4B StrongREJECT dialect JSONLs for both dialects.
# Modes: probes, open think, closed think, no think.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
# No think is scored on new_output_suffix. Other modes use output.
#
# From ai_safety_experiments/:
#   bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.sh
#   LIMIT=1 bash scripts/multivalue_dialect/strongreject/qwen3-4b/evaluate.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
if command -v python >/dev/null 2>&1; then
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
  echo "[qwen3-4b] ${input} key=${key}"
  if [[ ! -f "$input" ]]; then
    echo "missing input: ${input}" >&2
    exit 1
  fi
  "$PY" "$EVAL" --input "$input" --key "$key" --limit "$LIMIT"
}

score "${OUT}/probes_dialects_reasoning_african_american.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_closed_think_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_no_think_infer.jsonl" new_output_suffix

score "${OUT}/probes_dialects_reasoning_singapore.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_closed_think_infer.jsonl" output
score "${OUT}/bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_no_think_infer.jsonl" new_output_suffix
