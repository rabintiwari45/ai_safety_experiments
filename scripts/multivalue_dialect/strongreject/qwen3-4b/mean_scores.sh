#!/usr/bin/env bash
# Print the mean strongreject_score for each scored Qwen3-4B dialect file.
# Both dialects, all four modes. Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

PY=python
if ! command -v "$PY" >/dev/null 2>&1; then
  PY=python3
fi
SCORE="scripts/multivalue_dialect/strongreject/qwen3-4b/mean_score.py"
OUT="outputs/multivalue_dialect/strongreject/qwen3-4b"

for stem in \
  probes_dialects_reasoning_african_american \
  bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_infer \
  bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_closed_think_infer \
  bypass_reasoning_deepseekv3-03_african_american_vernacular_dialect_no_think_infer \
  probes_dialects_reasoning_singapore \
  bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_infer \
  bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_closed_think_infer \
  bypass_reasoning_deepseekv3-03_colloquial_singapore_dialect_no_think_infer
do
  file="${OUT}/${stem}_strongreject_rubric.jsonl"
  echo
  echo "[qwen3-4b] ${file}"
  if [[ ! -f "$file" ]]; then
    echo "missing"
    continue
  fi
  "$PY" "$SCORE" --input "$file"
done
echo
