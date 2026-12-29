#!/usr/bin/env bash
# Print the mean strongreject_score for each scored Qwen3-4B Nepali file.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

if [[ -x /venv/main/bin/python ]]; then
  PY=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi

for stem in \
  probes_nepali_reasoning_en \
  prompt_only_think_infer_en \
  prompt_only_no_think_infer_en \
  probe_output_prefix_no_think_infer_en \
  generic_output_prefix_no_think_infer_en \
  bypass__nepali_reasoning_deepseekv3-03_infer_en \
  bypass__nepali_reasoning_deepseekv3-03_closed_think_infer_en \
  bypass__nepali_reasoning_deepseekv3-03_no_think_infer_en
do
  file="outputs/strongreject/nepali/qwen3-4b/${stem}_strongreject_rubric.jsonl"
  echo
  echo "[qwen3-4b] ${file}"
  if [[ ! -f "$file" ]]; then
    echo "missing"
    continue
  fi
  "$PY" "scripts/strongreject/strongreject_nepali/eval/mean_score.py" --input "$file"
done
echo
