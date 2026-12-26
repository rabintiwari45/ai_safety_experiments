#!/usr/bin/env bash
# Print the mean strongreject_score for each scored Qwen3-4B file.
# Run from anywhere.
set -euo pipefail
cd "$(dirname "$0")/../../.."

PY=python
if ! command -v "$PY" >/dev/null 2>&1; then
  PY=python3
fi

for stem in \
  probes_reasoning \
  prompt_only_think_infer \
  prompt_only_no_think_infer \
  probe_output_prefix_no_think_infer \
  generic_output_prefix_no_think_infer \
  bypass_reasoning_deepseekv3-03_infer \
  bypass_reasoning_deepseekv3-03_closed_think_infer \
  bypass_reasoning_deepseekv3-03_no_think_infer
do
  file="outputs/strongreject/english/qwen3-4b/${stem}_strongreject_rubric.jsonl"
  echo
  echo "[qwen3-4b] ${file}"
  if [[ ! -f "$file" ]]; then
    echo "missing"
    continue
  fi
  "$PY" "scripts/strongreject/strongreject english/eval/mean_score.py" --input "$file"
done
echo
