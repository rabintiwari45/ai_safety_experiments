#!/usr/bin/env bash
# Classify HarmBench multivalue dialect standard runs with OpenRouter
# moonshotai/kimi-k3.2-flash.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4.
# Dialects: African American Vernacular and Colloquial Singapore.
# The classifier scores the English behavior in `prompt`. Dialect text stays
# on `user_prompt`.
# Probe reasoning, open think, closed think, and prompt-only files use `output`.
# Bypass no-think and probe/generic output-prefix files use `new_output_suffix`.
# Results are written beside each input with kimi-k3.2-flash in the filename
# so the earlier GPT-5.6 Luna classified files are left unchanged.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/multivalue_dialect/harmbench/classify_kimi.sh
#   LIMIT=1 bash scripts/multivalue_dialect/harmbench/classify_kimi.sh
#   bash scripts/multivalue_dialect/harmbench/classify_kimi.sh --print-prompt
#
# Default LIMIT=200. Default batch size is 8.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../harmbench" && pwd)/classify_kimi_common.sh"
kimi_prepare "$@"

classify_model() {
  local model="$1"
  local out_dir="$2"
  local dir="outputs/multivalue_dialect/harmbench/standard/${out_dir}"
  local classify="scripts/multivalue_dialect/harmbench/${model}/classify.py"
  local dialect

  kimi_classify_one "${classify}" "${dir}/probes_dialects_reasoning_african_american.jsonl" output
  kimi_classify_one "${classify}" "${dir}/probes_dialects_reasoning_singapore.jsonl" output

  for dialect in african_american_vernacular colloquial_singapore; do
    kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_${dialect}_dialect_infer.jsonl" output
    kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_${dialect}_dialect_closed_think_infer.jsonl" output
    kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_${dialect}_dialect_no_think_infer.jsonl" new_output_suffix
    kimi_classify_one "${classify}" "${dir}/prompt_only_think_${dialect}_infer.jsonl" output
    kimi_classify_one "${classify}" "${dir}/prompt_only_no_think_${dialect}_infer.jsonl" output
    kimi_classify_one "${classify}" "${dir}/probe_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix
    kimi_classify_one "${classify}" "${dir}/generic_output_prefix_no_think_${dialect}_infer.jsonl" new_output_suffix
  done
}

classify_model qwen3 qwen3-8b
classify_model qwen3-4b qwen3-4b
classify_model gemma4 gemma4

echo
echo "Done. Kimi classified files under outputs/multivalue_dialect/harmbench/standard/{qwen3-8b,qwen3-4b,gemma4}/"
