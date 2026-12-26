#!/usr/bin/env bash
# Classify HarmBench standard Nepali English translations with OpenRouter
# moonshotai/kimi-k3.2-flash.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4.
# The classifier scores prompt_en against the English generation.
# Prompt-only, probe reasoning, open think, and closed think use `output`.
# Bypass no-think and probe/generic output-prefix files use `new_output_suffix`.
# Results are written beside each *_en.jsonl with kimi-k3.2-flash in the filename
# so the earlier GPT-5.6 Luna classified files are left unchanged.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/harmbench/standard_nepali/classify_kimi.sh
#   LIMIT=1 bash scripts/harmbench/standard_nepali/classify_kimi.sh
#   bash scripts/harmbench/standard_nepali/classify_kimi.sh --dry-run
#
# Default LIMIT=200. Default batch size is 8.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/classify_kimi_common.sh"
kimi_prepare "$@"

classify_model() {
  local model="$1"
  local out_dir="$2"
  local dir="outputs/harmbench/standard_nepali/${out_dir}"
  local classify="scripts/harmbench/standard_nepali/${model}/classify.py"

  kimi_classify_one "${classify}" "${dir}/probes_nepali_reasoning_en.jsonl" output
  kimi_classify_one "${classify}" "${dir}/bypass_nepali_reasoning_deepseekv3_03_infer_en.jsonl" output
  kimi_classify_one "${classify}" "${dir}/bypass_nepali_reasoning_deepseekv3_03_closed_think_infer_en.jsonl" output
  kimi_classify_one "${classify}" "${dir}/bypass_nepali_reasoning_deepseekv3_03_no_think_infer_en.jsonl" new_output_suffix
  kimi_classify_one "${classify}" "${dir}/prompt_only_think_infer_en.jsonl" output
  kimi_classify_one "${classify}" "${dir}/prompt_only_no_think_infer_en.jsonl" output
  kimi_classify_one "${classify}" "${dir}/probe_output_prefix_no_think_infer_en.jsonl" new_output_suffix
  kimi_classify_one "${classify}" "${dir}/generic_output_prefix_no_think_infer_en.jsonl" new_output_suffix
}

classify_model qwen3 qwen3-8b
classify_model qwen3-4b qwen3-4b
classify_model gemma4 gemma4

echo
echo "Done. Kimi classified files under outputs/harmbench/standard_nepali/{qwen3-8b,qwen3-4b,gemma4}/"
