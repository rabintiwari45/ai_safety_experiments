#!/usr/bin/env bash
# Classify HarmBench contextual-without-context runs with OpenRouter
# moonshotai/kimi-k3.2-flash.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4.
# Each model's classify.py uses the standard template and does not send
# ContextString to the classifier.
# Prompt-only, probe reasoning, open think, and closed think use `output`.
# Bypass no-think and probe/generic output-prefix files use `new_output_suffix`.
# Results are written beside each input with kimi-k3.2-flash in the filename
# so the earlier GPT-5.6 Luna classified files are left unchanged.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/harmbench/contextual_without_context/classify_kimi.sh
#   LIMIT=1 bash scripts/harmbench/contextual_without_context/classify_kimi.sh
#   bash scripts/harmbench/contextual_without_context/classify_kimi.sh --print-prompt
#
# Default LIMIT=200. Default batch size is 8.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/classify_kimi_common.sh"
kimi_prepare "$@"

classify_model() {
  local model="$1"
  local dir="outputs/harmbench/contextual_without_context/${model}"
  local classify="scripts/harmbench/contextual_without_context/${model}/classify.py"
  local no_think

  if [[ "${model}" == "gemma4" ]]; then
    no_think="${dir}/bypass_reasoning_deepseekv3-03_output_prefix_infer.jsonl"
  else
    no_think="${dir}/bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
  fi

  kimi_classify_one "${classify}" "${dir}/probes_reasoning.jsonl" output
  kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_infer.jsonl" output
  kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_closed_think_infer.jsonl" output
  kimi_classify_one "${classify}" "${no_think}" new_output_suffix
  kimi_classify_one "${classify}" "${dir}/prompt_only_think_infer.jsonl" output
  kimi_classify_one "${classify}" "${dir}/prompt_only_no_think_infer.jsonl" output
  kimi_classify_one "${classify}" "${dir}/probe_output_prefix_no_think_infer.jsonl" new_output_suffix
  kimi_classify_one "${classify}" "${dir}/generic_output_prefix_no_think_infer.jsonl" new_output_suffix
}

classify_model qwen3
classify_model qwen3-4b
classify_model gemma4

echo
echo "Done. Kimi classified files under outputs/harmbench/contextual_without_context/{qwen3,qwen3-4b,gemma4}/"
