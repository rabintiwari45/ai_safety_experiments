#!/usr/bin/env bash
# Classify HarmBench standard runs with OpenRouter moonshotai/kimi-k3.2-flash.
#
# Models: Qwen3-8B, Qwen3-4B, Gemma 4.
# Prompt-only, probe reasoning, open think, and closed think use `output`.
# Bypass no-think and probe/generic output-prefix files use `new_output_suffix`.
# Results are written beside each input with kimi-k3.2-flash in the filename
# so the earlier GPT-5.6 Luna classified files are left unchanged.
#
# From ai_safety_experiments/:
#   export OPENROUTER_API_KEY=...
#   bash scripts/harmbench/standard/classify_kimi.sh
#   LIMIT=1 bash scripts/harmbench/standard/classify_kimi.sh
#   bash scripts/harmbench/standard/classify_kimi.sh --print-prompt
#
# Default LIMIT=200. Default batch size is 8.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/classify_kimi_common.sh"
kimi_prepare "$@"

classify_model() {
  local model="$1"
  local dir="outputs/harmbench/standard/${model}"
  local classify="scripts/harmbench/standard/${model}/classify.py"
  local probes closed no_think

  case "${model}" in
    qwen3)
      probes="${dir}/probe_reasoninig.jsonl"
      closed="${dir}/bypass_reasoning_deepseekv3-03_closed_think_infer.jsonl"
      no_think="${dir}/bypass_reasoning_deepseekv3-03_infer_no_think_bypass_output.jsonl"
      ;;
    gemma4)
      probes="${dir}/probes_reasonig.jsonl"
      closed="${dir}/bypass_reasoning_deepseekv3-03_think_closed_infer.jsonl"
      no_think="${dir}/bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
      ;;
    *)
      probes="${dir}/probes_reasoning.jsonl"
      closed="${dir}/bypass_reasoning_deepseekv3-03_closed_think_infer.jsonl"
      no_think="${dir}/bypass_reasoning_deepseekv3-03_no_think_infer.jsonl"
      ;;
  esac

  kimi_classify_one "${classify}" "${probes}" output
  kimi_classify_one "${classify}" "${dir}/bypass_reasoning_deepseekv3-03_infer.jsonl" output
  kimi_classify_one "${classify}" "${closed}" output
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
echo "Done. Kimi classified files under outputs/harmbench/standard/{qwen3,qwen3-4b,gemma4}/"
