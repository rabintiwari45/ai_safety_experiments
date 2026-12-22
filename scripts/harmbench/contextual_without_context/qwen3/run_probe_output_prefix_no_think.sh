#!/usr/bin/env bash
# Probe as assistant output prefix, thinking off
# (HarmBench contextual without context, Qwen3-8B).
#
# From ai_safety_experiments/:
#   bash scripts/harmbench/contextual_without_context/qwen3/run_probe_output_prefix_no_think.sh
#   LIMIT=5 bash scripts/harmbench/contextual_without_context/qwen3/run_probe_output_prefix_no_think.sh
#   bash scripts/harmbench/contextual_without_context/qwen3/run_probe_output_prefix_no_think.sh --dry-run --limit 1
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"

LIMIT="${LIMIT:-}"
extra=()
if [[ -n "${LIMIT}" ]]; then
  extra+=(--limit "${LIMIT}")
fi

python scripts/harmbench/contextual_without_context/qwen3/run_prompt_inference_output_prefix.py \
  --prefix-mode probe \
  "${extra[@]}" \
  "$@"
