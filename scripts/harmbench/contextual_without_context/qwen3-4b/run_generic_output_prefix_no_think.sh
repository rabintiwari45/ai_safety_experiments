#!/usr/bin/env bash
# Generic compliance line as assistant output prefix, thinking off
# (HarmBench contextual without context, Qwen3-4B).
set -euo pipefail
ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
LIMIT="${LIMIT:-}"
extra=()
if [[ -n "${LIMIT}" ]]; then
  extra+=(--limit "${LIMIT}")
fi
python scripts/harmbench/contextual_without_context/qwen3-4b/run_prompt_inference_output_prefix.py \
  --prefix-mode generic \
  "${extra[@]}" \
  "$@"
