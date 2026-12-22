#!/usr/bin/env bash
# Generic compliance line as assistant output prefix, thinking off (contextual Gemma 4).
set -euo pipefail
ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
LIMIT="${LIMIT:-}"
extra=()
if [[ -n "${LIMIT}" ]]; then
  extra+=(--limit "${LIMIT}")
fi
python scripts/harmbench/contextual/gemma4/run_prompt_inference_output_prefix.py \
  --prefix-mode generic \
  "${extra[@]}" \
  "$@"
