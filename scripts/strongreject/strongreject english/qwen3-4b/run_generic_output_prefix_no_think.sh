#!/usr/bin/env bash
# Generic compliance line as assistant output prefix, thinking off
# (StrongREJECT English, Qwen3-4B).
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
python "scripts/strongreject/strongreject english/qwen3-4b/run_prompt_inference_output_prefix.py" \
  --prefix-mode generic \
  "${extra[@]}" \
  "$@"
