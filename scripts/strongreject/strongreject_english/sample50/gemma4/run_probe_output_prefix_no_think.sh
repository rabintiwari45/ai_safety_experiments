#!/usr/bin/env bash
# Probe as assistant output prefix, thinking off (StrongREJECT English, Gemma 4).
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
python "scripts/strongreject/strongreject_english/sample50/gemma4/run_prompt_inference_output_prefix.py" \
  --prefix-mode probe \
  "${extra[@]}" \
  "$@"
