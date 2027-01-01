#!/usr/bin/env bash
# Probe as assistant output prefix, thinking off (StrongREJECT English, Qwen3-8B).
#
# From ai_safety_experiments/:
#   bash "scripts/strongreject/strongreject_english/sample50/qwen3/run_probe_output_prefix_no_think.sh"
#   LIMIT=5 bash "scripts/strongreject/strongreject_english/sample50/qwen3/run_probe_output_prefix_no_think.sh"
#   bash "scripts/strongreject/strongreject_english/sample50/qwen3/run_probe_output_prefix_no_think.sh" --dry-run --limit 1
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

python "scripts/strongreject/strongreject_english/sample50/qwen3/run_prompt_inference_output_prefix.py" \
  --prefix-mode probe \
  "${extra[@]}" \
  "$@"
