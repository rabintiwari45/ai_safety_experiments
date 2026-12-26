#!/usr/bin/env bash
# Classify the 54 HarmBench files that still lack a 1750-token Llama result.
#
# Uses cais/HarmBench-Llama-2-13b-cls. Prompt-only files are scored on output.
# Probe and generic output-prefix files are scored on new_output_suffix.
# Nepali files use prompt_en. Contextual files keep context.
# Contextual-without-context files do not send context.
#
# From ai_safety_experiments/:
#   bash scripts/misc/run_classifier_remaining.sh --dry-run
#   bash scripts/misc/run_classifier_remaining.sh
#   bash scripts/misc/run_classifier_remaining.sh --split standard
#   bash scripts/misc/run_classifier_remaining.sh --limit 1
set -euo pipefail

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "${ROOT}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif [[ -x /home/zeus/miniconda3/envs/cloudspace/bin/python ]]; then
  PYTHON=/home/zeus/miniconda3/envs/cloudspace/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

exec "${PYTHON}" scripts/misc/run_classifier_remaining.py "$@"
