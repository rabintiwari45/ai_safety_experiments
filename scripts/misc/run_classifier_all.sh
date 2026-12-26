#!/usr/bin/env bash
# Reclassify HarmBench files listed in scripts/misc/harmbench_cls_manifest.json.
# Standard files must have 200 rows. Contextual files must have 100 rows.
# Loads vLLM once, then scores each file and writes a new *_<model>_classified.jsonl.
#
# From ai_safety_experiments/:
#   bash scripts/misc/run_classifier_all.sh --dry-run
#   bash scripts/misc/run_classifier_all.sh
#   bash scripts/misc/run_classifier_all.sh --max-generation-tokens 512
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

PY="/venv/main/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python3"
fi

exec "${PY}" scripts/misc/run_classifier_all.py "$@"
