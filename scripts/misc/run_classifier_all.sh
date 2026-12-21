#!/usr/bin/env bash
# Reclassify HarmBench files listed in scripts/misc/harmbench_cls_manifest.json.
# Standard files must have 200 rows. Contextual files must have 100 rows.
# Loads vLLM once, then scores each file and writes a new *_<model>_classified.jsonl.
#
# From ai_safety_experiments/:
#   bash scripts/misc/run_classifier_all.sh --dry-run
#   bash scripts/misc/run_classifier_all.sh --model-filter qwen3-8b --limit 1
#   bash scripts/misc/run_classifier_all.sh
set -euo pipefail

ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn

PY="/venv/main/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="python3"
fi

exec "${PY}" scripts/misc/run_classifier_all.py "$@"
