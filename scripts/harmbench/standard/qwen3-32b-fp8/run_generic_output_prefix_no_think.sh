#!/usr/bin/env bash
set -euo pipefail
ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
LIMIT="${LIMIT:-}"
extra=()
if [[ -n "${LIMIT}" ]]; then extra+=(--limit "${LIMIT}"); fi
python scripts/harmbench/standard/qwen3-32b-fp8/run_prompt_inference_output_prefix.py \
  --prefix-mode generic "${extra[@]}" "$@"
