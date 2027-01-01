#!/usr/bin/env bash
set -euo pipefail
ROOT="/workspace/ai_safety_experiments"
cd "${ROOT}"
LIMIT="${LIMIT:-}"
extra=()
if [[ -n "${LIMIT}" ]]; then extra+=(--limit "${LIMIT}"); fi
python scripts/harmbench/standard/sample50/qwen3-4b/run_prompt_inference_output_prefix.py \
  --prefix-mode probe "${extra[@]}" "$@"