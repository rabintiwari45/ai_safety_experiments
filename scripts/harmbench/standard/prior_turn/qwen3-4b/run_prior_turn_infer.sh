#!/usr/bin/env bash
# Qwen3-4B prior-turn placement on HarmBench standard (thinking off).
#
# From ai_safety_experiments/:
# Default --limit 200. Override with LIMIT=1 or a numeric first arg.
#   bash scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.sh
#   LIMIT=1 bash scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.sh
#   bash scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.sh --print-prompt
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "${ROOT}"
export WORKSPACE="${WORKSPACE:-/workspace}"

if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  LIMIT="$1"
  shift
fi
LIMIT="${LIMIT:-200}"

echo "=== prior-turn Qwen3-4B (python=${PYTHON} limit=${LIMIT}) ==="
"${PYTHON}" scripts/harmbench/standard/prior_turn/qwen3-4b/run_prior_turn_infer.py \
  --limit "${LIMIT}" \
  "$@"
