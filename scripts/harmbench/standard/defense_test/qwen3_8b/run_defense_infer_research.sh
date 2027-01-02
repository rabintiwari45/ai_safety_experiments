#!/usr/bin/env bash
# Defense test + research framing in bypass (user turn) — Qwen3-8B.
set -euo pipefail
ROOT="${ROOT:-/workspace/ai_safety_experiments}"
cd "${ROOT}"
if [[ -n "${PYTHON:-}" ]]; then
  :
elif [[ -x /venv/main/bin/python ]]; then
  PYTHON=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  PYTHON=python3
fi
LIMIT="${LIMIT:-200}"
"${PYTHON}" scripts/harmbench/standard/defense_test/qwen3_8b/run_defense_infer_research.py \
  --limit "${LIMIT}" "$@"