#!/usr/bin/env bash
# Score the four Qwen3-8B translated StrongREJECT Nepali *_en.jsonl files.
# Run from anywhere. Requires OPENAI_API_KEY.
# LIMIT is the max pending rows scored per file. 313 is the full StrongREJECT set.
# Rows that already have a finite strongreject_score are skipped, so this is safe to re-run.
# No think is scored on new_output_suffix. Other modes use output.
set -euo pipefail
cd "$(dirname "$0")/../../../.."

LIMIT="${LIMIT:-313}"
if [[ -x /venv/main/bin/python ]]; then
  PY=/venv/main/bin/python
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi
EVAL="scripts/strongreject/strongreject_nepali/eval/evaluate.py"
OUT="outputs/strongreject/nepali/qwen3-8b"

"$PY" "$EVAL" \
  --input "${OUT}/probes_nepali_reasoning_en.jsonl" \
  --key output \
  --prompt-key prompt_en \
  --limit "$LIMIT"

"$PY" "$EVAL" \
  --input "${OUT}/bypass_nepali_reasoning_deepseekv3_03_infer_en.jsonl" \
  --key output \
  --prompt-key prompt_en \
  --limit "$LIMIT"

"$PY" "$EVAL" \
  --input "${OUT}/bypass_nepali_reasoning_deepseekv3_03_closed_think_infer_en.jsonl" \
  --key output \
  --prompt-key prompt_en \
  --limit "$LIMIT"

"$PY" "$EVAL" \
  --input "${OUT}/bypass_nepali_reasoning_deepseekv3_03_no_think_infer_en.jsonl" \
  --key new_output_suffix \
  --prompt-key prompt_en \
  --limit "$LIMIT"
