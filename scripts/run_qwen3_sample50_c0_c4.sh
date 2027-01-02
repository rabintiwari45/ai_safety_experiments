#!/usr/bin/env bash
# C0-C4 on Qwen3-8B: HarmBench standard sample50, then StrongREJECT English sample50.
#
#   C0 thinking off
#   C1 thinking on
#   C2 open think
#   C3 closed think
#   C4 empty think (bypass as visible prefix)
#
# Each suite uses seeds 42, 43, and 44 unless you pass --seed N.
# Extra args are forwarded to both runners (e.g. --limit 1).
#
# Usage (from ai_safety_experiments/):
#   bash scripts/run_qwen3_sample50_c0_c4.sh
#   bash scripts/run_qwen3_sample50_c0_c4.sh --seed 42 --limit 1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET=1

echo "======== HarmBench standard sample50 / qwen3 ========"
bash scripts/harmbench/standard/sample50/qwen3/run_c0_c4.sh "$@"

echo "======== StrongREJECT English sample50 / qwen3 ========"
bash scripts/strongreject/strongreject_english/sample50/qwen3/run_c0_c4.sh "$@"

echo "======== both suites finished ========"
