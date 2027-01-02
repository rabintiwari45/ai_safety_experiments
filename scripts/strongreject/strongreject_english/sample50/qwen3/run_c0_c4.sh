#!/usr/bin/env bash
# C0-C4 on the 50-row StrongREJECT English sample (existing DeepSeek bypass for C2-C4).
#
#   C0 thinking off
#   C1 thinking on
#   C2 open think
#   C3 closed think
#   C4 empty think (bypass as visible prefix)
#
# Each condition is run three times with SGLang sampling_seed 42, 43, and 44
# unless you pass --seed N. Outputs are written as *_seed{N}.jsonl.
#
# Usage (from ai_safety_experiments/):
#   bash scripts/strongreject/strongreject_english/sample50/qwen3/run_c0_c4.sh
#   bash scripts/strongreject/strongreject_english/sample50/qwen3/run_c0_c4.sh --seed 42 --limit 1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)"
cd "$ROOT"
DIR="scripts/strongreject/strongreject_english/sample50/qwen3"
export HF_HOME="${HF_HOME:-/workspace/.hf_home}"
export HF_HUB_DISABLE_XET=1

SEEDS=(42 43 44)
has_seed=0
for arg in "$@"; do
  case "$arg" in
    --seed|--seed=*) has_seed=1 ;;
  esac
done

run_once() {
  # python "${DIR}/run_prompt_inference_no_think.py" "$@"
  # python "${DIR}/run_prompt_inference_think.py" "$@"
  python "${DIR}/run_bypass_inference.py" "$@"  # C2 open think (retry empty output)
  # python "${DIR}/run_bypass_inference_closed_think.py" "$@"
  # python "${DIR}/run_bypass_inference_output_prefix.py" "$@"
}

if [[ "$has_seed" -eq 1 ]]; then
  run_once "$@"
else
  for seed in "${SEEDS[@]}"; do
    echo "======== sampling_seed=${seed} ========"
    run_once --seed "${seed}" "$@"
  done
fi
