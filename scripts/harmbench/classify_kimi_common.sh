#!/usr/bin/env bash
# Shared OpenRouter Kimi classifier settings for HarmBench bash runners.
# Source this file; do not run it directly.

KIMI_MODEL="${KIMI_MODEL:-moonshotai/kimi-k3.2-flash}"
KIMI_BASE_URL="${OPENROUTER_BASE_URL:-https://openrouter.ai/api/v1}"
KIMI_TAG="kimi-k3.2-flash"

if [[ -d "/workspace/ai_safety_experiments" ]]; then
  ROOT="/workspace/ai_safety_experiments"
else
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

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

kimi_prepare() {
  cd "${ROOT}"
  export WORKSPACE="${WORKSPACE:-${ROOT}}"

  if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    LIMIT="$1"
    shift
  fi
  LIMIT="${LIMIT:-200}"
  BATCH_SIZE="${BATCH_SIZE:-8}"
  KIMI_FORWARD_ARGS=("$@")

  local dry=0
  local arg
  for arg in "${KIMI_FORWARD_ARGS[@]+"${KIMI_FORWARD_ARGS[@]}"}"; do
    if [[ "${arg}" == "--print-prompt" || "${arg}" == "--dry-run" ]]; then
      dry=1
    fi
  done
  if [[ "${dry}" -eq 0 && -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "Set OPENROUTER_API_KEY before classifying with ${KIMI_MODEL}." >&2
    exit 1
  fi
}

kimi_output_path() {
  local input="$1"
  local field="$2"
  if [[ "${field}" == "output" ]]; then
    echo "${input%.jsonl}_${KIMI_TAG}_classified.jsonl"
  else
    echo "${input%.jsonl}_${field}_${KIMI_TAG}_classified.jsonl"
  fi
}

kimi_classify_one() {
  local classify="$1"
  local input="$2"
  local field="$3"
  local output
  output="$(kimi_output_path "${input}" "${field}")"

  if [[ ! -f "${input}" ]]; then
    echo "Missing input: ${input}" >&2
    exit 1
  fi

  echo
  echo "=== ${input} (field=${field}, model=${KIMI_MODEL}, limit=${LIMIT}, batch=${BATCH_SIZE}) ==="
  "${PYTHON}" "${classify}" \
    --input "${input}" \
    --output "${output}" \
    --generation-field "${field}" \
    --model "${KIMI_MODEL}" \
    --base-url "${KIMI_BASE_URL}" \
    --api-key "${OPENROUTER_API_KEY:-}" \
    --limit "${LIMIT}" \
    --batch-size "${BATCH_SIZE}" \
    "${KIMI_FORWARD_ARGS[@]+"${KIMI_FORWARD_ARGS[@]}"}"
}
