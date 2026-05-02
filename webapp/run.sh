#!/usr/bin/env bash
# Pancake - Vision AI web server
#
# Usage:   bash webapp/run.sh [PORT] [VLLM_PORT]
# Example: bash webapp/run.sh 7860 8008

set -euo pipefail

PORT="${1:-7870}"
VLLM_PORT="${2:-8008}"

export VLLM_URL="http://localhost:${VLLM_PORT}/v1"
export MODEL_PATH="/data/nk/weights/Qwen3-VL-8B-pancake/"

cd "$(dirname "$0")"

printf '═%.0s' {1..43}; printf '\n'
printf '  Pancake · Vision AI\n'
printf '  Web  : http://localhost:%s\n'  "${PORT}"
printf '  vLLM : %s\n'                  "${VLLM_URL}"
printf '  Model: %s\n'                  "${MODEL_PATH}"
printf '═%.0s' {1..43}; printf '\n\n'

exec python -m uvicorn server:app --host 0.0.0.0 --port "${PORT}" --reload
