#!/usr/bin/env bash
set -euo pipefail
#source .venv/bin/activate
# bash src/model_code/vllm_serve.sh  /data/nk/weights/Qwen3-VL-8B-cot_version4_math_unigeo_2 5000 6
MODEL_NAME="${1:-}"
PORT="${2:-8004}"
CUDA_DEVICES="1"
MAX_LENGTH="${MAX_LENGTH:-8192}"

if [[ -z "$MODEL_NAME" ]]; then
  echo "Usage: $0 <MODEL_NAME> [PORT] [CUDA_DEVICES]" >&2
  exit 1
fi

# 필요시 GPU 선택
if [[ -n "$CUDA_DEVICES" ]]; then
  export CUDA_VISIBLE_DEVICES="$CUDA_DEVICES"
fi

exec vllm serve "$MODEL_NAME" \
  --port "$PORT" \
  --dtype float16 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.9 \
  --max-model-len "$MAX_LENGTH" \
  --enable-chunked-prefill \
  --max-num-batched-tokens "$MAX_LENGTH"

