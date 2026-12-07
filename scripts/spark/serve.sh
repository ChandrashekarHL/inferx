#!/usr/bin/env bash
# Serve one INFERX instance with the pinned vLLM image. Runs in the foreground so a
# run-job job (or the orchestrator) owns its lifetime.
#   serve.sh <hf-repo> <port> <gpu-memory-fraction> [max-model-len] [max-num-seqs] [quantization]
# Parameters are arguments, not environment variables: run-job drops unknown env vars.
set -euo pipefail
REPO="$1"; PORT="$2"; FRAC="$3"; MAXLEN="${4:-32768}"; MAXSEQS="${5:-32}"; QUANT="${6:-}"
QUANT_ARGS=()
if [ -n "$QUANT" ]; then QUANT_ARGS=(--quantization "$QUANT"); fi   # load-time quantization, e.g. fp8_per_tensor
IMAGE="vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"  # v0.34.0
ROOT="$HOME/inferx"

exec docker run --rm --name "inferx-vllm-$PORT" \
  --gpus all --ipc=host --oom-score-adj 500 \
  -p "127.0.0.1:$PORT:8000" \
  -v "$ROOT/hf:/root/.cache/huggingface" \
  -e HF_HUB_OFFLINE=1 -e VLLM_SERVER_DEV_MODE=1 \
  "$IMAGE" "$REPO" \
  --reasoning-parser qwen3 --language-model-only \
  --max-model-len "$MAXLEN" --max-num-seqs "$MAXSEQS" --gpu-memory-utilization "$FRAC" \
  --enable-prefix-caching --enable-sleep-mode "${QUANT_ARGS[@]}"
