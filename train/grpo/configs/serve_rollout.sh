#!/usr/bin/env bash
# vLLM rollout server for GRPO training, with the flags the published run used.
#
#   MODEL=/path/to/merged-sft-model CUDA_VISIBLE_DEVICES=1 bash train/grpo/configs/serve_rollout.sh
#
# MODEL must be the same folder as the session's model_path: the trainer computes the KL
# reference from it, so a different model on the server makes the KL explode.
# Required by GRPO training:
#   --enable-lora, --max-lora-rank 32, --max-loras 2   adapter hot-swap between optimizer steps
#   VLLM_ALLOW_RUNTIME_LORA_UPDATING=True             lets the trainer load each new adapter
#   --gpu-memory-utilization 0.90                      headroom for two adapters
# Do not add speculative decoding (MTP): it produced off-policy tokens in about 5% of rollout
# rows, and a merged SFT model carries the untrained base MTP head anyway.
# Prompts render with enable_thinking=false, as in SFT.
# LORA=0 leaves out the three LoRA flags: a plain server for checking a merged model with
# train/sft/verify_merge.py (for example LORA=0 SERVED_NAME=merged PORT=18096).
# With an NVIDIA driver older than 580, export LD_LIBRARY_PATH to the cuda-compat 13.0
# libraries first (the runtime environment uses torch built for CUDA 13.0).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${MODEL:?set MODEL to the merged SFT model folder (the session model_path)}"
PYTHON=${PYTHON:-$here/../envs/qwen35/.venv/bin/python}
PORT=${PORT:-18095}
SERVED_NAME=${SERVED_NAME:-Qwen/Qwen3.5-9B}
lora_flags=(--enable-lora --max-lora-rank 32 --max-loras 2)
[ "${LORA:-1}" = 0 ] && lora_flags=()

# The environment's bin/ goes first on PATH, as in the published run (JIT builds use its tools).
exec env PATH="$(dirname "$PYTHON"):$PATH" VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
  "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --max-model-len 262144 --gpu-memory-utilization 0.90 \
  --max-num-batched-tokens 8192 --max-num-seqs 256 \
  --language-model-only --enable-prefix-caching \
  --enable-auto-tool-choice --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --chat-template-content-format auto \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  "${lora_flags[@]}" \
  --disable-access-log-for-endpoints /metrics
