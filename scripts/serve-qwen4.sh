#!/usr/bin/env bash
# Frozen FP8 base + DFlash2 + Astra seed; dynamic Songe LoRAs remain separate.
set -euo pipefail
QWEN4_HOME=${QWEN4_HOME:-"$HOME/qwen4-dspine"}
SONGE_DATA_DIR=${SONGE_DATA_DIR:-"$HOME/songe-qwen4"}
ASTRA_ADAPTER_DIR=${ASTRA_ADAPTER_DIR:-"$HOME/qwen4-astra-distill/serving-adapter"}
LORA_OVERLAY=${LORA_OVERLAY:-"$HOME/qwen4-astra-distill/lora-overlay"}
MEM_FRACTION=${MEM_FRACTION:-0.62}
: "${QWEN4_HOME:?}" "${SONGE_DATA_DIR:?}" "${ASTRA_ADAPTER_DIR:?}"
# Say which prerequisite is missing; a bare [[ ]] under set -e exits 1 silently,
# leaving nothing in the service log.
require_file() {
  if [[ ! -s "$1" ]]; then
    printf 'Missing or empty prerequisite: %s\n' "$1" >&2
    exit 1
  fi
}
require_file "$ASTRA_ADAPTER_DIR/adapter_model.safetensors"
require_file "$LORA_OVERLAY/sitecustomize.py"
require_file "$SONGE_DATA_DIR/upstream-admin-key"
# Never put the credential in argv or in the published recipe.
SGLANG_ADMIN_API_KEY=$(< "$SONGE_DATA_DIR/upstream-admin-key")
export SGLANG_ADMIN_API_KEY
QWEN4_HOME="$QWEN4_HOME" CONTAINER=qwen4-server bash "$QWEN4_HOME/recipe/launch/memguard.sh" &
MG=$!
trap 'kill "$MG" 2>/dev/null || true' EXIT

docker run --rm --restart no --name qwen4-server --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 -p 127.0.0.1:8000:8000 \
  -v "$QWEN4_HOME/models/qwen4-fp8-abliterated:/models/target:ro" \
  -v "$QWEN4_HOME/models/dflash2:/models/draft:ro" \
  -v "$QWEN4_HOME/sglang-cache:/root/.cache" \
  -v "$ASTRA_ADAPTER_DIR:$ASTRA_ADAPTER_DIR:ro" \
  -v "$SONGE_DATA_DIR:$SONGE_DATA_DIR:ro" \
  -v "$LORA_OVERLAY:/opt/qwen4-lora-overlay:ro" \
  -e PYTHONPATH=/opt/qwen4-lora-overlay -e HF_HUB_OFFLINE=1 \
  -e SGLANG_ADMIN_API_KEY -e SGLANG_ENABLE_LORA_DUAL_GRAPH=1 \
  -e TORCH_CUDA_ARCH_LIST=12.1a -e FLASHINFER_CUDA_ARCH_LIST=12.1a -e CUTE_DSL_ARCH=sm_121a \
  --entrypoint python3 \
  lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd \
  -m sglang.launch_server --model-path /models/target --served-model-name qwen4-fp8-abliterated \
  --host 0.0.0.0 --port 8000 --trust-remote-code --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --context-length 262144 --mem-fraction-static "$MEM_FRACTION" --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --chunked-prefill-size 8192 --max-running-requests 4 --random-seed 42 \
  --speculative-algorithm DFLASH --speculative-draft-model-path /models/draft \
  --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification --enable-cache-report --mamba-track-interval 1024 \
  --enable-linear-replayssm-spec --no-ple-offload-embedding --kv-cache-dtype bf16 \
  --cuda-graph-max-bs-decode 4 --enable-lora --lora-backend triton_v2 --max-lora-rank 16 \
  --max-loaded-loras 3 --max-loras-per-batch 1 --lora-paths "astra-ft=$ASTRA_ADAPTER_DIR"
