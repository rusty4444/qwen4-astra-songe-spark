#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Local checks only; never starts containers or prints secrets.
set -euo pipefail
: "${QWEN4_HOME:?set QWEN4_HOME explicitly}"
: "${SONGE_DATA_DIR:?set SONGE_DATA_DIR explicitly}"
: "${ASTRA_ADAPTER_DIR:?set ASTRA_ADAPTER_DIR explicitly}"
: "${LORA_OVERLAY:?set LORA_OVERLAY explicitly}"
require_file() {
  if [[ ! -s "$1" ]]; then
    printf 'Missing or empty prerequisite: %s\n' "$1" >&2
    exit 1
  fi
}
for path in \
  "$QWEN4_HOME/models/qwen4-fp8-abliterated/config.json" \
  "$QWEN4_HOME/models/dflash2/config.json" \
  "$QWEN4_HOME/recipe/launch/memguard.sh" \
  "$ASTRA_ADAPTER_DIR/adapter_model.safetensors" \
  "$ASTRA_ADAPTER_DIR/adapter_config.json" \
  "$LORA_OVERLAY/sitecustomize.py" \
  "$LORA_OVERLAY/qwen4_lora_geometry.py" \
  "$SONGE_DATA_DIR/upstream-admin-key"; do
  require_file "$path"
done
bash -n "$QWEN4_HOME/recipe/launch/memguard.sh"
printf 'Local files present; provenance, guard effectiveness and GPU execution NOT verified.\n'
