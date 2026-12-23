#!/usr/bin/env bash
# Serve real-observation Policy/IDM inference in an activated accelerator environment.
# Usage: bash scripts/causal_cosmos3/inference_scripts/serve_action.sh \
#   --checkpoint /path/to/run/checkpoints/global_step_17184/hf_ckpt \
#   --config /path/to/matched_server.yaml
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

PYTHON_BIN="${PYTHON_BIN:-python}"
SERVER_CONFIG="${SERVER_CONFIG:-$REPO_ROOT/configs/server/causal_cosmos3_server.yaml}"

exec "$PYTHON_BIN" -m tasks.client_server.server.server --config "$SERVER_CONFIG" "$@"
