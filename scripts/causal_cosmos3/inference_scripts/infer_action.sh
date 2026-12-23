#!/usr/bin/env bash
# Run single-NPU policy rollout in an activated torch_npu/CANN environment.
# Usage:
#   bash scripts/causal_cosmos3/inference_scripts/infer_action.sh \
#     --config /path/to/matched_inference.yaml \
#     --checkpoint /path/to/training_run/checkpoints/global_step_17184/hf_ckpt \
#     --dataset /path/to/lerobot_v3 --episode 2 --start 0 \
#     --prompt "Task instruction" --output outputs/rollout_episode2
# For an initial observation NPZ, replace --dataset/--episode/--start with
# --input-npz /path/to/initial_observation.npz --fps 30.
# Export DCP first and place the matching model_assets/config.json in the weights directory.
# Relative paths resolve from the caller's working directory.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false

PYTHON_BIN="${PYTHON_BIN:-python}"
# The default config contains legacy POC assets; match it to the training run.
INFERENCE_CONFIG="${INFERENCE_CONFIG:-$REPO_ROOT/configs/infer/causal_cosmos3.yaml}"
# 128 = 4 blocks * 32 action steps for the current frame-wise recipe.
# This is a rollout horizon, not a model limit; override for other training runs.
MAX_ACTIONS="${MAX_ACTIONS:-128}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_cosmos3_rollout}"

exec "$PYTHON_BIN" "$REPO_ROOT/tasks/infer/infer_causal_cosmos3.py" \
    --config "$INFERENCE_CONFIG" \
    --mode rollout --task policy \
    --max-actions "$MAX_ACTIONS" \
    --output "$OUTPUT_DIR" \
    "$@"
