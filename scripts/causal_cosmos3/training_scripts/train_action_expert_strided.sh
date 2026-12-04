#!/usr/bin/env bash
# Launch causal Cosmos3 Case 2 (strided 3-expert MoT, half-layer/half-width, random init) action training.
# Usage: bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh [training CLI overrides]
# Pretraining:  DIT_CONFIG=configs/dit/pretraining/causal_cosmos3_edge_action_frame.yaml DATA_CONFIG=configs/data/pretraining/action_datasets.yaml bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Posttraining: DIT_CONFIG=configs/dit/posttraining/causal_cosmos3_edge_action_frame.yaml DATA_CONFIG=configs/data/posttraining/robotwin.yaml MODEL_PATH=/path/to/Cosmos3-WAM bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$REPO_ROOT"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a VIDEO_DEVICES <<< "$ASCEND_RT_VISIBLE_DEVICES"
export NPROC_PER_NODE="${NPROC_PER_NODE:-${#VIDEO_DEVICES[@]}}"
export NNODES="${NNODES:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-offline}"

DIT_CONFIG="${DIT_CONFIG:-configs/dit/causal_cosmos3_edge_action_frame.yaml}"
MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/public/ckpts/Cosmos/Cosmos3-Edge}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/frame_datasets.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_cosmos3_action_expert_strided}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
mkdir -p "$WANDB_DIR"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-$NPROC_PER_NODE}"

exec bash "$REPO_ROOT/train.sh" tasks/train_causal_cosmos3.py \
    "$DIT_CONFIG" \
    --model.model_path "$MODEL_PATH" \
    --data.train_path "$DATA_CONFIG" \
    --model.model_config '{"action_expert_mode": "strided"}' \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "$@"
