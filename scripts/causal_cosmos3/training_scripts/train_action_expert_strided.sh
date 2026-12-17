#!/usr/bin/env bash
# Launch causal Cosmos3 Case 2 (strided 3-expert MoT, half-layer/half-width, random init) action training.
# Usage: bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh [training CLI overrides]
# Pretraining (Cosmos3-Edge -> Case 2):
#   DIT_CONFIG=configs/dit/pretraining/causal_cosmos3_edge_action_frame.yaml DATA_CONFIG=configs/data/pretraining/action_datasets.yaml bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Posttraining (Case 2 WAM -> Case 2, inherit all 1024-wide action/state weights):
#   DIT_CONFIG=configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_all_image_augmentation.yaml DATA_CONFIG=configs/data/posttraining/robotwin_all.yaml MODEL_PATH=/path/to/Case2-WAM bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Posttraining (480 continuation, warm-start from 256 Case 2 WAM; set DATA_CONFIG to your 480 data YAML or edit robotwin_all_480.yaml):
#   DIT_CONFIG=configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_all_image_augmentation_480.yaml DATA_CONFIG=configs/data/posttraining/robotwin_all_480.yaml MODEL_PATH=/path/to/Case2-WAM-256 bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Posttraining (shared WAM -> Case 2, skip 2048-wide action/state heads and re-init at 1024 width):
#   FROM_SHARED_WAM=1 DIT_CONFIG=configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_all_image_augmentation.yaml DATA_CONFIG=configs/data/posttraining/robotwin_all.yaml MODEL_PATH=/path/to/Shared-WAM bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Posttraining (full Case 1 WAM -> Case 2, skip all 2048-wide *action*/state_* weights including layers.*.*action* and norm_moe_action, re-init 1024-wide strided expert, and verify all Video GEN/UND weights load):
#   FROM_FULL_WAM=1 DIT_CONFIG=configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_all_image_augmentation.yaml DATA_CONFIG=configs/data/posttraining/robotwin_all.yaml MODEL_PATH=/path/to/Full-WAM bash scripts/causal_cosmos3/training_scripts/train_action_expert_strided.sh
# Backup / C2R posttraining DIT_CONFIG choices:
#   - RoboTwin ALL backup (mild color_jitter): configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_all_color_jitter.yaml
#   - Clean-to-Random (heavy C2R augmentation): configs/dit/posttraining/causal_cosmos3_edge_action_frame_robotwin_c2r.yaml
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
DATA_CONFIG="${DATA_CONFIG:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/causal_cosmos3_action_expert_strided}"
FROM_SHARED_WAM="${FROM_SHARED_WAM:-0}"
FROM_FULL_WAM="${FROM_FULL_WAM:-0}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
mkdir -p "$WANDB_DIR"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-$NPROC_PER_NODE}"

DATA_ARGS=()
if [[ -n "$DATA_CONFIG" ]]; then
    DATA_ARGS=(--data.train_path "$DATA_CONFIG")
fi

if [[ "$FROM_SHARED_WAM" == "1" || "$FROM_FULL_WAM" == "1" ]]; then
    MODEL_CONFIG='{"action_expert_mode": "strided", "weight_loading": {"skip_patterns": ["audio_*", "*action*", "state_*"], "initialize_missing_patterns": ["*action*", "state_*"]}}'
else
    MODEL_CONFIG='{"action_expert_mode": "strided"}'
fi

exec bash "$REPO_ROOT/train.sh" tasks/train_causal_cosmos3.py \
    "$DIT_CONFIG" \
    --model.model_path "$MODEL_PATH" \
    "${DATA_ARGS[@]}" \
    --model.model_config "$MODEL_CONFIG" \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "$@"
