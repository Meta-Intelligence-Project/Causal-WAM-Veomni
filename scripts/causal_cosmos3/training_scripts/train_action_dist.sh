#!/usr/bin/env bash

# 云道多机 NPU Action 训练：平台在每个节点各执行一次本脚本。
# Usage: bash scripts/causal_cosmos3/training_scripts/train_action_dist.sh [VeOmni CLI overrides]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$REPO_ROOT"

# 云道以 GPU 字段名提供 NPU 资源数；显式设置的 torchrun 变量优先。
export NPROC_PER_NODE="${NPROC_PER_NODE:-${MA_NUM_GPUS:?Set MA_NUM_GPUS or NPROC_PER_NODE}}"
export NNODES="${NNODES:-${MA_NUM_HOSTS:?Set MA_NUM_HOSTS or NNODES}}"
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:?Set VC_TASK_INDEX or NODE_RANK}}"
WORKER_HOSTS="${VC_WORKER_HOSTS:-}"
export MASTER_ADDR="${MASTER_ADDR:-${WORKER_HOSTS%%,*}}"
: "${MASTER_ADDR:?Set VC_WORKER_HOSTS or MASTER_ADDR}"
export MASTER_PORT="${MASTER_PORT:-50012}"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-8}"

# Optional source-YAML override; explicit CLI arguments below take precedence.
EPISODE_ARGS=()
if [[ -n "${TRAIN_EPISODE_FRACTION:-}" ]]; then
    EPISODE_ARGS=(--data.train_episode_fraction "$TRAIN_EPISODE_FRACTION")
fi

# 直接使用指定环境的 Python；可通过 PYTHON_BIN 覆盖，无需激活 conda。
PYTHON_BIN="${PYTHON_BIN:-/mnt/sfs_turbo/public/apps/miniforge3/envs/infer-wam-veomni/bin/python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE=offline

TRAIN_CONFIG="${TRAIN_CONFIG:-configs/dit/causal_cosmos3_edge_action.yaml}"
MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/public/ckpts/BaseModel/0930/Veomni_Subtasks}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/action_datasets.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/pick_up_cable_finetune_full}"

export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$WANDB_DIR" "$LOG_DIR"

echo "Launching node $NODE_RANK/$NNODES: $NPROC_PER_NODE NPUs, shard size $DP_SHARD_SIZE, master $MASTER_ADDR:$MASTER_PORT"
"$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --rdzv_backend=static \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$REPO_ROOT/tasks/train_causal_cosmos3.py" "$TRAIN_CONFIG" \
    --model.model_path "$MODEL_PATH" \
    --data.train_path "$DATA_CONFIG" \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "${EPISODE_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_DIR/train_node_${NODE_RANK}.log"
