#!/usr/bin/env bash

# 云道多机 8 卡 910B NPU 4 步轨迹蒸馏：平台在每个节点各执行一次本脚本。
# Usage: bash scripts/causal_cosmos3/training_scripts/distill_action_dist.sh [VeOmni CLI overrides]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$REPO_ROOT"

export NPROC_PER_NODE="${NPROC_PER_NODE:-${MA_NUM_GPUS:?Set MA_NUM_GPUS or NPROC_PER_NODE}}"
export NNODES="${NNODES:-${MA_NUM_HOSTS:?Set MA_NUM_HOSTS or NNODES}}"
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:?Set VC_TASK_INDEX or NODE_RANK}}"
WORKER_HOSTS="${VC_WORKER_HOSTS:-}"
export MASTER_ADDR="${MASTER_ADDR:-${WORKER_HOSTS%%,*}}"
: "${MASTER_ADDR:?Set VC_WORKER_HOSTS or MASTER_ADDR}"
export MASTER_PORT="${MASTER_PORT:-50012}"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-8}"

PYTHON_BIN="${PYTHON_BIN:-/mnt/sfs_turbo/public/apps/miniforge3/envs/infer-wam-veomni/bin/python}"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE=offline

TRAIN_CONFIG="${TRAIN_CONFIG:-configs/dit/posttraining/causal_cosmos3_edge_action_frame_distill_4step.yaml}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/outputs/posttrain/1230poc_posttrain_action_prefix_1222/hf_ckpt_step_2018}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/action_datasets.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/distill/1230poc_posttrain_action_prefix_1222_distill_from_step2018}"

# 当 MODEL_PATH 为独立 hf_ckpt 目录（不含 text_tokenizer/ 和 vae/）时，可通过以下变量指定基础资源路径。
EXTRA_ARGS=()
if [[ -n "${TOKENIZER_PATH:-}" ]]; then
    EXTRA_ARGS+=(--model.tokenizer_path "$TOKENIZER_PATH")
fi
if [[ -n "${VAE_PATH:-}" ]]; then
    EXTRA_ARGS+=(--model.condition_model_cfg.vae_path "$VAE_PATH")
fi
if [[ -n "${TEACHER_MODEL_PATH:-}" ]]; then
    EXTRA_ARGS+=(--distill.teacher_model_path "$TEACHER_MODEL_PATH")
fi

export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
LOG_DIR="$OUTPUT_DIR/logs"
mkdir -p "$WANDB_DIR" "$LOG_DIR"

echo "Launching 4-step distillation node $NODE_RANK/$NNODES: $NPROC_PER_NODE NPUs, shard size $DP_SHARD_SIZE, master $MASTER_ADDR:$MASTER_PORT"
"$PYTHON_BIN" -m torch.distributed.run \
    --nnodes="$NNODES" \
    --nproc_per_node="$NPROC_PER_NODE" \
    --node_rank="$NODE_RANK" \
    --rdzv_backend=static \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$REPO_ROOT/tasks/distill_causal_cosmos3.py" "$TRAIN_CONFIG" \
    --model.model_path "$MODEL_PATH" \
    --data.train_path "$DATA_CONFIG" \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "${EXTRA_ARGS[@]}" \
    "$@" 2>&1 | tee -a "$LOG_DIR/distill_node_${NODE_RANK}.log"
