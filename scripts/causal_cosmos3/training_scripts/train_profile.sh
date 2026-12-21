#!/usr/bin/env bash
# Usage: bash scripts/causal_cosmos3/training_scripts/train_profile.sh [training CLI overrides]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
cd "$REPO_ROOT"

# 初始化conda环境
CONDA_HOME="/efs-mi-east4-1/apps/miniconda3"
source "$CONDA_HOME/etc/profile.d/conda.sh"
conda activate causal-wam

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NPROC_PER_NODE="$MA_NUM_GPUS"
export NNODES="$MA_NUM_HOSTS"
export NODE_RANK="$VC_TASK_INDEX"          # 当前机器序号 VC_TASK_INDEX
export MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"  # 主节点(Rank 0)的内网IP
export MASTER_PORT="${MASTER_PORT:-50012}"
export ASCEND_LAUNCH_BLOCKING=0
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# 补充torchcodec需要的库
export PYTHON_BIN=$CONDA_PREFIX/bin/python
export pybind11_DIR=$($PYTHON_BIN -m pybind11 --cmakedir)
export FFMPEG_ROOT=$CONDA_PREFIX
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig
export CMAKE_PREFIX_PATH=$CONDA_PREFIX
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 建议增加 NCCL 调试日志和网卡指定（如果有多网卡环境）
export HCCL_DEBUG=INFO
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_ASYNC_ERROR_HANDLING=0
export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
export LOG_TIME=$(date +"%Y%m%d_%H%M%S")

CONFIG_FILE="${CONFIG_FILE:-configs/dit/pretraining/causal_cosmos3_edge_action_28l_2048_profiling.yaml}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/pretraining/sampling_groups_15k.yaml}"

MODEL_PATH="${MODEL_PATH:-/efs-mi-east4-1/Embodied-AI/ckpts/Cosmos3/Cosmos3-Edge}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/v1230-causal-wam-15k-profiling-v2}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
NODE_DIR="$(realpath -m -- "$OUTPUT_DIR/node_$NODE_RANK")"
mkdir -p "$WANDB_DIR" "$NODE_DIR"
export OOM_SNAPSHOT_PATH="$NODE_DIR"
export ASCEND_PROCESS_LOG_PATH="$NODE_DIR"
export VEOMNI_LOG_FILE="$NODE_DIR/train.log"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-$NPROC_PER_NODE}"

exec bash "$REPO_ROOT/train.sh" --log-dir="$NODE_DIR/torchrun" cosmos3_ascend_profile.py \
    "$CONFIG_FILE" \
    --model.model_path "$MODEL_PATH" \
    --data.train_path "$DATA_CONFIG" \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "$@"
