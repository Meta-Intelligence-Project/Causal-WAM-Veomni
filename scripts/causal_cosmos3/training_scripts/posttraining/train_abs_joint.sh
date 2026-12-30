#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
cd "$REPO_ROOT"

# 集群配置
export NPROC_PER_NODE="${NPROC_PER_NODE:-${MA_NUM_GPUS:-8}}"
export NNODES="${NNODES:-${MA_NUM_HOSTS:-1}}"
export NODE_RANK="${NODE_RANK:-${VC_TASK_INDEX:-0}}"
export MASTER_ADDR="${MASTER_ADDR:-${VC_WORKER_HOSTS:-127.0.0.1}}"
export MASTER_ADDR="${MASTER_ADDR%%,*}"
export MASTER_PORT="${MASTER_PORT:-50012}"
export ASCEND_LAUNCH_BLOCKING="${ASCEND_LAUNCH_BLOCKING:-0}"

# HCCL 调试及超时配置
export HCCL_DEBUG=INFO
export HCCL_EXEC_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_ASYNC_ERROR_HANDLING=0
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
export ASCEND_HOME_PATH="/usr/local/Ascend/ascend-toolkit/latest"
export LOG_TIME="$(date +'%Y%m%d_%H%M%S')"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=offline
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

CONFIG_FILE="${CONFIG_FILE:-configs/dit/posttraining/causal_cosmos3_edge_action_frame.yaml}"
DATA_CONFIG="${DATA_CONFIG:-configs/data/posttraining/robotwin_absolute_joint.yaml}"

MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/public/ckpts/BaseModel/1215/posttraining_init_120k_step}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/v1230-abs-joint-c2r-posttrain-v0}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_DIR}"
export VEOMNI_LOG_FILE="${VEOMNI_LOG_FILE:-$OUTPUT_DIR/train_${LOG_TIME}_node${NODE_RANK}.log}"
mkdir -p "$WANDB_DIR" "$(dirname -- "$VEOMNI_LOG_FILE")"
DP_SHARD_SIZE="${DP_SHARD_SIZE:-$NPROC_PER_NODE}"

# 与 IDM 一致，激活 Conda 后再加载 CANN 环境。
CONDA_HOME="${CONDA_HOME:-/mnt/sfs_turbo/public/apps/miniforge3}"
CONDA_ENV="${CONDA_ENV:-causal-wam}"
set +u
source "$CONDA_HOME/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
source "${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
set -u
unset TORCH_DEVICE_BACKEND_AUTOLOAD

# 补充 Python、TorchCodec 和编译依赖。
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
export PYTHON="$PYTHON_BIN"
export pybind11_DIR="$("$PYTHON_BIN" -m pybind11 --cmakedir)"
export FFMPEG_ROOT="$CONDA_PREFIX"
export PKG_CONFIG_PATH="$CONDA_PREFIX/lib/pkgconfig"
export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="${TMPDIR:-/tmp}"
mkdir -p "$TMPDIR"

exec bash "$REPO_ROOT/train.sh" tasks/train_causal_cosmos3.py \
    "$CONFIG_FILE" \
    --model.model_path "$MODEL_PATH" \
    --data.train_path "$DATA_CONFIG" \
    --model.accelerator.dp_shard_size "$DP_SHARD_SIZE" \
    --train.checkpoint.output_dir "$OUTPUT_DIR" \
    "$@"
