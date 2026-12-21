#!/usr/bin/env bash
# 48 台机器各执行一次，调度器提供 NODE_RANK、MASTER_ADDR 和 MASTER_PORT。
# PROFILE_RUN_ID=probe_01 bash scripts/causal_cosmos3/training_scripts/train_profile.sh
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

TRAIN_CONFIG="${TRAIN_CONFIG:-configs/dit/pretraining/causal_cosmos3_edge_action_28l_1024_profiling.yaml}"
MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/public/ckpts/Cosmos/Cosmos3-Edge}"
export PROFILE_RUN_ID="${PROFILE_RUN_ID:-${SLURM_JOB_ID:-profile_01}}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/cosmos3_profiles/$PROFILE_RUN_ID}"
export OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"
export WANDB_DIR="$OUTPUT_DIR"
export WANDB_MODE="${WANDB_MODE:-offline}"
unset ASCEND_LAUNCH_BLOCKING PROF_CONFIG_PATH WANDB_RUN_ID WANDB_RESUME

NNODES="${NNODES:-48}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ $NNODES != 1 && ${1:-} != --dry-run ]]; then
    : "${NODE_RANK:?请设置节点编号}" "${MASTER_ADDR:?请设置主节点地址}"
fi
export NODE_RANK="${NODE_RANK:-0}"
node_dir="$OUTPUT_DIR/node_$NODE_RANK"

# 共享输出目录下按节点区分日志，避免不同机器互相覆盖。
export OOM_SNAPSHOT_PATH="$node_dir"
export ASCEND_PROCESS_LOG_PATH="$node_dir"
export TOKENIZERS_PARALLELISM=false TORCH_NCCL_AVOID_RECORD_STREAMS=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
cmd=(torchrun --nnodes="$NNODES" --nproc-per-node="$NPROC_PER_NODE" --node-rank="$NODE_RANK"
    --master-addr="${MASTER_ADDR:-127.0.0.1}" --master-port="${MASTER_PORT:-12345}"
    --log-dir="$node_dir/torchrun" cosmos3_ascend_profile.py "$TRAIN_CONFIG" --model.model_path "$MODEL_PATH"
    --train.checkpoint.output_dir "$OUTPUT_DIR")
if [[ -n ${DATA_CONFIG:-} ]]; then cmd+=(--data.train_path "$DATA_CONFIG"); fi
if [[ ${1:-} == --dry-run ]]; then
    printf '%q ' "${cmd[@]}" "${@:2}"
    printf '\n'
    exit 0
fi
mkdir -p "$OUTPUT_DIR"
if ! mkdir "$node_dir"; then
    echo "无法新建 $node_dir，请检查 OUTPUT_DIR 是否已用于其他运行" >&2
    exit 2
fi
"${cmd[@]}" "$@" 2>&1 | tee "$node_dir/train.log"
