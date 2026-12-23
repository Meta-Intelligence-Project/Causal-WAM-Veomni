#!/usr/bin/env bash
# 修改下面的默认值后，运行 bash scripts/causal_cosmos3/stats_scripts/compute_action_stats.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ==================== 常用配置 ====================
# 直接运行时修改下面两行。每次只计算一个 source。
DEFAULT_INPUT="/path/to/train.json"                       # 训练清单、数据目录或通配符
DEFAULT_WINDOW_INDEX="meta/unified_train_index.jsonl"      # G6 使用此索引，EgoSuite 等整集数据改为 ""

# 每个 root 在内存中独立计算，只写入自己的 meta/causal_action_stats.json。
# 多个 root 的内存占用会叠加，大数据集可调低 WORKERS。
BLOCK="${BLOCK:-32}"                       # 每个 action chunk 的步数，与训练配置保持一致
WORKERS="${WORKERS:-32}"                   # 同时处理多少个 root
QUANTILE_WORKERS="${QUANTILE_WORKERS:-4}"  # 每个 root 并行计算统计量的线程数

RESUME="${RESUME:-1}"                      # 1 复用匹配的结果，0 强制重算

# 优先使用 PYTHON_BIN 或已激活的环境，否则尝试使用共享环境。
SHARED_PYTHON="/mnt/sfs_turbo/public/apps/miniforge3/envs/causal-wam-veomni/bin/python"

# ==================== 启动逻辑 ====================
if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -x "$SHARED_PYTHON" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$SHARED_PYTHON}"
fi
PYTHON_BIN="${PYTHON_BIN:-python}"

# 外部指定输入时沿用原有用法，窗口索引由环境变量或命令行单独指定。
if [[ -n "${INPUT:-}" ]]; then
    set -- "$INPUT" "$@"
elif (( $# == 0 )); then
    set -- "$DEFAULT_INPUT"
    EPISODE_WINDOW_INDEX="${EPISODE_WINDOW_INDEX-$DEFAULT_WINDOW_INDEX}"
fi

# 避免每个进程再启动额外的 BLAS 线程。
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

args=(
    --block "$BLOCK"
    --workers "$WORKERS"
    --quantile-workers "$QUANTILE_WORKERS"
)

if [[ -n "${EPISODE_WINDOW_INDEX:-}" ]]; then
    args+=(--episode-window-index "$EPISODE_WINDOW_INDEX")
fi
if [[ "$RESUME" == 1 ]]; then
    args+=(--resume)
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/compute_action_stats.py" "${args[@]}" "$@"
