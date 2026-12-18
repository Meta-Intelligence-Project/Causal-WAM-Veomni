#!/usr/bin/env bash
# 运行 bash scripts/causal_cosmos3/stats_scripts/merge_action_stats.sh
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# ==================== 常用配置 ====================
# 与计算脚本使用同一个 source 的训练清单、数据目录或通配符。
DEFAULT_INPUT="/path/to/train.json"

# 留空时，多个 root 写入共同父目录，单个 root 写入自己的 meta 目录。
# 默认文件名为 merged_action_stats.json，也可以直接指定完整的输出文件路径。
OUTPUT="${OUTPUT:-}"

SHARED_PYTHON="/mnt/sfs_turbo/public/apps/miniforge3/envs/causal-wam-veomni/bin/python"

# ==================== 启动逻辑 ====================
if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -x "$SHARED_PYTHON" ]]; then
    PYTHON_BIN="${PYTHON_BIN:-$SHARED_PYTHON}"
fi

if [[ -n "${INPUT:-}" ]]; then
    set -- "$INPUT" "$@"
elif (( $# == 0 )); then
    set -- "$DEFAULT_INPUT"
fi
if [[ -n "$OUTPUT" ]]; then
    set -- --output "$OUTPUT" "$@"
fi

exec "${PYTHON_BIN:-python}" "$SCRIPT_DIR/merge_action_stats.py" "$@"
