#!/usr/bin/env bash
# 一键启动 Causal-WAM-Veomni 纯视频批量 Rollout（产出 Xi Bench 格式目录 NNNN/video.mp4）
# 示例（双卡 0,4 跑 custom40，默认加载 1128_30000 + shift=3.0 + addsteer scale=1.5 + latent_feedback）：
#   bash scripts/causal_cosmos3/run_xi_bench_video.sh \
#     --suite custom40 --npus 0,4 \
#     --output-root /mnt/sfs_turbo/guzhai/outputs/xi_bench/vid_1128_lat_s3_add1p5_custom40
set -eo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
VEOMNI_ENV="${VEOMNI_ENV:-/mnt/sfs_turbo/public/apps/miniforge3/envs/causal-wam-veomni}"
CONDA_HOME="${CONDA_HOME:-/mnt/sfs_turbo/public/apps/miniforge3}"
ASCEND_ENV="${ASCEND_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
STDCPP_SO="${STDCPP_SO:-/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/lib/libstdc++.so.6}"

# 清理外部宿主环境残留的 Python 3.13 LD_LIBRARY_PATH，避免 libtorch_python 符号冲突
unset LD_LIBRARY_PATH
source "$ASCEND_ENV"
if [[ -f "$VEOMNI_ENV/bin/activate" ]]; then
  source "$VEOMNI_ENV/bin/activate"
else
  source "$CONDA_HOME/etc/profile.d/conda.sh"
  conda activate "$VEOMNI_ENV"
fi
if [[ "${USE_STDCPP_PRELOAD:-0}" == "1" && -f "$STDCPP_SO" ]]; then
  export LD_PRELOAD="$STDCPP_SO${LD_PRELOAD:+:$LD_PRELOAD}"
fi
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

exec python -u "$REPO_ROOT/scripts/causal_cosmos3/rollout_xi_bench_video.py" "$@"
