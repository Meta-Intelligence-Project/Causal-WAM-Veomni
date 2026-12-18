# Causal Cosmos3 在线推理服务（Server）使用指南

本目录提供基于 WebSocket + NumPy-aware MessagePack（协议 `cosmos-causal-action-v2`）的在线 Policy 推理服务端，核心代码位于：

- 服务入口：`tasks/client_server/server/server.py`
- 会话与滑窗状态：`tasks/client_server/server/session.py`
- 动作/状态适配器：`tasks/client_server/server/adapter.py`
- 启动脚本：`scripts/causal_cosmos3/inference_scripts/serve_action.sh`
- 示例配置：`configs/server/causal_cosmos3_server.yaml`

---

## 1. 架构与核心特性

- **滑窗 RGB 环形缓冲（无 128 步硬重置）**：维护容量为 `(max_blocks - 1) * actions_per_block + 1`（默认 `max_blocks=4, actions_per_block=32`，即 `97` 帧）的拼接视角 RGB 环形缓冲；每次推理按 `video_stride`（默认 `4`）取出历史块做全窗口无状态 VAE 重编码与非 KV Transformer 采样。
- **可配置闭环重规划步长（`--receding-horizon`）**：支持设置每次请求执行的动作步数 `1..actions_per_block`（默认 `32`，常用 `32 / 16 / 8`），在单次仍采样完整 32 步动作块的前提下实现更高频的视觉/状态闭环反馈。
- **多格式权重加载**：`--checkpoint` 同时支持 VeOmni DCP 目录（如 `RUN/checkpoints/global_step_N`）和导出的 `safetensors` 目录（含单文件 `model.safetensors` 或分片 `model.safetensors.index.json`）。
- **单活跃客户端独占**：每个 server 进程通过互斥锁服务 1 个活跃客户端连接；第二个并发连接会被立即关闭并返回 WebSocket close code `1013`。

---

## 2. 环境与依赖

在推理环境中安装传输层依赖（见 `tasks/client_server/requirements.txt`）：

```bash
pip install -r tasks/client_server/requirements.txt
# 包含: numpy>=1.24, msgpack>=1.0,<2, websockets>=15,<17
```

注意事项：
- 服务必须以**单进程**启动（`server.py` 会校验 `WORLD_SIZE == 1`，禁止使用 `torchrun` 多进程启动）。
- 若宿主机存在多个 Python / Conda 环境，请确认激活对应推理环境，避免 `LD_LIBRARY_PATH` 中混入其他环境的 `libtorch_python.so`。

---

## 3. 启动单个 Server

在仓库根目录执行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
bash scripts/causal_cosmos3/inference_scripts/serve_action.sh \
  --config configs/server/causal_cosmos3_server.yaml \
  --checkpoint /path/to/checkpoint_dir \
  --statistics /path/to/training_action_stats.json \
  --device npu:0 \
  --host 0.0.0.0 \
  --port 8000 \
  --receding-horizon 16 \
  --resolution 256 \
  --shift 1.0  # 480 模型改传 --resolution 480（可对比 --shift 1.0 / 3.0 / 5.0）
```

也可直接通过 Python 模块启动（需确保 `PYTHONPATH` 包含仓库根目录）：

```bash
PYTHONPATH=. python -m tasks.client_server.server.server \
  --config configs/server/causal_cosmos3_server.yaml \
  --checkpoint /path/to/checkpoint_dir \
  --statistics /path/to/training_action_stats.json \
  --device npu:0 \
  --host 0.0.0.0 \
  --port 8000 \
  --receding-horizon 16 \
  --resolution 256 \
  --shift 1.0
```

当终端打印如下日志时，表示权重加载完毕并开始监听请求：

```text
Causal inference listening on ws://0.0.0.0:8000
```

### 常用命令行参数

命令行参数会覆盖 `--config` YAML 中的同名配置（完整定义见 `tasks/client_server/server/server.py`）：

| 参数 | 必填 | 默认值 / 配置来源 | 说明 |
|---|---|---|---|
| `--config` | 否 | `configs/server/causal_cosmos3_server.yaml` | 基础服务配置 YAML |
| `--checkpoint` | 是 | - | VeOmni DCP 目录或导出的 `safetensors` 目录 |
| `--statistics` | 推荐显式指定 | YAML `statistics` | **必须与训练所用统计文件一致**（校验 `min_max` / `q01_q99` 与掩码覆盖） |
| `--model-config` | 否 | 自动解析 | 显式覆盖训练 `config.json` 路径 |
| `--adapter-config` | 否 | 由统计文件 `provenance` 推导 | JSON 文件，显式指定 55 维 `state_mask` / `action_mask` 及可选 arm DOF |
| `--device` | 否 | YAML `device`（示例 `npu:0`） | 推理设备 |
| `--dtype` | 否 | YAML `dtype`（`bfloat16`） | 可选 `float32` / `bfloat16` / `float16` |
| `--attention-backend` | 否 | YAML `attention_backend`（`npu_tnd`） | 可选 `dense` / `grouped` / `npu_tnd` |
| `--host` | 否 | `0.0.0.0` | 监听地址 |
| `--port` | 否 | `8000` | 监听端口 |
| `--max-blocks` | 否 | YAML `max_blocks`（`4`） | 滑窗最大块数，需匹配训练时的 `candidates.max_blocks` |
| `--receding-horizon` | 否 | YAML `receding_horizon`（默认 `actions_per_block=32`） | 每次推理要求客户端执行的步数（`1..actions_per_block`） |
| `--fps` | 否 | YAML `fps`（`30.0`） | 与训练对齐的控制频率（video subsampling 前） |
| `--resolution` | 否 | YAML `source.resolution`（`'256'`） | 输入分辨率桶（`'256'` 或 `'480'`），需与训练分辨率一致 |
| `--steps` | 否 | YAML `sampling.steps`（`20`） | 扩散去噪步数 |
| `--shift` | 否 | YAML `sampling.shift`（`1.0`） | Flow-Matching UniPC 去噪时间步偏移（须为正数）；`256` 模型默认 `1.0`，`480` 模型（训练 `shift=5`）可先用 `1.0` 或尝试 `3.0` / `5.0` 对比 |
| `--seed` | 否 | YAML `sampling.seed`（`42`） | 随机种子 |

#### 480 分辨率启动与 `shift` 说明

- **切换到 480 模型**：无需复制 YAML，启动时直接在命令行追加 `--resolution 480` 即可覆盖默认的 `'256'`（或修改 `configs/server/causal_cosmos3_server.yaml` 中的 `source.resolution`）。
- **`--shift` 设置与作用**：推理端支持直接传 `--shift <值>`（或修改 `causal_cosmos3_server.yaml` 中的 `sampling.shift`）。`shift` 按 $\sigma' = \frac{s \cdot t}{1 + (s - 1)t}$ 重映射 UniPC 采样时间步，`shift > 1` 会把更多去噪步分配到高噪声区间（`480` 训练时噪声偏移为 `5`）；动作策略在 `shift=1.0` 下通常也能稳定执行，建议先测默认 `1.0`，再视需要 A/B 对比 `--shift 3.0` / `--shift 5.0`。
- **480 并发提示**：`480` 下单进程显存与单次去噪耗时明显增大，910B3（64 GB）建议单卡最多并发 1–2 个 server 进程。

---

## 4. 推理服务地址与客户端连接

服务基于 **WebSocket（`ws://`）**：

- **同机客户端**：
  ```text
  ws://127.0.0.1:8000
  ```
- **局域网 / 跨机客户端**：
  ```text
  ws://<宿主机IP>:8000
  ```
  - 可在服务端机器运行 `hostname -I` 查看本机 IP。
  - 若运行在 `--network host` 容器内，容器监听端口直接对应宿主机端口，无需额外 `-p` 端口映射。
- **跨网段 / 有防火墙限制**：在客户端机器通过 SSH 端口转发后连接本地 `ws://127.0.0.1:8000`：
  ```bash
  ssh -N -L 8000:127.0.0.1:8000 <user>@<宿主机IP>
  ```
- **独占机制**：同一端口同时只服务 1 个活跃客户端连接；若前一个连接尚未断开，新连接会被关闭并返回 `1013`（`An inference client is already connected`）。客户端断开时，服务端会自动重置当前 session 与录像状态。

---

## 5. 开启多个 Server（多卡并行）

由于单进程一次只能服务 1 个客户端，需要并发评测或服务多路客户端时，按 **“1 张卡 + 1 个独立端口 = 1 个 server 进程”** 的方式启动多个实例。

示例：在 NPU `0..3` 上启动端口 `8000..8003`（`nohup ... &` 只代表后台进程已投递，脚本会轮询进程存活与 `Causal inference listening` 日志，并在失败时打印日志尾部定位原因）：

```bash
CKPT=/path/to/checkpoint_dir
STATS=/path/to/training_action_stats.json
RESOLUTION=256   # 256 或 480（需与训练分辨率一致）
SHIFT=1.0        # 256 默认 1.0；480 可先用 1.0 或尝试 3.0 / 5.0
RECEDING_HORIZON=16
BASE_PORT=8000
LOG_DIR=./server_logs
STARTUP_TIMEOUT=300
mkdir -p "$LOG_DIR"

CARDS=(0 1 2 3)
PORTS=()
PIDS=()
LOGS=()
STATES=()

for i in "${!CARDS[@]}"; do
  idx="${CARDS[$i]}"
  port=$((BASE_PORT + idx))
  log_file="$LOG_DIR/server_npu${idx}_p${port}.log"
  ASCEND_RT_VISIBLE_DEVICES=$idx \
  nohup bash scripts/causal_cosmos3/inference_scripts/serve_action.sh \
    --config configs/server/causal_cosmos3_server.yaml \
    --checkpoint "$CKPT" \
    --statistics "$STATS" \
    --device npu:0 \
    --host 0.0.0.0 \
    --port "$port" \
    --receding-horizon "$RECEDING_HORIZON" \
    --resolution "$RESOLUTION" \
    --shift "$SHIFT" \
    > "$log_file" 2>&1 &
  pid=$!
  PORTS+=("$port")
  PIDS+=("$pid")
  LOGS+=("$log_file")
  STATES+=("pending")
  echo "Launching NPU $idx on port $port (PID=$pid, log=$log_file)..."
done

deadline=$((SECONDS + STARTUP_TIMEOUT))
while (( SECONDS < deadline )); do
  pending=0
  for i in "${!PIDS[@]}"; do
    [[ "${STATES[$i]}" == "pending" ]] || continue
    card="${CARDS[$i]}"
    port="${PORTS[$i]}"
    pid="${PIDS[$i]}"
    log="${LOGS[$i]}"
    if grep -q "Causal inference listening" "$log" 2>/dev/null; then
      STATES[$i]="ready"
      echo "READY: NPU $card listening on port $port (PID=$pid)"
    elif ! kill -0 "$pid" 2>/dev/null; then
      STATES[$i]="failed"
      echo "FAILED: NPU $card on port $port (PID=$pid) exited early. Last 20 lines of $log:"
      tail -n 20 "$log" 2>/dev/null || true
    else
      pending=$((pending + 1))
    fi
  done
  (( pending == 0 )) && break
  sleep 2
done

ready_count=0
failed_count=0
for i in "${!PIDS[@]}"; do
  if [[ "${STATES[$i]}" == "ready" ]]; then
    ready_count=$((ready_count + 1))
  elif [[ "${STATES[$i]}" == "pending" ]]; then
    STATES[$i]="timeout"
    failed_count=$((failed_count + 1))
    echo "TIMEOUT: NPU ${CARDS[$i]} on port ${PORTS[$i]} (PID=${PIDS[$i]}) not ready within ${STARTUP_TIMEOUT}s. Check ${LOGS[$i]}"
  else
    failed_count=$((failed_count + 1))
  fi
done

echo "Server startup summary: ${ready_count} ready, ${failed_count} failed/timeout."
if (( failed_count > 0 )); then
  echo "ERROR: $failed_count server(s) failed or timed out during startup." >&2
fi
```

启动后对外提供 4 个服务地址：
- `ws://<宿主机IP>:8000`（NPU 0）
- `ws://<宿主机IP>:8001`（NPU 1）
- `ws://<宿主机IP>:8002`（NPU 2）
- `ws://<宿主机IP>:8003`（NPU 3）

常用管理命令：

```bash
# 确认所有实例已完成加载并开始监听
grep "Causal inference listening" ./server_logs/server_*.log

# 优雅停止所有 server 实例
pkill -f "tasks.client_server.server.server"
```

---

## 6. 协议与关键行为说明

### 连接握手 Metadata

客户端建立 WebSocket 连接后，服务端会立即推送一条 MessagePack metadata，核心字段包括：

- `protocol`: `"cosmos-causal-action-v2"`
- `observation_mode`: `"window"`、`context_reset`: `"sliding_window"`、`kv_cache`: `false`
- `actions_per_block`: 每个采样块的动作长度（默认 `32`）
- `execute_steps` / `receding_horizon`: 每次推理需要执行的动作步数
- `rgb_buffer_capacity`: 环形缓冲最大帧数（默认 `97`）
- `max_blocks` / `history_latents`: 最大历史块数与历史 latent 数
- `video_stride` / `video_fps` / `prediction_video_fps` / `video_decode_mode`: 视频采样步长、预测视频帧率（`fps / video_stride`）与 `"whole_sequence"` 整段解码模式
- `available_control_modes` / `left_arm_dof` / `right_arm_dof` / `quaternion_order` / `eef_pose_frame`

### 请求字段速查

| 字段 | 适用时机 | 说明 |
|---|---|---|
| `reset` | episode 开始或出错恢复 | 设为 `true` 清空 RGB 缓冲、历史 latent 与录像；可单独发送，也可随首帧观测一起发送 |
| `prompt` | 首帧（或带 `reset=true`） | 非空任务指令字符串；同一 episode 内保持不变 |
| `control_mode` | 可选 | `"joint"` 或 `"eef"`（需在 `available_control_modes` 内）；同一 episode 内固定 |
| `obs` | 推理请求 | 包含 `cam_high`、`cam_left_wrist`、`cam_right_wrist` 的 RGB `uint8` 数组。首帧（`observation_step=0`）传 `1` 帧（`[H,W,3]` 或 `[1,H,W,3]`）；后续请求传上一次动作执行后的 `receding_horizon` 帧（`[receding_horizon,H,W,3]`） |
| `state` | 推理请求 | 当前时刻物理状态（`joint_action` 和/或 `endpose`，需覆盖服务端 `state_mask`） |
| `observation_step` | 推理请求 | 当前累计环境步数：`0`、`receding_horizon`、`2 * receding_horizon`... |
| `executed_steps` | 后续推理请求 | 第 2 次及之后请求必须等于 `receding_horizon` |
| `record_video` | 与 `reset=true` 同传 | 设为 `true` 开启整段预测录像录制（默认 `false`） |
| `finish_video` | episode 结束时单独发送 | 设为 `true` 导出录制的预测 MP4（返回 `video_mp4`、`video_frames`、`video_fps`），无需 `obs`/`state` |
| `final_executed_steps` | 可选，与 `finish_video=true` 同传 | 最后一次推理后实际执行的步数（`[0, receding_horizon]` 整数）；用于提前结束任务时截断最后一块多余尾帧 |

### 预测录像导出（`prediction.mp4`）

1. **步长整除要求**：启用 `record_video=True` 时，要求 `receding_horizon % video_stride == 0`（默认 `video_stride=4`，即 `4 / 8 / 16 / 24 / 32`），否则将在 `reset` 时拒绝录制以防止时间轴漂移。仅推理而不录视频时不受此限制。
2. **完整历史 Causal VAE 解码**：每次推理录制时会把该请求使用的**完整真实历史 `latents`**（最多 `history_latents` 个）与预测出的未来 latent 一并缓存到 CPU；收到 `finish_video=true` 时，按块拼接真实历史与预测 latent 调用 `vae.decode`，再仅截取预测区间像素帧拼成 MP4（第 0 块保留首帧），避免非首帧因果 latent 缺少上下文导致的画面开头失真。
3. **失败可重试**：若 `finish_video` 因参数校验（如非法 `final_executed_steps`）或编码失败抛错，服务端会保留已录制的片段，不触发 `needs_reset`，客户端可修正后重试导出。

### 短 `receding_horizon` 的滑窗与耗时特性

- **前期历史长度变化**：因为模型训练以 `actions_per_block`（`32` 步）为单位组成历史块，当 `receding_horizon=16` 时：
  - 第 `0` 步：编码 `[0]`（1 帧）；
  - 第 `16` 步：buffer 只有 17 帧，凑不齐 1 个完整 32 步历史块，仍只编码当前帧 `[16]`；
  - 第 `32` 步：首次凑满 1 块历史，编码 `[0..32]`；
  - 第 `48` 步：按 32 步滑窗编码 `[16..48]`；
  - 从第 `96` 步起：稳定吃满完整 3 个历史块 `[t-96..t]`。
- **推理耗时**：无论 `receding_horizon` 设多少，每次请求都会去噪采样完整 `32` 步动作块，单次请求耗时基本不变；缩短 `receding_horizon` 会按比例增加请求次数与总耗时。

---

## 7. 常见问题排查

- **`Serving requires measured training statistics` / 统计与掩码不匹配**
  - 检查 `--statistics` 路径是否与训练该 checkpoint 时使用的统计文件完全一致；不同数据集统计文件的 `min_max` / `q01_q99` 与 `valid` 掩码不同，混用会导致动作发散或报错。
- **`Inference serving requires one process; launch with python, not multi-rank torchrun`**
  - 环境变量 `WORLD_SIZE` 不为 `1`（例如在 `torchrun` 中启动）。请直接用 `python` 或 `serve_action.sh` 启动单进程服务。
- **客户端连接直接断开且 close code 为 `1013`**
  - 该端口当前已有另一个客户端占用连接；等待前一个客户端断开或另起一个端口的 server 实例。
- **导入报错 `undefined symbol: PyObject_ClearManagedDict` 或 `torch_npu` 加载失败**
  - 检查当前 shell 的 `LD_LIBRARY_PATH` 是否残留了其他 Python 版本（例如 3.13）的 `libtorch_python.so`，或未正确加载 Ascend CANN 环境脚本。
