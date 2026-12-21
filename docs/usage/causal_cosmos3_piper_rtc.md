# Piper 纯异步 RTC（流式视觉 KV / 当前帧首帧 + Action Prefix 条件模式）

Piper 根据服务端 YAML 的 `async_infer` 配置选择串行或纯异步 RTC 规划。RTC 支持两种视觉历史模式：

- **双通道流式视觉 KV 模式（`rtc_history_blocks > 0`，`rtc_history="streaming_blocks"`，推荐）**：服务端维护偶通道（`step=0, 32, 64, ...`）与奇通道（`step=16, 48, 80, ...`）两条流式 VAE + `ObservationKVCache`，每条通道严格按完整 block（`actions_per_block`）推进，保留最多 `rtc_history_blocks` 个历史视觉块，消除起步阶段单帧无法感知速度导致的动作回拉；非当前通道的 4 帧 VAE 编码延后至回复客户端之后的空闲期执行，不增加关键路径延迟。
- **无历史单帧模式（`rtc_history_blocks: 0`，`rtc_history="current_frame"`）**：每次 RTC 推理都将当前时刻观测帧作为首帧（`block=0`），不跨请求累积 VAE 或 Transformer 历史（天然满足任意 `max_blocks >= 1` 约束，耗时恒定）。

两种模式均默认开启 **Action Prefix 条件化（`rtc_action_prefix: true`）**，将推理延迟期间即将执行的旧计划动作段作为前缀条件输入模型，避免交接处动作跳变与抖动。

## 配置与兼容条件

在服务端配置（如 [causal_cosmos3_server_poc.yaml](../../configs/server/causal_cosmos3_server_poc.yaml)）中配置 `compile_model` 与 `async_infer`：

```yaml
compile_model: true  # CUDA 端开启 cudnn.benchmark + DiT/VAE torch.compile 与启动自动 warmup
async_infer:
  rtc_enabled: true
  rtc_delay: 8
  rtc_action_prefix: true
  rtc_history_blocks: 2
```

| 字段 | 缺省值 | 含义 |
| --- | --- | --- |
| `compile_model` | `false` | CUDA 端开启 `cudnn.benchmark`、DiT 生成层动态 `torch.compile`、Wan2.2 3D VAE 编码器 `torch.compile`，并在服务端常驻单线程推理 worker 上启动前自动 warmup，消除首局冷启动卡顿 |
| `async_infer.rtc_enabled` | `false` | 启用纯异步 RTC；`false` 走串行执行路径 |
| `async_infer.rtc_delay` | `16` | 提交新请求后继续执行旧计划的动作步数 `d`（4 步蒸馏 + `compile_model: true` 在 RTX 4090 上稳态 RTT 约 `225 ms`，推荐 `rtc_delay: 8`） |
| `async_infer.rtc_action_prefix` | `true` | 开启后，每次预取请求携带即将执行的 `d` 步旧计划动作作为 `condition_frame_indexes_action=[0..d-1]` 条件 |
| `async_infer.rtc_history_blocks` | `0` | `0` 为无历史单帧模式；`>= 1`（且须 `< max_blocks`）启用双奇偶通道流式视觉 KV，保留最多 `rtc_history_blocks` 个历史视觉块 |

- 设 `H = actions_per_block`，规划间隔固定为 `S = H / 2`；开启 RTC 时必须满足 `H` 为偶数且 `1 <= d <= S`；`rtc_history_blocks > 0` 时还需满足 `S` 为 `actions_per_latent` 的整数倍。
- 服务端通过连接 metadata 的 `async_infer`、`rtc_async`、`rtc_history` 下发配置；客户端 JSON 不再接受 `rtc_enabled` / `rtc_delay` / `rtc_action_prefix` / `rtc_history_blocks`，请求中携带 RTC 覆盖字段会被服务端拒绝。
- Piper 端开启 RTC 时，[causal_cosmos3_piper.json](../../configs/client/causal_cosmos3_piper.json) 中须使用关节控制（非 `eef`，推荐 `control_mode: "movejs"` 或 `"movej"`），可配合 `smooth_method: "spline"` 等关节平滑器使用；开启平滑后，RTC 会在 chunk 交接处做 12 步余弦过渡融合，跳过中间关键帧的 `wait_target` 停顿（仅末块收尾等待），并将平滑后的对应动作段作为 `action_prefix` 传给服务端。
- 服务端在 CUDA 上自动使用 GPU 批量双三次缩放拼接（`_compose`），并将所有客户端的 `reset` / `infer` / `run_post_infer` / `warmup` 固定在常驻单线程 worker 上执行。
- 串行 RoboTwin `run_episode()` 连接 `rtc_enabled: true` 的服务端时会主动报错。
- 兼容 **4 步蒸馏模型（`FixedStepSampler`）**、**10 步标准 UniPC + `residual_reuse_full_steps`** 以及 **`kv_cache: true/false`**；开启 `kv_cache: true` 时，`PolicyBlockKVCache` 在首步将 Action Prefix（role 2，不注入 `time_embedder`）与状态一起缓存，后续去噪步仅计算剩余 `H - d` 个待预测动作与视频 token，在提升推理速度的同时与完整 pack 数值等价。

## 执行流水与 Action Prefix 条件推理

以 `H = 32, S = 16, d = 8, rtc_history_blocks = 2` 为例：

1. **首轮（`step=0`）**：客户端采集当前 1 帧图像和 `state`（无 `action_prefix`），提交并等待预测 A（执行 `A[0:24]`）。
2. **后台预取（`step=16`）**：执行完 `A[0:16]` 后，客户端采集当前 `state` 与过去 16 步缓存的 4 帧关键帧（`observation_stride = 4`；无历史模式仅发当前 1 帧），并附上即将执行的 `d` 步平滑后旧计划动作 `action_prefix = A[16 : 16 + d]`，通过单线程 RPC worker 异步提交预测 B；主线程继续以 30 Hz 无停顿执行 `A[16:24]`。
3. **服务端流式视觉 KV + 前缀条件推理**：服务端将 `action_prefix` 相对当前 `state` 编码归一化后固定在 `action[0:d]`（`condition_frame_indexes_action = [0, ..., d-1]`）；双通道模式下，当前通道用累计的 2 个真实视频 latent 更新 `ObservationKVCache` 并执行去噪，回复客户端后再在空闲期为另一通道编码本轮 4 帧并缓存 1 个 latent。
4. **交接（`step=24`）**：执行完 `A[16:24]` 后，记录 `handoff_due`，获取预测 B 的结果，对 `B[d:16+d]` 做平滑与 12 步交接余弦融合后无缝续接执行，如此循环。

## 耗时统计（`piper_timings.json`）

任务正常结束、异常或停止后，客户端会在结果目录写入 `piper_timings.json` 并在 `report.json` 中记录 `timing_path` 与 `timing_summary`（同时打印 `PIPER_TIMINGS`）：

- `request_submitted` / `request_completed`：客户端提交与返回耗时（含 `client_round_trip_ms` 与服务端 `server_infer_ms`）。
- `execution_start` / `execution_end` / `command` / `arrival_wait`：每轮执行段、控制指令间隔与到位等待耗时。
- `handoff_due` / `handoff_received`：旧计划结束与新预测就绪的对比，输出 `execution_overlap_ms`、`slack_ms`、`uncovered_inference_ms` 和 `late_handoffs`。

## RTC 按请求保存预测视频

在客户端配置 `save_prediction_video: true` 时：

- **串行模式（`rtc_enabled: false`）**：沿用原有整段拼接 `prediction.mp4`。
- **RTC 模式（`rtc_enabled: true`）**：服务端在 `<prediction_debug_root>/<run_id>/predictions/` 下按每次请求独立保存 `0000.pt`（当前帧条件 latent + 未来预测 latent）、`0000.npz`（真实观测帧、状态、动作）和 `manifest.json`（`history: "current_frame"`、`action_prefix`、`action_prefix_steps`），**断开连接后**由服务端逐段解码为 `0000.mp4` 和 `0000-observation.png`，不阻塞在线控制。
