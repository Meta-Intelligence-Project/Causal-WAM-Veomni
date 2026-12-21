# Piper 纯异步 RTC（当前帧首帧 + Action Prefix 条件模式）

Piper 根据服务端 YAML 的 `async_infer` 配置选择串行或纯异步 RTC 规划。当前实现中，**每次 RTC 推理都将当前时刻观测帧作为首帧（`block=0`、`rtc_history="current_frame"`）**，不跨请求累积 VAE 或 Transformer 历史（天然满足任意 `max_blocks >= 1` 约束，耗时恒定），同时默认开启 **Action Prefix 条件化（`rtc_action_prefix: true`）**，将推理延迟期间即将执行的旧计划动作段作为前缀条件输入模型，避免交接处动作跳变与抖动。

## 配置与兼容条件

在服务端配置（如 [causal_cosmos3_server_poc.yaml](../../configs/server/causal_cosmos3_server_poc.yaml) 或 4 步蒸馏配置 [causal_cosmos3_server_poc_4step.yaml](../../configs/server/causal_cosmos3_server_poc_4step.yaml)）中配置 `async_infer`：

```yaml
async_infer:
  rtc_enabled: true
  rtc_delay: 16
  rtc_action_prefix: true
```

| 字段 | 缺省值 | 含义 |
| --- | --- | --- |
| `async_infer.rtc_enabled` | `false` | 启用纯异步 RTC；`false` 走串行执行路径 |
| `async_infer.rtc_delay` | `16` | 提交新请求后继续执行旧计划的动作步数 `d` |
| `async_infer.rtc_action_prefix` | `true` | 开启后，每次预取请求携带即将执行的 `d` 步旧计划动作作为 `condition_frame_indexes_action=[0..d-1]` 条件 |

- 设 `H = actions_per_block`，规划间隔固定为 `S = H / 2`；开启 RTC 时必须满足 `H` 为偶数且 `1 <= d <= S`。
- 服务端通过连接 metadata 的 `async_infer`、`rtc_async`、`rtc_history` 下发配置；客户端 JSON 不再接受 `rtc_enabled` / `rtc_delay` / `rtc_action_prefix`，请求中携带 RTC 覆盖字段会被服务端拒绝。
- Piper 端开启 RTC 时，[causal_cosmos3_piper.json](../../configs/client/causal_cosmos3_piper.json) 中须使用关节控制（非 `eef`）且 `smooth_method: "none"`。
- 串行 RoboTwin `run_episode()` 连接 `rtc_enabled: true` 的服务端时会主动报错。
- 兼容 **4 步蒸馏模型（`FixedStepSampler`）**、**10 步标准 UniPC + `residual_reuse_full_steps`** 以及 **`kv_cache: true/false`**；开启 `kv_cache: true` 时，`PolicyBlockKVCache` 在首步将 Action Prefix（role 2，不注入 `time_embedder`）与状态一起缓存，后续去噪步仅计算剩余 `H - d` 个待预测动作与视频 token，在提升推理速度的同时与完整 pack 数值等价。

## 执行流水与 Action Prefix 条件推理

以 `H = 32, S = 16, d = 16` 为例：

1. **首轮（`step=0`）**：客户端采集当前 1 帧图像和 `state`（无 `action_prefix`），提交并等待预测 A（执行 `A[0:32]`）。
2. **后台预取（`step=16`）**：执行完 `A[0:16]` 后，客户端采集**当前时刻的 1 帧图像 + `state`**，并附上即将执行的 `d` 步旧计划动作 `action_prefix = A[16 : 16 + d]`，通过单线程 RPC worker 异步提交预测 B；主线程继续执行 `A[16:32]`。
3. **服务端无历史 + 前缀条件推理**：每次请求仅用 `pipe.vae.encode_pack` 编码当前单帧为 1 个首帧 latent，并将 `action_prefix` 相对当前 `state` 编码归一化后固定在 `action[0:d]`（`condition_frame_indexes_action = [0, ..., d-1]`）；若开启 `kv_cache: true`，在单次去噪内部新建 `ObservationKVCache` 复用文本/首帧/状态/前缀动作 KV，请求结束后释放，跨请求不累积历史，推理耗时恒定。
4. **交接（`step=32`）**：执行完 `A[16:32]` 后，记录 `handoff_due`，获取预测 B 的结果（其 `B[d:]` 已与 `A[16:16+d]` 平滑衔接），并立即以当前最新单帧及 `B[16:16+d]` 预取预测 C，主线程执行 `B[16:32]`，如此循环。

## 耗时统计（`piper_timings.json`）

任务正常结束、异常或停止后，客户端会在结果目录写入 `piper_timings.json` 并在 `report.json` 中记录 `timing_path` 与 `timing_summary`（同时打印 `PIPER_TIMINGS`）：

- `request_submitted` / `request_completed`：客户端提交与返回耗时（含 `client_round_trip_ms` 与服务端 `server_infer_ms`）。
- `execution_start` / `execution_end` / `command` / `arrival_wait`：每轮执行段、控制指令间隔与到位等待耗时。
- `handoff_due` / `handoff_received`：旧计划结束与新预测就绪的对比，输出 `execution_overlap_ms`、`slack_ms`、`uncovered_inference_ms` 和 `late_handoffs`。

## RTC 按请求保存预测视频

在客户端配置 `save_prediction_video: true` 时：

- **串行模式（`rtc_enabled: false`）**：沿用原有整段拼接 `prediction.mp4`。
- **RTC 模式（`rtc_enabled: true`）**：服务端在 `<prediction_debug_root>/<run_id>/predictions/` 下按每次请求独立保存 `0000.pt`（当前帧条件 latent + 未来预测 latent）、`0000.npz`（真实观测帧、状态、动作）和 `manifest.json`（`history: "current_frame"`、`action_prefix`、`action_prefix_steps`），**断开连接后**由服务端逐段解码为 `0000.mp4` 和 `0000-observation.png`，不阻塞在线控制。
