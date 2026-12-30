# RoboTwin client/server 闭环推理

本适配参考 Cosmos Framework 的 `docs/causal_action_server.md` 和
`cosmos_framework/inference/causal_action/`，使用
`cosmos-causal-action-v3` WebSocket + MessagePack/NumPy 协议、原生 joint/EEF
字典和客户端坐标转换。v3 将抽帧移到客户端，需同步升级两端。模型端使用 VeOmni 的
[CausalCosmos3Pipeline](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L108)。
运行时不依赖 Cosmos Framework checkout。

服务端使用通用 unified55 状态/动作协议，不加载 RoboTwin 环境或资产。
本文以 RoboTwin 客户端为例；设备观测读取、控制执行和坐标转换由各自客户端负责。

## 代码布局

在线 client/server 代码统一放在 `tasks/client_server/`，共享通信协议和依赖列表位于该目录根部。

- [通用客户端](../../tasks/client_server/client/runtime.py#L167)负责 WebSocket 请求。通用 episode 循环统一处理抽帧、计时、动作校验和文件记录。
  设备接入约定见 [RobotDevice 接口](causal_policy_client.md)。
- [RoboTwin 适配](../../tasks/client_server/client/robotwin/simulator.py#L138)提供 `RoboTwinDevice`，封装观测、动作执行、EEF 坐标转换和结束判断；runner 负责环境、任务与评测组织。
  从仓库根目录运行 `python -m tasks.client_server.client.robotwin`；在独立仿真环境中也可按下文的绝对路径启动。
- [服务端](../../tasks/client_server/server/server.py#L19)负责连接和模型会话，模型推理由 Session 提交给 Pipeline。
- [推理会话](../../tasks/client_server/server/session.py#L54)校验协议并把真实观测转换成 Pipeline 的 BlockInput。
- [Unified55 适配](../../tasks/client_server/server/adapter.py#L13)将协议字典映射到 55 维状态/动作通道。
- [通信协议](../../tasks/client_server/wire.py#L31)由 client 和 server 共用，不依赖 VeOmni/Torch。

## RoboTwin C2R

[专用启动脚本](../../scripts/causal_cosmos3/robotwin_c2r.sh)配合
[绝对关节后训练](causal_cosmos3_training.md)使用。启动前按下节准备两端环境和模型资产。
服务端通过 `--source-config` 读取训练用的单来源 YAML，同时采用其中的动作模板和统计文件。
该参数与 `--statistics` 互斥。更换数据配置时，通过 `DATA_CONFIG` 指定与训练一致的文件。

```bash
# 模型服务端
CHECKPOINT_PATH=/path/to/global_step_N/hf_ckpt bash scripts/causal_cosmos3/robotwin_c2r.sh server

# RoboTwin 仿真端
ROBOTWIN_ROOT=/path/to/RoboTwin SERVER_URI=ws://127.0.0.1:8000 \
  EVAL_OUTPUT_DIR=outputs/c2r_step_N bash scripts/causal_cosmos3/robotwin_c2r.sh eval
```

默认在 `demo_randomized` 上使用 unseen 指令、Joint 控制和 command 关节反馈，
50 个任务各跑 100 个 episode。可先设置 `TASK_NAME=adjust_bottle EPISODES=1` 验证连接。
客户端默认断点续评，更换权重时请使用独立的 `EVAL_OUTPUT_DIR`，避免沿用旧结果。

## 两端启动

server 在 VeOmni 推理环境运行，client 在已经能运行 RoboTwin 的仿真环境运行。
两者可以分处不同机器。server 加载完整的 safetensors 或 `.bin` 权重。
如果只有 DCP，先按[离线推理文档](causal_cosmos3_inference.md#加载训练权重)导出权重并复制模型配置。

在两端各自的 Python 环境安装额外的传输依赖；这是独立的可选工具依赖列表，
无需在 RoboTwin 环境安装 VeOmni、Torch 或模型依赖：

```bash
uv pip install -r tasks/client_server/requirements.txt
```

client 的 RoboTwin 环境还需 NumPy、OpenCV 和带 `libx264` 的 FFmpeg 命令行程序，
用于保存真实观测视频。server 使用 VeOmni 原有的 PyAV 编码依赖。

1. 编辑 [配置模板](../../configs/server/causal_cosmos3_server.yaml)，填写
   `tokenizer`、`vae`、`statistics`。确保 `--checkpoint` 指向的权重目录包含
   对应训练的 `config.json`。推理 YAML 不支持 `model_config`。

   `geometry`、`source.resolution`、`fps`、
   `ops_implementation` 必须与训练对应；`fps` 是对齐后的 action/control FPS，
   视频 FPS 为 `fps / video_stride`。Edge/Nano/Super 架构由 checkpoint 的
   `config.json` 决定，tokenizer 必须匹配该模型。
2. 在仓库根目录启动单进程模型服务，Ascend 环境先按本机设置加载驱动和 toolkit：

   ```bash
   python -m tasks.client_server.server.server \
     --config configs/server/causal_cosmos3_server.yaml \
     --checkpoint /path/to/global_step_N/hf_ckpt \
     --device npu:0 --host 0.0.0.0 --port 8000
   ```

   等待 `Causal inference listening`。支持 `--statistics`、`--adapter-config`、
   `--fps`、`--steps`、`--max-blocks`、`--context-mode`、`--window-source` 和 `--seed` 覆盖。
   Server 配置默认启用 [Policy 的 NPU 图回放](causal_cosmos3_inference.md#policy-的-npu-图回放)。
   首次遇到新形状的请求会承担录图耗时。可用 `--no-npu-graph` 关闭，切换到 CPU 时也需关闭。
   默认 32 actions/block、20 步采样、guidance=1，
   每轮执行完整 32 步。服务端始终使用流式观测和跨请求 KV 缓存。升级旧启动脚本时，请删除
   `--kv-cache`、`--no-kv-cache` 和 `--observation-mode` 及其取值。无需分布式初始化。

   准备好 adjust_bottle 第 2300 步的 `hf_ckpt` 后，可用默认脚本启动服务。

   ```bash
   bash scripts/causal_cosmos3/server_scripts/server.sh
   ```

   可用 `PYTHON_BIN`、`INFER_CONFIG`、`CHECKPOINT_PATH`、`ASCEND_RT_VISIBLE_DEVICES`、`HOST`、`PORT` 环境变量覆盖启动参数。
   `INFER_CONFIG` 如果已在当前终端导出，会覆盖脚本默认的服务端 YAML。
   `configs/infer/causal_cosmos3_edge_action_policy.yaml` 也提供 `fps: 30.0`，可以继续用于本机
   adjust_bottle 在线服务；离线 teacher forcing 仍从数据集读取实际 FPS。
   server 会在加载权重前打印实际配置绝对路径并校验 FPS。
   对默认 30 FPS 数据，可明确选择配置或补充 `--fps 30`：

   ```bash
   INFER_CONFIG=configs/server/causal_cosmos3_server.yaml \
     bash scripts/causal_cosmos3/server_scripts/server.sh
   # 复用缺少 fps 的离线配置时，显式指定与训练数据一致的 action/control FPS：
   bash scripts/causal_cosmos3/server_scripts/server.sh --fps 30
   ```
3. 在仿真机器运行独立入口，路径指向这个仓库：

   ```bash
   python /path/to/Causal-WAM-Veomni/tasks/client_server/client/robotwin/__main__.py \
     --robotwin-root /path/to/RoboTwin \
     --server-uri ws://SERVER_IP:8000 \
     --task-name adjust_bottle --task-config demo_clean \
     --control-mode joint --state-source command \
     --seed 100000 --episodes 1 --max-steps 64 \
     --output /path/to/outputs/robotwin_sim
   ```

   也可在 RoboTwin 环境使用客户端 Shell 入口：

   ```bash
   ROBOTWIN_ROOT=/path/to/RoboTwin \
   SERVER_URI=ws://SERVER_IP:8000 MAX_STEPS=64 \
     bash scripts/causal_cosmos3/client_scripts/robotwin_client.sh
   ```

   脚本默认连接 `ws://127.0.0.1:8000`，运行 `adjust_bottle/demo_clean/joint`，
   seed 为 100000、episodes 为 1，`ROBOTWIN_ROOT` 默认指向本仓库同级的 `RoboTwin`。
   可通过 `PYTHON_BIN`、`ROBOTWIN_ROOT`、`SERVER_URI`、`TASK_NAME`、`TASK_CONFIG`、
   `CONTROL_MODE`、`STATE_SOURCE`、`SEED`、`EPISODES`、`OUTPUT_DIR` 覆盖默认值。
   `MAX_STEPS`、`INSTRUCTION`、`INSTRUCTION_TYPE` 仅在设置时传入；其余参数可直接
   追加到脚本命令后，命令行参数优先于脚本默认值。

   客户端内置共享 ALOHA 基座的 [T_WORLD_BASE](../../tasks/client_server/client/robotwin/simulator.py#L27)：位置 `[0, -0.65, 0]`，
   四元数 `wxyz=[0.707, 0, 0, 0.707]`（使用前自动归一化），与当前处理后的
   RoboTwin 数据集一致。joint 和 EEF 模式都使用这组变换，将观测转换为基座
   `xyz+xyzw`，EEF 动作再转换回世界 `xyz+wxyz` 执行。启动时无需额外的 EEF
   配置文件或数据集路径；更换基座安装方式时，修改客户端中的 `T_WORLD_BASE`。

## 状态、动作与掩码

server 从统计文件 `provenance.sources` 解析精确的 `state_mask` 和 `action_mask`。
如果统计包含多个不同机器人/掩码，或缺少来源记录，必须通过 `--adapter-config`
提供 JSON，字段为两个长度 55 的 0/1 数组 `state_mask`、`action_mask`，以及可选的
`left_arm_dof`、`right_arm_dof`（默认均为 6，支持 1..7）。也可直接写入 YAML
的 `adapter` 字段。掩码采用训练的 canonical unified55 顺序，不能用混合统计的
`valid` 并集替代。

`joint_action` 和 `endpose` 是 unified55 通道的命名表示，不要求由某个仿真器产生。
当前 Adapter 的映射如下，区间采用左闭右开约定：

| 协议字段 | unified55 通道 |
| --- | --- |
| `joint_action.left_arm` | `[0:7]` 内的前 `left_arm_dof` 个关节 |
| `joint_action.right_arm` | `[7:14]` 内的前 `right_arm_dof` 个关节 |
| `endpose.left_endpose` | `[14:21]`，数据坐标的 `xyz+xyzw` |
| `endpose.right_endpose` | `[21:28]`，数据坐标的 `xyz+xyzw` |
| `left_gripper` / `right_gripper` | `[28]` / `[29]`；可放在 `joint_action` 或 `endpose` 中，前者优先 |

当前接口映射表中的关节、EEF 和夹爪通道，未使用的通道由 mask 屏蔽。
metadata 的 `state_format` 和 `action_format` 均为 `unified55-native`。
服务端配置使用 `adapter:`，外部 JSON 覆盖参数为 `--adapter-config`。

服务端验证统计覆盖有效通道、相对动作所需状态锚点和统计中声明的 block/stride
几何。joint 模式要求两个手臂和夹爪的动作通道完整；EEF 模式要求两组 EEF 和夹爪
完整。缺失模式不会出现在连接 metadata 的 `available_control_modes` 中。

客户端 `state_source=command` 使用 `get_obs()['joint_action']` 的 drive target；
`measured` 使用实测关节 qpos。每轮发送 `joint_action` 和 `endpose` 字典，服务端
组装 unified55，再使用训练统计归一化。返回的动作已经反归一化并完成 delta 解码，
是绝对目标。joint 排列为左臂、左夹爪、右臂、右夹爪；EEF 为每臂
`xyz + xyzw + gripper`，总宽度 16。

EEF 协议始终使用数据集坐标的 `xyz+xyzw`。客户端负责与 RoboTwin 世界坐标
`xyz+wxyz` 双向转换，服务端不重复转换。动作通过 RoboTwin 原有
`take_action(..., action_type='qpos'/'ee')` 执行。

## 请求生命周期与历史

Server 同时接收一个客户端。新连接获得占用后绑定执行设备，调用
`CausalCosmos3ServerSession.reset()` 清理旧 episode，再发送 metadata。占用期间其他连接以 1013 拒绝。

1. 首次请求携带非空 prompt、三路真实 RGB、物理状态和 `observation_step=0`。客户端也可先单独发送 reset 绑定任务。
2. 客户端逐步采集真实图像，按 metadata 的 `video_stride` 选取每组动作的末帧。默认执行 32 步，下一请求包含第 4、8、…、32 步后的 8 组三路图像、末步状态、`executed_steps=32` 和 `observation_step=32`。后续的 `observation_step` 继续按累计动作数递增。
3. 服务端校验每路相机的反馈帧数等于 `actions_per_block // video_stride`，按训练布局缩放拼接后直接调用 Pipeline。响应返回动作、当前请求的 `observation_step`、本块的 `execute_steps` 和计时，首次附带 `structured_prompt`。
4. 启用顶层 `return_video` 或 `--return-video` 时，响应另含 uint8 RGB `video[T,H,W,3]` 和 `video_fps`。默认只返回动作和元信息。
5. 输入错误以 1008 关闭，计算、转换和编码等内部错误以 1011 关闭。服务端尽可能发送含 error、error_code、reset_required 和 connection_closing 的错误包。在途计算退出后释放连接占用。重新连接从新的真实观测开始。

客户端还会将每次动作预测请求的 `client_round_trip_ms` 写入 `requests.json`，单位为毫秒。
计时从调用 `client.infer(request)` 前开始，到包含 actions 的响应接收并解包后结束，
包含请求封包、发送、服务端处理、响应传输和解包；不包含观测采集、动作执行和文件保存。
每条记录还包含服务端响应 `server_timing` 中的四个字段，单位均为毫秒。
reset 和 episode 结束时的 `finish_video` 请求不计入这些动作预测记录。

| 字段 | 每次动作预测的计时范围 |
| --- | --- |
| `infer_ms` | 服务端收到完整消息后，从解包到准备好响应的总耗时，截止于响应封包前。 |
| `vae_encode_ms` | 观测 RGB 的 VAE 编码。RGB 滑窗重建时累计窗口内各段编码，latent 滑窗只编码新观测。 |
| `kv_update_ms` | 各 CFG 分支的观测视频 KV 更新，包含滑窗重建和 IDM 临时视频 KV 预填充。首次文本预填充单独执行，不计入此项。 |
| `denoise_ms` | 完整采样阶段，含调度器和首次 NPU 录图。Policy 联合采样一次，IDM 累计视频和动作两阶段。 |

[Pipeline 分阶段计时](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L463)在加速器上使用设备流事件，在 CPU 上使用单调时钟。
每个 Block 都有独立的 `BlockPrediction.timing`。Server 将三项耗时复制到 `server_timing` 并补充 `infer_ms`。
三项之和不覆盖全部 `infer_ms`，例如图像拼接、VAE 解码和动作后处理只计入总耗时。

[Server 配置](../../configs/server/causal_cosmos3_server.yaml)默认使用 4 块的 RGB 滑窗。

```yaml
sampling:
  max_blocks: 4
  context_mode: sliding
  window_source: rgb
```

启动脚本支持 `MAX_BLOCKS`、`CONTEXT_MODE` 和 `WINDOW_SOURCE`，显式 CLI 参数优先。升级时请删除 `sampling.history`、`--history` 和 `HISTORY`。旧版顶层 `max_blocks` 和 `sampling.max_blocks` 只能选一个。省略或设为 `null` 时保留全部视频 KV，长 episode 会占用更多显存。

| 参数 | 第 5、6 次预测前的观测 latent ID | VAE 行为 |
|---|---|---|
| `--context-mode reset` | 8，然后 8–10 | 每 4 块从反馈末帧重启 |
| `--context-mode sliding --window-source rgb` | 2–8，然后 4–10 | 窗口移动后从首帧重放 RGB |
| `--context-mode sliding --window-source latent` | 2–8，然后 4–10 | 保持流式状态，只编码新反馈 |

两种滑窗都按新位置逐块重建视频 KV。第 5 次预测起，段内观测索引固定为 0–6，预测索引为 7、8。客户端仍提交完整 8 帧和末步状态。每个 CFG 分支保留文本 KV，预测视频和动作不会写入实测历史。详见[窗口重建与时间位置](../design/causal_cosmos3_kv_cache.md)。

连接 metadata 包含 `context_mode`、`window_source`、`max_blocks`、`kv_cache=true`、`observation_mode=streaming` 和 `video_decode_mode=whole_sequence`。动作响应与客户端 `requests.json` 中的 `context_reset` 表示是否重建视频 KV，滑窗满后每次移动都为 true。
每个成功块都保存完整预测 RGB。显式 reset、新连接初始化和服务关闭清空累计录像。
提前成功或到达任务上限时，客户端直接结束并读取录像，实际执行量记录在 executed_steps。

## 仿真与产物

客户端读取 `--robotwin-root` 下的 `scripts/eval_policy_xpolicylab.py`，复用其
任务配置、环境创建、instruction 和清理辅助函数，不进入原来的 RPC 循环。
不传 `--instruction` 时先执行专家过程生成文本，再以相同 seed 重建初始场景；
专家观测不会发送到模型。可用 `--instruction "..."` 覆盖并跳过该过程。

`--task-name`、`--task-config`、`--control-mode` 支持逗号分隔，顺序执行笛卡尔积。
每组输出到 `<output>/<task>/<config>/<mode>/`，包含 `metrics.json` 和
`seed<seed>/` 下的 `action_joint.npy` 或 `action_eef.npy`、`requests.json`、
`structured_prompt.json`、`info.json`、真实观测 `video.mp4` 和预测 `prediction.mp4`。
metrics 记录已完成/成功轮数和 `success_rate`；不稳定 seed 与专家失败的 seed 不计入
成功率分母。`--max-steps` 单位是 `take_action()` 次数；client 场景 seed 和 server
采样 seed 各自独立。

指定输出目录且存在成功预测时，客户端在正常连接内发送 `finish_video`，以
`fps/video_stride` 保存累计的完整预测块。录像从第一张预测 RGB 开始，最后一个块中途结束也保留整块。
同一连接可以重复读取录像。客户端实测观测录像使用 `--video-fps` 指定的帧率。

### 断点续评

客户端默认启用 `--resume`。中断后保持相同的输出目录、起始 seed 和评测配置，再次执行原命令即可。
每个任务、配置、控制模式组合独立读取自己的 `metrics.json`，也支持升级前保存的汇总文件。
`--episodes` 表示希望累计完成的总数。比如设为 10，已完成 4 轮，就再跑 6 轮。
已达目标的组合直接跳过，无需连接 Server。调大总数可继续补跑。

- 已完成的 `finished` 轮次无论任务成功或失败都保留，成功率按全部已完成轮次重新计算。
- 已记录的 `skipped_expert`、`skipped_unstable` 不再尝试，也不占完成名额。
- `error` 或中断的轮次从该 seed 的初始场景重跑。不会从中途动作或 KV 缓存继续。
- 客户端逐次原子替换汇总文件。若新版客户端已写完 `info.json` 但还没更新汇总，重启会按同一次评测的 `run_id` 补回该轮记录。

保留 `metrics.json`，缺少它时客户端从头开始。显式传入 `--no-resume` 也会从头评测，覆盖这次写到的同名文件，未重新访问的旧 seed 目录仍会保留。Python 和 Shell 入口都接受这两个选项。
续评时客户端会核对已记录的起始 seed、状态来源、步数限制等参数，连接后还会校验已记录的推理模式和滑窗设置。
Server 元数据不含 checkpoint 身份，不同权重请使用不同的 `--output`，避免混合统计。

## Policy 与 IDM

`--task policy` 联合生成视频与动作。`--task inverse_dynamics` 先生成视频，在每个 CFG 分支
临时压入视频 KV 后再采样动作。两阶段沿用同一组模型权重和同一目标范围。下一块仍使用机器人真实反馈。
服务端自动使用 checkpoint 中的 `use_action_expert` 和 `action_layer_indices`。两种任务都支持共享 GEN 和独立动作专家，无需更改客户端。两端共用相同的 unified55 物理动作接口。详见[推理缓存与专家路由](../design/causal_cosmos3_kv_cache.md)。
