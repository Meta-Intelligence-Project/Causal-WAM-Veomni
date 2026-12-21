# Causal Cosmos3 推理架构重构方案

**第一块动作预测完，第二块从哪里开始？** 在线运行时，机器人执行动作后送回实测观测。离线运行时，Runner 可以从数据集读取观测，也可以把上一块的预测作为反馈。重构后，三条路径都将本次观测组装为 `BlockInput`，调用同一个 `predict_next_block()`。

第 3 节用连续两个预测块介绍重构后的实现。第 2 节的旧架构以 `feat/client-server` 的 `0115eb34` 为基线，后续接口设计与迁移章节保留了当时的方案和决策。功能测试、运行环境和验证范围见[实施记录](causal_cosmos3_inference_implementation_zh.md)。

## 1. 目标与范围

重构前，在线 Session 和离线流程分别组织观测历史与采样条件。以逆动力学（IDM）为例，旧离线 teacher forcing 使用本块的真实未来视频来预测动作，旧在线路径则使用 Policy 联合生成的视频。同一任务在两个入口收到了不同的条件。[IDM 实施记录](causal_cosmos3_inference_implementation_zh.md)

重构把这两个决定分开。**调用方选择块间反馈**，在线 Session 适配机器人请求，离线 Runner 读取数据并运行 episode 循环。**Pipeline 决定块内如何预测**，例如 IDM 在两种入口下都先生成当前块的视频，再结合该视频和机器人状态预测动作。

本次方案包含职责重构与推理能力收敛，确定以下范围：

- 在线、离线 teacher forcing 和离线 rollout 均只支持 Policy / IDM；移除推理场景的 FD 支持。
- 唯一执行路径是 `observation_mode=streaming` 且 `kv_cache=true`。
- 删除 window、关闭 KV 和内部 full-pack 推理参考实现；不把它们迁入测试工具作为备用路径。
- 保留模型权重格式、训练代码和 Policy 的既有 streaming + KV 采样算法；IDM 改为视频、动作顺序去噪及临时视频 KV 写入/恢复。
- 视频输出统一为逐块自动解码 RGB；扩展可选的逐次视频响应，保留最终录像请求和 MP4 封装。
  最终录像内容改为累计预测 RGB，具体兼容变化见第 8 节。
- 任务与执行模式相关 CLI/YAML 按第 8 节迁移，不再承诺所有旧配置都能继续执行。

`_sample_stage(stage=...)` 明确支持 video、action、video_action 三种内部预测目标。
`video` 仅对当前块视频去噪，以文本和历史视频为条件；
`action` 读取本块已临时压入 video_cache 的生成视频，只对动作去噪；`video_action` 为 Policy 联合采样。
外部 task 仍只有 Policy / IDM，video-only 是 IDM 的第一阶段，不新增 FD 或独立的视频 task。
teacher forcing IDM 不再接收真实未来视频条件，teacher forcing 仅表示块间使用真实观测与状态反馈。
用户负责提供适用于上述两阶段 IDM 的 checkpoint。推理实现沿用常规权重加载校验，无需探测 checkpoint 的 IDM 能力。

默认仍为单进程、单活跃客户端；对象拆分不代表支持并发推理。
不在本次重构中增加 RTC、异步动作执行、部分块在线反馈或多模型切换。
推理层删除 full-pack 参考不等于删除训练所需的模型 forward、packing 或 attention 实现，
也不改变训练端的任务支持。

## 2. 修改前：已有能力与边界问题

### 2.1 当前调用关系

```mermaid
flowchart TD
    CLI[离线 CLI] -->|调用 teacher_forcing / rollout| P[CausalCosmos3Pipeline]
    P -->|调用模块级函数| OFF[teacher_forcing / rollout 循环]
    CLIENT[机器人客户端] -->|WebSocket 请求| SERVER[InferenceServer]
    SERVER -->|infer 字典请求| SESSION[CausalInferenceSession]
    SESSION -->|读取模型资源和配置| P
    SESSION -->|自行准备样本与历史| PREP[rollout_sample / ObservationSequence]
    OFF -->|准备样本与历史| PREP
    PREP --> SAMPLE[共享 sample_block / sample_rollout_block]
    SESSION --> SAMPLE
    OFF --> SAMPLE
    SAMPLE --> MODEL[Cosmos3Model / KV cache]
```

图中箭头表示调用或资源访问，不表示继承。当前 Session 并不调用 `pipe.rollout()`。

当前源码证据：

| 位置 | 当前行为 |
| --- | --- |
| [Pipeline](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L124) | 持有模型、VAE、processor、tokenizer 和采样配置 |
| [Pipeline 离线方法](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L199) | 读取输入，调用完整离线循环；rollout 还写入 `last_input_identity` |
| [Session 初始化与 reset](../../tasks/client_server/server/session.py#L60) | 持有 Pipeline、adapter、在线进度和观测状态 |
| [Session streaming 分支](../../tasks/client_server/server/session.py#L108) | 直接读取 Pipeline 内部组件，构造样本、准备缓存、调用采样器 |
| [Session window 分支与动作还原](../../tasks/client_server/server/session.py#L247) | 直接调用 VAE、窗口采样与 processor.decode |
| [共享采样](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L834) | 已共享去噪循环；当前 IDM 为联合 prior 后重采样动作，目标方案需改变采样目标与缓存编排 |
| [网络处理](../../tasks/client_server/server/server.py#L46) | 管连接和收发，同时直接访问 `session.pipe.device` 设置线程设备 |

### 2.2 实际问题

1. Pipeline 同时充当模型资源容器与离线流程入口；在线调用方却绕过它的流程接口。
2. Session 同时处理协议、观测准备、缓存推进、采样和动作还原，修改输入条件时容易牵涉多处。
3. 去噪算法已经共享，但采样前后编排仍散布在在线、teacher forcing、rollout 路径。
4. `inference.py` 同时包含加载、Pipeline、缓存组织、采样、完整运行循环与文件导出。
5. `last_input_identity` 把一次离线运行的元信息写回长期存活的 Pipeline。

目标不是将现有函数简单搬到新类中，而是让两类调用方都通过明确的单块计算接口使用 Pipeline。

## 3. 修改后：职责与依赖

### 3.1 目标架构

#### Session、Runner 与 Pipeline 的调用关系

```mermaid
flowchart LR
    CLIENT[机器人客户端] <-->|观测与动作| SERVER[InferenceServer]
    SERVER <-->|请求与响应| SESSION[CausalCosmos3ServerSession]
    CLI[离线 CLI] --> RUNNER[CausalCosmos3OfflineRunner]
    SESSION -->|每次预测请求提交一块| PIPE["CausalCosmos3Pipeline.predict_next_block(BlockInput)"]
    RUNNER -->|每次循环提交一块| PIPE
```

以默认配置为例，每块包含 32 个控制步，每 4 步对应一帧视频。**第一块**的输入是初始 RGB 帧和机器人状态，Pipeline 预测 32 个动作，并解码出 8 帧预测 RGB。[示例配置](../../configs/infer/causal_cosmos3_edge_action_policy.yaml#L19)

**第二块**仍调用同一个接口，区别在于谁提供 `BlockInput.pixels` 和 `BlockInput.anchor_state`。下表中的步数从本次推理的初始观测算起。

| 运行方式 | 第二块的 8 帧 RGB | 第二块的起始状态 |
| --- | --- | --- |
| 在线 Session | 客户端执行第一块动作后回传实测图像，Session 取第 4、8、…、32 步的画面 | 执行完第 32 步后的实测状态 |
| 离线 teacher forcing | 数据集中同一段的 8 帧实测图像 | 数据集记录的第 32 步块边界状态 |
| 离线 rollout | 第一块解码出的 8 帧预测画面 | 第一块最后一个有效的绝对动作，此处为第 32 个动作 |

因此，teacher forcing 下的 IDM 也要生成本块的视频。表中的实测画面在第二块开始时才作为历史输入。[在线观测适配](../../tasks/client_server/server/session.py#L201) · [Teacher forcing 取块](../../veomni/models/diffusers/causal_cosmos3/inference/offline_runner.py#L94) · [Rollout 回填](../../veomni/models/diffusers/causal_cosmos3/inference/offline_runner.py#L165)

#### 从 episode 的逐块预测到 Pipeline 的逐步去噪

最外层循环由调用方驱动。在线 Session 每收到一次预测请求就提交一个块，离线 Runner 按预测步数逐块调用。每块内部，Policy 联合生成视频和动作。IDM 先生成视频，再临时挂载该视频的 KV 生成动作，随后恢复观测历史。

```mermaid
sequenceDiagram
    participant A as 在线 Session / 离线 Runner
    participant P as Pipeline
    participant S as 采样器
    participant C as CachedInference 子类
    A->>P: reset，开始一个 episode
    loop episode 中的每个预测块
        A->>P: predict_next_block(BlockInput)
        P->>P: 编码新增观测，更新观测 KV 和 VAE 状态，推进 next_frame
        loop 采样阶段（Policy 为 video_action，IDM 依次为 video、action）
            P->>S: _sample_stage 调用 sample_block
            loop 当前阶段的每个去噪时间步
                S->>C: 用缓存计算条件分支的速度预测
                opt 当前时间步启用 CFG
                    S->>C: 计算无条件分支的速度预测
                    S->>S: 合并两个分支的预测
                end
                S->>S: scheduler.step 更新带噪样本
            end
            S-->>P: 返回当前阶段的采样结果
        end
        P->>P: 还原物理动作，解码并累计本块预测 RGB
        P-->>A: 返回 BlockPrediction
        Note over A: 若继续预测，在线等待实测反馈，离线按模式取下一块输入
    end
```

| 生命周期 | 保留或更新的状态 |
| --- | --- |
| 跨块观测历史 | 每个 `CachedInference` 分支复用文本 KV，保留最近 `history` 个观测 latent 帧的 KV。VAE 保留观测编解码状态。只有新观测提交成功，Pipeline 才推进 `next_frame`。 |
| IDM 动作阶段 | 刚生成的视频 KV 临时供本阶段的所有去噪步读取。动作阶段结束时恢复原来的观测 KV。 |
| 单个去噪步 | `CachedInference` 子类读取本分支 KV，计算当前时间步的速度预测。Sampler 按需合并 CFG 分支，用 `scheduler.step()` 更新带噪样本，再进入下一步。 |

在 rollout 中，Runner 将第一块生成的 RGB 填入第二块的 `BlockInput`。这些帧经 VAE 重新编码后才写入观测历史。[观测提交](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L319) · [单块预测与阶段选择](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L354) · [采样器的时间步循环](../../veomni/models/diffusers/causal_cosmos3/inference/sampling.py#L114)

### 3.2 职责边界

| 组件 | 负责 | 不负责 |
| --- | --- | --- |
| `InferenceServer` | 监听、封解包、准入锁、连接生命周期、请求计时和传输层错误返回 | 图像预处理、动作语义、KV、采样 |
| `CausalCosmos3ServerSession` | prompt/control_mode、observation_step/executed_steps 校验，协议图像与 unified55 适配，响应、reset、累计视频读取与 MP4 封装 | 去噪循环、直接操作 KV、观测编码编排 |
| `CausalCosmos3OfflineRunner` | 读取 episode/NPZ、horizon、任务循环、反馈来源、GT 对照、有效尾块与时间戳、汇总结果 | WebSocket、机器人执行、独立复制采样算法 |
| `CausalCosmos3Pipeline` | 管理模型资源、各 CFG 分支的生命周期和流式 VAE。每块提交观测并推进 `next_frame`，安排 Policy / IDM 的采样阶段及 IDM 临时视频 KV 的使用范围，最后还原物理动作、解码并累计预测 RGB。处理计算失败和 episode 重置 | 网络消息、数据集路径选择、完整 episode 循环、写输出目录、选择反馈来源 |
| [CachedInference](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L24) 及其子类 | 每个实例维护一个 CFG 分支的文本和观测视频 KV。Policy / IDM 子类复用这些 KV，在给定时间步执行一次模型前向，返回视频或动作的速度预测。IDM 子类还提供临时挂载和恢复生成视频 KV 的接口 | 遍历去噪时间步、合并 CFG 分支、选择采样阶段 |
| Sampler（[sampling.sample_block](../../veomni/models/diffusers/causal_cosmos3/inference/sampling.py#L18)） | 执行一个采样阶段。初始化噪声，遍历调度器的时间步，调用对应的 `CachedInference` 子类计算速度，按需合并 CFG 分支，再以 `scheduler.step()` 更新样本。返回该阶段的结果和随机种子 | 决定 Policy / IDM 的阶段顺序、维护跨块观测 KV、推进 episode |

Session 仍负责把客户端的每步多相机观测转成训练布局的 RGB 序列，保留现有
`_cameras()` / `_compose()` / `Unified55Adapter`。离线 reader 负责相应的数据集适配。
两边复用现有 `camera_layout` 等数据工具；Pipeline 接收统一张量，不解释相机协议字段。

在线服务接纳连接后，在处理请求的线程调用 `session.pipe.bind_execution_device()` 选择设备，再重置会话并发送元数据。[连接初始化](../../tasks/client_server/server/server.py#L62)

#### 例：请求 35 个动作会得到多少帧？

沿用上面的默认配置，离线 teacher forcing 需要预测两个完整块。**动作保留 35 个**，因为 Runner 取第一块的 32 个和第二块的前 3 个。**预测视频有 16 帧**，因为 Pipeline 按完整块保存，每块 8 帧。**真实视频有 9 帧**，来自初始观测（第 0 步）和第 4、8、…、32 步。这组数量由 CPU 功能测试覆盖。生产 checkpoint 的 NPU 延迟、长 episode 显存和 RoboTwin 成功率仍待实测。[尾块与导出测试](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L551) · [验证环境与范围](causal_cosmos3_inference_implementation_zh.md)

### 3.3 生命周期与内存归属

- Pipeline 通常随服务进程或离线作业存活，加载权重一次；内部计算状态属于当前 episode。
- ServerSession 可跨连接复用；新连接获得独占使用权后，Server 先绑定执行设备并调用 `session.reset()`，
  转调 `pipeline.reset()` 清空旧计算状态、协议进度与累计视频，再发送 metadata 和处理请求，不依赖客户端先发送 reset。
  正常断开或错误断开均只在旧请求计算退出后释放连接占用，不在连接处理器 finally 中执行 episode reset。
  连接内显式 reset 仍转调 Pipeline；在线输入校验或请求处理失败终止当前连接，不终止整个服务进程。
- OfflineRunner 读取本次输入后，调用 `pipeline.reset(prompt=caption, fps=resolved_fps)` 绑定 prompt/FPS 并清空旧序列；取得累计 RGB 快照、完成结果收集后，在 finally 中调用 `pipeline.reset()`，异常也释放缓存。
- 流式编解码特征属于 Pipeline 持有的 VAE，全部 CFG 历史 KV 属于 Pipeline；IDM 生成视频 KV 是同一 video_cache 的临时后缀，动作阶段结束即移除。
- 所有成功块的预测 RGB 由 Pipeline 的 `video_prediction` 持有，与历史 KV 分开保存；Session 不再累计录像 latent。
  Session 负责响应封装和 MP4 编码，Runner 持有导出结果快照与 GT。读取不清空累计视频，显式 reset、
  新连接接入时的 reset 或服务关闭清理才释放；无新连接时，断开后剩余缓存与视频继续占用内存。
- 同一 Pipeline 一次处理一个 episode。调用方串行执行 reset、逐块预测和视频读取。在线服务由连接独占并逐条处理请求，shutdown 等待在途调用完成后清理。离线 Runner 在同步循环内逐块调用。

### 3.4 Pipeline 的内部字段与 reset

字段名为实现建议，不作为调用方直接访问的接口：

| 内部内容 | 更新方式 | reset 行为 |
| --- | --- | --- |
| `vae` 内的 `_enc_feat_map` / `_feat_map` | 新 RGB 推进编码缓存；已提交观测 latent 推进解码缓存，当前预测在临时解码分支中处理 | 调用 `vae.reset_stream()` 清空两套缓存，不重载权重 |
| `kv_caches` | `update_und_cache` 初始化 cond/uncond 文本 KV；`update_video_cache` 提交视频历史；IDM 动作阶段临时追加生成视频 KV，结束后恢复 | 丢弃全部缓存对象及其文本、视频 KV 和位置 |
| `next_frame` | Pipeline 唯一可变时间游标，表示下一段尚未提交为观测的绝对 latent 起始索引；encoder、全部 CFG 历史 KV 和观测 decoder 更新成功后增加本次 latent 数；预测不推进 | 归零，等待初始 latent 0 |
| 本 episode 的 `caption` / `self.fps` | `reset(prompt=..., fps=...)` 绑定任务描述与动作控制 FPS；视频 FPS 由 `self.fps / geometry.video_stride` 推导 | 清除旧绑定后采用本次参数；未提供的字段为 None，不继承旧值或自动读取配置 |
| 本 episode 绑定的 task/masks/几何 | 首次块输入绑定，后续输入校验一致 | 清除，允许新 episode 重新绑定 |
| IDM 临时视频段与恢复信息 | 调用局部保存各 CFG 分支追加前的历史 KV、长度与位置；生成 V 的 KV 临时追加，动作阶段退出时恢复 | 清除临时视频段及恢复信息 |
| 观测 decoder 上下文 | 与每批观测同步更新，不另存解码计数；预测在临时快照中解码后恢复 | 清空观测 decoder 缓存；临时快照随调用释放 |
| `video_prediction` | 整次预测及解码成功后按顺序追加整块 CPU RGB uint8 预测帧，不按 KV history 淘汰，不用于驱动计算位置 | 清空所有累计块；在线断开不清空，新连接接入时 reset，旧视频不能跨连接读取 |
| `needs_reset` | 计算失败后需要重置 | reset 成功后清除，恢复可接收首帧的状态 |

删除 Pipeline 的 `next_block_index`、`observation_revision`、`decode_revision`，以及 cache 的
`revision` 和独立可变 `next_frame` 副本。各分支只接收 Pipeline 指定的观测/目标位置；
持久 `frame_ids` 保留为 KV 内容的绝对位置元信息，不作为独立游标推进。
预测位置表按本次调用的目标起点派生并在去噪期间复用，不另用版本号管理有效性。
所有阶段与临时结果限定在同一次串行调用内；不返回可复用的计算上下文，也不另存 episode 代次计数。
跨 reset 的旧请求由 Session/Runner 的生命周期隔离，不能仅凭相同帧索引识别不同 episode。

模型、VAE 权重、processor、tokenizer、采样配置和 loading_report 不随 reset 释放。
reset 可以重复调用，但不能与推理同时执行；释放缓存引用不承诺设备内存池立即归还全部显存。

### 3.5 `Cosmos3VideoVAE` 的流式接口

下列三个方法均为拟新增 API，替代当前
[StreamingVideoEncoder](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L123)
封装；保持同一份 Wan VAE 权重，不修改 Diffusers 安装包。

| 方法 | 输入 / 输出 | 缓存语义 |
| --- | --- | --- |
| `encode_stream(video)` | 新增 RGB uint8 `[3,T,H,W]` → 新增归一化 FP32 latent `[C,Tz,Hz,Wz]` | 直接调用 `self.vae.encoder(..., feat_cache=self.vae._enc_feat_map, feat_idx=[0])`，跨调用保留编码历史 |
| `decode_stream(latents, *, commit_cache=True)` | 新增归一化 latent `[C,Tz,Hz,Wz]` → 新增 RGB uint8 `[3,T,H,W]` | 直接调用 `self.vae.decoder(..., feat_cache=self.vae._feat_map, feat_idx=[0], first_chunk=...)`；默认提交本次 decoder 缓存更新，False 时使用已有历史解码，成功后恢复调用前的 decoder 状态 |
| `reset_stream()` | 无输入 / 无返回值 | 调用 `self.vae.clear_cache()`，同时清空 encoder / decoder 缓存及底层索引；不重载权重 |

VAE 构造后先执行一次 `reset_stream()`，保证冷启动时两套缓存字段已经存在。
Pipeline 统一通过 `reset(prompt=None, fps=None)` 转调 `vae.reset_stream()`；
同时清理 Pipeline 的几何绑定、观测 decoder、KV、IDM 临时缓存，并将 next_frame 归零。VAE 层统一使用 `reset_stream()`，
不新增 `reset()` 别名，也不保留 `stream_encoder()` 工厂。

#### 增量编码与解码

- `encode_stream()` 保留当前流式编码的像素归一化、可选 patchify、时间分块、quant_conv、
  后验均值和 latent 归一化，不直接套用每次清缓存并重走首帧逻辑的 `_encode_pixels()`。
  首次输入必须恰好一帧，之后为时间压缩倍率的正整数倍；只返回本次新 latent。
- `decode_stream()` 先反归一化并执行 post_quant_conv，逐 latent 调用底层 decoder，
  再做可选 unpatchify、有限值检查、clamp 和 uint8 转换，保持当前 RGB 输出精度与设备契约。
  不调用会清缓存的高层 `self.vae.decode()`。仅整条流的第一个 latent 使用 `first_chunk=True`；
  首次调用可含多个 latent，后续 latent 均按非首块处理。时间倍率为 4 时，首次 N 个 latent
  输出 `1 + 4*(N-1)` 帧，后续 N 个输出 `4*N` 帧；输出不重复历史 RGB。
- `commit_cache` 为仅限关键字的参数，默认 True，控制是否提交本次解码产生的 decoder 缓存更新。
  两种模式都会使用已有历史，解码过程中也都会更新当前分支缓存。True 用于正式观测，成功后
  提交本次缓存更新；False 用于预测，在 VAE 内部保存并隔离 decoder 状态，
  解码成功后恢复，再返回 RGB。它不表示无历史解码，也不修改 encoder 缓存。
  恢复涵盖缓存槽位、上采样标记、索引及首块判断状态；冷启动下的临时解码完成后仍恢复为空流，
  下一次正式解码仍按首块处理。解码或恢复失败时清理流状态并抛出，不允许恢复旧状态后继续推理。
  Pipeline 的目标范围校验、整块帧数校验、CPU 转换及累计结果由 `predict_next_block()` 负责，
  不下沉至 VAE；具体快照隔离与异常约束见第 5.5 节。
- 两个方法都使用 no-grad，保持原有 autocast/dtype 规则；每个内部时间块的 `feat_idx`
  重新从 0 开始，不能把层索引当作累计时间位置。解码缓存包含上采样初始化标记，不能只保留 Tensor 项。
- 为使 `reset_stream()` 仅需调用 `clear_cache()`，编解码是否开始分别从各自空缓存状态推导，
  不另存会在 reset 后残留的首帧标记或 `shape`。VAE 方法负责本次输入格式、空间对齐、通道和时间长度校验；
  跨调用尺寸不变由 Pipeline 的 episode 几何绑定保证，包含 RGB 和 latent 两种尺寸。
  单独调用 VAE 的使用者也必须遵守固定几何契约，切换视频先 reset。
- 编码与解码正常推进时互不清缓存；计算失败则清理流状态并向上抛出，Pipeline 使整个 episode
  失效，不能只清 VAE 后继续使用旧 KV。未修改状态前的输入校验失败遵循第 4.5 节。
- 直接调用 decoder 不经过 Diffusers 的空间 tiling 分支。本方案先限定非 tiled 流式编解码；
  遇到启用 tiling 的流式请求须明确拒绝，不能静默绕过。若以后支持，须按空间 tile 分别保存历史并单独验证。

#### 普通编解码与流式缓存隔离

当前 [完整编码](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L48) 和
[decode](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L105) 都会清缓存；
当前环境的 `AutoencoderKLWan.clear_cache()` 同时把 `_enc_feat_map` / `_feat_map` 重新绑定为空列表，
并重置 `_enc_conv_idx` / `_conv_idx`。因此只删除外层 finally 中的清理不足以保护历史，
底层高层 encode/decode 仍会清理。

保留 `forward()` / `encode_pack()` / `decode()` 处理独立完整视频的语义。离线预测录像直接使用累计 RGB。
这些方法进入时保存两套缓存与索引引用，使用空的临时缓存计算，在 finally 中先清理临时状态再恢复原引用；
不能让完整视频计算修改活动流的列表。这里利用 clear_cache 重新绑定列表的行为，不需要复制历史 Tensor。
实现时需核对实际 Diffusers 版本；普通调用发生异常也必须恢复引用，再由推理上层决定整条 episode 失效。
这与第 5.5 节预测分支的快照不同：后者会修改活动 decoder 列表，必须隔离其写入。

一个 VAE 实例只承载一条编码流和一条持久解码流；普通操作的临时缓存切换、预测分支和 reset
全部串行执行。Session/Runner 不持有或传递这些缓存，内部快照也不成为外部推理状态类。

### 3.6 唯一时间游标、生成范围与 mRoPE

`next_frame` 的单位固定为 **video latent 帧**，不是 RGB 帧、动作步或 mRoPE 坐标。
索引相对于本次 reset 后的序列；离线 reader 的数据集起始偏移与时间戳由 Runner 另行映射。
reset 后为 0；初始 RGB 生成 latent 0，观测更新成功后变成 1。
后续每批完整观测增加一个 latent 块；预测、IDM 临时 KV 与预测解码均不推进它。

观测更新完成后，将 `n = next_frame` 固定为本次调用的目标起点。以下均为局部派生值，
不存为第二套进度状态；范围统一使用左闭右开区间：

```python
A = geometry.actions_per_block
S = geometry.video_stride
C = geometry.temporal_compression
B = A // (S * C)                 # 每块 latent 数
V = A // S                       # 每块 RGB 帧数
action_start = (n - 1) * S * C    # 零起始动作数组索引
video_start = 1 + (n - 1) * C     # 采样后 RGB 序列索引，初始 RGB 占 0
```

| 对象 | 完整生成范围或位置 |
| --- | --- |
| video latent | `[n, n+B)` |
| 采样后的 RGB 视频 | `[video_start, video_start+V)` |
| action 数组 | `[action_start, action_start+A)` |
| 当前 state 的 latent 位置 | `n-1` |
| action mRoPE 起始步位置 | `action_start+1`，沿用现有从 1 开始的约定 |

`A`、`S`、`C` 必须为正整数且 `A % (S*C) == 0`，沿用
[Geometry](../../veomni/data/causal_cosmos3/transforms/processing.py#L35) 的整组 latent 约束。
因此仅有 actions_per_block 与 video_stride 还不足以换算 latent 位置，必须使用 VAE 时间压缩倍率。
Pipeline 为每块生成完整动作和视频。Runner 仅保留尾块有效动作；视频保存该块全部 `V = A // S` 帧，包括尾块中超出所请求动作步数的预测帧。
这些预测帧不推进观测时间游标。

默认 `A=32, S=4, C=4` 时：

| 观测更新后的 n | 目标 latent | 目标 RGB 索引 | 目标 action 数组索引 |
| --- | --- | --- | --- |
| 1 | `[1,3)` | `[1,9)` | `[0,32)` |
| 3 | `[3,5)` | `[9,17)` | `[32,64)` |
| 5 | `[5,7)` | `[17,25)` | `[64,96)` |

预测 latent 1、2 完成后 n 仍为 1；下次显式反馈编码并提交到 latent 1、2 后，n 才变为 3。
不能按“生成完成”再加 B，否则真实反馈会被错写到后面的时间位置。

#### mRoPE 位置与游标的边界

沿用当前 [缓存位置构造](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L213)
与 [mRoPE 公式](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/mrope.py#L168)，
将原先从 revision 推导的位置改为从上述范围直接构造。每个 CFG 分支的
`position_offset = len(text_ids) + temporal_modality_margin` 在 episode 内固定；不同分支的文本长度可以不同。

- `temporal_offset=position_offset` 是 mRoPE 坐标空间的基础偏移，在 FPS 缩放后相加。
- `start_frame_offset=start` 是本次片段的绝对 latent 起点，在 FPS 缩放前与局部帧索引相加。
- 视频使用 `fps=self.fps/S`、`temporal_compression_factor=C`，默认 base temporal compression 也为 C。
  `t = position_offset + (local_index + start) / (video_fps/C) * (base_fps/C)`。
- 初始 latent 的 start=0、count=1，其所有 patch 的时间坐标均为 position_offset；
  h/w 按 patch 后网格从 0 展开，宽度变化最快。`next_frame=0` 不等于 mRoPE 时间坐标为 0。
- 目标视频使用 start=n、count=B；state 沿用 latent 位置 n-1 和一个空间 token。
  动作使用 start=action_start+1、count=A、1×1 网格、fps=self.fps、
  temporal_compression_factor=1、base_temporal_compression_factor=C，保持现有跨模态位置数学。
- 默认 reset_spatial_indices=True，h/w 不加时间偏移；`next_frame` 不能同时加进 temporal_offset。
  函数返回的第二项 next_temporal_offset 是 mRoPE 坐标偏移，不能拿来更新 next_frame。

`prediction_tables` 可按 video/action/state 分片，在本次多阶段采样中复用；video-only 路径只取
video 部分。它是派生计算结果，不是记录“处理到哪里”的状态。

#### 随机流与兼容性

噪声以 `(base_seed, n, stream)` 为键，video/action/`idm-action-stage` 分流；
不再传递或保存 seed_block、cache_revision 或 episode 块序号。
实现时将当前 [noise_seed](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L301) 的位置参数改为
目标 latent 起点并标记新的随机流方案。相同 base_seed 的结果可能与旧版不同；
固定 seed 用于新实现自身的可复现性，不要求与旧版输出数值相等。

目标采样接口删除 `initial_noise` 参数及其外部噪声注入分支；视频/动作初始噪声始终在采样器内部
按派生 seed 生成，删除参数不意味着取消初始噪声。FixedStep SDE 中途噪声仍由独立的 `sampler`
随机流生成，按同一目标起点和所属阶段派生，不与视频/动作初始噪声共用 Generator。
不增加替代的外部噪声张量、Generator 或随机状态注入参数，也不为数值对照新增测试层噪声重放入口。
本次重构不执行 Policy 数值回归、IDM 分阶段数值测试或 VAE 编解码数值等价测试；
不保存固定噪声与期望输出工件、不制定数值容差。实际生成质量和运行效果由用户后续自行运行判断，
功能验证范围见第 9 节。

## 4. 单块接口设计

以下类型、方法与调用示例均为拟新增 API。调用方通过 reset 和逐块输入推进 Pipeline，
不直接修改其 encoder、cache 或位置，也不创建外部推理状态对象。

### 4.1 Pipeline 公共方法

| 方法 | 输入 / 输出 | 调用者与效果 |
| --- | --- | --- |
| `from_pretrained(checkpoint, config)` | 当前 checkpoint/config 契约 → Pipeline | 服务启动或离线启动，沿用现有加载实现 |
| `reset(prompt=None, fps=None)` | 清空当前序列的 VAE/KV、进度、IDM 临时缓存、解码上下文及累计视频，并绑定可选的任务描述与动作 FPS | 无参调用用于清理；开始 episode 时传入 prompt/FPS。未提供的字段为 None；不重载权重，尚不 prefill KV |
| `predict_next_block(block_input)` | 当前观测及本块条件 → `BlockPrediction`，按配置附带当前块 `video` | 自动完成采样、预测解码、累计 RGB 和块提交，内部 no-grad；调用方无需再解码 |
| `get_video_prediction()` | 无输入 → 全部累计预测 CPU RGB uint8 `[3,T_total,H,W]` 的独立快照；无成功块时返回 None | 只拼接已保存的 RGB，不调用 VAE，不清空累计视频或修改推理缓存；Session/Runner 在 reset 前取出 |
| `bind_execution_device()` | 无返回值 | 在线工作线程或离线执行线程绑定模型设备 |

Pipeline 构造后内部处于一次 reset 后的空序列状态。每个 episode 的上层入口仍显式 reset，
避免复用实例时遗留历史。公共预测接口统一使用 `BlockInput`；Policy 联合生成，IDM 顺序生成视频与动作。
在线、teacher forcing 与 rollout 仅由上层选择块间反馈来源，不改变块内采样条件。

#### 统一 reset 与 prompt/FPS 来源

`reset()` 是唯一的序列重置入口，同时接受可选的 prompt/FPS。拟实现语义如下；以下为伪代码，
校验与清理辅助函数表示职责，不是当前已有函数：

```python
def reset(self, prompt=None, fps=None):
    # 先校验所有提供的参数；失败时不破坏当前序列。
    if prompt is not None:
        validate_nonempty_prompt(prompt)
    if fps is not None:
        validate_positive_finite_fps(fps)  # 拒绝 bool
    clear_episode_state()  # VAE 编解码流、KV、进度、IDM 临时缓存、绑定与失败标志等
    self.next_frame = 0
    self.video_prediction = []
    self.caption = prompt
    self.fps = None if fps is None else float(fps)
```

- `reset()` 无参调用后，prompt/FPS 均为 None；只提供其中一个时，另一个也为 None。
  不沿用上一个 episode 的值，也不在 reset 内读取配置默认值；需要默认 FPS 时由调用方解析并显式传入。
- 首次观测更新/预测前必须通过一次 `reset(prompt=..., fps=...)` 绑定完整的任务描述和动作 FPS。
  参数未绑定时在修改 VAE/KV 前报错；后续 reset 始终清空整条序列，不能用多次 reset 分别补齐字段。
- `self.fps` 绑定后表示动作控制 FPS；结构化 prompt 的 FPS、视频时间位置和导出帧率使用
  `self.fps / self.geometry.video_stride`。`base_fps` 仍是位置编码基准，不作为实际 FPS 的兜底。
- 提供的 prompt 必须非空，提供的 FPS 必须是有限正数且不能为 bool。不能用
  `fps or config["fps"]` 掩盖零等非法输入；Pipeline 的参数校验失败不得自行清除已有序列，绑定不修改配置。
  在线请求触发此错误时，上层仍按第 4.5 节关闭连接；episode reset 推迟到新连接获准接入时，
  不表示允许在原连接修正后重发。
- 改变 prompt 或 FPS 会使历史视频 KV 失效，因此每次 reset 都清理整条旧序列。
  即使传入相同 prompt/FPS，也重新开始；无参 reset 后不能继续使用旧绑定。
- reset 不立即构造文本 KV。首次 `update_video_cache()` 从处理后 RGB 的形状取得
  `image_size`，检测文本 KV 后调用 `update_und_cache()`；后者读取 `self.caption`、
  `self.fps` 和 source 中的视角信息完成 format/tokenize/prefill。同一 episode 后续复用，
  不再由逐块输入重复指定 caption/FPS。这里的两个 cache method 是拟拆分的内部职责。
- Pipeline 始终维护用于预测解码的观测 decoder 缓存，不提供额外开关。
  每次正式提交观测时推进 decoder；每次采样完成后自动在临时分支解码当前预测，再恢复观测缓存。
  在线只返回动作时也执行解码并累计 RGB；返回配置不影响计算或保存。reset 清空旧 decoder
  和 `video_prediction`，详细执行顺序见第 5.5 节。

调用方按以下规则绑定：

| 调用方 | `reset(prompt=..., fps=...)` 的 FPS 参数 |
| --- | --- |
| 默认配置控制的调用 | 调用方读取并校验 `config["fps"]`，再显式传入 |
| ServerSession 控制 | 传入 `session.fps`；客户端请求 prompt 传入 reset 的 prompt 参数，内部存为 caption |
| 数据集 rollout | reader 解析后传入 `initial.fps`；数据集 FPS 覆盖 Pipeline 默认配置 |
| 数据集 teacher forcing | 传入 reader 的 `sample["conditioning_fps_action"]`，保持数据集时间尺度 |
| 初始 NPZ rollout | 无显式覆盖时使用配置 FPS；CLI `--fps` 按既有规则覆盖配置，直接 Python 调用也可显式传值 |

NPZ reader 本身需要有效 FPS，Runner 必须先按同一规则解析值供 reader 使用，再将该值传给
`reset(prompt=..., fps=...)`，确保 `initial.fps` 与 `pipeline.fps` 一致。结果时间戳、视频导出及在线 metadata
均使用本次解析后的 FPS；配置快照保留默认值时，运行记录还应明确记录生效 FPS。

### 4.2 `BlockInput`：每次传入当前观测

| 字段 | 约定 |
| --- | --- |
| `pixels` | 已按训练布局缩放拼接、按 video_stride 采样的 CPU RGB uint8 `[3,T,H,W]`；首次 `T=1`，后续为一个完整新增视频块 |
| `anchor_state` | canonical unified55 物理量浮点 `[55]`；不是已经归一化的 state token |
| `state_mask` / `action_mask` | bool `[55]`，来源在 adapter/reader 中确定，跨块不可随意变化 |
| `task` | `policy` 或 `inverse_dynamics` |
| `start_frame` | 本次新增观测的绝对 latent 起始索引，必须为非 bool 的非负整数且等于更新前的 next_frame；初次为 0，随后为 1、1+B、1+2B…；它是输入位置标签，不是额外计数器 |

Pipeline 处理 action/state normalization，构造未知目标，维护内部流式观测上下文，
调用现有采样核心并还原动作。canonical 输入不得再次应用数据源通道 mapping。
caption/FPS 已由 `reset(prompt=..., fps=...)` 绑定，不属于逐块 `BlockInput`；Pipeline 负责组织结构化 prompt 和文本 token。
自主 rollout 产生的 RGB 和动作由 Runner 在下一次调用中显式提供，Pipeline 不自行反馈。
调用方传入的是本次需要处理的观测帧或新增视频片段，不重复传入完整历史，也不传入 KV/encoder。
删除 `BlockInput.block_index`。start_frame 标记的是**输入观测**，不是更新后待预测视频的起点。
它使 Pipeline 能在修改 VAE/KV 前拒绝重复或跳跃输入；只有形状相同的 RGB 无法完成此校验。
Session 从已校验的 observation_step/反馈区间换算输入位置，Runner 从 reader 的切片位置换算；
不得为重发的旧 RGB 随意填上新的 start_frame。该标签不能识别内容伪标或跨 episode 的同号旧请求，
上层必须隔离 reset 前的在途消息，离线切片位置相对本次序列起点计算。
例如在线动作步 step=0 时输入 start_frame=0；后续完整反馈满足 step>=A 且 step%A=0，
其输入 start_frame 为 `1 + (step-A)//(S*C)`，不能直接用更新后的目标起点代替。
自主 rollout 下一次反馈沿用上一结果 latent_range 的起点；teacher forcing 按对应真实区间切片。

### 4.3 离线 teacher forcing 也按块传观测

第一阶段保留 [read_teacher_window](../../veomni/data/causal_cosmos3/readers/observation.py#L130)
已有的样本契约，由 Runner 切片并适配成 `BlockInput`，不把完整 teacher sample 交给 Pipeline：

- 第一块传初始 RGB 帧，后续传上一块真实视频对应的新增观测片段；每次都提供当前物理状态 anchor。
- reader 中 `anchors` 已是 canonical 物理量，适配时使用它而不是已归一化的 `states`；
  复用映射后的 masks，Pipeline 负责本次归一化，不再做第二次通道 mapping。
- Policy / IDM 均不传本块未来真实视频；IDM 在 Pipeline 内部生成 V，再生成 A。
- 真实未来视频只留在 Runner 用于评价/导出；进入下一块后，上一块真实视频才作为新增观测编码。
- Runner 保留真实动作、原始视频、时间戳等评价/导出数据；不把 ground-truth actions 当作 Policy/IDM 条件。
- Runner 按剩余 horizon 裁剪返回的物理动作；reader 的 padding 仅用于整理数据窗口。预测使用完整块的几何和噪声布局。

Pipeline 将统一输入准备为 compact encoded sample、内部 cache branches、decode context 和 anchor，
再执行单块采样与动作还原。compact sample 的局部切片位置只描述张量布局，不是 episode 进度；
绝对位置与随机流统一来自观测更新后的 next_frame，不传 cache_revision 或 block_index。
teacher window 只是 Runner 读取的数据范围。

IDM 始终先单独生成 V，再临时压入 video_cache、生成 A 并移除 V。
Pipeline 统一管理临时缓存生命周期，在线与离线不各自维护采样流程。

以 teacher forcing 的第 n 块为例：先用文本与截至该块开始前的真实观测生成未来视频 `Vn`，
再结合生成的 `Vn` 与当前真实状态生成动作 `An`。本块真实未来视频 `Vn_gt`
不作为这两个阶段的输入。成功后，第一阶段生成的 `Vn` 解码为 RGB，并追加到 `video_prediction`；
保存的是生成视频，不是 `Vn_gt` 或其 VAE 重建。进入第 n+1 块时，才将 `Vn_gt` 作为新增历史观测。

### 4.4 `BlockPrediction` 与输出约定

返回值至少包含：

- `actions`：反归一化、按 anchor 还原后的 CPU 物理动作 `[actions_per_block,55]`，保留有效通道语义。
- `video_latents`：当前目标块的完整预测 latent `[C,block_latents,Hl,Wl]`；不夹带 compact 假前缀。
- `video`：配置 `return_video=True` 时携带本块完整预测 RGB uint8 `[3,valid_video_frames,H,W]`；
  False 时为 None，网络响应省略该字段。只包含当前块，不重复返回历史。
- `action_mask`、`valid_video_frames`、`seeds`。
- `latent_range`、`action_range`、`video_range`：第 3.6 节定义的完整左闭右开生成范围；
  返回动作覆盖 `[action_start, action_start + actions_per_block)`，视频 latent 和 RGB 均覆盖完整生成范围。
  这些是结果元信息，不是另一组可变游标；不返回 block_index、版本或可复用解码句柄。
- `structured_prompt` 与该块 geometry 元信息，供首次在线响应和离线记录使用。

每个成功块的 `valid_video_frames` 等于实际解码的整块帧数 `actions_per_block // video_stride`。
Runner 在离线记录中保存有效动作数与 padding 步数；尾块也返回、累计全部预测帧，采样维度和随机流沿用完整块。
IDM 的 `seeds` 保留两个阶段的信息。完整噪声块无需作为客户端响应暴露。

Pipeline 始终维护观测前缀对应的 decoder 特征。每次 `predict_next_block()` 在内部采样完成且临时
KV 已恢复后，校验目标范围和视频 latent 形状，自动调用一次
`vae.decode_stream(prediction.video_latents, commit_cache=False)` 解码完整预测块。
VAE 内部恢复观测 decoder 后返回 RGB；统一入口校验整块帧数并转为 CPU RGB，
整块成功后将该结果追加到 `video_prediction`；不再推进 next_frame。
不能把 compact sample 的零占位当成真实前缀，也不能把预测 decoder 状态直接提交为观测状态。

Pipeline 不再设置独立的 `decode_prediction()` 方法；Session/Runner 不主动解码，也不保留
Pipeline 的整段 latent 解码入口。底层 `Cosmos3VideoVAE.decode()` 保留独立解码能力。
`video_latents` 保留为当前块结果，不为最终录像累计完整预测 latent 序列。

#### 视频返回配置与累计结果

新增 Pipeline 顶层配置 `return_video: false`（默认值）；服务和离线配置使用同名字段。
这是输出配置，不属于 `sampling`，也不作为 reset 参数：

| 配置/请求 | 返回内容 | 解码与累计 |
| --- | --- | --- |
| `return_video=True` | 每次 `BlockPrediction.video` / 在线响应 `video` 为当前块完整预测 RGB | 每块自动解码并持续追加 |
| `return_video=False` | 每次返回动作及原有元信息，不携带 RGB | 仍每块自动解码并持续追加 |
| 客户端请求全部视频 | Session 从 `get_video_prediction()` 读取全部累计 RGB，经既有 `finish_video` 请求封装为 MP4 返回 | 只读取和编码 MP4，不重新执行 VAE 解码，不清空累计结果 |

`video_prediction` 内部建议为按块保存的 CPU RGB 列表；逻辑上等于沿时间维拼接所有成功块的
完整预测 RGB，长度为成功块数乘以每块帧数 `V`。不会因 KV 淘汰、关闭逐次视频返回、
读取录像或进入下一块而丢弃旧块；只在 reset（包括新 episode、新连接接入）或服务关闭清理时清空。
按块追加避免每一步复制完整视频；仅获取全部视频时拼接成独立快照。逐次返回的 `video` 也不得与
内部保存块共享可被调用方修改的存储，避免外部修改破坏最终录像。

离线 teacher forcing 和 rollout 均直接将 `get_video_prediction()` 的完整快照保存为 `generated.mp4`。

| 离线模式 | 视频文件 | 帧来源 |
| --- | --- | --- |
| teacher forcing | `generated.mp4`、`ground_truth.mp4` | 前者拼接各块预测 RGB，后者直接取 reader 按步幅采样并拼接的真实 RGB |
| rollout | `generated.mp4` | 从初始观测开始，用上一块预测反馈继续生成，拼接各块预测 RGB |

teacher forcing 的 `ground_truth.mp4` 保留初始真实观测。设窗口内实际有效动作数为 `N = sample["real_action_steps"]`、视频步幅为 `S = geometry.video_stride`，GT 依次保存窗口相对步 `0, S, 2*S, …, (N // S)*S` 的真实 RGB，共 `1 + N // S` 帧。
Runner 从 reader 已采样的视频取 `sample["video"][:, :1 + N // S]`。尾块不足一个步幅时，只保留已到达的采样点，排除 [reader 为补齐窗口而重复查询的末帧](../../veomni/data/causal_cosmos3/readers/lerobot.py#L291)。两种离线模式均省去整段 GT 的 VAE 重建和重建视频导出。

两种模式的 `generated.mp4` 和 teacher forcing 的 `ground_truth.mp4` 均以本次生效的控制 FPS 除以 `S` 编码。即使 GT 只有初始帧，导出时也显式传入同一帧率。`ground_truth_video_timestamps` 单独保存各帧在数据集中的源时间戳，供回查源数据。

按控制步对照时，预测第 0 帧与 GT 第 1 帧同属窗口第 `S` 步，双方共有 `N // S` 个预测采样点。以默认几何为例，`N=3` 时预测有 8 帧，GT 仅含初始帧，共有采样点为 0；`N=35` 时预测有 16 帧，GT 有 9 帧，可对照第 4 至 32 步的 8 帧。

`generated.mp4` 的首帧是第一块的首张预测 RGB。以 `A=32, S=4, horizon=3` 为例，一次成功预测返回 3 步动作，录像保存全部 8 帧预测。
在线最终录像直接使用累计预测帧，因此不再额外包含旧路径的初始 latent 重建帧。
RoboTwin 的 `prediction.mp4` 保存所有成功预测块的全部有效预测帧。即使机器人在最后一个动作块中途结束，
该块的预测视频也完整保留；实际执行步数单独记录在 `executed_steps`。
`finish_video` 在没有成功块时返回明确的“尚无预测视频”错误，在线按第 4.5 节关闭连接并释放占用；
正常读取可重复执行，读取后可继续推理。

离线 rollout 必须取得本块 RGB 作为下一次反馈，调用方构造 Pipeline 时设 `return_video=True`，
Runner 在运行前检查该配置；关闭时提前报错并提示开启，不能在循环中临时重解码或静默切换配置。
这是逐次返回配置的用途，不改变所有模式均自动解码并保存的规则。teacher forcing 可关闭逐次返回，
结束时读取全部累计视频。Session 将当前块 `video` 转成 wire 支持的 CPU uint8 数组，沿用视频 FPS
`pipeline.fps / geometry.video_stride`，不得把它当作客户端真实观测自动反馈。

### 4.5 Pipeline 推进、reset 与失败语义

1. 先校验输入类型、start_frame、几何、mask、prompt 及生命周期标志，再修改编码器或缓存。
   调用方等待本次预测返回后再发起下一次调用。统一入口按任务顺序完成观测更新、采样和解码。
2. 消费本次反馈，同步更新 encoder、全部 CFG 历史 KV 和观测 decoder，成功后才推进 next_frame。
   冻结本次局部目标范围，采样、解码并恢复观测 decoder；整次成功后追加 RGB，不再推进游标。
   next_frame 表示观测边界，不表示已成功输出多少块；同一调用只能追加一次结果。
3. VAE/KV 已经变更后发生异常，不能只回滚游标并继续：先完成临时作用域清理，再调用
   `vae.reset_stream()` 清空编解码缓存，释放 KV、IDM 临时段及快照，并设置 needs_reset。
   失效后的 next_frame 不可用于继续计算，显式 reset 才重新置零；预测解码失败同样执行此规则。
   Pipeline 内部失效处理保留此前成功块的 video_prediction，失败块不追加；失败清理后不得再恢复旧缓存。
   在线断开不额外 reset，剩余状态和累计视频留到新连接接入时清空；原连接已经终止，
   新连接在任何请求前必须 reset，因此不提供跨连接获取旧录像的窗口。
4. 在线输入校验及请求处理失败统一按下述连接终止契约处理，不能仅返回错误后继续收取下一条消息。
   OfflineRunner 仍终止本次运行、在 finally 中 reset 后向外抛出异常，不涉及 WebSocket。
5. 输入校验失败且尚未修改状态时，Pipeline 校验本身不推进或破坏 VAE/KV、next_frame；
   在线 Server 随后仍关闭连接，待当前计算退出后仅释放占用；新连接接入时才 reset 全部
   episode 状态，不支持在原连接修正后重发。
6. Runner 按 horizon 结束循环，汇总有效动作并读取累计视频。
7. 显式 reset 清除失败标记、累计视频和全部序列数据；需要视频时必须先读取独立快照，再 reset。第一帧到达后重新初始化缓存。失败清理本身不能将 Pipeline 自动恢复成可重试状态。

#### 在线错误响应、断开与新连接 reset

以下为目标协议，覆盖请求解包、字段/顺序校验、观测预处理、Pipeline 计算、动作协议转换、
响应序列化/发送以及 reset/finish_video 请求处理中的错误。输入问题包括 start_frame 或
observation_step 不匹配、帧数/shape/dtype 错误、无效状态、缺失 prompt/FPS、未 reset 就改变
task/mask/几何等；不再区分“可在原连接修正”的输入错误与需要终止连接的计算错误。

1. 首次错误后停止处理该连接的后续请求，包括已排队的消息，不继续预测、不重放旧响应。
2. 服务端打印详细错误：处理阶段、错误类型；涉及输入校验时记录字段名、期望值和实际值；张量记录 shape、dtype、
   帧数和必要的无效位置摘要，不打印整段图像/张量。异常日志包含 traceback；发送/关闭/清理再次
   失败时补充日志，不覆盖最初原因。
3. 连接仍可写时尽可能发送一次错误响应，保留既有 `error` 字段，并设置 `reset_required=true`、
   `connection_closing=true`，附机器可读的 `error_code`。即使 Pipeline 尚未修改状态，这两个标志
   也为 true，表示当前连接即将终止，客户端必须重连开启新 episode，而非在原连接发送 reset。
   例如：

   ```json
   {
     "error_code": "INVALID_OBSERVATION",
     "error": "pixels 帧数错误：期望 8，实际 7",
     "reset_required": true,
     "connection_closing": true
   }
   ```

4. 随后关闭 WebSocket：输入/协议约定错误使用关闭码 `1008`，内部处理异常使用 `1011`。
   已断开的连接不保证收到错误响应或关闭码；错误响应发送失败仍关闭并最终释放占用，不循环重发。
   正常退出、shutdown 和单客户端准入拒绝沿用各自的关闭流程。
5. 当前请求计算与临时 KV/decoder 作用域退出后，连接处理器 finally 只释放连接占用并移除
   连接登记，不调用 Session/Pipeline reset；错误响应或关闭再次失败也必须进入该 finally。
   WebSocket 断开不等于模型计算已经停止，旧计算未退出时仍持有占用，其他连接按单客户端规则拒绝。
   若请求在输入校验阶段失败或计算已退出，则直接释放，无需额外等待。
6. 下一条连接获得占用后，Server 在该处理线程绑定执行设备，主动调用 `session.reset()`，
   转调 `pipeline.reset()` 清空旧 VAE/KV、prompt/FPS、位置、协议进度及累计视频；成功后才发送
   metadata 并处理任何请求（包括 infer、reset、finish_video）。不要求客户端主动发送首个 reset。
   初始化/reset 失败则记录错误、关闭新连接并释放占用，不进入请求循环，也不允许读取残留状态。
7. 客户端收到错误响应或连接断开后停止当前请求流程，不自动重发旧请求或重复执行旧动作。
   重连后以当前真实图像和状态开始新 episode；服务端不将生成成功视为客户端收到或机器人执行完成。
   Pipeline 已成功、但 Session 动作转换或响应发送失败，也按同一断开、释放占用及新连接 reset 规则处理。

断开不执行 episode reset，不改变第 4.5 节前述 Pipeline 计算异常的失效处理：临时作用域仍须
退出，已损坏的计算缓存仍按其异常契约释放并标记 needs_reset；Server 不在 finally 重复整条 episode 重置。
如果一直没有新连接，未被异常清理释放的缓存、协议字段和累计视频会继续驻留，直到显式 reset
或服务关闭。shutdown 仍先等待在途计算退出，再由服务所有者清理；模型权重在服务运行期间保留。

Pipeline 计算成功、响应交付与机器人执行是不同完成点；本方案不增加请求去重、响应重放或
断线续跑。旧录像虽可能在断开后暂留内存，新连接的强制 reset 仍使其无法跨连接获取；本次也不新增失败录像自动落盘。
需要保留的视频必须在连接正常期间成功获取，已经交付的独立结果/视频快照不受清理影响。

Pipeline/cache 的计算状态、输入校验和种子均不再使用 revision 或块计数。
在线 observation_step/executed_steps 仍属于协议中的动作步校验；为保持既有客户端兼容，
成功响应的旧 `revision` 字段可由完整 action_range 的结束位置除以 actions_per_block 派生，
从 1 开始，不另存计数、不传回 Pipeline，也不用于驱动计算。初次响应由本次输入 start_frame=0 判断。
当前 [ObservationSequence.prepare](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L774)
的内部 revision 及 [Session](../../tasks/client_server/server/session.py#L286) 的自增响应计数在迁移时移除。

### 4.6 Pipeline 内部三个计算方法

下列接口均为目标设计，当前源码尚未实现。这三个方法与预测解码一起由 `predict_next_block()` 编排，
Session/Runner 不需要接触 encoder/KV 或分别管理各阶段进度。方法不再接收外部构造的完整
`sample` 字典；需要的 compact sample 由 Pipeline 内部按显式输入构造。

| 方法 | 核心职责 | 不承担的职责 |
| --- | --- | --- |
| `update_und_cache(*, image_size, task=None)` | format prompt、tokenize、创建或复用文本 KV | 编码视频、采样动作、推进 next_frame |
| `update_video_cache(pixels)` | 检查文本 KV、编码新增观测、同步更新历史视频 KV 与观测 decoder，成功后推进 next_frame | 当前块去噪、自动采用预测视频作为历史 |
| `_sample_stage(..., ranges)` | 读取文本/视频缓存，按本次局部范围执行 video/action/video_action 采样及动作还原 | 永久提交预测视频为观测历史、推进 next_frame |

#### `update_und_cache()`：文本准备与缓存

```python
def update_und_cache(self, *, image_size, task=None):
    ...
```

- 调用前必须完成 `reset(prompt=..., fps=...)`。从 `self.caption`、`self.fps / geometry.video_stride`、
  `image_size` 和 source 的视角/布局信息构造结构化 prompt，再 tokenize；不要求调用方重复提供 caption/FPS。
- `und` 指模型的 understanding 文本分支，不等同于 CFG 的 `uncond`。条件分支始终构造；
  CFG 开启时还按现有负向 prompt 契约构造独立的无条件分支，不能把条件文本 KV 直接共用给它。
- 缓存缺失时完成文本 prefill；已存在且文本、几何及固定配置一致时复用。
  已有视频历史时不得仅替换文本 KV，因为历史视频层表示已经依赖文本条件；需要 `reset(prompt=..., fps=...)` 重开序列。
- 文本 KV 可以先于视频历史存在，此时视频 KV 为空，不能开始预测。
  [CachedInference 初始化](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L27)
  完成文本 prefill；首帧视频 KV 由随后调用的 `update()` 写入。
- 本方法只更新 Pipeline 持有的文本缓存及 prompt/token 元信息，不向调用方返回可变缓存。

#### `update_video_cache()`：推进历史观测

```python
def update_video_cache(self, pixels, *, start_frame, task=None):
    ...
```

`pixels` 沿用 `BlockInput.pixels` 的 CPU RGB uint8 `[3,T,H,W]` 契约；
不接收 observation_index 或 revision；统一入口已校验 block_input.start_frame 等于更新前的 next_frame。
caption/FPS 从 `reset(prompt=..., fps=...)` 绑定的 Pipeline 字段读取，不作为该方法参数。

1. 检查 prompt/FPS 已绑定、序列可用且当前处于统一入口的观测阶段；以局部 start 保存更新前的
   next_frame。start=0 表示初始观测，随后只能接收完整反馈块，不允许在预测阶段重新进入。
2. 从 `pixels.shape[-2:]` 取得 `image_size`，校验它与已绑定布局一致；检查各 CFG 分支的文本 KV，
   缺失时调用 `update_und_cache(image_size=...)`。必须在推进 VAE/视频历史前完成文本准备。
3. 用 `vae.encode_stream()` 编码新增 RGB；首次必须得到一个 latent 帧，后续必须得到
   `geometry.actions_per_block // geometry.actions_per_latent` 个新 latent 帧。
4. 首次初始化视频历史，后续将新观测追加到各 CFG 分支。观测索引为 `[start,start+count)`，
   count 为本次新 latent 数；分支只使用显式位置，不维护独立游标或版本。
   保留原有绝对位置和历史预算淘汰规则；部分更新失败按第 4.5 节让整条序列失效。
5. 将本次已提交观测 latent 送入 `vae.decode_stream()`，丢弃其 RGB，
   使 decoder 历史与全部分支包含同一观测前缀；不累计完整 latent 前缀，不保存解码版本。
   编码、全部分支和 decoder 均成功后，一次性设置 next_frame=start+count。
   IDM 的生成视频临时 KV 不经过此方法，不推进观测 encoder/decoder。
   方法不向 Session/Runner 暴露 KV；此步失败也让整条序列失效，不能只恢复游标后重试。

在线输入来自真实执行反馈；teacher forcing 来自数据集；自主 rollout 来自上一次生成视频的
RGB 解码结果。方法只消费显式传入的观测，不自行选择反馈来源。RGB 帧块及尾块规则继续沿用第 4.2/5.4 节。

#### `_sample_stage()` 执行当前块的一个采样阶段

```python
def _sample_stage(
    self,
    *,
    anchor_state,
    state_mask,
    action_mask,
    stage,                       # "video" / "action" / "video_action"
    ranges,                        # 本次调用从 next_frame 派生的不可变范围
):
    ...
```

- 校验文本与初始视频历史已建立、观测阶段已完整结束，且 ranges.latent_start == next_frame。
  ranges 由统一入口在观测更新后创建，不接受上层构造；持久 frame_ids 的末帧应为 next_frame-1。
  `anchor_state` 和 mask 沿用 `BlockInput` 契约；阶段选择由 `stage` 明确控制，
  有效通道 mask 不充当“是否生成该模态”的开关。
- 不再接收 `condition_video`、`condition_video_latents` 或 `condition_actions` 参数。
  视频 V 在 Pipeline 内部生成并写入临时缓存；动作阶段从缓存读取，不由调用方传入视频条件。
- `video` 阶段只有视频噪声和视频去噪目标；不构造参与 attention 的当前块动作 token，
  不采样动作噪声、不计算动作速度，也不能以零动作条件或联合生成后丢弃动作代替。
  视频仅关注文本、历史视频和本块含噪视频。当前状态首次用于动作去噪。
  输出完整 padded 当前块视频 latent，视频 token 使用本块的绝对位置。
- `action` 阶段要求同一次调用、相同 ranges 的临时 V 已在所有 CFG 分支就绪；
  缺失、过期或部分分支未准备成功时拒绝执行。只采样动作噪声并计算动作速度，固定视频 KV 在去噪中复用。
- `video` / `video_action` 不允许在已有临时 V 时开始；每次去噪不改写缓存。
  本方法不调用 `update_video_cache()`，不推进 next_frame；临时 V 的压入/移除由统一入口负责。

| `stage` | 当前块条件 | 采样及输出语义 |
| --- | --- | --- |
| `video_action` | 文本、历史视频、当前状态 | 联合生成视频与动作，即 Policy |
| `video` | 文本、历史视频 | 仅生成视频 V，作为 IDM 第一阶段；不返回临时动作 |
| `action` | 文本、历史视频、当前状态，以及 video_cache 内本块临时 V | 仅生成动作 A，作为 IDM 第二阶段；不重新生成视频 |

在线、teacher forcing 和 rollout 的 IDM 均按阶段解释 `sampling.steps`。使用 UniPC 时，`steps=20` 表示 V 去噪 20 步、A 去噪 20 步，每个块共 40 次 scheduler 更新。两个阶段分别从各自 schedule 的第一步开始，中间的干净 V prefill 单独执行。
启用 [FixedStepSampler](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/fixed_step.py#L30) 时沿用现有 `t_list` 优先级，每个阶段各走一遍完整的固定时间表，实际更新次数取该表的区间数。

video-only 的条件语义在本次设计中已确定；当前源码仍需实现对应 token/attention/采样路径，
不能把本表当作已有能力。它不接收给定动作，不属于 FD；FD 拒绝规则保持不变。
单阶段结果携带该阶段生成的 latent 或物理动作、mask、长度和种子元信息；
完整 `BlockPrediction` 由统一入口组装，IDM 的最终视频来自第一阶段。
这里的“最终视频”就是首次视频去噪得到的 Vn；动作阶段不另生成或替换视频。

#### `predict_next_block()`：三个方法的编排与提交

先完整校验 `BlockInput`，再调用一次 `update_video_cache()`；该方法按需调用 `update_und_cache()`。
观测提交完成后固定 `start = next_frame`，按第 3.6 节创建本次局部 ranges 与分支位置表，
直到输出提交前不再更新观测。阶段范围不能根据追加临时 KV 后的 token 长度重新推算。
随后按任务选择，teacher forcing、在线和自主 rollout 共用同一块内算法：

| 上层任务 | 当前块执行顺序 |
| --- | --- |
| Policy | 一次 `stage="video_action"`，联合得到 V 和 A |
| IDM | `stage="video"` 得到 V → 将 V 的 KV 临时压入 video_cache → `stage="action"` 得到 A → 移除临时 V |

IDM 的具体步骤：

1. 在当前观测历史上仅对视频去噪，得到完整当前块 V；尚未修改 video_cache。
2. 保存各 CFG 分支原有缓存与元信息，按去噪完成的 V 在 `t=0` 重新 prefill KV，
   将本块视频 KV 作为同一 video_cache 的临时后缀压入。不能使用最后一次含噪 forward 的 KV，
   也不经过 VAE 解码再编码。临时段的 attention、位置和恢复契约见第 5.3 节。
3. 在“文本 + 历史视频 + 临时 V + 当前状态”的条件下，仅对动作去噪，得到 A。
   两阶段使用同一局部 start/ranges、anchor 与 masks；动作阶段保留独立的 `idm-action-stage` 噪声流，
   各运行方式使用相同阶段种子规则。视频阶段不消耗动作随机流。
4. 在 `finally` 中移除刚压入的生成视频 KV，恢复全部 CFG 分支。
   成功、动作采样异常和部分分支 prefill 失败都必须执行清理；中途失败继续按第 4.5 节使序列失效。
5. 缓存恢复成功后，组装 V + A 的 `BlockPrediction`；自动解码 V 一次，恢复观测 decoder，
   追加整块预测 RGB 到 `video_prediction`，next_frame 保持不变，等待下一次显式观测反馈。

临时 KV 被移除不等于丢弃视频结果：V 的 latent 保留到结果解码完成，再按正常生命周期释放。
阶段间不 reset、不推进 next_frame、不将临时 V 留给下一块作为历史。
当前 [sample_rollout_block](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L834)
仍是联合 prior 后重采样动作，必须替换其 IDM 编排；共享去噪积分器，无需复制第二套积分循环。
`BlockInput` 仅保留任务、当前观测及其 start_frame、状态与 mask，不暴露内部阶段或条件视频参数。

## 5. 缓存与反馈必须保留的语义

### 5.1 缓存分类

| 状态 | 所有者 | 何时更新 / 释放 |
| --- | --- | --- |
| 流式 VAE 编码特征 `_enc_feat_map` | Pipeline 持有的 `Cosmos3VideoVAE` | 新观测 RGB 编码时更新；pipeline.reset/失败通过 reset_stream 释放 |
| 流式 VAE 解码特征 `_feat_map` | 同一个 `Cosmos3VideoVAE` | 随每次已提交观测推进；预测仅临时分支解码后恢复；pipeline.reset/失败释放 |
| 文本与 clean 视频 KV | Pipeline 直接持有的各 CFG 分支 `CachedInference` | `update_und_cache` 构造文本 KV；`update_video_cache` 首帧 prefill/后续完整反馈块 update，视频按历史预算淘汰；pipeline.reset/失败释放两者 |
| 当前 IDM 生成视频 KV | Pipeline 管理各 CFG 分支的临时视频后缀 | V 去噪后 prefill 并压入；动作阶段退出时移除/恢复；不跨请求保存，不参与历史淘汰 |
| `video_prediction` | Pipeline | 每次成功预测自动解码后追加整块预测 CPU RGB；读取不消费、失败保留已成功块，显式 reset 清空 |

当前待迁移的实现分别见 [VAE stream encoder](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L123)、
[VAE 完整解码](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L105)、
[CachedInference](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L24)、
[CachedIDMInference](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L268)。
Policy 与持久观测缓存保留原有 attention、mRoPE、prefill 和 eviction 数学。
IDM 新增无动作 token 的视频去噪与临时视频 KV；条件 prefill 复用 clean 视频的逐层计算，但存储和生命周期按第 5.3 节调整。

### 5.2 唯一执行路径：streaming + KV

Pipeline 初始化/reset 时调用 `vae.reset_stream()` 清空编解码流；`reset(prompt=..., fps=...)` 绑定文本/FPS。
第一帧到达后，`update_video_cache()` 检查并调用 `update_und_cache()` 建立文本 KV，再建立视频历史；
随后每个完整反馈块仅增量更新视频历史，复用文本 KV。
采样器必须接收已初始化、观测前缀和本次范围一致的 cache branches，不再接受 `kv_cache=None` 作为备用执行路径。
CFG 开启时仍需要条件/无条件两份历史缓存；这与能否关闭 KV 是不同概念。

删除以下推理分支和辅助函数，不迁入新的运行模块或测试工具：

- `sample_window_block()` 及其窗口内 KV 重建逻辑。
- `expand_observation_sample()` 及为无缓存计算保留完整前缀的逻辑。
- `sample_block()` 内 `pack_model_inputs → model.forward` 的无缓存推理分支。
- teacher forcing、rollout、Session 中 window/no-KV 分支及 FD 任务分支。

Pipeline 不保存移动 RGB 窗口或选择执行模式；预测解码依赖观测 decoder 特征，不保存完整 latent 前缀。
Session 的最终录像直接读取 Pipeline 累计的预测 RGB。离线 teacher forcing 完成预测后，Runner 直接取 reader 的真实 RGB 导出 GT，省去用于重建对照的整窗 VAE 编码与解码。

`history` 的单位仍是视频 latent 帧，KV 淘汰后绝对位置不重置。保留的历史表示可能已经融合
更早上下文，不能把它解释为从最后若干帧重新编码计算。旧 window 运行结果不在数值等价承诺范围内。

### 5.3 IDM 临时 video_cache 的写入与恢复

本节的 video_cache 指各 CFG 分支缓存中的视频 KV；同一对象区分持久观测前缀与本次生成视频临时后缀。
临时写入由 Pipeline 的 IDM 编排管理，不复用会推进观测的 `update_video_cache(pixels, ...)` 接口。

- **生成与 prefill**：第一阶段只生成 V。动作阶段前以扩散时间 0 对最终干净 V 做一次视频 prefill。
  各层视频 query 读取文本、原历史视频和本块 V。每个 CFG 分支暂存拼接了本块 V 的视频 KV。
  这次 prefill 复用 clean 视频计算，保留完整观测前缀和原 frame_ids，退出时恢复。
- **动作可见性**：每步把当前状态和含噪动作送入 Transformer。动作读取文本、原历史视频、临时 V、同块动作与状态。
  状态只读文本和自身，每步重新计算。scheduler 只更新动作，整段动作采样复用同一份视频 KV。
- **时间位置**：V 使用当前目标块原有绝对视频位置；动作和状态也沿用该块位置。
  压入 V 不改变 next_frame、持久 frame_ids、调用局部 ranges 或已构造的位置表，不能让动作错用
  下一段的位置。临时段仅在当前调用内记录长度和位置，持久元信息仍只描述正式提交的观测前缀。
- **历史预算**：临时段不参与持久历史的 eviction；追加前已有的历史 KV 必须完整保留。
  动作阶段可见长度为原保留历史加一个完整目标块，允许短暂超过 `history`，并据此估算峰值内存。
  不能先淘汰旧历史，再仅删除末尾 V；被淘汰的历史无法靠截尾恢复。
- **事务与恢复**：追加前保留所有层持久 KV 和元信息的恢复信息，不能被原地写入或 Tensor 别名污染。
  全部分支 prefill 成功才进入动作去噪；finally 恢复每个分支原有历史内容、长度和位置，
  释放临时 V 的 KV 和恢复信息。禁止嵌套临时段；失败后仍执行第 4.5 节的失效/reset 契约。
- **观测与 VAE**：临时压入/移除不调用 VAE，不推进编码/观测解码流，也不保留待提升条件。
  teacher forcing 下一块编码实际数据集观测；在线等待执行后的真实反馈；自主 rollout 将 V 解码成 RGB，
  再在下一次显式观测输入时编码。三者都不能直接把本次临时 KV 提升为持久历史。

取消 `condition_video` 后，teacher forcing IDM 也执行“生成 V → 临时压入 → 生成 A → 移除 V”。
目标块真实视频仅用于 Runner 评价/导出，尚未到达下一块时不能作为生成条件。

#### 单一 next_frame 下的两阶段实例

默认几何为 A=32、S=4、C=4。假设本次观测更新完成后 next_frame=3，历史已提交到 latent 2：

| 阶段 | 计算或读取的内容 | 位置与缓存效果 |
| --- | --- | --- |
| 固定范围 | start=3；video latent `[3,5)`、RGB `[9,17)`、action 数组 `[32,64)` | state latent 位置为 2；动作 mRoPE 起点为 33 |
| video-only 去噪 | 文本、历史视频、本块含噪视频 | 每步视频仍位于 latent 3、4；扩散 timestep 变化不改变帧索引；不写历史 KV |
| 干净 V prefill | 第一阶段最终 V 读取文本、历史和本块 V | 沿用视频位置，每层 V 的 KV 临时追加 |
| action-only 去噪 | 动作 query 读取文本、历史视频、V、当前含噪动作与 state | 动作数组范围始终为 `[32,64)`；state 使用原块位置，每步计算状态表示，只对动作做 scheduler 更新 |
| 恢复与解码 | 移除临时视频 KV；V 在观测 decoder 的临时快照中解码并恢复 | 返回第一阶段 V 的 8 帧 RGB 与第二阶段 32 步动作，next_frame 仍为 3 |
| 下一次反馈 | 新 RGB 重新编码为观测 latent 3、4 | 完整更新成功后 next_frame=5，下一目标 latent 才变为 `[5,7)` |

每帧有 P 个 patch 时，临时 V 在每层占 B*P 个 token；逻辑上 video_cache 从
`[持久观测 KV]` 变成 `[持久观测 KV | 临时 V KV]`。临时写入没有改变“已提交观测到哪里”，
不能把临时段末尾当成新的 next_frame，也不能把 latent 3、4 加入持久 frame_ids。

prefill 使用第一阶段最终干净 latent，扩散 timestep=0；这里的 0 不是视频 frame index。
不能复用最后一次去噪 forward 的 KV：其输入可能是积分器更新前的含噪 V。
两阶段之间不调用 VAE；最终 V 直接 patchify 后进入 Transformer。不同 CFG 分支分别 prefill，
因为文本条件不同而不能共享视频 KV；分支的物理帧范围相同，mRoPE 基础偏移按各自文本长度构造。
动作每步去噪中，各步复用固定的视频 KV，计算当前状态及含噪动作的 Q/K/V。
最终视频始终是第一阶段 V，第二阶段既不改写 V，也不再次生成视频。

下列为作用域设计伪代码；辅助方法尚未实现，ranges 是调用局部只读数据，不是外部状态对象：

```python
validate_input(block_input)  # 包含 start_frame == next_frame 和生命周期校验
try:
    update_video_cache(block_input.pixels)
    start = self.next_frame
    ranges = derive_ranges(start, self.geometry)
    V = _sample_stage(stage="video", ranges=ranges, **stage_args)  # 只使用文本和历史视频作为条件
    # 进入失败也必须恢复已修改的分支；退出清理先于外层序列失效处理。
    with temporary_video_condition(V, ranges):
        A = _sample_stage(stage="action", ranges=ranges, state=state, state_mask=state_mask, **stage_args)
    validate_prediction_phase(ranges, next_frame=self.next_frame)  # 临时 KV 已恢复且目标起点匹配
    rgb = self.vae.decode_stream(V, commit_cache=False)  # VAE 内部隔离写入并恢复观测 decoder
    validate_frame_count(rgb, expected=self.geometry.actions_per_block // self.geometry.video_stride)
    rgb = rgb.cpu()
    result = build_prediction(V, A, rgb, ranges)
    append_prediction_rgb(rgb)  # 整次成功后提交一次；不推进 next_frame
    return result
except Exception:
    invalidate_episode()  # 清计算缓存，needs_reset=True，保留此前成功 RGB
    raise
```

temporary_video_condition 不跨请求保留、不允许嵌套或交错，动作阶段从当前作用域读取生成视频 KV，从本块输入读取状态。
进入时保存历史内容且隔离 Tensor/列表原地写入，不能只记录一个长度再假定截尾可恢复。
若一个 CFG 分支 prefill 失败或恢复失败，外层清理整条序列，禁止恢复旧缓存后继续运行。
观测更新和 reset 在此作用域内都不允许发生，因此不再需要用 revision 检测条件过期。
内部解码也只消费当前调用的 V，不接受旧 episode 的结果句柄；返回给调用方的数据不再进入计算上下文。
这改变了旧 teacher forcing IDM 的输入信息与评估含义；旧的真实未来视频条件结果不能作为新算法的等价基线。

### 5.4 反馈来源和执行限制

| 路径 | 视频反馈 | 状态反馈 | 目标任务支持 |
| --- | --- | --- | --- |
| 在线 | 客户端真实图像 | 实际末步状态 | Policy / 两阶段 IDM |
| 离线 teacher forcing | 数据集真实视频 | 数据集块起始状态 | Policy / 两阶段 IDM |
| 离线 rollout | 预测 latent 解码为 uint8 RGB，再编码 | 最后一个有效绝对动作 | Policy / 两阶段 IDM |

`source.columns` 中的 `state`、`target`、对应的 mask 列名和 `target_offset` 只用于从当前数据集读取数据。teacher forcing 按配置取观测状态和对应行的 GT 动作；数据集 rollout 读取初始图像、状态及所需 mask，后续块使用上一块预测反馈。初始 NPZ rollout 直接读取 NPZ。三种入口均不把这些列名或偏移传入 Pipeline。

实施时从 [validate_feedback](../../veomni/data/causal_cosmos3/readers/observation.py#L155) 移除对列名相同和固定偏移的要求。例如 `state=state_unified`、`target=action_unified`、`target_offset=0` 可以用于数据集 rollout。动作回馈为下一状态时仍检查通道 mapping、映射后的有效 mask 和统计几何；两个 mask 的源列可以不同。

在线仍完整执行 32 步再反馈 32 组相机图像，服务端抽成 8 个视频帧，编码为 2 个新 latent
（默认几何）。客户端在块内结束时不发送半块反馈，见
[客户端循环](../../tasks/client_server/client/runtime.py#L381)。

### 5.5 预测解码的观测前缀与临时分支

`decode_stream(latents, *, commit_cache=True)` 默认连续追加 latent 并提交本次 decoder 缓存更新；
`commit_cache=False` 使用相同历史条件解码，但成功后恢复调用前的 decoder 状态。
不能把所有旧 `decode()` 调用机械替换成默认提交缓存更新的 `decode_stream()`。
当前 [teacher forcing](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L582) 和
[rollout](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L912) 每次解码的都是
“已到达观测的 latent 前缀 + 当前预测块”。例如两次调用分别对应 `L0 + P0`、`L0 + O1 + P1`，
不能直接沿用解码 `P0` 后的缓存而变成 `L0 + P0 + P1`。rollout 的 `O1` 是 uint8 RGB
重新编码后的结果，也不能假定等于原预测 `P0`。

目标执行顺序如下，保持原来的条件历史，只消除反复解码完整前缀的计算：

1. Pipeline 始终维护持久观测 decoder，在线和离线使用相同规则；reset 清空其缓存，不另存解码版本。
   `predict_next_block()` 在本次采样后自动调用 `vae.decode_stream(..., commit_cache=False)`，
   完成后才向上层返回；不设置独立的 Pipeline 预测解码方法。
2. `update_video_cache()` 将初始 latent 及后续每个正式提交的观测块依次交给
   `vae.decode_stream(observed_latents)`，使用默认 `commit_cache=True`，忽略生成的观测 RGB，
   保留其 decoder 特征；无论逐次返回是否携带视频，
   都按观测顺序推进。只有该步骤与全部 CFG 更新成功，update_video_cache 才推进 next_frame；
   同步调用顺序保证 decoder 与历史一致，不使用 decode_revision。
3. `predict_next_block()` 仅使用当前调用的生成结果，确认处于采样完成且临时 KV 已恢复的阶段、
   ranges.latent_start == next_frame，再调用
   `vae.decode_stream(prediction.video_latents, commit_cache=False)`。VAE 内部保存并隔离
   观测 decoder 快照，在临时分支中解码本块 latent。
4. VAE 解码成功后恢复观测 decoder 快照并返回 RGB，不修改 encoder；Pipeline 的历史 KV 和
   next_frame 不变。统一入口将整块预测转为 CPU RGB，仅在整个块成功时追加一次，不另有块计数。
   内部重复解码不得推进观测历史或重复累计。下一次仍只用显式收到的 RGB 编码结果推进观测 decoder。
5. 任一解码计算/恢复失败都由 Pipeline 清理整条序列的计算缓存并设置 needs_reset；不能先恢复部分字段就允许继续。
   临时快照必须释放，异常清理后不得又恢复旧缓存使失效序列复活；保留已成功块 RGB，失败块不得进入累计视频。

快照、分支隔离及恢复全部属于 `decode_stream(..., commit_cache=False)` 的 VAE 内部实现；
Pipeline 只选择是否提交本次 decoder 缓存更新并组织业务阶段，Session/Runner 不访问私有缓存。
decoder 会写入缓存列表槽位，因此 `saved = self.vae._feat_map` 后继续在同一列表上计算不是有效快照。
必须隔离列表写入，并保留 Tensor、None 和上采样标记；只有确认底层不会原地修改共享 Tensor 后，
才可用列表副本共享 Tensor，否则需复制相应 Tensor。索引和所有影响首块判断的状态也须一致恢复。
该机制不新增独立状态类，保持 `commit_cache=True` 的连续追加契约；禁止用清空两套缓存的
`reset_stream()` 代替仅 decoder 的分支恢复。

所有模式的 encoder 与持久 decoder 都只跟随正式观测历史，不再提前编码 IDM 的真实未来视频。
IDM 临时 V 的 KV 在动作生成后先清除，再解码该 V 的结果；此次解码仍恢复到观测 decoder 分支。

预测录像统一复用各块 `decode_stream(..., commit_cache=False)` 解码得到的整块 RGB，
并由 Pipeline 累积；最终只拼接 RGB 并编码 MP4。
不再设置连续预测 latent 的另一条 decoder 流，也不保留 Pipeline 的 `decode_video()` 接口。
这是有意改变的录像语义：每块以当时的观测历史为上下文，最终像素不要求与旧的
“初始 latent + 连续预测 latent”整段解码一致。块间观测反馈来源保持不变；IDM 块内条件按第 5.3 节变更。

## 6. 修改后的完整调用流程

### 6.1 服务端启动与请求

以下示例表达目标 API，需要实施后才能运行：

```python
pipeline = CausalCosmos3Pipeline.from_pretrained(checkpoint, config)
session = CausalCosmos3ServerSession(pipeline, fps=fps, task=task)
with create_server(session, host=host, port=port) as server:
    server.serve_forever()
```

1. 新连接取得独占使用权后，Server 先调用 Session 的设备绑定和 reset 接口；Session reset
   转调 `pipeline.reset()` 清空旧 episode 与累计视频，成功后才发送 metadata 并进入请求循环。
   此初始化由 Server 自动执行，不依赖新客户端发送 reset 请求。
2. Server 解包消息，调用 `session.infer(request)`。
3. Session 校验反馈顺序、prompt、控制模式和相机形状；新 episode 的 prompt 确定后调用
   `pipeline.reset(prompt=prompt, fps=self.fps)`，随后将本次观测帧/新增视频、当前状态与按第 4.2 节换算的 start_frame 构造为 `BlockInput`。
   连接建立时若还没有 prompt，只执行无参 reset；后续同一 episode 不重复 reset，改变 prompt/FPS 需重开序列。
4. Session 调用 `pipeline.predict_next_block(block_input)`，不传外部计算状态，也不在每个 block 前 reset。
5. Pipeline 内先 `update_video_cache()`（按需 `update_und_cache()`），再由 `_sample_stage()` 完成
   Policy 或两阶段 IDM；随后自动调用 `vae.decode_stream(..., commit_cache=False)`、
   将整块预测 RGB 转为 CPU，整块成功后追加一次到 video_prediction。
   next_frame 只在本次观测提交时推进，按 `return_video` 决定是否返回当前 RGB。
6. Session 用 adapter 转换为 joint/EEF，更新协议进度；除原有字段外，配置开启时附带当前块 `video`，Server 封包发送。
7. 客户端执行动作并反馈实际观测，重复步骤 2–6。连接内显式 reset 时通过 Session 清空 Pipeline；
   正常或错误断开时仅在计算退出后释放占用，不执行 episode reset；下一连接按步骤 1 清理旧状态，权重继续驻留。
8. 任一步请求处理失败，按第 4.5 节记录详细错误、尽可能发送错误响应并关闭 WebSocket，
   待当前计算退出后在 finally 中只释放连接占用；不在该连接继续处理下一请求。

Session 仍提供 `infer()`、`reset()`、`metadata`、`needs_reset` 和 `finish_video()`。
预测录像保留 `finish_video` 请求与 `video_mp4` / `video_frames` / `video_fps` 返回字段；
Session 读取 `pipeline.get_video_prediction()` 的 RGB 快照后编码 MP4，不直接操作 VAE 或累计 latent。
即使之前逐次返回关闭、客户端没有设置 `record_video`，也可请求全部累计视频。旧 `record_video` 字段
可接受但不再控制计算或保存。连接建立时，Server 发送的首条 `session.metadata` 消息保留
`video_decode_mode="whole_sequence"`，告诉客户端可通过一次 `finish_video` 获取当前 episode 的完整预测录像。
`whole_sequence` 是该协议字段唯一支持的值，由服务端固定发送；YAML 和 CLI 均无切换选项。
每个预测块由 Pipeline 使用截至该块的观测历史解码，最终录像按顺序拼接这些 RGB。metadata 另声明
`return_video`、逐次 RGB 的布局及最终录像不含初始观测帧。
`finish_video()` 只读取，不清空 `video_prediction` 或观测缓存，重复请求返回当前全部累计结果；
需要视频时先请求成功再 reset/断开。错误触发断开时不立即清空累计视频，但不再处理原连接的
finish_video；新连接读取前必须 reset，因此不能获取旧录像。finish_video 自身校验或 MP4 编码失败同样终止连接。
reset/shutdown 与视频读取均不得和在途推理重叠。

### 6.2 离线运行

两种离线模式的公共 Python 入口分别是 `CausalCosmos3OfflineRunner.teacher_forcing()` 和 `CausalCosmos3OfflineRunner.rollout()`。CLI 与 Python 调用方均通过 Runner 执行完整循环。teacher forcing 从数据集取下一块反馈，可以使用 `return_video=False`；rollout 需要 `return_video=True` 以取得上一块预测 RGB。以下是 teacher forcing 的调用示例。

```python
pipeline = CausalCosmos3Pipeline.from_pretrained(checkpoint, config)
runner = CausalCosmos3OfflineRunner(pipeline)
result = runner.teacher_forcing(dataset, episode, start, horizon, task=task)
save_result(result, output, config=pipeline.config, checkpoint=checkpoint,
            identity=result.identity, loading_report=pipeline.loading_report)
```

1. teacher forcing 调用 `read_teacher_window()` 按配置读取指定窗口及 GT 动作。rollout 读取数据集初始观测或初始 NPZ，按第 5.4 节校验动作反馈的通道与几何。
2. 每次运行开始调用 `pipeline.reset(prompt=caption, fps=resolved_fps)`；
   `resolved_fps` 按第 4.1 节规则取配置默认值、reader 解析值或显式覆盖；两种模式均逐块构造 `BlockInput`，
   首次传初始帧与 start_frame=0，后续传新增视频、对应 start_frame 及当前物理状态；不传当前块未来视频条件。
3. 循环调用 `pipeline.predict_next_block(block_input)`，内部每块更新一次视频历史、按需准备文本 KV，
   再按 task 调用 `_sample_stage()`；所有 IDM 均先生成 V、临时压入缓存、生成 A、移除 V，
   随后将第一阶段生成的 Vn 解码一次，将整块预测 RGB 追加到 `video_prediction`，teacher forcing 同样执行。
   即使 `return_video=False` 也解码并保存；该开关仅控制是否逐次返回视频。块间不 reset，Runner 不额外调用解码。
4. teacher forcing 下一块继续取真值；rollout 在运行前确保 `return_video=True`，使用返回的本块 `video`
   和最后一个有效动作作为反馈，不重新解码或每次读取整个累计视频。
5. Runner 负责时间戳、teacher forcing 的真实 GT 视频与 block records；返回前取得 `get_video_prediction()` 的独立快照，
   直接作为 `InferenceResult.video` 导出。teacher forcing 和 rollout 均以初始观测时刻 `t0` 和本次生效的控制频率 `fps` 计算预测动作与预测视频的时间戳。
   `action_timestamps[i] = t0 + (i + 1) / fps` 表示第 `i+1` 个控制步的结束时刻，即 `actions[i]` 的目标时刻。
   `i` 从 0 开始，在本次输出内跨块连续计数，只覆盖实际返回的动作。teacher forcing 的 `target_offset` 只决定 reader 取哪一行 GT 动作，时间戳始终按控制步计算。
   `video_timestamps[j] = t0 + (j + 1) * video_stride / fps` 覆盖所有保存的预测帧，`j` 同样从 0 开始。默认 stride 为 4，首张预测帧对应第 4 步结束时刻，与 `actions[3]`（若返回）的目标时刻一致。
   teacher forcing 另外在结果和 `actions.npz` 中保存 `ground_truth_video_timestamps = sample["timestamps"][:N + 1:S]`，每个值对应 `ground_truth.mp4` 的一帧。该字段保留 reader 的源时间戳；当数据集存储帧率与生效控制频率不同时，按控制步配对的 GT 与预测可以具有不同的秒值。
   正常返回与异常退出均在 finally 中调用 `pipeline.reset()`，释放本次运行的编解码缓存、临时快照和累计 RGB，并清零 next_frame；已交付的快照不受影响。
6. CLI 调用导出函数写文件；Runner 不把 identity 写回 Pipeline。

已有 `InferenceResult.identity` 可承接输入来源；CLI 自身的 dataset/episode/task 等字段
仍按原规则与它合并，避免迁移时丢失 `run.json` 内容。

## 7. 文件布局与改动清单

### 7.1 拟新增模块

以下路径均相对于仓库根目录，标为“新增”的文件目前不存在。保留 `inference.py` 作为公共入口，
不同时创建同名 `inference/` 包，以免发生 import 解析冲突。

| 新增文件 | 内容 |
| --- | --- |
| `veomni/models/diffusers/causal_cosmos3/inference_types.py` | `BlockInput` 与 `BlockPrediction` 数据契约；不持有运行期缓存或 episode 状态 |
| `veomni/models/diffusers/causal_cosmos3/inference_sampling.py` | 迁入共享去噪积分器与 Policy 缓存路径，新增 IDM video-only/action-only 阶段及独立噪声；删除 initial_noise 参数和外部噪声注入分支，统一内部按 seed 生成噪声；移除旧联合 prior IDM、FD/window/full-pack 分支 |
| `veomni/models/diffusers/causal_cosmos3/offline_runner.py` | `CausalCosmos3OfflineRunner` 与两个完整离线循环；汇总输入、反馈和结果。迁移 teacher forcing 时删除[预测循环后的整窗 GT 重建](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L624)，直接取 reader 的真实 RGB 供导出 |
| `veomni/models/diffusers/causal_cosmos3/inference_io.py` | 迁入 InferenceResult、write_video、action_plot、save_result；按第 4.4 节导出预测视频与可用的真实视频，移除 [save_result 的重建视频写出项](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L1031) |

依赖方向为 `offline_runner → inference.py → inference_types / inference_sampling`，
`server/session → inference.py`；`inference_sampling` 依赖底层 core 与数据契约。
`inference_types` 不导入 Pipeline；调用方可直接导入输入/输出类型。
`inference_io` 不导入 Pipeline/Runner。加载函数先保留在 `inference.py`，避免同时改动加载边界。
已有 `ObservationSequence` 的流式观测管理逻辑并入 Pipeline 后移除该封装，不再引入替代状态容器。

### 7.2 必须修改的现有文件

| 现有文件 | 具体改动 |
| --- | --- |
| [inference.py](https://github.com/Meta-Intelligence-Project/Causal-WAM-Veomni/blob/0115eb342416f7e942f6725e5e793a42fa85c723/veomni/models/diffusers/causal_cosmos3/inference.py#L124) | Pipeline 增加统一 reset、update_und_cache、update_video_cache、_sample_stage 和统一编排入口；吸收 ObservationSequence，移除独立 encoder 参数/工厂，改用 vae.encode_stream/reset_stream；唯一持有 next_frame，以局部范围和串行阶段管理预测/解码；删除版本与块计数，噪声改由目标 latent 起点派生；统一入口自动调用 vae.decode_stream(..., commit_cache=False)、校验整块帧数并累计 video_prediction、按 return_video 附带 RGB 并提供 get_video_prediction；移出完整循环和导出，删除 FD/window/no-KV 路径 |
| [cosmos3_core/vae.py](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L24) | 删除 StreamingVideoEncoder/stream_encoder；新增 encode_stream、decode_stream(latents, *, commit_cache=True)、reset_stream，使用底层两套缓存；完整编解码临时隔离并恢复活动流；commit_cache=False 时内部隔离并恢复 decoder 状态，保留训练 forward/encode_pack 语义 |
| [cosmos3_core/inference_cache.py](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L24) | 拆分文本与初始视频 prefill；删除 revision、分支 next_frame 副本及过期版本校验，接收显式帧范围并构造 mRoPE；保留持久 frame_ids；补充 video-only 与临时 V 的 prefill/追加/恢复；IDM 条件限定在调用作用域内，避免 V 的 KV 重复拼接；保持历史 eviction 与 Policy 数学 |
| [server/session.py](../../tasks/client_server/server/session.py#L60) | 类更名为 CausalCosmos3ServerSession；移除自行持有的 observations/kv_caches，reset 转调 Pipeline；每次传 start_frame、当前观测和状态，响应 revision 改为从结果范围派生；删除直接采样/VAE/KV 编排及录像 latent 累计；按配置返回当前 RGB，finish_video 读取累计 RGB 并编码 MP4，更新 metadata |
| [server/server.py](../../tasks/client_server/server/server.py#L188) | 初始化新类；新连接取得占用后绑定线程设备并自动 reset，成功后才发送 metadata/接收请求；请求失败记录详细日志、尽可能返回错误后关闭；finally 在计算退出后仅释放占用，移除断开时的 episode reset，shutdown 等待后单独清理 |
| [server/policy.py](../../tasks/client_server/server/policy.py#L1) | 导出新类，并维护旧 CausalInferenceSession / CausalPolicy 别名 |
| [离线 CLI](../../tasks/infer/infer_causal_cosmos3.py#L88) | 创建 OfflineRunner；移除 last_input_identity 依赖；task 仅保留 policy/inverse_dynamics，移除 forward_dynamics/all，迁移模式参数，保留其他 overrides 与产物路径 |
| [离线观测 reader](../../veomni/data/causal_cosmos3/readers/observation.py#L155) | 按第 5.4 节调整数据集与 NPZ 共用的 rollout 反馈校验，移除源列名与偏移限制 |
| [推理测试](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L27) | 调整 import/monkeypatch 和 VAE 替身；验证 Pipeline 缓存归属、逐块输入、reset、自动解码、累计 RGB、返回配置及观测/预测解码分支；删除 FD/window/no-KV 用例、内部 full-pack oracle 和 initial_noise 注入调用；不迁移数值对照，保留独立的临时缓存恢复与状态契约断言 |
| [在线测试](../../tests/models/diffusers/test_causal_cosmos3_robotwin.py#L18) | 新 Session 构造、reset 传递和输入适配；验证错误日志、响应与断开、计算退出后释放占用、新连接先 reset 后处理请求；验证逐次 RGB、正常连接下录像重复读取、失败块不追加和旧录像不能跨连接读取；移除模式开关矩阵，保留真实 WebSocket 与客户端测试 |
| [VAE 集成测试](../../tests/models/diffusers/test_causal_cosmos3_vae.py#L20) | 迁移 teacher forcing 到 Runner、stream_encoder 用例到三个流式接口；验证流式帧数/形状、commit_cache 默认值与两种分支、交错与普通调用隔离、快照恢复、冷启动、reset 和失败；不迁移整段/增量数值对照，更新 teacher IDM 不预编码真实未来视频的断言 |
| [CLI 默认离线配置](../../configs/infer/causal_cosmos3.yaml#L35)、[Edge Policy 离线配置](../../configs/infer/causal_cosmos3_edge_action_policy.yaml#L32) | 各自保留用于读取数据集的列与偏移；删除 observation_mode/kv_cache 可选项及 --no-kv-cache 指引；保留 history、steps、CFG 和随机种子；新增顶层 return_video，rollout 开启逐次 RGB 返回 |
| [服务配置](../../configs/server/causal_cosmos3_server.yaml#L33) | 删除 observation_mode/kv_cache 可选项；task 仍支持 policy/inverse_dynamics；新增顶层 return_video，默认 False 仍自动解码并保存 |

尤其注意：重导出 `sample_block` 不会使新模块内的调用自动经过旧模块上的 monkeypatch。
现有测试对 `inference.sample_block`、Session 模块采样函数和 `_empty_model` 有替换；迁移时明确
实现所在模块与测试注入点，保证故障注入命中实际执行路径，也不增加动态模块替换技巧；
原有用例中的数值对照按第 9 节移除，不保留失去作用的噪声注入参数。

`tasks/client_server/client/runtime.py` 沿用对 `video_decode_mode == "whole_sequence"` 的判断。
指定输出目录且有成功预测时，现有客户端在正常连接内通过 `finish_video` 保存最终 `prediction.mp4`，
包括 `return_video=False` 的情况。逐块预览独立于最终录像。
客户端及相关响应类型需检查可选 `video`
字段的接收、布局/FPS 和最终录像帧数预期，`wire.py` 沿用现有 uint8 数组序列化，必要时调整字段校验。
视频获取仍经 Session，client 不直接访问服务端 Pipeline 对象；机器人动作执行和真实反馈顺序保持不变。
客户端同时识别终止连接的错误响应及无响应断开，停止当前请求流程，不在旧 episode 上自动重试；
重新连接后必须从当前真实观测开始，不能自动重发或重复执行旧动作。

### 7.3 文档与导航

| 文件 | 实施时的更新 |
| --- | --- |
| [推理使用说明](../usage/causal_cosmos3_inference.md) | 离线 Python API 改为 Runner；仅介绍 Policy/IDM 与 streaming + KV，删除 FD/window/no-KV 用法并写明迁移规则 |
| [RoboTwin 使用说明](../usage/causal_cosmos3_robotwin.md) | Server → ServerSession → Pipeline 调用和 reset 生命周期 |
| [客户端说明](../usage/causal_policy_client.md) | 服务端类名和相关代码锚点；保留动作协议，补充视频响应、错误后断开及重连开启新 episode 的约定 |
| [KV 设计说明](causal_cosmos3_kv_cache.md) | 更新状态持有者与唯一执行路径，从兼容名称清单移除旧缓存别名；删除内部 full-pack 参考的维护计划，历史验证结果仅作为历史记录 |
| [架构知识](../../.agents/knowledge/architecture.md) | 仅在代码实施后更新实际模块布局和推理入口 |
| [文档目录](../index.md) | 本次加入本文；实施后继续保留设计演进说明 |

### 7.4 原则上无需改动的文件

- `tasks/client_server/server/adapter.py`：保留 unified55 到 joint/EEF 的协议转换。
- `tasks/client_server/client/robotwin/`：机器人执行语义不变；视频响应与读取适配见第 7.2 节。
- `cosmos3_core/packing.py`、`attention.py`、`unipc.py`、`fixed_step.py`：保留通用算子和积分器；IDM 无动作 token 的注意力组织在缓存推理路径实现。`vae.py` 流式接口及 `inference_cache.py` 初始化、video-only 与临时 KV 扩展已列入第 7.2 节。
- `veomni/data/causal_cosmos3/` 中除第 7.2 节所列离线观测 reader 外，继续复用现有数据窗口、action processor、tokenization 和布局；训练共用工具可保留 FD 数据准备能力，推理 API 在调用前拒绝 FD。
- `scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh`、`server_scripts/server.sh`、`client_scripts/robotwin_client.sh`：默认调用不需改变；透传旧模式参数时由新 CLI 执行迁移校验。
- Trainer、模型注册、分布式训练、依赖文件与 generated 模型代码不属于本次改动范围。

这里表示计划范围；如果实现确实需要改动以上文件，应单独说明原因。能力删除仅作用于本次
推理入口及其实现，不扩展为训练端 FD 或通用模型 forward 的删除。

## 8. 兼容与迁移顺序

### 8.1 兼容策略

- 保留 `inference.py` 的 CausalCosmos3Pipeline、load_trained_model、InferenceResult、save_result 导入路径。
- 移除 `CausalCosmos3Pipeline.rollout()`、其写入的 `last_input_identity` 和 `inference.py` 中的模块级函数 `rollout(pipe, initial, *, task="policy")`。原先调用 Pipeline 方法或直接导入模块级函数的代码统一迁移到 `CausalCosmos3OfflineRunner(pipe).rollout(...)`，将 dataset 或初始 NPZ 交给 Runner 读取，从返回的 `InferenceResult.identity` 获取输入来源。
- 移除 `pipe.teacher_forcing()` 和 `inference.py` 中的模块级函数 `teacher_forcing(pipe, sample)`。原先调用这两个入口的代码统一迁移到 `runner.teacher_forcing(dataset, episode, start, horizon, task=...)`。CLI 保留 `--mode teacher_forcing`，直接调用 Runner。整窗 sample 由 Runner 从 reader 取得并在内部切块，公共入口接受数据集窗口参数。
- `CausalInferenceSession`、`CausalPolicy` 指向 CausalCosmos3ServerSession，覆盖 session.py 与 policy.py 两处旧导入。
- 重构时从 `inference.py` 移除 `create_policy_caches`、`compact_policy_sample`、`encode_cached_observation` 三个函数别名，从 `cosmos3_core/inference_cache.py` 移除类别名 `OnlinePolicyKVCache`。四个旧名的导入和调用均退出兼容范围。
  原先通过这些入口组织推理的调用方改用 `pipeline.reset(prompt=..., fps=...)` 和 `pipeline.predict_next_block(block_input)`。Pipeline 内部直接管理各分支的 `CachedInference`。
- ObservationSequence 仅作内部迁移，不增加外部状态工厂或状态兼容类；Session/Runner 调用点全部改为 reset 和逐块输入。
- 删除 BlockInput/BlockPrediction 的 block_index 和内部 revision/observation_revision/decode_revision 契约，
  输入改用 start_frame、输出携带派生范围；不为旧版本参数保留另一套进度机制。
  旧网络响应 revision 仅按第 4.5 节派生，客户端动作步校验仍在 Session；不再保存或自增响应计数。
  block records 若需保留序号只在导出时枚举，不能传回采样或位置构造。
  随机流按目标 latent 起点派生，运行记录标明新方案；同 base_seed 不承诺与旧版逐位一致。
- 删除低层采样接口的 `initial_noise` 参数；旧调用传入该参数时明确报错，不静默忽略。
  测试调用同步移除该参数，本次重构不提供噪声注入兼容层或替代参数。
- 删除 StreamingVideoEncoder/stream_encoder 的内部调用与测试替身；统一使用 VAE 的 encode_stream/decode_stream/reset_stream。
  Pipeline 公共 reset 不改名；不再设置 decode_prediction 方法，由 predict_next_block 自动调用
  vae.decode_stream(..., commit_cache=False) 并累计整块预测帧，Runner 直接消费返回 RGB/累计快照，
  不再主动解码；移除 Pipeline 的 decode_video，不为旧的整段预测 latent 录像保留兼容实现。
- 删除 sample_window_block、expand_observation_sample 及无缓存低层调用契约，不为这些已移除能力提供兼容实现。
- 新 CLI 的 task 只有 policy/inverse_dynamics；forward_dynamics/all 在加载权重前报错，Python API 同样拒绝 FD。
- 取消 `condition_video` 及外部视频/动作条件参数；旧式条件参数明确报错，不静默忽略。
  teacher forcing 从 reader 的窗口中提取截至块起点已到达的真实观测与状态，本块未来 GT 留在 Runner 供评价与导出。
  `inverse_dynamics` 统一指先生成视频，再以生成视频的临时 KV 为条件生成动作。
- 新 YAML 不再列出 observation_mode/kv_cache。兼容旧 YAML 时只接受缺省或 streaming/true，其他值明确报错，不静默覆盖。
- 旧 CLI 的 --observation-mode streaming / --kv-cache 暂作兼容参数接受；window / --no-kv-cache 明确报错，不触发备用路径。
- 有效配置与 run.json 仍记录 observation_mode=streaming、kv_cache=true；网络 metadata 同样保留这两个固定字段。
- 保留动作响应字段、reset_required、初次 structured_prompt、finish_video 请求及 MP4 返回字段与产物命名；
  新增可选 `video` 响应和 return_video 配置。record_video 不再作为解码、保存或获取录像的前置条件。
  首条 metadata 保留旧客户端识别的 `video_decode_mode="whole_sequence"`。最终录像从第一块的首张预测 RGB 开始，覆盖全部成功块。
  离线 `generated.mp4` 的第 0 帧改为首张预测 RGB，尾块保留全部预测帧；`video_timestamps` 与实际保存的预测帧逐帧对应。
- 在线错误处理有意改变：保留错误文本字段 `error`，新增 `error_code` / `connection_closing`；
  请求错误一律声明 reset_required=true 并关闭连接，输入校验失败也不再支持原连接修正重发。
  客户端必须处理错误响应未送达即断开的情况；断开仅在计算退出后释放占用，episode 与累计录像
  由新连接获准接入后的 Server 自动 reset 清空，不依赖客户端先发 reset，也不允许跨连接读取旧录像。

### 8.2 实施阶段

1. **确认验证范围**：明确本次只做接口、数据流、缓存与生命周期等功能验证；不执行数值测试，
   不采集旧版数值基线、固定噪声或期望输出工件，不保留旧可执行推理副本或 full-pack oracle。
   实际运行效果由用户后续自行判断；功能检查的硬件/依赖限制或已有失败需明确记录。
2. **收敛能力并拆模块**：迁移保留的缓存采样、结果与导出函数；删除 FD/window/no-KV 路径、内部 full-pack 参考及对应测试辅助代码。
   同步删除 initial_noise 参数及注入分支；将删除能力单独列明。保留 Policy 路径的 mask 与采样算法，
   分别记录随机流键迁移和 IDM 算法变更，不以新旧输出数值一致作为验收条件。
3. **统一缓存归属和单块 API**：先迁移 VAE 三个流式接口、普通调用隔离及内部 decoder 快照/恢复；Pipeline 管理 VAE/KV、episode 字段与 reset，实现 BlockInput/BlockPrediction，封装流式观测和 Policy/IDM 阶段输入准备，移除真实未来视频条件及 pending 提升流程。
   拆分文本/视频 prefill；实现 `update_und_cache → update_video_cache → _sample_stage` 的职责边界，
   由 `predict_next_block` 编排；Pipeline 唯一持有 next_frame，删除版本/块计数，以 start_frame 校验输入并派生目标范围。
   实现第 4.6 节的纯视频去噪与临时 V 压入/动作采样/移除，阶段间不推进游标。
   同步推进观测 decoder，通过 decode_stream(..., commit_cache=False) 自动解码预测，
   VAE 内部恢复观测 decoder 后，由统一入口校验整块帧数并提交累计 RGB；
   实现 return_video 和只读 get_video_prediction，区分失败保留已成功结果与 reset 清空。
   按 Policy/IDM 契约验证临时 KV 恢复、absolute positions、种子派生、状态推进、编解码交错及 reset 清理。
4. **迁移离线 Runner**：迁入两个离线循环，将 CLI 和旧 Python 调用方分别迁至 `runner.teacher_forcing(...)` 或 `runner.rollout(...)`，从结果读取 identity；每次运行 reset、每块传当前观测、退出 finally 清理。
5. **迁移 ServerSession**：改名，改为统一单块接口和 reset 转调，收回对 model/processor/VAE/KV 的直接计算访问；
   Server 覆盖完整请求链的错误日志、错误响应和关闭；finally 只在计算退出后释放占用，新连接
   获准接入后先自动 reset 再处理请求，客户端同步停止旧 episode 并按重连规则处理。
6. **更新配置、文档与收尾**：清理旧模式示例，明确任务范围；确认依赖方向与协议契约，执行相关功能与静态检查，记录未验证项。

每阶段形成可检查的差异；机械搬迁与 IDM 算法变更分开验证，块间反馈策略不变。
视频返回与录像语义按本方案独立迁移并验收，不宣称与旧整段录像像素一致。
阶段完成不意味着自动提交 Git；提交和 PR 按用户后续明确指令执行。

## 9. 验证计划与验收标准

按用户决定，本次重构不执行数值测试，也不将数值基线或新旧输出等价作为完成条件。
下述验证仅覆盖接口、输入/输出结构、数据流、缓存恢复及生命周期；可用固定返回值替身检查
动作裁剪、整块视频拼接和存储隔离，但不以真实模型/VAE 的输出误差、固定噪声或容差作数值验收。
实际生成质量与运行效果由用户后续自行运行判断。

### 9.1 优先复用已有测试

| 覆盖目标 | 现有承载位置 |
| --- | --- |
| checkpoint 完整性、CFG 分支、固定步数配置、缓存生命周期、尾块、teacher/rollout | `tests/models/diffusers/test_causal_cosmos3_inference.py` |
| 实际反馈、非法请求拒绝后断开、详细错误、失败清理、单客户端、重连、shutdown、预测录像 | `tests/models/diffusers/test_causal_cosmos3_robotwin.py` |
| 流式 VAE 编解码、普通调用隔离、decoder 快照与 teacher forcing 语义 | `tests/models/diffusers/test_causal_cosmos3_vae.py` |
| 数据窗口、mapping、归一化、反馈约束 | `tests/data/test_causal_cosmos3_pipeline.py`、`test_causal_cosmos3_reader.py` |

在上述文件补充或调整架构迁移所需的断言：

- 移除 FD/window/no-KV 参数化用例与依赖内部 full-pack 的数值对照；保留同一用例中独立有效的缓存行为断言，不仅仅 skip 旧路径。
- 删除 initial_noise 参数、注入分支与测试调用；旧参数明确拒绝，正常噪声由内部种子派生路径生成。
  本次迁移不保留或新增 Policy/IDM/VAE 数值对照，不用测试层噪声重放替代已删除的注入参数。
- FD、task=all、window 和 kv_cache=false 在公共入口明确失败；兼容参数的合法固定值与 metadata 仍一致。
- 同一个 Pipeline 顺序运行两个 episode，中间 reset 后权重不重载，encoder/decoder 特征、KV、IDM 临时缓存、位置、prompt 及累计视频全部清空，next_frame=0；不支持交错运行两条序列。
- VAE 冷启动无需先完整 encode/decode；reset_stream 后两套底层缓存与索引初始化，首帧规则重新生效。
  流式 encode 保留当前精度和因果语义；流式 decode 检查各次输出帧数、形状及拼接顺序，
  覆盖首调用含多个 latent、后续调用不重复首帧、可选 patchify/unpatchify、非法格式与 tiling 明确拒绝。
- encode_stream/decode_stream 交错时互不清缓存；穿插普通 forward/encode_pack/decode 及其异常后，
  活动流状态按契约保留。显式 reset_stream 同时清空两套缓存；流式计算失败使 Pipeline 的旧 KV 同步失效。
- decode_stream 默认 commit_cache=True，与显式 True 进入同一提交分支，成功后提交本次 decoder 缓存更新；
  False 使用同一历史条件解码，成功后完整恢复调用前的 decoder 状态，
  不修改 encoder。覆盖冷启动 False 后仍为空流、下一次正式解码仍走首块逻辑，以及解码/恢复失败后
  清理流状态、Pipeline 标记 needs_reset 且不能恢复旧缓存继续运行。
- 使用 commit_cache=False 临时预测解码后，decoder 恢复到观测前缀；检查调用顺序、输入来源与缓存恢复，
  验证 teacher forcing 和 uint8 RGB 回馈重编码的 rollout 都未变成连续预测 latent 解码，不运行 VAE 整段数值对照。
  快照测试覆盖列表槽位写入和 Tensor 别名污染、上采样标记、内部重复解码不重复追加、关闭逐次视频返回、异常释放；
  IDM 临时 KV 写入/移除不调用 VAE，teacher forcing 不预编码目标块真实视频。
- `reset()` 的 prompt/FPS 参数默认 None，不继承旧绑定或自动读取配置；只提供其中一个时另一个保持 None。
  零/负数/bool/NaN/Inf FPS 或空 prompt 等非法非 None 参数在清理旧状态前报错。
  缺少任一绑定时，首次视频更新/预测必须在修改 VAE/KV 前拒绝；多次 reset 不累积绑定。
  Session、数据集 rollout/teacher forcing、NPZ 在调用方解析 FPS 后显式传入，绑定、结构化 prompt、
  时间戳和导出 FPS 一致；默认配置与显式覆盖均不被 reset 修改。
  无参 reset 后不能继续使用旧 prompt/FPS，首次视频更新前完成重新绑定。
- 在线和离线每次提交观测均推进 decoder，每次成功预测均自动解码并追加一次整块预测 RGB；
  return_video 为 True/False 时均执行采样、解码及累计；用固定返回值替身检查仅响应是否携带当前块 video 不同。
  两阶段 IDM 只对最终块结果解码一次；失败块不追加或提交，Pipeline 层在上层 reset 前仍保留已成功块。
  在线错误触发断开，episode reset 推迟到新连接接入时；不提供失败后通过原连接继续读取视频的接口。
  teacher forcing IDM 中，断言送入预测解码的是第一阶段生成的 Vn，累计 RGB 等于其全部解码帧；
  真实 Vn_gt 不能混入 `video_prediction`。覆盖 `return_video=False` 时仍保存的情况。
  reset 清空旧 decoder 和累计视频并清零游标，不跨 episode 保留。
- 相同 canonical 观测、状态、任务、种子下，Session 和 Runner 向 Pipeline 提交一致的输入与配置，
  用固定返回值替身检查结果适配；共用实例测试时两次运行之间必须 reset，不比较真实模型输出或完整轨迹。
- `update_video_cache` 首次自动准备文本 KV，后续观测复用；仅文本就绪时拒绝预测。
  重复/乱序观测在 VAE/KV 修改前拒绝；各 CFG 分支初始化与失败清理一致。
- `_sample_stage(video_action)` 保留联合采样；`_sample_stage(video)` 的去噪目标只有视频 token/噪声/速度，
  不存在当前块状态或动作 token、动作噪声或动作输出，也不接受给定动作；不能用联合采样后丢弃动作代替。
- `_sample_stage(action)` 仅在本块临时 V 就绪时执行；无临时段、过期段或 CFG 分支不齐时拒绝。
  动作只读取一次 V 的 KV，视频 prefill 每个分支每块执行一次，状态投影只在动作去噪的各步执行。
- 用 scheduler 调用记录检查 IDM 的阶段步数：UniPC 配置 `steps=20` 时 V、A 各更新 20 次；使用固定时间表时，每个阶段各自从首步走到末步。
- 观测更新 → 视频去噪 → 干净 V prefill/临时压入 → 动作去噪 → 恢复缓存 → 解码 V → 提交，顺序严格成立。
  三种运行方式使用相同帧起点种子规则与独立动作噪声；每批观测只推进一次 next_frame，成功预测只追加一次 RGB。
- 临时压入不推进 next_frame、持久 frame_ids、本次 ranges/位置表或 VAE 状态；
  不淘汰已有历史。覆盖 history 已满、history 小于目标块、CFG、尾块 padding 和重复 start_frame 拒绝。
  移除后逐层历史 KV、长度和绝对位置与压入前完全一致，包含 Tensor 别名污染检查。
- 对单个 CFG 分支 prefill 失败、动作去噪失败及恢复失败注入故障，验证全部分支清理且序列失效；
  失败块不解码/追加，已有成功 RGB 保留。成功路径中临时视频 KV 不跨块残留。
- `BlockInput` 和 `_sample_stage` 均无外部条件视频参数；旧参数明确拒绝。teacher forcing 不把当前块 GT
  提前送入模型，下一块才编码其真实反馈；检查 reader/Runner 向本块 Pipeline 提交的输入不含未来 GT。
  生成 V 不转为待提升历史，也不直接提交为下一块 KV。
- 初始帧与每个新增块的编码/prefill 次数正确；块内去噪多次调用底层 cache.predict 不改写历史 KV，
  重复/跳跃 start_frame 在状态修改前拒绝；eviction 后保留长度与绝对位置正确。
- reset→初始观测→预测→反馈的 next_frame 依次为 0→1→1→1+B；预测/临时 prefill/解码不推进。
  覆盖多批输入与历史淘汰，检查第 3.6 节的 latent/RGB/action 范围和 state 位置，初始 latent 0 的
  mRoPE 时间坐标为 position_offset；不同 FPS、CFG 文本长度和 patch 网格下均保持位置契约。
  检查 temporal_offset 固定、start_frame_offset 随帧推进，不能用 mRoPE 返回的 next offset 更新游标。
  部分 CFG 或 decoder 更新失败时不得提交新游标，缓存失效；观测成功后采样失败也必须 reset。
- cache/采样签名不再依赖 revision、cache_revision、seed_block 或 episode block_index，CFG 分支无独立可变游标。
  位置表在本次调用内复用；IDM 两阶段用相同目标范围，动作不能因临时 KV 长度增加而移至下一段。
  检查相同 base_seed、目标起点、模态/阶段键派生相同种子，各用途使用独立 Generator；
  不比较真实模型的重复采样输出，新旧随机流变化有独立记录。
- Runner 按尾块有效步数裁剪动作并保留整块预测视频；在线仍拒绝半块继续运行。
- 调整[原有 rollout 拒绝用例](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L1105)：在反馈通道及几何有效时，分别使用不同的 state/target 列、不同的 mask 列名以及 offset 0 验证数据集 rollout 可以从初始观测推进；NPZ rollout 同样不依赖数据集列与偏移。保留对不匹配的通道 mapping 和实际 mask 的拒绝检查。teacher forcing 仍按配置的偏移读取 GT 行。
- 异常发生在观测编码后或 IDM 第二阶段时，Pipeline 清理缓存且 needs_reset 保持置位；显式 reset 后可重新开始。
- 在线输入错误覆盖帧数/shape/dtype、状态、prompt/FPS、mask/几何及重复/乱序位置；
  检查校验报错前未推进 VAE/KV，随后仍打印字段、期望/实际值与处理阶段，尽可能返回
  error/error_code/reset_required=true/connection_closing=true，关闭码为 1008；断开 finally 不调用
  Session/Pipeline reset，已有缓存及累计视频保留到新连接 reset，不对新客户端暴露旧状态。
- 对计算、Pipeline 成功后的动作转换、MP4 编码及响应序列化注入内部异常，检查 traceback、
  1011 关闭与 finally 释放占用；即使错误响应发送或关闭再次失败，也退出消息循环并释放占用。
  网络已断开时不要求错误响应送达，不在同一连接继续处理排队请求。
- 用在途调用替身验证：客户端断开时计算可仍在运行，旧连接继续持有占用，新客户端不能使用
  Pipeline；当前计算和临时作用域退出后才释放占用，断开处理不执行 episode reset。
- 新连接获得占用后，由 Server 自动绑定执行设备并调用 Session/Pipeline reset；验证 reset
  成功前不发送 metadata、不处理任何请求、不读取旧视频，客户端无需先发送 reset。初始化/reset
  失败则关闭新连接并释放占用，不进入请求循环；正常 reset 后 next_frame=0、旧缓存/协议字段/视频清空。
  服务继续接收新客户端且模型不重载，重连使用新真实观测开始，旧请求/动作不自动重放或重执行。
- 新连接初始化、连接内显式 Session reset 和 Runner finally 清理均传递到 Pipeline；shutdown
  等待在途计算退出后单独清理。预测中不得 reset，清理不破坏已交付的独立结果/录像快照。
- predict_next_block 在调用 VAE 解码前校验本块 latent 的目标范围和形状。解码只使用当前调用的结果。
  调用方等待该块完成后才能 reset 并开始新的 episode。
  Runner 在最后一个 block 返回后裁剪动作，读取全部视频并结束本轮推理。
- video_prediction 等于全部成功块通过 decode_stream(..., commit_cache=False) 解码的
  完整 RGB 的按序拼接，不含初始观测；
  跨 KV history 淘汰仍保留所有块。逐次响应 video 恰为当前块，修改返回数组不污染内部累计结果。
- 使用新的输出目录验证两种离线模式的视频文件清单与第 4.4 节一致。teacher forcing 检查 GT 帧来自 reader，并用调用记录确认预测结束后未执行用于 GT 重建的整窗 VAE 编码或解码。用这些检查替换现有的 `result.reconstruction.shape` 断言；逐块观测与预测的流式编解码仍按第 5.5 节验证。
  用带步号的 reader 替身检查默认几何下 `N=3` 和 `N=35` 的 GT 分别取步 `[0]` 和 `[0,4,…,32]`。逐帧核对 `ground_truth_video_timestamps` 与对应源行，即使源帧率与控制频率不同，也分别保留 GT 源时间轴与完整预测时间轴。
  例如控制 FPS 为 30、数据集存储 FPS 为 20、stride 为 4 时，同时检查预测和 GT 的 MP4 编码帧率均为 7.5 FPS；覆盖单帧 GT。
- 正常 finish_video/get_video_prediction 不调用 VAE，不修改观测缓存，不清空累计视频；没有 record_video
  或 return_video=False 时仍可获取全部。重复读取帧数和内容不变，继续推理后只增加新块。
  无成功块时 get_video_prediction 返回 None，finish_video 返回明确错误并终止在线连接。
  Pipeline 失败保留此前成功块仅限上层 reset 前；在线断开暂留累计结果，新连接先 reset 后处理
  finish_video，不能获取旧录像。没有新连接时，不因断开额外释放仍驻留的 episode 数据。
- 独立快照在 reset 后仍有效；rollout 使用本块返回 video 作反馈，teacher forcing 结束时读取累计快照；
  检查 `generated.mp4` 编码前的帧序列等于快照。默认几何下，horizon=3 时应有 3 步动作、8 帧预测；
  horizon=35 时应有 35 步动作、16 帧预测。两个用例的首张 RGB 都来自第一块预测。
  horizon=3 时，3 个动作时间戳从 `t0 + 1/fps` 到 `t0 + 3/fps`，8 个视频时间戳从 `t0 + 4/fps` 到 `t0 + 32/fps`。
- 检查首条 metadata 的 `video_decode_mode` 等于 `"whole_sequence"`，视频响应布局/FPS 与实现一致。用现有客户端指定输出目录，验证成功预测后实际发送 `finish_video`，返回的 MP4 帧数为各块有效预测帧数之和；
  RoboTwin 在最后一块只执行部分动作时仍保存该块全部有效预测帧，逐块返回关闭时也能取得最终 MP4。
  run.json、blocks.jsonl、actions.npz 中的预测帧数及视频时间戳覆盖完整预测视频；运行记录包含生效的 return_video 和录像解码模式。
  MP4 编码前的 RGB 必须等于累计预测 RGB；有损编码后的像素不能直接用于逐位相等断言。
- 移除 [旧缓存别名一致性测试](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L1412)，核对第 8.1 节列出的四个旧名均已退出模块导出。继续验证高层导入与 Session 旧类名，故障注入命中实际执行路径。
- 核对 Pipeline 的 `teacher_forcing` 方法和模块级 `inference.teacher_forcing` 均已移除。将原先直接传 sample 的推理与 VAE 测试迁至 `runner.teacher_forcing(...)`，由 reader 替身返回既有样本，验证真实 RGB 与物理 anchor 的逐块输入、尾块裁剪和累计预测输出。CLI 用例检查 `--mode teacher_forcing` 调用 Runner。
- 核对 Pipeline 的 `rollout` 方法和 `inference.rollout` 模块级函数均已移除。将原先直接调用模块级 rollout 的测试迁至 `runner.rollout(...)`，保留适用的块间反馈和尾块断言，并检查 `result.identity` 包含本次输入来源。

两份硬件 suite 已整目录收集 tests/models 和 tests/data，无需为这些已有文件额外增加 CI 条目；
CPU/硬件标记与环境限制仍需遵循 [测试说明](../../.agents/knowledge/testing.md)。

### 9.2 功能验证与用户运行判断

功能验证覆盖 Policy/IDM × teacher forcing/rollout/在线，以及 CFG、fixed-step 的分支选择和阶段调用、
多次历史淘汰、reset 和尾块；删除 FD/window/no-KV 的测试矩阵。优先使用现有替身和故障注入检查
输入/输出结构、调用顺序、缓存恢复与异常处理，不构造数值 oracle，也不执行模型或 VAE 的数值对照。
本方案不要求采集重构前的输出、不重放固定噪声、不保存数值期望值，也不制定误差容差。
数值测试不作为实施前置条件或完成门槛；未执行的验证如实记录，不宣称重构具有数值等价证明。

实际运行效果由用户后续自行判断，不要求代理代为完成真实硬件或仿真效果验收。
为便于用户复现，运行记录保留 checkpoint、dtype、ops、attention backend、FPS、geometry、history、
base_seed、派生种子和有效长度。随机流继续使用目标 latent 起点，
相同 base_seed 不承诺与旧版输出相同；删除 initial_noise 不改变内部按 seed 生成噪声的规则。
用户后续可根据实际视频、动作与闭环表现判断效果；在用户完成运行前，模型质量、时延和长时闭环表现均标为未验证。

流式 VAE/KV 不代表整个生成流程恒定内存：Pipeline 的 video_prediction 按 episode 帧数持续增长，
即使 return_video=False 也不会停止保存；完整视频快照、Runner 输出与 GT 还有额外内存占用，
普通编解码临时缓存和预测快照也有内存开销。不得把删除完整观测 latent 前缀等同于整个进程恒定内存。

### 9.3 完成标准

- Session 和 Runner 不再直接调用底层采样函数，正常生成均通过 Pipeline 单块接口。
- Pipeline 独占一条活跃 episode 的 VAE 编解码流、KV、IDM 临时缓存、唯一时间游标 next_frame 和 video_prediction；reset 转调 vae.reset_stream 并清空全部序列数据及累计视频但保留权重，不提供外部推理状态类。
- StreamingVideoEncoder 和工厂已移除；Cosmos3VideoVAE 通过 encode_stream/decode_stream 使用底层两套缓存，普通编解码不破坏活动流；decode_stream 默认 commit_cache=True，预测传 False 并在 VAE 内恢复 decoder 历史，Pipeline 不再设置独立预测解码方法。
- Session/Runner 每块显式传入 start_frame、当前观测与状态，块间不 reset；计算层无 revision/块计数，旧网络 revision 仅为派生展示字段。
- 离线 teacher forcing 和 rollout 各自只有一个公共 Python 入口，即 OfflineRunner 的同名方法。Runner 读取输入并执行完整循环，依赖方向为 CLI → OfflineRunner → Pipeline。
- 文本缓存、历史视频更新和当前块预测分别通过 update_und_cache、update_video_cache、_sample_stage 完成；
  统一入口负责一次观测更新与 next_frame 推进、多阶段采样、一次预测解码及 RGB 提交，生成完成不再推进游标；
  IDM 严格执行 video-only → 临时压入 V → action-only → 移除 V，两阶段共享局部范围，无外部条件视频参数。
- 推理仅支持 Policy/IDM 的 streaming + KV；没有 FD/window/no-KV 分支，也没有内部或测试工具中的 full-pack 推理参考副本。
- 采样核心只有一份，训练和机器人动作执行语义保持不变；逐次视频响应、最终累计视频获取和新的录像语义按第 8 节迁移。
- 所有成功块均自动解码并累计；return_video 只控制逐次响应，最终读取不重新解码、不消费累计结果；Pipeline 不保留 decode_video。
- 在线输入校验及请求处理失败均有详细日志，尽可能返回错误后关闭 WebSocket；当前计算退出后
  只释放连接占用，不执行 episode reset。新连接取得占用后由 Server 自动 reset 清空旧 episode
  与录像，再发送 metadata 和处理请求；不支持原连接修正重发或断线续跑，服务及模型权重继续驻留。
- initial_noise 参数及外部噪声注入分支已移除；接口、缓存/生命周期和删除能力的拒绝检查通过，文档/引用更新。
  不要求数值测试或数值基线验收；真实运行效果留待用户后续自行判断，未验证部分单独列明。

## 10. 本次文档交付边界

以下记录对应 2026-12-04 核对的基线及随后几次设计修订。设计阶段的交付物为接口方案与验收计划，后续代码落地情况见[重构实施记录](causal_cosmos3_inference_implementation_zh.md)。

### 设计修订记录

2026-12-07 设计更新：移除独立 `StreamingVideoEncoder`，流式编解码统一收进
`Cosmos3VideoVAE.encode_stream()` / `decode_stream()` / `reset_stream()`；本次仍只更新文档。
2026-12-08 设计更新：统一 `reset(prompt=None, fps=None)`；每块自动解码预测视频，
Pipeline 累积 RGB 到 `video_prediction`，按配置返回当前块或按客户端请求返回全部累计视频。
同日 IDM 设计更新：先仅对视频 V 去噪，再临时写入 video_cache，随后仅对动作 A 去噪，
最后移除临时 V。取消 `condition_video` 参数，所有 IDM 路径共用这一流程；仍只修改设计。
同日进度设计更新：Pipeline 只用 latent 帧单位的 `next_frame` 管理观测时间进度；移除
revision、block_index、observation_revision 和 decode_revision 的计算契约。视频、动作、state
位置及噪声流从同一次调用的目标起点派生，IDM 两阶段共享该范围；详见第 3.6、4.6、5.3 节。
同日解码接口更新：统一使用 `decode_stream(latents, *, commit_cache=True)`；观测解码默认提交
本次 decoder 缓存更新，预测解码传 `commit_cache=False`，由 VAE 内部恢复 decoder 状态，不再设置 Pipeline 的
`decode_prediction()` 方法。目标范围校验、整块帧数校验及 RGB 累计并入 `predict_next_block()`。
同日验证范围更新：目标采样接口移除 `initial_noise` 参数，初始噪声由内部按 seed 生成；
本次重构不安排数值测试或数值基线验收，保留功能与生命周期验证，实际运行效果由用户后续自行判断。
同日在线错误处理更新：输入校验及请求处理失败均打印详细错误，尽可能返回错误响应后关闭 WebSocket，
旧连接在当前计算退出后只释放连接占用，不执行 episode reset；新连接获准接入后由 Server
先调用 Session/Pipeline reset，再处理请求。不支持在原连接修正重发，重连使用当前真实观测重新开始。
2026-12-09 离线导出设计更新：取消整段 GT 的 VAE 重建计算和 `vae_reconstruction.mp4` 保存。两种离线模式都导出逐块预测视频，teacher forcing 另存数据集真实视频。
