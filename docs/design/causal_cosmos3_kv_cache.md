# Causal Cosmos3 的观测 KV 缓存与流式 VAE

每个 `CausalCosmos3Pipeline` 实例一次处理一个 episode，按顺序预测各个块。离线 Runner 和在线服务端 Session 都把观测整理成相同的块输入，交给同一个预测接口。`reset()` 会清除当前 episode 绑定的提示词和帧率、VAE 流状态、文本与观测视频的 KV 缓存、latent 帧游标、状态标志和已保存的 RGB 帧。模型权重常驻内存。

## 观测与时间位置

首帧确定图像尺寸后，每个 CFG 分支预填充一次文本 KV。[Pipeline](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py) 负责保存反馈、推进 VAE 编解码流并选择重建时机。所有分支共享同一份观测 latent，各自按时间顺序建立视频 KV。只有完成全部更新后，`next_latent_index` 才前移到下一次预测的全局起点。

每个分支用 `frame_ids` 记录当前观测 KV 的全局 latent 编号。[CachedInference](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py) 用首个编号作为窗口时间原点，末尾编号用于校验下次观测或预测的起点。视频、当前状态和动作的 mRoPE 都从窗口内的相对位置计算。输出范围和噪声种子始终使用 episode 全局时间。

### 视频上下文

`sampling.max_blocks` 包含即将预测的一个块。设窗口长度为 M，每块有 B 个 latent，预测前最多保留 `1 + (M - 1) × B` 个观测 latent。设为 `null` 或省略时保留全部观测，KV 随 episode 增长。在线和离线都先校验完整反馈。

- `context_mode: reset` 每预测 M 块，在下一次请求中重置 VAE 编解码流，以最新 RGB 末帧为新锚点。后续正常追加反馈。
- `context_mode: sliding` 从第 M+1 次请求开始，每次向前移动一块。以最早一块反馈的末帧为锚点，再依次预填余下 M−1 块，保留原有因果注意力边界。每次移动都重新计算各层视频 KV，避免继续使用旧位置的旋转和旧窗口的注意力结果。两种模式都复用文本 KV，保留累计预测 RGB，并在重建时返回 `context_reset=true`。

滑窗的 `window_source: rgb` 在 CPU 上保留采样后的反馈图像。移动时重置 VAE，从新锚点开始逐块编码和解码，VAE 和视频 KV 都只依赖当前窗口。选择 `latent` 时只对新反馈运行一次流式 VAE，在模型设备上保留观测 latent。移动时用已有的末尾 latent 作锚点，重建视频 KV，VAE 的因果状态会带入更早的观测信息。两种来源在请求完成后都最多保留 M−1 个反馈块，显式 reset 和推理失败会释放它们。

以 M=4、B=2 为例，区间均含两端。下表的 mRoPE 索引为 FPS 缩放与模态偏移前的时间索引。

| 模式 | 预测块 | 观测全局 ID | 观测段内索引 | 预测全局 ID | 预测段内索引 |
|---|---|---|---|---|---|
| 两种 | 4 | 0–6 | 0–6 | 7、8 | 7、8 |
| reset | 5 | 8 | 0 | 9、10 | 1、2 |
| reset | 6 | 8–10 | 0–2 | 11、12 | 3、4 |
| sliding | 5 | 2–8 | 0–6 | 9、10 | 7、8 |
| sliding | 6 | 4–10 | 0–6 | 11、12 | 7、8 |

默认每块执行 32 步。第 5、6 次滑窗预测的 RGB 窗口分别覆盖第 32–128 步和第 64–160 步，每隔 4 步取一帧，共 25 帧。状态均使用段内 latent 索引 6，动作起始索引为 97。客户端继续提交 8 帧反馈和最新状态。

## 单块预测

首块的任务决定所有 CFG 分支使用的推理类，直到下次重置。`CachedInference` 管理观测 KV 缓存，提供视频、动作和状态的 token 编码器，并通过 `prediction_tables()` 构造位置表。

- **Policy** 调用 `CachedPolicyInference.predict_video_action()`，在同一时间步对当前块的视频和动作联合去噪。
- **逆动力学（IDM）** 先调用 `CachedIDMInference.predict_video()`，以文本和历史观测视频为条件生成当前块的视频。随后，每个 CFG 分支以文本、历史视频和刚生成的视频块为输入，预填充一次生成视频的 KV。各层的临时缓存先放当前保留的完整观测视频前缀，再接上生成视频的 KV。在每个动作去噪步，`CachedIDMInference.predict_action()` 对当前状态和带噪动作进行编码。动作 token 的查询可以读取文本、视频缓存、当前动作和状态，状态 token 的查询只读取文本和状态。调度器只更新动作。动作阶段结束后，各层恢复原来的缓存引用，临时 KV 不写入反馈窗口。

每个采样阶段独立执行完整的采样序列。

### 动作专家

[缓存推理](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L178)和训练复用[相同的 Q/K/V 投影](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/layers.py#L146)。仅去噪目标添加时间嵌入，即使目标时间步为零也要添加。实测视频、IDM 临时视频和状态均不添加时间嵌入。

- 共享 GEN 时，视频、动作和状态按顺序拼接。
- 独立专家使用 `action_time_embedder`、动作投影、归一化和 MLP。参与联合注意力的层分别计算视频与动作的查询，两者读取同一组 K/V，允许查询头数和隐藏宽度不同。状态只读取文本和自身。
- 未列入 `action_layer_indices` 的层将动作和状态原样传递。Policy 的视频查询在这些层看不到动作和状态，IDM 的动作阶段直接跳过这些层。未指定层列表时所有层都处理动作。

VAE 解码器在处理观测时持续推进解码状态。解码预测视频时，Pipeline 对每个成功块调用一次 `decode_stream(..., commit_cache=False)`，将这次调用对解码器特征张量、缓存槽位和索引的修改与观测流隔离。Pipeline 在 CPU 上保存整个 episode 的预测 RGB 帧，类型为 uint8，尾块也完整保留。下一块的观测由调用方提供。对整段视频执行常规 VAE 编解码时，VAE 会临时切换到独立的编码和解码缓存。

## 失败处理与重置

更新观测前，Pipeline 会校验输入位置、掩码、形状和当前 episode 的绑定信息。计算失败会使所有分支的缓存和 VAE 流状态失效。此前成功块的 RGB 帧仍可读取，直到下次重置。在线推理出错时，服务端会结束当前连接。接纳新连接后，服务端先重置会话，再向客户端发送元数据。服务关闭时会等待正在处理的请求结束，然后释放 episode 数据。

[离线推理接口](../usage/causal_cosmos3_inference.md) ·
[服务端协议](../usage/causal_cosmos3_robotwin.md)
