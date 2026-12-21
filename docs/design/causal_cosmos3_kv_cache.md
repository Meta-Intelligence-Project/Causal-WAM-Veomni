# Causal Cosmos3 的观测 KV 缓存与流式 VAE

每个 `CausalCosmos3Pipeline` 实例一次处理一个 episode，按顺序预测各个块。离线 Runner 和在线服务端 Session 都把观测整理成相同的块输入，交给同一个预测接口。`reset()` 会清除当前 episode 绑定的提示词和帧率、VAE 流状态、文本与观测视频的 KV 缓存、latent 帧游标、状态标志和已保存的 RGB 帧。模型权重常驻内存。

## 观测与时间位置

首帧确定图像尺寸后，每个 CFG 分支各预填充一次文本 KV。之后，每次收到观测，Pipeline 先调用 `encode_stream` 将新增 RGB 帧编码为视频 latent，再逐层更新观测视频 KV，最后调用 `decode_stream` 解码这些 latent 并提交解码器状态。三步完成后，`next_latent_index` 才按新增的 latent 帧数前移。

每个分支保留最近 `history` 个观测 latent 帧的绝对编号。构造预测位置表时，目标视频从待预测块的首个 latent 位置开始，当前机器人状态对应前一个 latent 位置，动作起点则以控制步为单位。旧帧被淘汰后，其余帧沿用原来的绝对编号。

## 单块预测

首块的任务决定所有 CFG 分支使用的推理类，直到下次重置。`CachedInference` 管理观测 KV 缓存，提供视频、动作和状态的 token 编码器，并通过 `prediction_tables()` 构造位置表。

- **Policy** 调用 `CachedPolicyInference.predict_video_action()`，使用同一个时间步嵌入，对当前块的视频和动作联合去噪。
- **逆动力学（IDM）** 先调用 `CachedIDMInference.predict_video()`，以文本和历史观测视频为条件生成当前块的视频。随后，每个 CFG 分支以文本、历史视频和刚生成的视频块为输入，预填充一次生成视频的 KV。各层的临时缓存先放当前保留的完整观测视频前缀，再接上生成视频的 KV。在每个动作去噪步，`CachedIDMInference.predict_action()` 对当前状态和带噪动作进行编码。动作 token 的查询可以读取文本、视频缓存、当前动作和状态，状态 token 的查询只读取文本和状态。调度器只更新动作。动作阶段结束后，各层恢复原来的缓存引用，临时 KV 不占用历史帧的保留配额。

两种采样器都为每个阶段独立执行完整的采样序列。

VAE 解码器在处理观测时持续推进解码状态。解码预测视频时，Pipeline 对每个成功块调用一次 `decode_stream(..., commit_cache=False)`，将这次调用对解码器特征张量、缓存槽位和索引的修改与观测流隔离。Pipeline 在 CPU 上保存整个 episode 的预测 RGB 帧，类型为 uint8，尾块也完整保留。下一块的观测由调用方提供。对整段视频执行常规 VAE 编解码时，VAE 会临时切换到独立的编码和解码缓存。

## 失败处理与重置

更新观测前，Pipeline 会校验输入位置、掩码、形状和当前 episode 的绑定信息。计算失败会使所有分支的缓存和 VAE 流状态失效。此前成功块的 RGB 帧仍可读取，直到下次重置。在线推理出错时，服务端会结束当前连接。接纳新连接后，服务端先重置会话，再向客户端发送元数据。服务关闭时会等待正在处理的请求结束，然后释放 episode 数据。

[重构设计与位置计算公式](causal_cosmos3_inference_refactor_zh.md) ·
[实施决策与验证记录](causal_cosmos3_inference_implementation_zh.md) ·
[离线推理接口](../usage/causal_cosmos3_inference.md) ·
[服务端协议](../usage/causal_cosmos3_robotwin.md)
