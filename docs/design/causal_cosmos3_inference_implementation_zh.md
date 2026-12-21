# Causal Cosmos3 推理重构实施记录

2026-12-09，在 `feat/client-server-refactor` 工作区基于 `0115eb34` 实施。原始需求、时序公式和迁移范围见[设计方案](causal_cosmos3_inference_refactor_zh.md)。离线和在线启动示例分别见[离线使用说明](../usage/causal_cosmos3_inference.md)和[RoboTwin 使用说明](../usage/causal_cosmos3_robotwin.md)。

## 运行入口

| 调用方 | 负责的数据 | 实际入口 |
| --- | --- | --- |
| 在线 Session | 校验消息顺序、三路相机和机器人状态，返回 joint/EEF 动作，按需编码累计录像 | [CausalCosmos3ServerSession](../../tasks/client_server/server/session.py#L54) |
| 离线 Runner | 读取 dataset/NPZ，逐块选择真实反馈或生成反馈，裁剪动作、生成时间戳与导出数据 | [CausalCosmos3OfflineRunner](../../veomni/models/diffusers/causal_cosmos3/inference/offline_runner.py#L19) |
| 共用 Pipeline | 调用方串行执行 reset、预测与视频读取。Pipeline 负责观测编码、分支 KV、Policy/IDM 单块预测、物理动作还原和预测 RGB 提交 | [predict_next_block](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L354) |

## 实施中的问题和决定

| 问题 | 决定及后续分析时需要知道的影响 |
| --- | --- |
| Policy 与 IDM 共用观测 KV，但一次去噪的输入不同 | 每个 CFG 分支按首块的任务创建子类，直到 reset。Policy 的 `predict_video_action` 联合预测两种模态；IDM 先调用 `predict_video`，再在 `temporary_video` 作用域中调用 `predict_action`。三个入口复用父类的 token 编码和逐层注意力。[推理子类](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L248) |
| 旧 teacher forcing IDM 错用了当前块的 GT 视频，旧在线 IDM 错用了联合 Policy 生成的视频 | `inverse_dynamics` 定义为先单独生成视频，再用该视频的临时 KV 生成动作。两个阶段各自遍历完整 schedule。在 teacher forcing 中，本块 GT 到下一块才作为历史观测输入。在线和离线均以任务名标识这一流程，无需额外的算法版本字段。 |
| 2026-12-10 明确 IDM 第一阶段的视频生成条件 | 旧实现在每次视频去噪时也投影了当前 state。按修订后的定义，视频去噪各层只读文本、历史视频与本块含噪视频。生成结束后只对干净视频 prefill。Policy 仍在联合去噪中使用 state。 |
| 2026-12-10 明确 IDM 的 state 在哪一步参与 | 推理时生成视频的 KV 也独立于当前 state。每个动作去噪步随含噪动作输入归一化 state，state 读取文本与自身，scheduler 只更新动作。训练的 condition 角色仍允许读取同块 state，此次调整只应用于推理。 |
| 历史预算可能比目标块还短，动作阶段若直接追加再淘汰会丢失原历史 | 每个 CFG 分支暂存原层列表，拼接出包含完整历史和生成视频的新 K/V。退出时恢复原列表。临时段允许短时超出 history，持久 frame_ids 仍是观测的绝对位置。[临时段实现](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/inference_cache.py#L289) |
| Wan 的 clear_cache 同时重新绑定两套特征列表和索引。直接调用完整 decode 会清除另一条流 | 普通编解码临时切换空缓存并在 finally 恢复原引用。预测解码复制 decoder 的 Tensor 槽位，保留上采样标记和索引，防止原地写入污染观测分支。观测提交、预测恢复均成功才累计预测 RGB。[流式解码](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vae.py#L173) |
| 各缓存分支原先分别保存 revision 与位置 | Pipeline 只保存观测 latent 游标 next_latent_index。CFG 位置表在本次调用内构造并供两阶段复用。随机流用 `cosmos3-latent-start-v2`，按目标 latent 起点与用途派生；同一 base seed 可能产生不同于旧版的输出。Session 用动作范围末端校验下一次反馈的 `observation_step`。 |
| 输入错误、部分 CFG 成功、动作转换失败对应不同的提交点 | 输入校验在 VAE/KV 推进前完成。计算失败使 Pipeline 失效并释放计算缓存，先前成功块的 RGB 保留至 reset。动作转换或发送失败也终止连接。在途调用退出后释放占用，新连接先绑定线程设备并 reset，再收发业务消息。[连接处理](../../tasks/client_server/server/server.py#L46) |
| rollout 需要上一块的 RGB，但服务默认只回动作 | Python 与服务配置默认 `return_video=false`，两个离线示例配置设为 true。自主 rollout 在缺少逐块 RGB 返回时提前报错。复用离线 YAML 启服务时，`--no-return-video` 可关闭逐块预览。所有模式都累计完整 RGB，内存随 episode 增长。 |
| 状态列与目标列、两种 mask 列或 GT 行偏移可以不同 | 数据集 rollout 仅读初始状态、所需 mask 与首帧，窗口长度按观测边界规划。teacher forcing 仍按配置偏移读取 GT 动作。NPZ 支持单独的 npz_cameras。动作反馈沿用通道 mapping、实际 mask 与统计几何校验。 |
| 旧导出把初始帧混入预测，又按尾块动作数裁掉预测视频 | Pipeline 返回整块物理动作和完整预测 RGB，Runner 按剩余步数裁剪动作并记录有效步数。GT 直接从 reader 按有效步数切片。两份 MP4 都用控制 FPS 除以 stride；独立保存 GT 源时间戳、预测时间戳与有效动作数。[离线测试](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L542) |

## 功能验证

2026-12-10 的两阶段 IDM 修订在 CPU 上通过 104 项推理与 RoboTwin 接口测试，筛选排除 3 项。UniPC 和 FixedStep 均在两个 CFG 分支检查视频去噪的 token 数、临时视频 KV、状态投影只出现在动作去噪步，以及动作和状态各自可见的 KV 数。[阶段回归用例](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L613)

原重构的定向运行在 websockets 16.1.1 下通过 121 项，按功能范围过滤 287 项。make quality、Python 编译检查、两项文档路径检查及 git diff --check 全部通过。

使用 CPU、随机初始化的小型原生 Transformer、真实小型 Wan VAE 和记录调用的替身。WebSocket、MessagePack、预测 MP4 编解码及离线工件使用真实实现。

- 默认每块 32 动作、8 RGB 帧。horizon=3 导出 3 个动作、8 帧预测、1 帧 GT。horizon=35 导出 35 个动作、16 帧预测、9 帧 GT。用控制 FPS=30、数据集存储 FPS=20 验证两份 MP4 均为 7.5 FPS，NPZ 的 GT 时间戳保留源行时间。
- 两个任务均覆盖了在线、teacher forcing 和 rollout。检查同一套 canonical 输入提交给 Pipeline，IDM 的两个 UniPC 阶段各走 20 步，固定 schedule 的两个阶段均从首步走到末步。
- 检查历史淘汰后的绝对位置、临时 KV 写入的 Tensor 隔离、VAE 冷启动和普通调用隔离、失败后 reset、无参和部分绑定 reset、Runner 尾块裁剪、结果快照独立性。[缓存故障注入](../../tests/models/diffusers/test_causal_cosmos3_inference.py#L719)
- 检查无 record_video 的重复录像读取、无成功块时的错误响应、1008/1011、错误发送或关闭再次失败、计算中断开与新连接准入。假设备执行 35 步，经真实连接取回 16 帧 prediction.mp4，在两种 return_video 设置下分别检查是否产生逐块预览。[客户端录像测试](../../tests/models/diffusers/test_causal_cosmos3_robotwin.py#L496)

## 环境问题与复现

- 使用 `causal-wam` 的 Python 3.12.12、Torch 2.10.0、Diffusers 0.37.0、PyAV 14.2.0。该环境的 websockets 是 17.4，超出项目声明的范围。另用临时 Python 搜索路径单独引入本机 `infer-wam-veomni` 已安装的 websockets 16.1.1，保留其他依赖，复核声明范围内的连接行为。
- websockets 17.4 的 shutdown 会等待监听循环退出。直接向 handler 注入异常的用例也启动并回收监听线程。
- 本机模型环境缺少客户端实测录像所用的 OpenCV。客户端录像用例替换了独立的实测相机录像写入，保留预测预览写入、正常连接上的 finish_video、最终 MP4 写盘与帧数回读。
- 修改前的 `pytest tests/ --maxfail=1 -q` 在收集阶段缺少 patchgen。加入仓库自带的 `patchgen-pkg` 后，全仓 collect-only 收集到 3442 项，随后在与本次改动无关的分布式算子测试处因缺少 expecttest 停止。全仓测试结果未取得。

在满足项目可选传输依赖的环境中，从仓库根目录执行本次定向验证：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q \
  tests/models/diffusers/test_causal_cosmos3_{inference,robotwin,vae}.py \
  tests/data/test_causal_cosmos3_pipeline.py \
  -k '(not test_causal_cosmos3_pipeline or test_inference_) and not preserves_training_ops_on_npu and not matches_two_step_solution and not preserves_constant_velocity_solution and not normalization_shapes_and_patches and not pack_and_future_frames and not chunk_boundaries_tail and not inverts_normalization and not complete_checkpoint_loads' \
  --tb=short
make quality
python scripts/ci/docs/check_doc_task_paths.py
python scripts/ci/docs/check_agent_doc_paths.py
git diff --check
```

模型和 VAE 新旧版本的数值对照、生产 checkpoint 的 NPU 推理、长 episode 显存及延迟、RoboTwin 仿真成功率留待实际运行判断。
