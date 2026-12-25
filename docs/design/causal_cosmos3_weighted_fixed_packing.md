# Causal Cosmos3 加权采样与固定组包

`source_weighted` 支持用 `samples_per_pack` 固定组包。默认按 `sources[].weight` 选择来源，配置 [sampling_groups](causal_cosmos3_sampling_groups.md) 后按分类权重选择分类。

## 一个共用固定组包入口

Trainer 和独立辅助入口共用 [build_fixed_sample_dataloader](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L81)，由原来的 build_frame_epoch_dataloader 重命名而来。它接收已经构建好的 Dataset，每个 rank 一次读取 B × A 个样本，其中 B 为 samples_per_pack，A 为梯度累积次数。

唯一的 sampler 分支是：

- 可索引 Dataset：使用 [FrameEpochSampler](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L63)，保留打乱、DP 分片和尾部补齐。
- IterableDataset：不传索引 sampler，由已有加权数据流决定来源与样本。

两条路径共用 DistributedDataloader 和 [collate_frame_step](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L74)，将 B × A 个样本切成 A 个 pack，再逐 pack 调用原有 collator。仅有限 Dataset 打印候选总数、尾部重复数等日志。

职责分工：

| 层 | 职责 |
| --- | --- |
| [build_dataset](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L238) | 构建来源，沿用现有来源权重与来源内均匀抽样。 |
| sampler | 可索引 Dataset 的打乱与 DP 分片；加权 IterableDataset 自己取样。 |
| collator | 每 B 个样本组成一个 pack。 |
| [Trainer._build_dataloader](../../veomni/trainer/causal_cosmos3.py#L233) | 仍只区分固定组包和 token 组包，固定路径调用共用函数。 |
| [build_action_dataloader](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L423) | 构建 Dataset 后调用同一组包入口。 |

## epoch 与组包分开判断

只有 `sample_uniform + samples_per_pack` 使用有限 epoch，训练/验证划分后按 `ceil(N / (D × B × A))` 计算步数；D 为 DP rank 数，N 为训练候选数。

其他现有组合，包括加权固定组包，都使用显式正整数 `train.max_steps` 作为每轮更新次数。[Trainer._build_dataset](../../veomni/trainer/causal_cosmos3.py#L184) 不对加权流调用 len(dataset)。[训练循环](../../veomni/trainer/dit_trainer.py#L660) 已按步数消费，无须将 DataLoader 包装成有限迭代器。

独立辅助入口返回的加权固定组包流同样无限。调用方必须限制消费步数，不能直接 list(loader) 或依赖 len(loader)。

逻辑 global batch size 按样本计数为 `D × B × A`。例如 8 ranks × 8 samples/pack × 2 accumulate = 128 samples/update。配置中的 train.global_batch_size 仍按 pack 计数，为 D × A。加权采样控制概率，每步不强制来源配额。

[get_samples_per_pack](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L48) 允许现有两种采样模式；固定组包仍要求所有来源使用 frame_anchor，且 samples_per_pack 为正整数。

## 加权预训练的使用方式

固定组包和 token 组包均复用现有 WeightedMultiSourceDataset 与 UniformSource，保留原来的随机状态行为。每个 rank/worker 使用不同随机流，先按权重选择来源，再从该来源的全部候选中均匀、有放回抽样；不预先划分互斥的 rank 数据子集。

连续加权预训练使用 `num_train_epochs: 1`，由正整数 `max_steps` 决定训练何时结束。数据流无限，训练按步数消费，不需要在轮次间同步或重置随机流。checkpoint 保留现有恢复进度与 RNG、重新开始数据流的策略。

## 验证

[帧数据测试](../../tests/data/test_causal_cosmos3_frame_dataset.py)覆盖固定 pack 大小、模拟多个 DP rank 的随机流、0/2 workers、持续消费加权流并在步数预算后停止读取，以及 action/video 真实候选读取。

[Trainer 测试](../../tests/data/test_causal_cosmos3_pipeline.py)覆盖加权固定组包的 max_steps 校验、训练步数与调度器步数、训练/验证划分、来源权重不变、配置保存以及无限流按步数消费。原有有限 epoch 和 token 组包测试继续回归。
