# 按帧采样与 action/video 样本处理

新旧数据类保持独立。`LeRobotFrameDataset` 是抽象公共基类，管理前缀索引、读取计划、按帧标签、公共 history 和 RNG 状态；`ActionFrameDataset` 和 `VideoFrameDataset` 分别增加动作与纯视频的双向完整块采集及训练样本字段。旧 `LeRobotDataset → ActionDataset / VideoDataset` 的索引和区间标注规则保持不变。

训练 dataloader 支持原有 token 预算组包，也支持 `samples_per_pack` 固定样本数组包（均匀采样为有限 epoch，加权采样按步数消费）。模型验证在 `full_history=True` 时复用现有 Validator；`build_dataset` 和 `iter_frame_samples` 也可检查样本。完整权重与真实数据下的 VAE、loss 和梯度对照尚待联调。

## 缺失相机视角

`concat_view` 保留上方 head、下方 left/right 两个腕部槽位的固定画布。
自动识别允许缺少一个或两个腕部视角；显式 `cameras` 必须包含三个角色，
其中 `head` 必须对应真实视频，`left/right` 可以为 YAML `null`。例如 EgoSuite：

```yaml
viewpoint: concat_view
cameras:
  head: observation.images.head_left
  left: null
  right: null
```

空槽不读取 metadata 视频列、不解码、不做颜色增强，并保持黑色；不会自动切换到
`ego_view`，也不会重复使用头部相机填充腕部槽。`read_sample` 返回 `camera_presence`
及实际视角描述，`make_sample` 据此生成 prompt。两种逐帧 stage 和旧数据集共用
相机规则。声明为真实相机但文件损坏或缺失时仍按读取错误处理，不自动补黑；
直接读取及逐帧验证传播错误，训练 `dataset[index]` 会随机补选其他候选。

## 类与索引

`LeRobotFrameDataset` 直接继承 PyTorch Dataset。初始化读取 metadata、相机配置、文本表和 source FPS，不读取帧 payload、不展开逐窗口表。前缀数量只随 episode 数量增长，`locate(index)` 用二分查找得到元数据行号和当前帧 t。调用方传入 `[0, len(dataset))` 内的整数候选编号，`locate` 只负责定位。

数据检查和训练统一使用 ActionFrameDataset / VideoFrameDataset：read_sample 返回原始 payload，make_sample 继续进行训练预处理；两者使用相同的 SWAM multi-anchor 窗口规则：

- `candidates` 统一配置 `mode=frame_anchor`、候选间隔 `anchor_stride` 和两侧合计的块数上限 `max_blocks`。max_blocks 默认 4，必须是正整数。Action/Video 共用这些默认值和校验。Dataset 不再提供 past_frames/future_frames 或单独的固定帧窗配置。
- Action 的块跨度 S=`actions_per_block`；Video 的 S=`最终 video_stride × temporal_compression × latent_block_size`。S 由各自 geometry 推导，最多采集 K 个真实完整块，不再把帧数预算换算为块数。
- 在能容纳至少一个完整块及末端观测的范围 `[lo, hi)` 内，枚举 `lo + k × anchor_stride < hi`，步长为 1 时包括末帧。Action 同时考虑 target_offset 的可用范围；过短 episode 不产生候选。自动 split 使用相同的最小块要求。
- 从原始 t 开始，依次尝试 `t、t-S、t+S、t-2S、t+2S…`；某侧越界或块起点的原始 task 与 t 不同，就停止该侧。三种 subtask_mode 均只使用原始 task 选窗，允许跨 subtask；subtask 标签只用于窗口采好后的文本选择。

迁移旧 `frame_anchor` 配置时，删除 candidates 中的 past_frames/future_frames，改设 candidates.max_blocks。Action 的 `future_frames=128, actions_per_block=32` 对应 `max_blocks=4`；Video 需按原来的 S 换算 `ceil(128/S)`，S=8/16 时分别为 16/8 块。固定块数后，改变 video_stride 会改变时间跨度，不改变块数上限。非 `frame_anchor` 的 frame_window/segmented 配置与采样逻辑保持原样；混合数据源分别配置各自的 candidates，max_blocks 只用于 frame_anchor；source.candidates.max_blocks 可以覆盖公共上限。

### 训练补样与 source 边界

1. [`LeRobotFrameDataset.__getitem__`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L469) 先尝试采样器指定的起点。`EmptyTemporalSampleError` 会被静默跳过，其他样本读取或处理异常会记录位置和错误。首次失败后，在同一 root 的其余候选中随机、不放回地补选起点。含首次读取在内，最多尝试 32 个不同起点，候选不足 32 个时最多遍历一次。
2. 单 root 的 source 用尽尝试次数后直接报错。多 root 的 [`FrameSource`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L51) 在同一 source 内等概率、不放回地再选最多 3 个 root。每个备用 root 从随机起点开始，沿用 32 次上限。`sample_uniform` 和 `source_weighted` 都保留这条边界，补样不会跨到同一采样组的其他 source。
3. 任一起点成功即返回。单次请求最多尝试 4 个 root、128 个候选。用尽后抛出 `NoValidSampleError` 并列出已尝试的 root。未尝试的候选中仍可能存在有效窗口。

有限 epoch 的长度按原始候选数计算。补样占用原请求的槽位，不从采样器额外取索引。返回样本的 `subset` 和 `candidate_index` 分别记录实际采用的 root 和该 root 内的候选编号。不同请求可能返回相同窗口。直接调用 `read_sample`、`make_sample` 和模型验证都不补样。

### EgoSuite 手部异常帧过滤

在动作训练的 `frame_anchor` 模式下，[`build_dataset`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L238) 通过 [`ACTION_FRAME_DATASETS`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L33) [选择动作帧数据类](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L317)。省略 `dataset_type` 时使用 `action` 对应的 `ActionFrameDataset`，显式填写未注册的类型会触发 `KeyError`。

在 [EgoSuite source](../../../configs/data/pretraining/sources/egosuite.yaml) 的 `roots` 同级设置
`dataset_type: egosuite`。同一份 source 配置可以用于动作和纯视频训练。
在 `stage: video` 下，训练和验证都沿用普通视频 Dataset，无需手部标记，也不按该标记过滤窗口。
当 `stage: action` 且 `candidates.mode: frame_anchor` 时，训练和自动划分的验证集都会使用
[`EgoSuiteFrameDataset`](../../../veomni/data/causal_cosmos3/datasets/egosuite_dataset.py#L8)。示例 YAML 用一个通配符匹配所有任务。若 Body 和非 Body 各有一份统计量，应拆成两个 source，分别指定 `EgoStandard-body__*` 和 `EgoStandard__*` 及各自的统计文件，并在两份 source 中都设置 `dataset_type: egosuite`。

动作训练要求 `meta/info.json` 声明 `annotation.bad_frame.pose_hand`，Parquet 每帧提供一个布尔值。
读取动作时一起读取该列。只检查实际选中窗口内的所有观测帧，包含末端观测和视频抽帧间隔内的帧。
例如 4 个 32 步的完整块会检查 129 帧。任一标记为真就跳过整个窗口。

- 训练在视频解码前检查。若窗口被拒绝，沿用上述补样规则。
- 验证在启动时按 episode 预筛，保留有效索引。后续验证复用固定窗口，不随机补样。
- 过滤只影响 Dataset。已有统计文件和统计脚本的计算范围保持不变。

### 限定每集的可用帧

`frame_anchor` 支持在 source 顶层配置 `episode_window_index: meta/unified_train_index.jsonl`，与 `roots` 同级。路径相对每个 LeRobot root。JSON 清单先选 episode，JSONL 再按 `episode_index` 关联窗口。例如 `{"episode_index":0,"window":[31,1148]}` 允许帧 31 到 1147。

- 省略字段或设为 null 时，使用入选 episode 的全部帧，不探测索引文件。
- 配置了索引但文件不存在时，记录包含路径的警告，仅该 root 回退到入选 episode 的全部帧。清单中的 episode 选择保持不变。
- 文件存在但缺少部分入选 ID 的记录时，仅这些 episode 使用整集，其余 episode 仍按各自窗口采样。每次读取按文件汇总缺失数量并告警。要完全排除某集，应从 JSON 清单移除其 ID。
- 上游提供两个整数帧号。读取器将窗口裁到本集的有效帧范围内。例如长度为 1000 时，`[10, 1050)` 裁为 `[10, 1000)`。无交集、空窗口和反向窗口按零长度处理，按索引文件汇总告警，训练和自动划分均排除这些 episode。入选 ID 的窗口记录重复或文件读取权限错误仍会报错。

索引和采样遵循以下规则。


- 自动划分和各 Dataset 构建时分别逐行扫描索引。临时 ID 映射和 JSON 记录用完释放。候选数为 `ceil((hi-lo)/anchor_stride)`，过短窗口计为 0。首帧存入已有的 `anchor_starts`，启用索引时每个保留的 episode 多存一个 int64 终点，共增加 8 字节。
- 二分查找仍返回元数据行号和原始帧号。训练仅投影窗口内所需的行。双向选块用 `t-lo` 和 `hi-lo` 判断边界，视频末帧、标签、state 和偏移后的动作目标都落在同一窗口内。Parquet 行偏移、时间戳及视频文件起始时间保持原值。
- 验证每次只保留当前 episode 的可用范围。拟合统计量时使用划分后的训练 ID、同一索引和 geometry，关闭视频，调用 `read_sample` 和 `ActionProcessor(None)`，按 mask 统计块首 state 和块内编码后的 action。切换窗口后重新拟合。

用以下命令核对 AgiBot 的首、中、末候选。这里关闭 subtask，匹配预训练的 `subtask_mode: task`。

```bash
PYTHONPATH=. python scripts/causal_cosmos3/validate_frame_dataset.py \
  --root /mnt/obs/egodata/Pretrain/AgiBot/standard_v3/task_352 \
  --source agibot --viewpoint concat_view --episodes '[0,5]' \
  --episode-window-index meta/unified_train_index.jsonl \
  --labels '{"subtask_column":null}' --workers 0 --benchmark-samples 1 \
  --report /tmp/agibot_windows.json
```

## 直接读取与样本处理

```python
from veomni.data.causal_cosmos3 import ActionFrameDataset, ActionProcessor, FrameCandidateConfig

dataset = ActionFrameDataset(
    "/path/to/lerobot_v3",
    source="robotwin",
    viewpoint="concat_view",
    candidates=FrameCandidateConfig(max_blocks=4, anchor_stride=1),
    processor=ActionProcessor("/path/to/measured_block_statistics.json"),
    tokenize=tokenize_prompt,  # 实际训练 tokenizer 的回调
    mode="policy",
)
raw = dataset.read_sample(0)
sample = dataset.make_sample(0, mode="policy", history=9)
```

`processor=None` 时可以使用 `read_sample` 检查原始 action/state，不能生成处理后样本。`ActionProcessor(None)` 可用于未归一化的数据检查；配置构建 action 样本要求实测统计量。`tokenize` 在原始检查中可选，处理后样本要求显式回调。

Action/Video frame 数据类都支持 `color_jitter`，训练配置放在 `data.color_jitter`，参数见[颜色增强配置](../../usage/causal_cosmos3_training.md)。`dataset[index]` 在完成样本处理后，对所有帧和相机使用同一组颜色参数；`read_sample`、`make_sample` 和模型验证直接读取原图。未配置时关闭增强。

## 接口职责

下表中的实现均由框架提供；调用方可直接使用原始读取或处理后的样本接口，无须实现新的模型输入契约。

| 接口 | 输入输出及调用方 |
| --- | --- |
| [`LeRobotFrameDataset._candidate_counts(episode_lengths)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L215) | 按可用长度和步长计算候选数量，action/video 子类过滤不足一个完整块及末端观测的窗口。 |
| [`locate(index)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L262) | 返回元数据行号和 t，不读取 payload；由读取计划及异常上下文调用。 |
| [`plan_read_window(index)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L277) | 子类必须实现，返回含块 geometry 和 max_blocks 的 FrameWindow。可调用基类实现取得存储计划，FrameWindow 允许直接修改字段；Action 设置动作块的 block_span 和 max_blocks，Video 按源 FPS 选择 stride 并推导 block_span。由 read_sample 调用，具体窗口由 reader 选定。 |
| [`_concat_subtask_caption(task_id, subtask_ids, block_span)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L358) | 框架提供，由 read_sample 在 subtask_mode=subtask_concat 时调用。block_span 单位为原始帧间隔，subtask_ids 包含末端观测标签或为 None；返回 caption、整数 task ID、按时序保留的 subtask ID 列表和 caption_kind。没有可用 subtask 时返回 task 文本及空列表。 |
| [`read_validation_episode(index)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L307) | 验证 worker 每个 episode 调用一次；index 是该 episode 的候选编号，返回必要列的 NumPy 数组，供 validate_candidate 复用，任务结束释放。 |
| [`_check_window_labels(labels, window_slice)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L318) | 基类默认不做检查。子类可在初始化时向 `label_columns` 添加所需字段，并覆盖此方法。[`read_sample`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L402) 传入已截取的标签和 `slice(None)`，[`validate_candidate`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L331) 传入预读数据和实际窗口切片。两者都包含末端观测。检查通过时返回 `None`，[`EgoSuiteFrameDataset`](../../../veomni/data/causal_cosmos3/datasets/egosuite_dataset.py#L19) 遇到坏帧时抛出 `EmptyTemporalSampleError`。 |
| [`validate_candidate(index, episode_data)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L321) | 框架提供的完整块候选校验入口，由验证 worker 调用，Action/Video 共用；episode_data 是同一 episode 经 read_validation_episode 读取的 NumPy 列数组。成功返回 None；无法成块抛 EmptyTemporalSampleError，其他数据错误传播。不构造 caption 或样本张量。 |
| [`read_sample(index, *, video=None)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L387) | Action/Video 共用的原始 payload 接口，返回与训练相同的完整块、时间 mask、时间戳和窗口 caption。默认遵循实例 video 设置，也可显式跳过解码；不单独配置检查窗口。 |
| [`prepare_sample(sample)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L451) | 只生成 prompt 并按需 tokenize；元数据已由 read_sample 一次写入。由基类及两个子类的 make_sample 调用。 |
| [`_decode_sample_video(sample, real_intervals)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L441) | 基类提供处理后视频解码。子类传入实际窗口时间轴和有效帧间隔数，查询按 window.video_stride 抽取，写回 sample.video。由两个子类的 make_sample 调用。 |
| [`select_history(num_latents, *, explicit=None, rng=None)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L505) | 基类提供 latent 帧单位的 history 选择。显式值和 full_history 不抽随机数，否则使用传入 RNG 或按需初始化实例 RNG；由两个子类的 make_sample 调用。 |
| [`state_dict()` / `load_state_dict(state)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L516) | 基类统一保存、恢复实例 RNG，返回含 rng 的字典；由外层 Dataset wrapper 转发调用。 |
| [`read_frame_window(window, ..., block_size=None)`](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L575) | 由 read_sample 调用。有 block_span 时，一次读取有界范围的标签和 payload，按原始 task 选块并返回实际数据；底层 reader 仍可检查显式 FrameWindow 的边界 mask，不做动作编码。 |
| [`ActionFrameDataset.make_sample(index, *, mode=None, history=None)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L620) | 产生 block state/action、prompt/token IDs、conditioning、latent 索引和 token 数。由 `dataset[index]`、数据检查与模型验证调用。 |
| [`VideoFrameDataset.make_sample(index, *, history=None)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L714) | 产生纯视频 block 对齐样本、history、首 latent 条件、有效 latent 数及 token 数。由 `dataset[index]`、数据检查与模型验证调用。 |
| [`build_validation_indices(dataset)`](../../../veomni/data/causal_cosmos3/datasets/validation.py#L107) | 框架提供，在验证器初始化时调用一次；按 source/root 和原始候选顺序返回 (dataset, index) 列表。frame 候选用 validate_candidate(index, episode_data) 筛选，记录并跳过校验失败的候选，整段读取失败仍抛出异常；旧窗口候选直接保留。没有有效候选时抛 ValueError。不保存样本张量。 |
| [`iter_frame_samples(dataset, rank, world_size, *, raw=False)`](../../../veomni/data/causal_cosmos3/datasets/validation.py#L89) | 有限枚举样本，raw=True 调用 `read_sample`，否则调用 Dataset；用于数据检查，不是模型验证循环。 |

相关实现见 [帧数据类](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py)、[block 编码](../../../veomni/data/causal_cosmos3/transforms/processing.py) 和 [数据枚举](../../../veomni/data/causal_cosmos3/datasets/validation.py)。

### 动作样本的构建顺序

1. plan_read_window 保留原始 t、max_blocks 和 block_span；read_frame_window 一次投影读取 t 两侧至多 K 个块及 offset 目标所需的有界范围，不保留整个 episode 的 payload 缓存。
2. 同一批已读原始 task 标签交给 sample_multi_anchor_indices；read_sample 与 validate_candidate 均传入 subtask_column=None，不用 subtask 限制窗口。subtask 标签仍保留在 label_columns 中，供选窗后生成文本。同时确定完整块、视频末端及对齐的 action/state 索引。reader 返回实际窗口，window.anchor 始终是原始 t，实际首帧是 anchor-past，video_frame_indices 是 episode 内绝对帧号。
3. `read_sample` 在最终观测区间调用 `_check_window_labels`。
4. 根据 data.sample.subtask_mode 生成文本。task 不读取 subtask 列和文本表，使用原始 t 的 task 文本；subtask_concat 调用 `_concat_subtask_caption(task_id, subtask_ids, block_span)` 按时序拼接；subtask_single 选择覆盖最多视频采样点的连续段，并列选最早段；非连续同 ID 不合并，末端观测不计票，选中 -1 回退 task。subtask 列关闭或 auto 未找到时，两种 subtask 模式均回退到 task。原始列名仍由 FrameLabelConfig 配置。
5. `make_sample` 先选取模式与 history，按需解码最终窗口的视频，再用 ActionProcessor 按各 block 起始 state 编码动作并归一化，最后生成 prompt、token IDs 和 Geometry token 数。

## 模型验证

[`iter_validation_batches()`](../../../veomni/data/causal_cosmos3/datasets/validation.py#L262) 接受 ActionFrameDataset 和 VideoFrameDataset，要求 sample.full_history=True。自动划分仍以 episode 为单位，验证先筛选 held-out episode 的有效候选，再进行 DP 分片，不受训练 source 权重影响。

验证器初始化时各 rank 调用 build_validation_indices，按相同顺序扫描 frame 候选，以 episode 为任务分配给最多 8 个 CPU worker。worker 调用独立的 validate_candidate，复用训练的读取范围、task 边界、末端回退、target_offset、时间戳、mask 和标签 ID 检查；不调用 read_sample，不构造 state/action 张量、caption 或样本字典，也不解码视频、不消费 Dataset RNG。无法成块或命中 EgoSuite 手部异常标记的候选直接排除。其他候选校验错误打印 source、root、Parquet 路径、episode、candidate、anchor、异常类型和原因后跳过。episode 整段读取失败或全部候选被过滤时，沿用现有跨 rank 同步报错。旧窗口数据集不进行这次读取筛选。

每个 episode 任务用 read_validation_episode 一次读取可用帧范围内的必要列，逐候选复用 NumPy 切片，结束后释放数组。数据不保存在 Dataset 上，长期只保存数据集引用和原始有效 index。null/ragged 列在读取 episode 时直接报错；时间戳检查整个左右探查范围，mask 检查最终选中的窗口，标签检查锚点 task 和窗口内所有 subtask（含末端观测，允许 -1）。没有分块缓存或预读重试，单个 worker 的数据内存随当前 episode 大小增长。进度条仍按完成的 episode 更新。

CausalCosmos3Validator 缓存这份列表，按有效窗口数计算 window_count 和每个 mode 的轮数。每次验证共用该列表，不重新筛选。独立调用 iter_validation_batches 时，未提供 indices 才会先构建列表。过滤发生在分片之前，各卡正常验证自己的有效样本，尾部仍沿用重复样本且 weight=0 的补齐规则。

[ValidationDataset](../../../veomni/data/causal_cosmos3/datasets/validation.py#L160) 按 mode 排列窗口，每个 mode 独立补齐到 DP 卡数的整数倍，使各卡同步切换任务。`DistributedSampler(shuffle=False)` 按卡分配索引，DataLoader 将本卡索引分发给 worker。训练和验证共用 [build_sample_dataloader](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L129) 和训练的 data.dataloader 参数。每个 worker 一次准备一个窗口，主进程按固定顺序接收并组包，始终关闭打乱和丢弃尾批。训练迭代器保持原位置，验证期间两组 worker 可能同时驻留。

随后按以下顺序准备每条数据：

1. 固定当前任务模式，直接调用 frame 子类的 make_sample(index, mode=mode)；video 不传 mode，joint 按 FD、ID、policy 各遍历一次。未显式配置 sample.mode 时，Validator 从实际 Dataset 获取默认 mode，frame action 默认为 policy。
2. 复用 Dataset 的读取、窗口 caption、block 编码和完整 history。正式准备阶段只读取已分配的有效候选，保留其原始 index，不随机重采样，不初始化或推进训练 Dataset RNG。
3. 从返回样本生成 record：identity 包含 source/root、episode、candidate_index、caption、anchor、实际 past/future、max_blocks、video_stride 和实际长度。window 保存 Reader 返回的 FrameWindow；history_blocks 直接来自样本。固定完整 history 不生成 history_seed。
4. 按 identity 和 mode 派生独立的 time/video/action seeds，返回现有 batch/record/weight 协议。独立检查迭代器每次返回一个窗口。各 DP rank 获得等量窗口，末轮补齐项的 weight=0。
5. 交给 [CausalCosmos3Validator.evaluate()](../../../veomni/trainer/causal_cosmos3.py#L514) 完成 VAE 编码、固定噪声准备、causal forward 和 loss 汇总。筛选后的 frame 读取或处理异常仍交由现有跨 rank 错误同步，不转换成空样本。预先过滤的 anchor 不进入 loss/count；skipped_count 继续统计因某个 rank 读到空样本而同步跳过的真实窗口，同一批的其他窗口仍参与验证。

例如完整 128 步动作窗口按默认 geometry 产生 33 帧视频、9 个 latent，验证 history_blocks=9。较短窗口的 history 取实际完整块对应的 latent 数。模型输入与训练使用同一 make_sample 路径，旧 Dataset 的验证 identity、history_seed 和噪声 seeds 保持原有规则。

## 原始数据检查与训练

LeRobotFrameDataset 只提供公共实现，不能直接实例化。检查原始数据时调用 ActionFrameDataset / VideoFrameDataset.read_sample；不需要 tokenizer 或动作 processor，窗口仍由 candidates.max_blocks 和具体子类的 Geometry 决定，与训练和 validation 一致。FrameWindow.past/future 仅记录 reader 选定后的实际跨度，不是采样配置。

ActionFrameDataset / VideoFrameDataset 的 read_sample 已使用双向完整块。采集不足 K 块时返回真实块数，不把末端重复成新的有效块；所有保留的观测、视频和 action 时间位置均有效。有效性 mask 继续沿用。后续 geometry packing 按每条样本的实际长度工作，不把同一 pack 的样本补成相同时间长度。

原始 t 可能位于窗口中间或末端；VAE 首帧、首视频 latent 条件和 block action/state 参考使用实际窗口首帧。anchor_index 是原始 t 在最终观测时间轴中的位置，video_frame_indices 包含末端观测。state-derived action 的 target_offset 只应用一次，并严格检查目标边界。

## block 训练字段

每个 block 使用自己的起始 state。动作编码、归一化、有效 latent 数及 action/state latent 索引复用现有 `ActionProcessor`，不再使用单一 state[t] 编码整个窗口。

| 字段 | 含义 |
| --- | --- |
| `states / anchors / state_mask` | 每 block 一个归一化状态、未归一化参考状态和映射后的状态通道 mask。完整原始 state 保留在 raw 接口，不随处理后样本返回。 |
| `action / action_mask / action_valid_steps` | block 对齐的相对动作、有效通道和有效时间位置。 |
| `real_action_steps / num_valid_video_latents` | 有效原始动作数及参与视频监督的 latent 数。 |
| `state_action_indexes / state_latent_indexes / action_frame_ids` | block state 和 action 与视频 latent 的对应关系。 |
| `mode / history_blocks` | FD、ID、policy 或按权重抽取的 joint 模式；history_blocks 沿用现有命名，单位是 latent 帧。 |
| `condition_frame_indexes_vision / condition_frame_indexes_action` | policy 仅条件化首视频 latent，不将 action 设为条件。FD/ID 使用现有各自规则。 |
| `token_layout / token_length` | 文本、clean/target 视频两份、action 和 state 的实际 token 数。 |

当前 geometry 为 actions_per_block=32、video_stride=4、temporal_compression=4 时，完整 128 步窗口产生 33 帧视频、9 个视频 latent 和 4 个 block state。

统计量继续描述相对每个 block 起点的动作，必须匹配模板和 geometry。明确声明 `action_reference=current_frame` 的旧实验统计量会被拒绝；没有该声明的既有 block 统计量仍可使用。

`seed/rank/rng`、history 配置及校验、`_get_rng`、`select_history` 和 `state_dict/load_state_dict` 统一由基类管理，两个子类直接继承。Action 默认 full_history=True，Video 默认 False；history_range 默认 (1, 32)，RNG 的 seed/rank/worker 规则沿用原实现。有效起点显式传入 mode/history 不消耗 RNG；固定 mode 且 full_history=True 时，有效起点也不初始化或消耗 RNG。原始读取也不初始化或消耗 RNG，未初始化时所有帧数据类的状态统一为 `{"rng": None}`。这里的保存恢复指 Dataset.state_dict/load_state_dict；Trainer 继续使用既有 restart-data 策略，训练 checkpoint 恢复不承诺逐样本重放。

## 纯视频子类

`VideoFrameDataset` 继承原始读取和按帧标签，不读取 action/state 列，不依赖动作统计量。默认自动模式以 video_stride=1 构造读取计划，仅在基础 stride 为 1 时按 FPS 调整：source_fps > 16 时 stride=2，否则 stride=1。显式指定 `video_stride` 时使用固定间隔。

```python
from veomni.data.causal_cosmos3 import FrameCandidateConfig, VideoFrameDataset

dataset = VideoFrameDataset(
    "/path/to/lerobot_v3",
    source="robotwin",
    viewpoint="ego_view",
    candidates=FrameCandidateConfig(max_blocks=4, anchor_stride=1),
    latent_block_size=2,
    temporal_compression=4,
    tokenize=tokenize_prompt,
    full_history=False,
    history_range=(1, 32),
)
raw = dataset.read_sample(0)
sample = dataset.make_sample(0, history=9)
```

一次视频样本的调用顺序：

1. 根据 source FPS 或显式 stride 推导 S，K 直接取 max_blocks，一次投影读取有界范围内的 timestamp/task/subtask；不读 action/state。
2. 复用双向选块与末端处理，返回真实完整块和窗口 caption，按实际视频位置解码。
3. 写入 mode、latent block_size、history、首 latent 条件和有效 latent 数，生成 prompt/token IDs 及 video_token_layout。

VAE 首帧使用最终排序后的第一帧，可能早于原始 t。样本不包含 action/state 或动作条件字段。tokenize 在处理后样本中必需，在 raw 接口中可省略。

工厂在 `stage=video, candidates.mode=frame_anchor` 时构建此子类，接受旧 video 的 geometry 和 history 配置。实验配置仍写在 DiT recipe 的 `data` 段，例如：

```yaml
data:
  stage: video
  geometry:
    latent_block_size: 2
    temporal_compression: 4
    spatial_compression: 16
    patch_size: 2
  candidates:
    mode: frame_anchor
    max_blocks: 4
    anchor_stride: 1
  sample:
    full_history: false
    history_range: [1, 32]
```

纯视频检查同样调用 VideoFrameDataset.read_sample，与 make_sample 使用同一套块采集和 caption。自动 episode split 对 action/video 子类都排除无法容纳一个完整块及末端观测的 episode。

## 按帧标注

默认读取 t 的 `task_index → meta/tasks.parquet(task_index, task)`。info 声明 `subtask_index/subtask_id` 时，查 `meta/subtasks.parquet(subtask_index, subtask)`；没有 subtask 列或显式关闭时使用 task 文本。task_id 和 subtask_ids 直接转换为整数，均在当前数据根目录内按 ID 查表；subtask -1 表示缺失标注，其他未知 ID 报错，0 是有效 ID。`FrameLabelConfig` 支持配置列名和文本表，不再提供 task/subtask 的 episode 作用域配置。

加载 subtask 表时，仅跳过最后一条记录中的空字符串 `""`，兼容 `standard_v3` 的占位符。若逐帧数据引用该占位 ID，仍按未知 ID 报错。中间的空字符串、纯空白文本、重复 ID 和空 task 文本仍会触发校验错误。

JSONL 可以作为 ID→文本定义表，配置 `subtask_records_key` 等字段即可；新类不根据起止区间判断当前 subtask。只有区间标注的旧数据使用旧数据类。

采样和文本统一由 DiT 配置的 `data.sample.subtask_mode` 决定：

| 值 | 采样 | 文本 |
| --- | --- | --- |
| task | 仅检查原始 task 的块起点 | 使用原始 t 的 task 文本，不读取 subtask 列和文本表 |
| subtask_concat（默认） | 仅检查原始 task 的块起点，允许跨 subtask | 按下述规则拼接窗口内的 subtask 文本 |
| subtask_single | 仅检查原始 task 的块起点，允许跨 subtask | 选窗后按连续段投票，选中 -1 回退 task |

两种 subtask 模式遇到未启用或不存在的 subtask 列时，都回退到 task。显式指定的 subtask 列或文本表仍必须存在；task 模式不访问这些 subtask 定义。subtask_single 与 subtask_concat 使用相同的 task 块起点检查，不按 subtask 连续段裁剪窗口。

subtask_concat 先按完整逐帧 subtask ID 划连续段，再由 read_sample 调用独立的 `_concat_subtask_caption(task_id, subtask_ids, block_span)`：

- 首尾段在实际窗口内覆盖至少一个 block 才保留；中间段无论多短都保留，包括被视频 stride 跳过的短段。
- 覆盖长度以原始帧间隔计，阈值使用 window.block_span，不要求 subtask 边界与 block 边界对齐。末端观测不增加时长，也不单独形成一个 subtask 段。
- 保留的文本去掉首尾空白，末字符是字母或数字时补 `.`，已有标点则保留，再按时序用空格拼接；同一 ID 在非连续段出现时分别保留，不去重。
- 跳过 -1 段，不重新定义首尾段，也不合并缺失区间两侧的同 ID 段；没有有效保留段时，使用原始 t 的 task 文本。

例如每块跨度为 8，窗口内各段覆盖 `3 → 26 → 3` 个原始帧间隔时，仅保留中间段；覆盖 `9 → 1 → 14` 时，三段均保留。caption 先于 prompt/tokenize/token_layout 确定，原始检查、训练和 validation 共用规则。sample.subtask_indices 按时序保存参与最终文本的 ID，task 回退时为 []；只有一个 ID 时 sample.subtask_index 为该整数，多段或 task 回退时为 None。

```yaml
data:
  sample:
    subtask_mode: subtask_concat  # task / subtask_concat / subtask_single
```

`source.labels` 只配置 task/subtask 的列名和文本表映射。工厂只将 subtask_mode 传给 frame_anchor 类，混用旧窗口数据源时也不会改变旧类的 caption 逻辑。直接构造 ActionFrameDataset 或 VideoFrameDataset 时，传入同名参数。

subtask_single 通过 [`_caption(task_id, subtask_ids, video_offsets)`](../../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L337) 选择覆盖最多视频采样点的连续段，并列选最早段；非连续同 ID 不合并，末端观测不计票，选中 -1 回退 task。回退时 caption_kind=task、subtask_index=None、subtask_indices=[]；不使用 concat 的首尾短段过滤。旧 frame_window/segmented 路径保持原样。

## 配置与检查

[DiT 配置](../../../configs/dit/causal_cosmos3_edge_action_frame.yaml) 的 `data` 段设置 stage、geometry、candidates 和 sample，采用 `anchor_stride=1 / max_blocks=4 / mode=policy`。它通过 `data.train_path` 引用[数据源配置](../../../configs/data/frame_datasets.yaml)，后者只负责 sampling、可选 validation 和 sources（包含路径、统计量及标签列配置）。两份 YAML 经现有入口组装成 Dataset 配置，再传给 `build_dataset(config, tokenize)`；训练 dataloader 复用现有组包路径，不再按 sample_kind 拒绝帧样本。

未配置 `samples_per_pack` 时，多源混合的长度回调统一返回样本的真实 `token_length`；`source_weighted` 仍按样本权重混合，不按 token 数调整权重。`ActionBatchingStrategy.put_item` 接收帧样本，按同一 token 预算组包；超预算单样本保留单独成包的行为。`collate_action_pack` 将每个 pack 包装为 `{"samples": [...]}`。模型验证要求 full_history=True，并复用现有 episode 划分、验证回调和模型执行链路。

### 固定样本数与有限 epoch

在 DiT recipe 中配置：

```yaml
data:
  samples_per_pack: 8
  max_seq_len: 54000  # 配置 samples_per_pack 后失效
train:
  micro_batch_size: 1  # 一个 pack
  grad_accum_iter: 2  # 每 rank 每次更新两个 pack
  max_steps: null
  num_train_epochs: 3
```

数据源 YAML 仍只配置来源与采样，所有 source 的有效候选模式必须为 `frame_anchor`。action/video 均可使用。`sampling: sample_uniform` 使用下述有限 epoch；`source_weighted` 则使用无限加权数据流，必须配置正数 `train.max_steps`，由训练循环限制每轮更新次数，不使用索引 sampler 或 `len(dataset)`。不配置 `samples_per_pack` 时保留原有动态组包路径。

固定组包共用入口与步数约定见[加权采样与固定组包](../../design/causal_cosmos3_weighted_fixed_packing.md)。

设 B 为每 pack 样本数，D 为 DP rank 数，A 为梯度累积次数。框架的 `global_batch_size=D*A` 仍以 pack 计数；实际每次更新为 `B*D*A` 条样本。`sample_uniform` 按 episode 划分验证集后，N 个训练候选对应 `ceil(N/(B*D*A))` 步。sampler 用 seed+epoch 打乱，先覆盖全部请求候选槽位，再重复当前排列的前缀补齐完整更新；Dataset 跳过无效起点后返回实际样本，不减少 sampler 的槽位数。重复样本正常参与 loss，训练末尾没有额外零权重或 dummy 数据。即使 N 小于一次更新，也会补齐一次更新。

`max_seq_len` 和 `dyn_bsz_buffer_size` 不参与此路径，不会因为 token 数拆包或截断。`max_steps: null` 完整遍历；显式正数只限制每个 epoch 的步数，LR scheduler 沿用有效步数乘 epoch 数。验证也按每卡 B 个样本组包，每个 mode 单独处理最后一个不足 B 的包。只为 DP 对齐补齐窗口，补齐项的监督 mask 清零。未配置 B 时，验证复用训练的 token 预算、buffer 大小及贪心组包策略，每个位置取各 rank 最大 token 数，让所有 rank 的前向次数一致。每个窗口独立生成噪声，按有监督的真实窗口数计算平均 loss。改变组包大小时，BF16 下的 loss 可能有微小数值差异。

这些接口均由框架提供，无须模型实现新的钩子：

| 接口 | 调用方与作用 |
| --- | --- |
| [`get_samples_per_pack(config)`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L48) | Trainer 的 [`_setup`](../../../veomni/trainer/causal_cosmos3.py#L125) 和 [`build_action_dataloader`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L423) 调用，校验正整数及 frame_anchor 候选模式；未配置返回 None。 |
| [`FrameEpochSampler`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L63) | `build_fixed_sample_dataloader` 构造，只调整父 sampler 的 num_samples/total_size，使每 rank 样本数整除 B*A；shuffle、分片、set_epoch 和状态接口继承 StatefulDistributedSampler。 |
| [`collate_frame_step(samples, ...)`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L74) | 原生 loader 调用，将一次更新的 B*A 条样本切成 A 个 pack，再逐 pack 调用传入的 collator。默认返回 list[packs]；训练返回 list[dict(samples=...)]。 |
| [`build_fixed_sample_dataloader(...)`](../../../veomni/data/causal_cosmos3/datasets/pipeline.py#L81) | Trainer 的 [`_build_dataloader`](../../../veomni/trainer/causal_cosmos3.py#L233) 和 `build_action_dataloader` 共用；可索引 Dataset 返回有限 epoch，IterableDataset 返回无限流；每次迭代返回一次更新所需的全部 pack。 |

一次更新沿用 `Dataset → collate_frame_step → collate_action_pack → Condition / geometry packing → causal forward / loss → gradient accumulation → optimizer`。`set_epoch` 由现有 DiT 训练循环调用；checkpoint 沿用 Cosmos3 的恢复进度与 RNG、重新开始数据流策略。CPU 测试覆盖多 rank 全候选遍历、短数据集补齐、epoch shuffle、action/video、多 worker、配置覆盖及真实 Trainer 的验证划分和步数。

[CPU 测试](../../../tests/data/test_causal_cosmos3_frame_dataset.py) 检查原始读取、标签、索引内存，并核对逐帧候选、双向块、caption 投票，并对照相同实际窗口的旧 block 编码、时间戳、conditioning 和 token 数。action/video 两种阶段均经过真实 native dataloader，覆盖 sample_uniform/source_weighted、每步 microbatch 数、token 预算及超预算单样本；验证测试覆盖完整 history、单次 payload 读取、任务模式、固定 seeds、RNG 状态保持、DP 等长轮次及零权重补齐；另以固定 latent 替代 VAE 权重，实际运行 Condition、packing、tiny Cosmos3Model forward、loss 和 Validator，检查 action/video 默认 mode 与重复评估结果。

[源数据检查脚本](../../../scripts/causal_cosmos3/validate_frame_dataset.py) 用独立 Parquet/NumPy block 编码及 PyAV 解码核对样本，使用显式检查 tokenizer，不加载模型或 checkpoint：

```bash
PYTHONPATH=. python scripts/causal_cosmos3/validate_frame_dataset.py \
  --root /path/to/lerobot_v3 --source robotwin --viewpoint concat_view \
  --max-blocks 4 --report /tmp/frame-validation.json
```

从 state 生成目标时传 `--columns '{"target":"state_unified","target_mask":"mask_state","target_offset":1}'`。`--labels` 接受 FrameLabelConfig JSON；`--statistics` 可指定实测 block 统计量。多 worker 检查要求系统允许本地 socket 通信。

## 独立双向窗口索引采集

[`sample_multi_anchor_indices`](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L722) 是框架提供的确定性索引采集函数，由 read_frame_window 在同一次 payload 读取后调用，也可独立调用。Dataset/训练已通过该 reader 使用双向窗口。

选窗循环和末端回退直接改编自 SWAM 的 `sampling_strategy.py::sample_video_indices`，保留其先向前、再向后扩展的结构；适配本框架的每块视频采样点数、绝对帧索引和 action target_offset。action/state 从同一组已选块生成。

输入 anchor、length 均以 episode 内原始帧为单位，`max_blocks` 是块数上限。`block_span` 对 Action 取 `Geometry.actions_per_block`，对 Video 取最终 `video_stride × temporal_compression × latent_block_size`；不在采集函数内假定每块固定 8 个视频采样点。

`task_labels[frame]` 直接访问已有原始 task ID 或 language 标签，可传数组或按 episode 帧号索引的缓存。只有已确认整个 episode 的原始 task 相同时，调用方才可显式传 None 跳过查询。subtask 不替代原始 task；需要额外比较时，通过下述独立入口传入 subtask_labels。采集函数不读取 Parquet 或解码视频。

采集依次尝试 t、t-S、t+S、t-2S、t+2S，S=block_span。某侧越界或块起点 task 与原始 t 不同，即停止该侧；不增加整块逐帧同 task 检查。完整视频块先采 `[0, video_stride, …, S-video_stride]`，排序后再追加末端观测。末端不存在时，回退最后一块并保留其首帧作为前一块的末端；连一块都不能保留时抛出 EmptyTemporalSampleError，不补齐出有效块。

默认 target_offset=0 返回 action/state 索引；action j 的目标行是 j+target_offset，必须与相邻观测同时合法。只选择一次块起点，再统一生成 video/action/state 索引；目标行越界时抛出相同异常。`target_offset=None` 表示纯视频采集，action_indices/state_indices 都为 None，不依赖 action 列或 processor。该函数不替代读取端 ActionColumns 对目标列与 mask 的配置校验。

返回的 MultiAnchorIndices 包含原始 anchor、按时间排序的 block_starts、video_indices 和 action_indices，state_indices 为 action 路径的块起点。所有索引均为 episode 内绝对帧号，调用方不能再次加 anchor。函数不消耗 RNG、不重采样、不 padding；无效起点抛出 EmptyTemporalSampleError。

```python
from veomni.data.causal_cosmos3.readers.lerobot import sample_multi_anchor_indices

indices = sample_multi_anchor_indices(
    64, 200,
    block_span=32,
    video_stride=4,
    max_blocks=4,
    task_labels=None,  # 调用方已确认整个 episode 的原始 task 相同
)
assert indices.anchor == 64
assert indices.block_starts.tolist() == [0, 32, 64, 96]
assert indices.video_indices.tolist() == list(range(0, 129, 4))
assert indices.action_indices.tolist() == list(range(128))
```

### 同时匹配块起点的 subtask

[`sample_multi_anchor_indices_with_subtask`](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L832) 是框架提供的并列入口，复用原函数的双向循环、末端处理及 action/state 对齐，只增加候选块起点与原始 t 的 subtask 比较。调用者传入相同的 anchor、length、block_span、video_stride、max_blocks、task_labels、target_offset，另传可按 episode 绝对帧号访问的 subtask_labels；返回相同的 MultiAnchorIndices，无可用块时仍抛 EmptyTemporalSampleError。

该底层入口保留供显式调用；当前 frame Dataset 的三种 subtask_mode 均不启用 subtask 边界检查。训练读取和验证筛选都仅按 task 选窗，subtask_single 在选窗后按连续段覆盖的视频采样点投票，选中 -1 回退 task。

现有 [CPU 测试](../../../tests/data/test_causal_cosmos3_frame_dataset.py) 覆盖扩展顺序、task 边界、末端回退、末帧起点、无效短样本、不同块跨度/stride、state 目标 offset 和纯视频采集。Dataset 测试覆盖实际读取、caption、RNG 恢复、validation 确定性及有限 epoch。

## 离线拟合统一 55 维统计量

每个 source 单独运行两步。先为每个 LeRobot root 计算一份精确统计量，再合并同一 source 的 JSON。

### 用 Shell 启动

在 [计算脚本](../../../scripts/causal_cosmos3/stats_scripts/compute_action_stats.sh#L7) 和
[合并脚本](../../../scripts/causal_cosmos3/stats_scripts/merge_action_stats.sh#L7) 开头设置相同的 `DEFAULT_INPUT`，
或用环境变量 `INPUT` 指定同一份训练清单或目录。每次只处理一个 source。
手动修改脚本后无参数运行时，G6 保留默认的 `DEFAULT_WINDOW_INDEX="meta/unified_train_index.jsonl"`，
整集统计时改为 `""`。使用环境变量或命令行传入数据时，请单独指定窗口索引，省略时统计整集。

```bash
export INPUT=/path/to/abc_130k_train.json
export EPISODE_WINDOW_INDEX=meta/unified_train_index.jsonl
export WORKERS=8 QUANTILE_WORKERS=4

bash scripts/causal_cosmos3/stats_scripts/compute_action_stats.sh
bash scripts/causal_cosmos3/stats_scripts/merge_action_stats.sh
```

Shell 默认使用 `BLOCK=32`、`WORKERS=32`、`QUANTILE_WORKERS=4`、`RESUME=1`。
设 `RESUME=0` 强制重算。可用 `PYTHON_BIN` 指定装有 NumPy 和 PyArrow 的解释器，
用 `OUTPUT` 指定合并后的单个文件路径。

### 直接用 Python 启动

```bash
python scripts/causal_cosmos3/stats_scripts/compute_action_stats.py abc_130k_train.json \
    --episode-window-index meta/unified_train_index.jsonl --block 32 --workers 8 --resume
python scripts/causal_cosmos3/stats_scripts/merge_action_stats.py abc_130k_train.json --output abc_statistics.json

python scripts/causal_cosmos3/stats_scripts/compute_action_stats.py '/data/robotwin_processed/RoboTwin__*/clean'
python scripts/causal_cosmos3/stats_scripts/merge_action_stats.py '/data/robotwin_processed/RoboTwin__*/clean'
```

### 按 root 精确计算

[compute_action_stats.py](../../../scripts/causal_cosmos3/stats_scripts/compute_action_stats.py) 依赖 NumPy 和 PyArrow。
输入可以是 LeRobot v3 根目录、父目录、通配符或含 `lerobot_path`、`episodes` 的 JSON 清单。
例如，若 `/data/abc/train` 下只包含训练数据，可一次处理其中所有层级的子目录。

```bash
python scripts/causal_cosmos3/stats_scripts/compute_action_stats.py /data/abc/train --workers 8 --resume
```

脚本递归扫描传入的目录及通配符匹配的目录，遇到同时包含 `meta/info.json` 和 `data/` 的目录，
就将其作为独立 root 并停止向下查找。多个目录命中同一 root 只计算一次。发现 `meta/info.json`
却缺少 `data/`、整个输入路径或模式下找不到 root、目录和清单选中同一 root 时，脚本会在计算前报错。

目录模式会处理每个 root 的全部 episode，包括验证集。脚本不解析训练 YAML，不自动划分验证集。
训练和验证数据混放时，请用通配符限定训练目录，或用清单指定训练 episode。使用质检窗口时显式指定
`--episode-window-index`，每个入选 episode 须有唯一的半开窗口记录。
每集须位于单个 Parquet 文件，帧号从 0 连续递增。固定读取 `state_unified`、`action_unified`、
`mask_state`、`mask_action`，目标偏移为 0，不支持从下一帧 state 派生目标。

每个完整单块起点等权，默认 32 步加末端观测。使用其他块长时传入 `--block`。
跨块重叠按各自锚点重新编码，不模拟多块选窗带来的重复权重。掩码变化、有效维非有限或零四元数的块计入
`skipped_invalid_blocks`。标量按块首状态求差，手和夹爪保留绝对值，旋转用 xyzw 相对四元数。
每个 root 独立计算各维有效计数、极值、均值、总体标准差及线性分位数。
现有两层并行。外层 `--workers`（`WORKERS`）按 root 分配进程，默认最多 32 个，受 CPU 数量和
root 数量限制。内层 `--quantile-workers`（`QUANTILE_WORKERS`）控制每个进程并行统计的维度数，
默认按 CPU 数和实际进程数分配 1 至 4 个线程。单 root 的读取与编码在一个进程内完成。
每个进程在内存中按有效维度累积 float32 样本，直接在对应缓冲区上计算精确分位数。
每百万个有效块的样本约占 3.7 GB（state 和 action 各 28 个有效维度、每块 32 步）。
峰值还包括缓冲区扩容、Parquet 表和计算开销。多个 root 并行时内存占用叠加，可调低
`--workers`。单个超大 root 本身也必须能放入内存。

每个 root 只写入 `<root>/meta/causal_action_stats.json`，要求原始目录可写。
新的统计结果会覆盖同名文件，原始 `meta/stats.json` 保持不变。训练按 root 读取时可配置
`statistics: "{root}/meta/causal_action_stats.json"`。中断后可用 `--resume` 重跑，复用入选 ID、
块长、路径、源文件大小和修改时间均匹配的结果。若修改数据时保留了大小和时间戳，请强制重算。

`provenance.roots` 保留每个 root 的计数。`provenance.sources` 按 root 内实际参与统计的
`(state_mask, action_mask)` 组合分别记录 `source`（root 路径）、`blocks`（有效块数）和两组
55 维布尔掩码。同一组合跨 episode 累计，过滤掉的块不参与计数。没有有效块时写入空列表。
在线 Server 只在所有记录的掩码组合唯一时自动推断。多种组合需要显式配置
[`adapter.state_mask` 和 `adapter.action_mask`](../../usage/causal_cosmos3_robotwin.md#状态动作与掩码)。

旧版单 root 统计缺少 `sources` 时，使用原来的输入、块长和窗口参数执行计算脚本，
`--resume` 会自动重算这些文件。随后重新合并，更新 Server 使用的统计文件。

### 按 source 合并

[merge_action_stats.py](../../../scripts/causal_cosmos3/stats_scripts/merge_action_stats.py) 只依赖 NumPy。
用与计算阶段相同的清单、目录或通配符定位各 root 的统计文件，也可显式传入多份单 root JSON。
使用训练清单时还会通过文件元数据和 episode ID 校验统计结果是否匹配，目录模式直接合并已有结果。
缺失文件、重复的单 root JSON、不同块长、不同窗口索引设置或已合并的统计量会报错。
没有有效块的 root 保留零计数，所有输入都没有有效块时会报错。
合并结果保留各 root 的 `sources`。如果来源记录缺失、有效块总数或按维度统计的样本数与掩码不符，
脚本会报告对应输入文件并停止合并。
默认将 `merged_action_stats.json` 写到多个 root 的共同父目录，单 root 时写到其 `meta/` 下。
也可用 `--output` 显式指定合并文件名。

State 和 action 各自按维度合并。无效通道不参与计算，均值和总体方差按每维 `valid_counts`
加权，并计入各 root 之间的均值差。极值取全局最小值和最大值。
合并文件的 `q01` 取各有效 root 的最小 q01，`q99` 取最大 q99。
这两个值描述各 root 的分位数包络，与合并原始数值重算全局分位数的定义不同。
`provenance.method` 标为 `root_quantile_envelope`。训练读取 `low/high`，有效四元数维固定为
[-1, 1]，其他有效维使用上述包络。将合并文件填入对应 source 的 `statistics`。
