# Causal Cosmos3 多数据集组织与分类加权采样

状态：**已实现，待 review**。本文记录分类组合的设计与实现契约。保留已有 `sample_uniform`、`source_weighted` 两种采样模式，不引入第三种模式。

## 目标与边界

训练需要按分类控制采样概率，例如 robot、ego、umi、通识各占 25%；同一分类内，每个候选样本等概率、有放回抽样。分类包含多少数据集、各数据集包含多少子集，都不应额外改变分类内单个候选的概率。

同时保留每个读取单元独立的 `statistics`、列映射、相机和 episode 选择。RoboCoin 等数据集的子集可以使用不同统计文件；即使机器人型号相同，不同任务子集也可能需要不同统计文件。因此不能将整个分类或整个 RoboCoin 简化为一个共用 statistics 的 source。

本次扩展仅涉及配置展开与 Dataset 的最终组合：复用现有读取、预处理、validation 划分、加权采样和组包逻辑。分类名称不增加新的数据格式支持，子来源仍需符合当前 Cosmos3 action/video reader 的接口。固定组包的基础行为见 [加权采样与固定组包](causal_cosmos3_weighted_fixed_packing.md)。

## 顶层设计

### 三层组织，两级抽样

| 层次 | 示例 | 职责 |
| --- | --- | --- |
| 采样分类（group） | robot、ego | 定义分类权重；作为加权采样器的来源。 |
| 数据集集合 | RoboCoin、Agibot、EgoSuite | 引用子 YAML、组织来源、保留归属；不参与随机选择。 |
| 读取单元（原有 source） | 某型号某任务、若干同配置 roots | 指定 statistics、columns、cameras、episodes 等，独立构建 Dataset。 |

在 `source_weighted` 模式下，每次抽样只有两步：按权重选分类，再从该分类全部候选索引中均匀抽一个。没有“先等概率选择 RoboCoin 或 Agibot，再等概率选择子集”这一层。

`sampling_groups` 也支持 `sample_uniform`：展开所有子配置并合并全部候选，分类仅用于组织和追踪。分类权重及 source 权重均不参与采样，包括设为 0 的来源；分类权重也可省略。配置 `samples_per_pack` 后沿用有限 epoch 遍历及尾部补齐，各分类占比由候选数决定，不保证分类等权。省略 `sampling` 时同样使用原默认值 `sample_uniform`。

### 配置先展开，再共用处理流程

```text
旧配置 sources ───────────────────┐
                                 ├─ 完整来源配置及可选分类信息
新配置 sampling_groups + 子 YAML ─┘
                                      │
                          split_dataset_config
                                      │
                           按原有 source 构建 Dataset
                                      │
                      训练：按 sampling 选择分类加权或全量合并
                      验证：合并全部验证候选，sample_uniform
                                      │
                          原有固定组包 / token 组包
```

新格式增加配置展开步骤，不另写一套读取、statistics 处理或 validation 实现。子 YAML 被解析到完整配置后，后续流程无需再访问原子 YAML。

## YAML 组织

### 新的组合入口

以下是配置示例，路径均为占位符；运行前需要替换为实际子配置路径。

```yaml
# configs/data/pretraining.yaml
sampling: source_weighted

validation:
  split_ratio: 0.05
  seed: 73

sampling_groups:
  - name: robot
    weight: 1
    datasets:
      - name: robocoin
        config: ./robocoin.yaml
      - name: agibot
        config: ./agibot.yaml
  - name: ego
    weight: 1
    datasets:
      - name: egosuite
        config: ./egosuite.yaml
      - name: egodex
        config: ./egodex.yaml
```

这个示例中 robot 与 ego 各占 50%。加入 umi 和通识分类并同样设为 `weight: 1`，四类各占 25%。分类权重不需要根据下属数据量手算。

### 子配置保留现有 sources 写法

```yaml
# configs/data/robocoin.yaml
sources:
  - name: robot_a_task_1
    roots:
      - /path/to/robot_a/task_1
    statistics: /path/to/stats/robot_a_task_1.json
    viewpoint: concat_view
  - name: robot_b
    roots:
      - /path/to/robot_b/task_1
      - /path/to/robot_b/task_2
    statistics: /path/to/stats/robot_b.json
    viewpoint: concat_view
```

已有 source 的其他字段继续保留。一个 source 可包含多个 roots；它们必须能按该 source 的读取和预处理配置处理。不同统计文件仍通过独立 source 或已有 `{root}` statistics 模板表达，不合并或重新计算统计量。

### 顶层与子配置的职责

| 字段 | 单独使用旧 YAML | 作为新组合配置的子 YAML |
| --- | --- | --- |
| `sources` 的读取与预处理配置 | 沿用当前行为 | 原样展开，包括 episode 选择。 |
| `sources[].weight` | 仍控制原 source 的采样权重 | 不参与采样；分类内按候选数自然分配概率。 |
| 顶层 `sampling`、`validation` | 沿用当前行为 | 使用组合入口的设置，不继承子 YAML 的这些策略。 |
| 其他顶层运行参数 | 沿用当前训练入口的合并规则 | 不做隐式继承；运行参数由组合入口及训练配置提供。 |

`config: ./robocoin.yaml` 相对于包含该引用的 YAML 所在目录解析。这次不改变旧 `roots`、`statistics` 等路径的解释规则。

首次实现仅支持组合入口引用已有 `sources` 格式子文件，不引入任意层数的递归引用、配置继承和多层权重。

## 实现细节

### 1. 统一配置加载与展开

统一配置加载函数为 [load_dataset_config(path)](../../veomni/data/causal_cosmos3/datasets/config.py#L43)。训练入口 [parse_causal_cosmos3_args](../../tasks/train_causal_cosmos3.py#L26) 调用它，随后保持现有训练参数合并规则。

加载函数负责：

1. 识别旧 `sources` 格式、新组合格式或已展开的配置快照。
2. 对新格式按 YAML 顺序展开子文件中的 sources，保留读取参数和分类归属。
3. 为新格式生成稳定的来源名称，例如 `robot/robocoin/robot_a_task_1`，并保留原 source 名和数据集名称。旧格式不改名、不重排。
4. 检查分类名称、数据集名称和 source 身份的唯一性。组内数据集名称唯一，展开后的完整 source 名全局唯一。解析和构建阶段不检查跨 source 的重复 roots，也不按 YAML 路径去重；自动 validation 划分保留原有的 roots 唯一性检查。
5. 返回完整配置，使 split 和 build 阶段不再解析子 YAML。

数据集构建函数接收已经展开、校验的完整配置，不重复执行分组配置校验，也不另设子配置读取流程。其他需要读取 YAML 的入口也使用同一加载函数；直接传完整配置的调用方负责保证其满足相同契约。

**展开结果的契约**是：包含完整 sources、分类归属、分类权重和来源信息，不依赖原子 YAML。实现采用以下唯一表示：

```yaml
sampling: source_weighted
sampling_groups:
  - name: robot
    weight: 1
sources:
  - name: robot/robocoin/robot_a_task_1
    sampling_group: robot
    dataset_name: robocoin
    original_name: robot_a_task_1
    roots: [/path/to/robot_a/task_1]
    statistics: /path/to/stats/robot_a_task_1.json
    viewpoint: concat_view
```

分类成员由每个 source 的 `sampling_group` 表达，不另存一份成员列表。split 移除 source 时无需同步第二份成员列表。分组条目中的 `datasets` 表示待展开的文件引用；已展开条目只保存名称和权重。

需特别区分“带文件引用的输入形式”和“已展开形式”：后者自然可能同时包含 sources 和分类元数据，不能简单禁止两者共存。展开应幂等，重复加载不能再次加名称前缀或重复追加 sources。

### 2. 每个 source 继续独立构建

[build_dataset](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L229) 当前逐 source 解析 roots，为各 root 创建 Dataset，并在 action 阶段使用该 source 指定的 `ActionProcessor` 和 statistics。这个过程保留。

对于包含多个 root 的 `frame_anchor` source，[FrameSource](../../veomni/data/causal_cosmos3/datasets/frame_dataset.py#L51) 负责拼接索引和跨 root 补样。

```text
source
└── FrameSource
    ├── root 1 Dataset
    └── root 2 Dataset
```

单 root 的帧数据和旧版窗口数据使用 `StatefulConcatDataset`。单 root 没有其他任务可供补样。
在 [sample_uniform 分支](../../veomni/data/causal_cosmos3/datasets/pipeline.py#L354)，单个 source 直接返回。多个 source 合并时保留每个 `FrameSource`，其他容器展开为各自的子 Dataset。这样既能按全局候选索引取样，也能把补样限制在原 source 内。

例如 RoboCoin 的两个机型配置为两个 source 后，各自使用自己的统计量和列映射。即使它们同属 robot 分类，一个机型读取失败也不会从另一个机型补样。

### 3. 仅在最终组合阶段增加分类组合

新组合配置使用 `source_weighted` 时，按分类收集所属 source Dataset，再使用现有 [StatefulConcatDataset](../../veomni/data/causal_cosmos3/datasets/dataset.py#L561) 合并。它继承索引拼接行为并转发子 Dataset 的状态，可用于这层嵌套。

```text
WeightedMultiSourceDataset                  按分类权重选择
├── UniformSource(robot)                    在 robot 全部候选中均匀抽索引
│   └── StatefulConcatDataset
│       ├── RoboCoin/source A 的 Dataset    保留 A 的 statistics
│       ├── RoboCoin/source B 的 Dataset    保留 B 的 statistics
│       └── Agibot/source C 的 Dataset      保留 C 的 statistics
└── UniformSource(ego)
    └── StatefulConcatDataset
        ├── EgoSuite/source D 的 Dataset
        └── Egodex/source E 的 Dataset
```

[UniformSource](../../veomni/data/causal_cosmos3/datasets/dataset.py#L572) 继续随机选择一个候选索引；现有 `WeightedMultiSourceDataset` 继续负责来源权重，此处的“来源”变为分类。不新增 grouping Dataset、加权 sampler 或 epoch 同步类。

没有分类信息的旧配置继续按原 source 组合，保留原有名称、顺序、权重以及随机流构建顺序。新格式的分类名称用于采样器来源标识，叶子 source 的名称与数据集归属用于追踪样本，不能被分类名称覆盖。

### 4. 概率与有放回语义

设分类 g 的权重为 w_g，训练候选总数为 N_g。分类内任意候选 i 的采样概率为：

```text
P(group = g) = w_g / sum(w)
P(i | group = g) = 1 / N_g
P(i) = w_g / sum(w) / N_g
```

N_g 是完成训练/验证划分后，各 source Dataset 的候选数之和，受 candidate 配置、stride 和有效范围影响，不是原始帧数、episode 数或数据时长。

例如 robot 包含 100、300、600 个候选的三个 source。拼接后索引范围为 `[0, 1000)`，均匀抽一个索引，各 source 自然获得 10%、30%、60% 的分类内概率，每个候选都是 1/1000。若 robot 权重占 50%，其中每个候选的总概率就是 0.5/1000。

因此，将同一个不重叠候选集合重新拆成更多 source，不改变单个候选的目标概率。它不保证拆分前后随机抽样序列逐项一致。

抽样有放回：同一步、不同步骤、不同 rank 可以抽到同一候选。沿用当前 rank/worker 随机流，不预先分配互斥的 rank 子集。

上述公式描述**首次请求的候选索引**。帧数据在 root 内重试用尽后，会在同一 source 的其他 root 中等概率、不放回地选取至多 3 个，再在各自的候选中随机选起点。此时每个备用 root 被选中的概率与它的候选数量无关，因此最终返回的窗口分布可能与首次请求的分布不同。

### 5. validation 继续按原 source 划分

展开发生在 [split_dataset_config](../../veomni/data/causal_cosmos3/datasets/split.py#L40) 之前。split 仍按每个原 source 汇总其 roots 的 episode，并使用原有 seed、比例、候选资格和 episode 选择规则完成划分。

- 不先将整个 robot 分类合并成一个 source 再划分。
- `max_episodes_per_source` 仍针对原 source，不变成每个分类或每个数据集的上限。
- split 深拷贝配置后调整 sources 的 roots 和 episodes；新增分类归属信息随 source 保留。
- 某个 source 没有验证 episode 时，可以从验证 sources 中消失。验证构建不要求分类成员完整。
- 自动划分当前要求 sources 间 roots 不重复，这一限制继续保留，不能通过不同分类绕开。

[Trainer._build_dataset](../../veomni/trainer/causal_cosmos3.py#L248) 当前已将验证采样覆盖为 `sample_uniform`。新方案仍合并全部验证候选，不应用训练分类权重，也不因训练侧完整分类名单对验证子集报错。

原 source 的 roots、episode 选择、资格配置、seed 和比例不变时，单纯增加分类组织应保持 episode 划分结果。新格式的来源名称包含命名空间，可能改变 split manifest 的来源字段及 `split_id`；不承诺 manifest 字节完全一致。

### 6. 组包、训练步数与配置保存

固定组包和 token 组包继续消费相同的数据流，Trainer 不新增分类采样专用 DataLoader 分支。

逻辑样本 batch size 按 `D × B × A` 计算，其中 D 是 DP rank 数，B 是 `samples_per_pack`，A 是梯度累积次数。128 个样本时，robot/ego 等权意味着每类期望 64 个，不保证每步恰好 64 个。

连续加权预训练继续使用 `num_train_epochs: 1` 和正整数 `max_steps`，按步数消费无限数据流。旧 `sample_uniform` 固定组包的有限 epoch 行为不变。

Trainer 保存的 `dataset_config.yaml` 应使用展开后的完整配置。该快照重新加载时，不再依赖 `robocoin.yaml` 等子配置文件，并应得到相同的来源顺序、分类关系和权重。它仍依赖物理数据、statistics 和原有数据 manifest，不等于将数据本身打包进快照。

### 7. 必要校验与可观察性

仅在 `source_weighted` 下校验分类权重：有限、非负、总和为正。该模式下，正权重分类在划分和候选构建后为空时应明确报错，不能静默改变其余分类比例。零权重分类不进入抽样，也不应因空候选触发随机索引错误。`sample_uniform` 不校验或使用权重。

加载阶段报告不存在的引用、重复身份和不明确的输入形式；运行时报告各分类权重、训练候选数和下属 source 归属。组内候选数来自实际 Dataset 长度，不通过用户填写样本量推导。

`sampling_groups` 可配合两种现有采样模式使用；`sample_uniform` 的训练和验证路径均使用展开后的 sources，跳过分类加权组合。

## 新旧兼容性

| 使用方式 | 预期行为 |
| --- | --- |
| 新代码读取旧 `sources` YAML | 原采样模式、source 权重、名称、顺序和 validation 语义不变。 |
| 新代码读取 `sampling_groups` YAML | 展开子配置；`source_weighted` 分类加权，`sample_uniform` 全量合并并忽略权重。 |
| 旧 YAML 作为子配置引用 | 复用 sources 的读取配置；采用组合入口的采样和 validation 策略。 |
| 新代码重新读取展开快照 | 不需要原子 YAML；不重复展开或修改身份。 |
| 未升级的旧代码读取新格式 | 不支持；本方案保证新代码兼容旧配置，不保证旧代码识别新格式。 |

旧格式的兼容性包含随机流构建顺序，不只是让 YAML 能解析。新旧组织方式之间不承诺训练 checkpoint 的状态结构可以任意互换；不在本次增加跨组织方式的 checkpoint 迁移。

## 实施范围与验证计划

实际修改集中在配置加载入口、`build_dataset` 最终组合以及相关测试和使用文档。Trainer 的原有保存逻辑直接保存入口传入的展开配置；validation 算法、Trainer 组包逻辑和共享 `WeightedMultiSourceDataset` 均复用原实现。

实施顺序：

1. 实现配置展开、名称与归属保留、快照重载。
2. 复用逐 source 构建，增加分类层的拼接与权重组合。
3. 接通 split、验证 `sample_uniform` 和完整配置保存。
4. 执行回归及抽样统计验证，补充配置文档。

验收需要覆盖：

| 验证项 | 需要证明的行为 |
| --- | --- |
| 旧配置回归 | 相同 seed 下原权重、来源顺序、划分与采样行为不变。 |
| 独立统计量 | 同一分类内不同 source 实际使用各自 statistics。 |
| 不等大小的 sources | 分类频率符合权重；分类内各 source 频率正比于其候选数。 |
| 重新拆分 source | 不改变相同候选集合内各候选的目标概率。 |
| validation | 保留逐 source 划分，无训练/验证 episode 交叉；允许验证侧缺少部分 source。 |
| 配置加载与保存 | 相对引用解析正确，名称稳定；移走子 YAML 后展开快照仍可加载；重复加载幂等。 |
| 无效配置与空集合 | 非法权重、混合配置、错误归属及正权重空分类有明确错误；零权重不被抽到。 |
| DataLoader 接入 | 固定组包与 token 组包可用；多 worker、模拟多 rank 下保持既有随机流语义。 |

抽样频率测试使用确定 seed、足够样本量和合理统计容差，不要求每个 batch 精确匹配配额。

### 已执行的验证

[分组回归测试](../../tests/data/test_causal_cosmos3_pipeline.py)覆盖配置展开与快照重载、旧配置行为、独立 statistics、逐 source 的 validation、候选概率、零权重与空分类、两种组包、多 worker、模拟多 rank 和嵌套 Dataset 状态恢复。

本地试读使用 RoboCoin 的 `AI2_Alphabot_2_arrange_teaset`、`AI2_Alphabot_2_brush_egg_wash` 和 Lingbot 的 `AgiBotG1__BM-001` 三个真实子集，每个选择 3 个 episode，再按原 source 留出 1 个验证 episode。将 RoboCoin 两个子集合为一组，Lingbot 单独一组，权重均为 1；训练候选分别为 62、41、47。固定组包消费 12 次更新、每次 8 个样本，两组实际获得 51、45 个样本。三个独立 statistics、训练/验证 episode 不交叉、删除子 YAML 后重载快照均通过检查。

这次试读使用临时配置适配交付文件：去掉当前 reader 不接受的 `episode_window_index`，将交付文件中的 train/validation episode 映射转为原有显式列表；未改原始数据或交付文件。关闭视频解码，使用真实 action/state 行，不包含 VAE、模型训练或多机验证。部分 RoboCoin 候选的 mask 不符合现有读取要求，按原有逻辑跳过；该试读不证明最终返回窗口严格均匀，也不代表全量数据质量检查。

## 方案评估

对当前需求，**配置展开 + 原 source 独立构建 + 分类内索引拼接 + 现有两级采样**是推荐方案。它直接表达“分类等权、分类内样本等权”，且不要求用户计算来源权重。

| 替代方式 | 评估 |
| --- | --- |
| 将所有 roots 写成一个大 source | 无法普遍保留不同 statistics、列映射和相机配置；不适合 RoboCoin 这类组织。 |
| 先等概率选择数据集，再等概率选择子集 | 小数据集或小子集中的单个样本概率更高，不满足分类内样本等权。 |
| 自动计算并展开叶子 source 权重 | 数学上可实现相同分布，但依赖构建后的候选数，并增加派生权重与配置身份的衔接；分类拼接更直接。 |
| 新建分类 Dataset 或加权索引 sampler | 现有三个类已具备所需能力，暂时没有增加新类的理由。 |
| 通用递归采样树和配置继承 | 能力更广，但增加权重、覆盖及恢复语义；超出当前固定三层组织需求。 |

该方案的边界是分类内按候选等概率、有放回采样。如果未来需要每步精确分类配额、分类内无放回 epoch 或任意层级权重，应另行设计，而不是隐式改变本方案的语义。
