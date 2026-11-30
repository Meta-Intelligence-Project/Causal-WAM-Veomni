# 在 WAM 中接入具身动作数据集

训练侧使用 WAM 的 action 配方，**每个数据集通过 `data.train_path` 选择**。数据侧负责交付 LeRobot v3 数据、WAM 原生数据源 YAML、与训练窗口匹配的统计，以及少量可独立复核的样本。仓库维护读取代码、必要的数据集适配脚本和验收样本。视频、Parquet 和全量统计随数据版本存储。

## 训练同事使用 RoboCOIN

在 29 上，action 配方默认读取 `/mnt/sfs_turbo/public/datasets/robocoin/control/wam32-mask-profiles-v2/dual_pose.yaml`，覆盖双臂关节和双侧末端完整位姿，共 140,332 集训练、7,680 集验证。直接读取配方或启动 `train_action.sh` 都使用此默认值。选择其他数据时，用 `--data.train_path` 覆盖；启动脚本也接受 `DATA_CONFIG`，显式 CLI 参数优先。使用全量数据的覆盖项如下。

```text
--data.train_path /mnt/sfs_turbo/public/datasets/robocoin/control/wam32-episode-targets-v2/action_datasets.yaml
```

在已激活 WAM 环境的仓库根目录运行如下命令，即可通过默认配方取真实 batch 检查窗口、相机和动作。29 上使用 `causal-wam` 环境以及下列共享 tokenizer。其他节点需要能按发布清单中的路径访问数据与统计。

```bash
python -m scripts.causal_cosmos3.verify_action_data \
  --cases configs/data/checks/robocoin_wam32_v2.yaml \
  --tokenizer /mnt/sfs_turbo/public/ckpts/Cosmos/Cosmos3-Edge/text_tokenizer \
  --preview-dir /tmp/wam-action-previews
```

默认 `dual_pose` 的验证集在当前 160 步、起点步长 1 的配方下有 **4,731,361** 个候选窗口。配方每 1,000 个训练步启动一次完整验证，`joint` 为每个窗口遍历三种模式。仅检查数据接入时用上面的 batch 命令；短程训练如需跳过周期性验证，可显式设置 `--train.eval_steps 0 --train.eval_epochs 0`。

29 的独立 shell 可先执行以下三行，使 Python 与 CANN 使用同一组运行库。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PATH="/mnt/sfs_turbo/public/apps/miniforge3/envs/causal-wam/bin:$PATH"
export LD_PRELOAD="/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
```

| 样本 | 验收结果 |
| --- | --- |
| Agilex 关抽屉，第 3 集 | 审核观测范围 `[53,230)`，160 步窗口起点为 53 至 69。左腕槽使用 `right_wrist` 的文件，右腕槽使用 `left_wrist` 的文件。 |
| AIRBOT 放置海绵，第 2 集 | 147 个有效步、13 个补齐步。该集统一目标与下一帧实际状态相等。第 33 步第 4 维的归一化值约为 0.0405955。 |
| G1 托盘收苹果，第 0 集 | 单头部视角，一侧发布方目标未通过配对检验，全臂回退后有 28 个有效动作维度。 |

三集全部通过时末行显示 `PASS 3 real action batches`。PNG 是 batch 实际输入的第一帧，三视角布局为上方头部、左下左腕、右下右腕。训练侧直接使用已编码的 `sample["action"]`。监督位置为 `action_valid_steps[:, None] & action_mask[None, :]`。本版每 32 步重设锚点，使用同一行的 `action_unified`，数据侧已完成发布方动作与替代目标的选择。

**v2 动作来源。** 在训练与验证共 178,776 集中，65,731 集的有效目标全部来自发布方，111,168 集使用下一帧实测绝对构型（其中 31,245 集因单侧配对失败而双臂一起回退），1,877 集保留可信原生目标并逐组补齐末端或夹爪。逐集来源见 `meta/episodes.jsonl` 的 `training_action`。真实训练步的 `mask_state` 与 `mask_action` 逐维一致。

**头腰监督。** 18 个 Galbot 子库共 8,408 集有头腰观测、缺少对应原生指令。其中 5,439 集屏蔽头部，2,969 集同时屏蔽头部和腰部。数据保持 55 维，相关槽位在 `state_unified` 和 `action_unified` 中为零，两路 mask 为 false，归一化统计跳过这些维度。另有 69,753 集提供对应原生指令，沿用已发布的监督范围。训练侧按统一 mask 读取即可。

## 首尾裁剪如何进入 WAM

**先圈定可以抽的窗口，再按原帧号读。** 每个子库的 `meta/unified_train_index.jsonl` 每集一行。例如 Agilex 关抽屉第 3 集记录了 `"episode_index": 3, "window": [53, 230]`。这里的 53 和 230 是集内帧号，前者包含，后者排除。视频和 Parquet 继续使用原始时间轴。

从三个位置可以跟完一条样本：

1. **确定候选起点。** `_build_windows` 在建索引时读取 `episode_window_index`，按集号取审核区间。RoboCOIN 的 `target_offset=0`，所以 `first, stop` 就是审核区间的左右端点。如果其它数据源用了目标偏移，先收紧边界，使状态和目标行都在区间内。未配置审核索引的数据源沿用自身的 episode 边界。[建候选索引](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L202) · [目标偏移与合法边界](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L203)
2. **取一个原帧起点。** 审核过的定长滑窗每集只存首起点、有效步数和窗口个数。采样器抽中候选后，`get_window_metadata` 用集内候选序号和步长还原 `start`。[从候选序号还原原帧号](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L271)
3. **按原逻辑读取。** `plan_read_window` 直接把 `start` 和有效步数交给 `plan_window`，由后者换算成 Parquet 和 MP4 中的位置。`make_sample` 调用 `read_window` 读相同时间段。审核起点只在第 1 步进入候选范围。[传递原帧号](../../../veomni/data/causal_cosmos3/datasets/dataset.py#L452) · [实际读取](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L290)

定长滑窗的四行计算都在 `_build_windows`。其中 `T` 个动作间隔需要 `T+1` 帧观测，最后一帧是 `start + T`。区间里至少有两帧时执行：

```python
available = stop - first - 1
frame_intervals = min(available, c.max_actions)
last_start = stop - 1 - frame_intervals
starts = range(first, last_start + 1, c.start_stride)
```

**关抽屉第 3 集**共有 230 帧。审核后可用第 53 至 229 帧，最多读 160 步，步长 1，因此可以抽的起点是 **53 至 69，共 17 个**。下表使用集内原帧号，切片右端排除；视频帧按同一起点和配方的视频步长取样。

| 集内候选序号（从 0 起） | 原帧起点 | `state_unified` 的 161 帧 | `action_unified` 的 160 行 |
| ---: | ---: | --- | --- |
| 0 | 53 | `[53:214]` | `[53:213]` |
| 5 | 58 | `[58:219]` | `[58:218]` |
| 16 | 69 | `[69:230]` | `[69:229]` |

**边界情况。** 少于两帧时没有动作间隔。区间比配置窗口短时保留一个短窗，读完有效步后补齐到最近的 32 步倍数。例如 AIRBOT 海绵第 2 集保留 `[0,148)`，共 147 个真实动作步，补齐的 13 步由时间 mask 排除。分段模式先将子任务与审核区间求交；全部子任务都容不下一个动作间隔时，回退到审核区间和 episode 任务文本。

**两端都裁的验收例。** AI2 整理茶具第 229 集共 731 帧，审核区间为 `[36,594)`。160 步窗口最早从 36 开始，最晚从 433 开始，到第 593 帧结束。在当前发布数据上开启和关闭审核索引，各按这两个原帧起点读回样本。视频像素、时间戳、块状态、编码动作、mask、32 步锚点与文本 token 均逐元素一致。

**审核区间如何生成。** RoboCOIN 发布时从首尾向内分别检查 state 和 action 中有效的臂关节、手指与夹爪。关节和手指相对端点的容差为 0.005 rad，夹爪为该集该通道有效范围的 1%。两路共同连续静止满 1 秒才裁，在活动边界外留 0.3 秒，首尾重叠时保留整集。这个指标只衡量臂和手部静止，相机、底盘或场景物体可同时运动。

## 按 mask 选择训练全集或子集

训练侧只改 `data.train_path`。全量使用上面的 `wam32-episode-targets-v2/action_datasets.yaml`。分类清单在同级目录 `wam32-mask-profiles-v2/`。以下为互斥分类，分母为 WAM 的 178,776 集，含固定训练与验证两部分。表中每集计一次。实际训练按候选窗口采样。

| 条件 | 配置文件 | 训练集 | 验证集 |
| --- | --- | ---: | ---: |
| 双臂关节、完整位姿、双夹爪 | `dual_pose_gripper.yaml` | 98,903 | 5,325 |
| 双臂关节、完整位姿、双灵巧手 | `dual_pose_hand.yaml` | 20,449 | 1,105 |
| 双臂关节、完整位姿，手部无共同监督 | `dual_pose_no_tool.yaml` | 20,980 | 1,250 |
| 双臂关节、仅 XYZ、双夹爪 | `dual_position_gripper.yaml` | 14,445 | 775 |
| 双臂关节、仅 XYZ、双灵巧手 | `dual_position_hand.yaml` | 13,683 | 734 |
| 双臂关节、仅 XYZ，手部无共同监督 | `dual_position_no_tool.yaml` | 1,069 | 58 |

`dual_pose.yaml` 合并双臂完整位姿的三类，`dual_position.yaml` 合并双臂都仅有 XYZ 的三类。位姿要求 XYZ 和四元数齐全，关节按本体声明的 6 或 7 轴检查。腰、头和底盘不参与分组。

这些配置按集选择，保留全部选中样本的原有模态和 mask。每集仍属于父发布版原定的训练或验证分区，归一化沿用相同的父训练集统计，适合只改变数据选择的对照实验。筛选清单在每个 root 的 `episodes` 中明确列出 `train` 和 `validation` 集号。旧版 WAM 会拒绝这种清单。

例如，训练时只取双臂完整位姿且有双夹爪的数据，在原启动命令中设置：

```text
--data.train_path /mnt/sfs_turbo/public/datasets/robocoin/control/wam32-mask-profiles-v2/dual_pose_gripper.yaml
```

数据同事可离线用下列命令组合任意分类。一次列出多个分类表示取并集，输出供训练直接读取。训练侧只需要生成后的 YAML。

```bash
release=/mnt/sfs_turbo/public/datasets/robocoin/control/wam32-episode-targets-v2
profiles=/mnt/sfs_turbo/public/datasets/robocoin/control/wam32-mask-profiles-v2
python -m scripts.causal_cosmos3.datasets.robocoin.mask_profiles \
  --release "$release" --index "$profiles/index.json" \
  --profiles dual_pose_gripper dual_position_gripper \
  --output /tmp/robocoin-dual-gripper.yaml
```

## 数据同事接入下一个数据集

| 交付项 | 由谁维护 | 必须明确的内容 |
| --- | --- | --- |
| v3 根目录和审核结果 | 数据集维护者 | 每条 episode 的数据和视频、动作单位与参考系、可训练维度、逻辑相机槽位。若有首尾裁剪，提供按 episode 编号索引的观测帧区间 `[lo, hi)`。 |
| 源 YAML 和统计 | 数据集维护者 | 使用原生 `sources` 描述 roots、columns、viewpoint、cameras、statistics。数据集提供绝对目标时指定目标列和正确偏移。多个根可共用同一配置，也可按本体、相机映射及统计拆分。按最终训练集、窗口和有效 mask 拟合统计，保留其来源。 |
| 框架验收 | 数据集维护者和 WAM 开发者 | 登记少量有区分度的样本，例如裁剪边界、左右腕交换、短集、非零目标偏移。核对期望来自人工审核或独立检查的源文件。 |

1. 已有标准数据时，可直接编写 WAM 原生源 YAML。需要从厂家字段或审核索引导出时，将适配器放在 `scripts/causal_cosmos3/datasets/<dataset>/`。厂商坐标约定、旋转修复和相机判定属于数据侧。通用 loader 使用发布后的确定结果。
2. 小型原生源清单可直接提交到 `configs/data/`，大型清单可随数据版本发布。训练的 `data.train_path` 直接指向原生 YAML。验收可用 `--source-sha256` 校验整份清单的摘要。验收还会逐源检查统计中已记录的采样模式、最大窗口和起点步长（分段时也核对子任务开关，定长分段另核对重叠步数）是否与有效配方一致。
3. 在 `configs/data/checks/` 登记验收样本，并运行同一个验收命令。把源 YAML、统计版本和例子一起评审。遇到原生配置无法表达的新读取语义时，给 action dataloader 增加显式可选字段，并用旧数据集验证缺省行为。训练入口保持框架原版。

每个验收样本填写 `source`、`episode`、`observations`、`data_file` 和 `views`。每个逻辑视角给出 feature key、相对根目录的 MP4 路径和该集在 MP4 中的整数起始帧。多个 root 的 source 还要填写 `root`。显式 `columns` 可描述其它物理列和 `target_offset`。默认值与统一 55D 格式一致。可选 `stats_sha256` 锁定统计文件，`probe` 记录一个已知的归一化动作值。当前训练契约为每个窗口、每类张量提供一份维度 mask。验收会检查被读取的真实步是否满足这一条件。验收样本应属于训练选集。启用训练/验证划分时，命令先复用训练入口的划分规则。

**RoboTwin 的独立例子**使用已有 `RoboTwin__adjust_bottle/clean` 第 0 集和原生源 YAML，覆盖 138 个有效步、22 个补齐步及三路相机。它演示了另一套数据在同一框架中的读取，RoboTwin 的全量统计和数据质量仍由该数据集的维护者验收。沿用上面的命令，添加 `--data.train_path configs/data/checks/robotwin_sample.sources.yaml`，并将 `--cases` 改为 `configs/data/checks/robotwin_sample.yaml`。

## 复现 RoboCOIN 的源清单

RoboCOIN 适配器读取已审核的标准格式 v3 发布索引，逐集核对审核窗口、视频物理路径和帧偏移，按 mask 为少见通道保留训练样本，再输出原生源 YAML。以下命令使用已拟合的统计路径，在新目录重建清单。发布的原始数据和统计保持独立版本。

```bash
root=/mnt/sfs_turbo/public/datasets/robocoin
out=$(mktemp -d)
python -m scripts.causal_cosmos3.datasets.robocoin.prepare_sources \
  --inventory "$root/control/unified_training_v3/index.json" \
  --stats-dir "$root/control/wam32-episode-targets-v2/stats" \
  --output "$out/action_datasets.yaml"
sha256sum "$out/action_datasets.yaml"
```

`episode-targets-v2` 的 783 个子库应生成 `795e6531e2e57f7bce7e32a6333f27351acd5e3679355937b9651631f398c4df`。这一命令重建的是 WAM 源清单。原始传感器数据转换和训练统计拟合属于更早的数据发布步骤。

## 维护入口

- 训练 CLI 直接读取原生源 YAML。清单摘要和统计采样参数在数据验收阶段校验。[训练入口](../../../tasks/train_causal_cosmos3.py#L25) · [离线验收](../../../scripts/causal_cosmos3/verify_action_data.py#L31)
- 读取器加载每集的有效观测窗口。T 个动作步需要 T+1 个有效观测，最后一个动作需要有后续观测。[有效窗口](../../../veomni/data/causal_cosmos3/readers/lerobot.py#L172)
- 验收工具调用训练用的 native dataloader，从独立指定的 MP4 解码首、中、末帧逐像素核对，再按 episode 和本地帧号从 Parquet 读出目标和 mask，复用 WAM 编码核对张量。可用数值探针独立锁定一个结果。[验收入口](../../../scripts/causal_cosmos3/verify_action_data.py#L202)
- 需要为稀有通道保留训练集号时，适配器根据每集的 state/action 布尔 mask 离线计算需留在训练集的集号。action 的源配置显式提供 `required_train_episodes` 时才会启用保护。[稀有通道覆盖](../../../scripts/causal_cosmos3/datasets/train_coverage.py#L8)
- RoboCOIN 的源字段与审核索引在数据集适配器中解析。[源清单生成](../../../scripts/causal_cosmos3/datasets/robocoin/prepare_sources.py#L93)
