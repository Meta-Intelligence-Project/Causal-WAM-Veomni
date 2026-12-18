# 预训练数据来源

每份 YAML 使用现有 `sources` 格式。同组的多个任务目录放入一个 source 的
`roots`，共用该 source 的 `statistics`。RoboCoin 按目录名前缀分组，其他数据集按下表组织。统计量仍为 `/path/to/xxx.json` 占位符，
这里没有计算或复用交付目录中按任务生成的统计量。跨数据集的同名型号暂不合并统计量。

父配置 [sampling_groups.yaml](../sampling_groups.yaml) 通过
`config: ./sources/robocoin.yaml` 等路径引用这些文件，并统一设置
`sampling`、分类权重和 `validation`。相机根据每个 root 的 `meta/info.json` 自动识别，
因此同型号的单相机、双相机、三相机任务仍可放在同一个 source 中。

## 使用 G6 质检窗口

6 份 Robot 子配置中的全部 28 个 source 默认读取各 root 下的
`meta/unified_train_index.jsonl`。通配符仍会选中匹配目录中的所有 episode。
如需仅使用 G6 入选的 episode，请将 `roots` 替换为已映射到
`/mnt/obs/egodata/Pretrain` 的 JSON 清单，示例见下方。
EgoSuite source 省略该字段，两组共用父配置的 `source_weighted` 采样。
若某个 root 缺少已配置的索引文件，会打印警告并使用该 root 中入选 episode 的全部帧。
越界窗口按 episode 边界裁剪，空窗口和反向窗口不产生候选。索引中缺少某个入选 ID 时，仅该集使用全部帧，并汇总告警。入选 ID 重复时仍会报错。

```yaml
sources:
  - name: agibot
    roots: [configs/data/pretraining/g6_ego/manifests/agibot__agibot.json]
    episode_window_index: meta/unified_train_index.jsonl
    viewpoint: concat_view
    statistics: artifacts/statistics/g6_ego/agibot__agibot.json
    read: {decode_threads: 1}
```

清单和统计量需另行准备。训练 recipe 使用 `data.candidates.mode: frame_anchor` 和
`data.sample.subtask_mode: task`。详见[窗口边界与检查命令](../../../../docs/data/causal_cosmos3/frame_dataset.md#限定每集的可用帧)。

### ABC-130K 训练清单

`standard_v3` 同时含有 train 和 val 目录，部分训练目录没有完整块。
以下命令使用已有的训练清单 `abc_130k_train.json` 拟合统计量。清单应只包含通过质检的训练 episode。
将训练清单和最终合并的统计文件分别填入 [abc_130k.yaml](abc_130k.yaml) 的 roots 和 statistics。
计算脚本的 `--block` 默认为 32，须与训练设置一致。另做验证划分时先从清单中移除留出集。

```bash
python scripts/causal_cosmos3/stats_scripts/compute_action_stats.py abc_130k_train.json \
    --episode-window-index meta/unified_train_index.jsonl \
    --workers 8 --resume
python scripts/causal_cosmos3/stats_scripts/merge_action_stats.py abc_130k_train.json \
    --output abc_130k_xdof_abc_dual_arm_statistics.json
```

## 型号分组与目录匹配

RoboCoin 直接按任务目录前缀分组；其他数据集依据 `/mnt/obs/egodata/Pretrain` 下
各 root 的 `meta/info.json` 分组，用型号前缀或 `*--型号--*` 匹配目录。`roots` 在初始化时展开，因此新上传的匹配目录也会被纳入。
下表 root 数为首次核对时的数量，不是固定数量，也不代表已通过质检的训练数据量。
默认配置未导入交付文件中的 episode 白名单和原始 train/validation 划分。
启用父配置的自动 validation 划分时，
划分和 `max_episodes_per_source` 均以这里的 source（通常为型号）为单位。

| 文件 | source 数 | root 数 | 型号依据 |
|---|---:|---:|---|
| [agibot.yaml](agibot.yaml) | 1 | 180 | 元数据未标注型号，暂按整个 AgiBot 数据集保留一组，不能据此确认单型号 |
| [lingbot_gm100.yaml](lingbot_gm100.yaml) | 3 | 300 | `agibot_g1`、`agilex_cobot_magic`、`galaxea_r1pro` |
| [robocoin.yaml](robocoin.yaml) | 18 | 813 | 目录名前缀，区分大小写 |
| [yam.yaml](yam.yaml) | 1 | 1 | `bi_yam_follower` |
| [abc_130k.yaml](abc_130k.yaml) | 1 | 随 `*` 展开 | `xdof_abc_dual_arm` |
| [interndata_a1.yaml](interndata_a1.yaml) | 4 | 244 | `Franka`、`ARX Lift-2`、`AgileX Split Aloha`、`Genie-1` |
| [egosuite.yaml](egosuite.yaml) | 1 | 6088 | EgoSuite 保留一组，显式选择 `observation.images.head_left` |

七份配置均直接读取当前标准数据提供的 `state_unified` / `action_unified` 和两路 mask，
`target_offset=0`。其中 AgiBot 的 `info.custom.action.policy` 为 `fieldwise_absolute_v2`，
这里使用已生成的统一 action；与早期草稿中以下一帧 state 作 target 的设置不同。

父配置将前六个数据集放入 `robot`，EgoSuite 放入 `ego`，两组权重均为 1；
各组内部按有效候选样本均匀采样。使用 `source_weighted` 时，训练 recipe 需设置
正数 `train.max_steps`。`statistics` 占位文件不会被自动忽略，正式训练前仍需替换。

## RoboCoin 目录分组

直接按目录名前缀分组，source 名称保留前缀的拼写及大小写，不根据 `robot_type`
拆分同一前缀，也不将不同前缀作为别名合并。每个前缀使用独立的 statistics 占位路径。

例如 `Agilex_Cobot_Magic_*` 的 98 个目录共用一份统计量，
`Agilex_Split_Aloha_*` 的 66 个目录共用另一份统计量；不再按原始分辨率细分。
`AIRBOT_MMK2_*` 与 `Airbot_MMK2_*` 等不同拼写也分别保留。

`Galbot_G1` 保留原有目录匹配范围，继续排除 `Galbot_G1_pull_curtain`：
该目录在 `control/format_v3/datasets.json` 中标记为 `outside_training_snapshot`。
本次仅调整分组，不扩大数据范围。表中的 18 是目录分组数，不代表确认的物理型号数。

## 待确认的目录

ABC-130K 的 `*` 也会匹配新上传的目录；本次检查发现部分新目录尚缺少
`meta/info.json`。通配符只匹配路径，不筛选上传状态，训练前需要这些目录的数据完整。
