# Causal-WAM-Veomni

基于 VeOmni 的 Causal Cosmos3 视频 / 动作联合训练与推理，支持 FD（动作预测视频）、ID（视频预测动作）和 Policy（联合预测）。默认配置为 Cosmos3-Edge、55D 动作 / 状态接口、Ascend NPU。

以下命令均在 `Causal-WAM-Veomni/` 根目录执行，`/path/to/...` 需替换为实际路径。

## 1. 环境配置

当前使用环境（2026-10-29）：

| 项目 | 版本 / 路径 |
| --- | --- |
| 硬件 / 架构 | Ascend 910B3 / aarch64 |
| CANN | 9.1.0 |
| Python | 3.12.10 |
| PyTorch / torch_npu | 2.10.0 / 2.10.0.post6 |
| Transformers / Diffusers | 5.16.1 / 0.39.0 |
| PyAV / Datasets | 15.1.0 / 4.8.5 |
| 虚拟环境 | `/mnt/sfs_turbo/zheng/envs/veomni-cosmos3` |

复用当前机器环境：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /mnt/sfs_turbo/zheng/envs/veomni-cosmos3/bin/activate
export LD_PRELOAD=/mnt/sfs_turbo/public/apps/miniforge3/envs/cosmos-framework-py312/lib/libstdc++.so.6
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
```

新建环境使用仓库依赖（需预装兼容的驱动、CANN 和 uv）：

```bash
uv sync --locked --extra npu_aarch64  # x86_64 改用 --extra npu
source .venv/bin/activate
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

`pyproject.toml` 当前锁定 Diffusers 0.37.0、Datasets 2.21.0 等，与上表现有环境不同；新环境需重新验证。当前视频读写使用 PyAV。安装细节：[ARM](docs/get_started/installation/install_ascend_arm.md) / [x86](docs/get_started/installation/install_ascend_x86.md)。

## 2. 代码结构

```text
Causal-WAM-Veomni/
├── tasks/
│   ├── train_causal_cosmos3.py          # 训练入口、资源路径解析、梯度累积
│   └── infer/infer_causal_cosmos3.py    # 单卡推理 CLI
├── configs/
│   ├── dit/causal_cosmos3_edge_action.yaml     # 模型、优化器、并行、训练参数
│   ├── data/action_datasets.yaml       # 动作数据源、采样、验证集划分
│   ├── data/video_datasets.yaml        # 视频数据源、采样、验证集划分
│   ├── infer/causal_cosmos3.yaml        # 推理资源、输入语义、采样参数
│   └── model_configs/causal_cosmos3/    # Edge / Nano / Super 结构与 condition 配置
├── veomni/
│   ├── data/causal_cosmos3/
│   │   ├── readers/                    # LeRobot 读取、视频解码、初始观测
│   │   ├── transforms/                 # 动作归一化、相机布局、文本 tokenization
│   │   └── datasets/                   # 候选窗口、源采样、packing、验证集划分
│   ├── models/diffusers/causal_cosmos3/
│   │   ├── cosmos3_condition/          # VAE 编码、时间步 / 噪声、训练输入准备
│   │   ├── cosmos3_transformer/        # 主网络、权重加载、参数冻结、loss
│   │   ├── cosmos3_core/               # Attention、mRoPE、packing、VAE、采样器
│   │   └── inference.py                # 模型加载、分块生成、rollout、结果导出
│   └── trainer/causal_cosmos3.py        # 接入 DiTTrainer，训练与定期验证
├── scripts/causal_cosmos3/             # 网络校验、旧 Cosmos checkpoint 转换
└── train.sh                            # 通用 torchrun 启动脚本
```

## 3. 训练配置修改

### 模型与数据资源

`model.model_path` 指向完整预训练目录：

```text
/path/to/Cosmos3-Edge/
├── transformer/       # 预训练网络权重
├── text_tokenizer/    # 文本 tokenizer
└── vae/               # 训练 VAE
```

先修改以下两份 YAML：

| 配置文件 | 字段 | 修改内容 |
| --- | --- | --- |
| `configs/dit/causal_cosmos3_edge_action.yaml` | `model.model_path` | 完整预训练目录；当前机器可用 `/mnt/sfs_turbo/public/ckpts/Cosmos/Cosmos3-Edge` |
| 同上 | `model.config_path` / `model.condition_model_path` | 网络结构 / condition JSON；换 Nano、Super 时同步更换结构和权重 |
| 同上 | `data.train_path` | 数据源 YAML 路径 |
| 同上 | `train.checkpoint.output_dir` | 本次训练输出目录 |
| `configs/data/action_datasets.yaml` | `sources[].roots` | LeRobot v3 数据集根目录（支持列表、glob）或 JSON episode 清单文件 |
| 同上 | `sources[].statistics` | 实测动作归一化统计；支持 `'{root}/meta/causal_action_stats.json'` |
| 同上 | `sources[].cameras` | 可选；省略时按 OpenWAM 命名规则从 `meta/info.json` 自动选 head/left/right，也可显式覆盖 |
| 同上 | `sources[].columns` | state、target、mask 列及 `target_offset`；按机器人数据语义配置 |

数据 YAML 只配置 `sampling / validation / sources`；`stage / geometry / candidates / sample` 在 DiT YAML 的 `data` 块中配置。入口函数组装完整数据配置后显式传给 Trainer；输出目录的 `dataset_config.yaml` 保存组装结果，`veomni_cli.yaml` 保存框架参数。

数据需包含 LeRobot v3 的 `meta/`、`data/`、`videos/`；动作 / 状态统一为 55D，并提供有效通道 mask 和非空任务文本。子任务文本及边界可由 `meta/episodes.jsonl` 提供。

### 常改参数

| 所在配置 | 字段 | 当前默认 / 作用 |
| --- | --- | --- |
| 训练 YAML | `model.optimizer.lr` | `5e-5` |
| 训练 YAML | `model.model_config.train_generation_only` | `true`，选择 GEN 相关训练参数 |
| 训练 YAML | `model.accelerator.dp_shard_size` | `8`，每个 FSDP 分片组的卡数；4 卡训练改为 `4` |
| 训练 YAML | `train.grad_accum_iter` | `2`，每次更新累积的 pack 数 / DP rank |
| 训练 YAML | `train.max_steps` / `num_train_epochs` | `10000` / `1`；max_steps 为每个 epoch 的优化器更新上限 |
| 训练 YAML | `data.max_seq_len` / `dyn_bsz_buffer_size` | `54000` / `8`，packing 预算 / 候选缓冲数 |
| 训练 YAML | `data.dataloader.num_workers` | `8` |
| 训练 YAML | `train.eval_steps` / `train.checkpoint.save_steps` | 均为 `1000`；设 `0` 关闭对应的 step 触发 |
| 训练 YAML | `train.wandb.enable` | `true`；离线设 `WANDB_MODE=offline`，或将该字段设为 `false` |
| 数据 YAML | `sampling` | `sample_uniform`；`source_weighted` 时使用 `sources[].weight` |
| 训练 YAML | `data.sample.mode` / `data.sample.mode_weights` | `joint` / `[1, 1, 1]`，依次为 FD、ID、Policy；也可固定单任务 |
| 训练 YAML | `data.sample.enable_cfg` / `caption_dropout_prob` | `false` / `0.15`；默认关闭 CFG 训练，传 `--cfg` 开启 Policy 指令随机置空（验证集固定不置空） |
| 训练 YAML | `model.model_config.enable_txt_steering` / `txt_steering_method` / `txt_steering_scale` | `false` / `multiplication` / `1.3`；默认关闭跨模态文本注意力引导，传 `--txt-steering` 开启（可选 `multiplication` 乘 $\gamma(t)$ 或 `addition` 加 $\beta(t)=\ln(\text{scale})\cdot\text{ramp}(t)$，线性生效区间 `[250, 1000]`） |
| 数据 YAML | `validation` | 按 episode 留出 5%，每源最多 100 个，seed 为 73；移除 `split_ratio` 关闭划分与定期验证 |

窗口与阶段设置（均在 DiT 训练 YAML 的 `data` 块）：

| 字段 | Stage 1 默认 | Stage 2 示例 |
| --- | --- | --- |
| `data.candidates.mode` | `frame_window` | `segmented` |
| `data.candidates.max_actions` | `160` | `1792` |
| `data.candidates.overlap` | `0` | `321` |
| `data.sample.full_history` | `true` | `false` |
| `data.sample.history_range` | `[1, 32]` | `[1, 32]` |

- `max_actions: -1`：按完整子任务取样；无子任务时使用完整 episode。`use_subtask: false` 时始终按完整 episode。
- 所有模式的短窗口统一在尾部重复末值补齐到整 block；不扩展真实窗口范围，补齐的 action 步和纯补齐视频 latent 不参与监督。
- `micro_batch_size` 保持 `1`；指定 `grad_accum_iter` 时省略 `global_batch_size`。8 卡、累积 2 次对应 16 个 pack / 更新，pack 内样本数可变。
- 当前训练使用至少 2 卡、FSDP2、BF16、meta 初始化，SP / CP 保持 `1`。`cast_forward_inputs` 保持 `false`。
- 单个样本超过 `max_seq_len` 时仍会独立成包；长窗口需同时评估显存。

## 4. 启动训练与恢复

当前环境使用 Python 模块启动，避免依赖独立的 `torchrun` 可执行文件。

8 卡训练：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_MODE=offline
python -m torch.distributed.run --standalone --nproc_per_node=8 \
  tasks/train_causal_cosmos3.py configs/dit/causal_cosmos3_edge_action.yaml
```

4 卡短跑（CLI 参数覆盖 YAML）：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run \
  --standalone --nproc_per_node=4 \
  tasks/train_causal_cosmos3.py configs/dit/causal_cosmos3_edge_action.yaml \
  --model.accelerator.dp_shard_size 4 \
  --train.max_steps 10 --train.grad_accum_iter 1 \
  --train.checkpoint.output_dir outputs/causal_cosmos3_smoke \
  --train.wandb.enable false
```

已安装 `torchrun` 的环境也可使用现有脚本，日志写入 `log.txt`：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  bash train.sh tasks/train_causal_cosmos3.py configs/dit/causal_cosmos3_edge_action.yaml \
  --model.accelerator.dp_shard_size 4
```

多机使用 `train.sh`，各节点设置 `NNODES`、`NODE_RANK`、`MASTER_ADDR`、`MASTER_PORT`、`NPROC_PER_NODE`；总 DP 卡数需能被 `dp_shard_size` 整除。

恢复训练：在原启动命令末尾加上以下参数，并保持模型、GEN 参数选择和优化器配置一致。

```bash
--train.checkpoint.load_path outputs/causal_cosmos3_edge/checkpoints/global_step_1000
```

DCP 恢复模型、优化器、调度器和训练状态；动态数据加载器尚不保证逐样本完全重放。定期验证指标写入 `<output_dir>/validation.jsonl`，按 `eval/fd`、`eval/id`、`eval/policy` 分别记录；开启 `--cfg` 时额外在相同噪声与时间步下对照无条件空指令分支，记录 `eval/policy/loss_uncond`、`eval/policy/text_gain`（$= \text{loss}_{\text{uncond}} - \text{loss}_{\text{cond}}$）及分模态 `video_text_gain` / `action_text_gain`，用于在线监控模型是否真正利用文本指令。

## 5. 推理使用

### 准备完整训练权重

VeOmni DCP 可以直接把 `global_step_N/model/ckpt/` 传给推理的 `--checkpoint`，
并在推理 YAML 中设置 `model_config: <训练输出目录>/model_assets/config.json`。
加载器根据 `.metadata` 自动识别 DCP；只加载模型权重，无需恢复训练状态。
详见[独立推理](docs/usage/causal_cosmos3_inference.md)。

也可以先导出 safetensors，并保留该次训练的实际 `config.json`：

```bash
python scripts/merge_dcp_to_hf.py \
  --load-dir outputs/causal_cosmos3_edge/checkpoints/global_step_1000 \
  --save-dir outputs/causal_cosmos3_edge_1000_hf
cp outputs/causal_cosmos3_edge/model_assets/config.json \
  outputs/causal_cosmos3_edge_1000_hf/config.json
```

已有完整 native / HF 训练权重可直接使用。旧 Cosmos-framework DCP 使用 [专用转换脚本](scripts/causal_cosmos3/convert_inference_checkpoint.py)，命令见[推理文档](docs/usage/causal_cosmos3_inference.md)。

### 修改推理配置

编辑 `configs/infer/causal_cosmos3.yaml`；其中现有资源路径为 1030 POC 示例。

| 字段 | 要求 |
| --- | --- |
| `tokenizer` / `vae` | 匹配训练；推理 VAE 为包含 `config.json` 和权重的 Diffusers 目录 |
| `statistics` | 对应机器人、数据源的实测统计 |
| `source.cameras` / `source.columns` | 与输入数据列一致；核对 state / target / mask / offset |
| `geometry` / `source.resolution` / `source.viewpoint` | 与训练一致；默认每块 32 个 action，video stride 为 4 |
| `device` / `dtype` | 单卡 `npu:0` / `bfloat16` |
| `attention_backend` / `ops_implementation` | 与训练一致；当前为 `npu_tnd` + `torch_npu` RoPE / RMSNorm |
| `sampling` | 默认 20 步 UniPC、`enable_cfg: false`（等效 `cfg=1.0`）、`enable_txt_steering: null`（自动继承 checkpoint `config.json`）、`shift=1.0`、`history=32`；传 `--cfg` 启用预置 CFG 参数（`video_guidance=3.0`、`action_guidance=1.5`、`guidance_interval=[250, 1000]`、`normalize_cfg=true` 及同构空指令 JSON），其中 `normalize_cfg` 支持布尔或软归一化系数 $\rho \in [0, 1]$（`--normalize-cfg 0.5` / `--no-normalize-cfg`），按需传 `--cfg-diagnostics` 可导出归一化前后引导残差诊断；蒸馏权重可配置 fixed-step schedule |

### 运行

| 模式 | 行为 |
| --- | --- |
| `teacher_forcing` | 每块使用真实历史与状态；`--task all` 分别运行 FD / ID / Policy |
| `rollout` | 仅编码初始图像一次，后续在 latent 空间直接反馈生成视频潜变量并反馈最后有效动作，末尾统一解码 MP4；仅支持 `policy` |

```bash
export ASCEND_RT_VISIBLE_DEVICES=0  # 物理卡映射为逻辑 npu:0

# 使用真实历史，预览三种任务
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/causal_cosmos3_edge_1000_hf \
  --mode teacher_forcing --task all --no-kv-cache \
  --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 64 \
  --output outputs/teacher_episode0

# 使用真实历史，预览policy任务, 默认使用 kv-cache
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/causal_cosmos3_edge_1000_hf \
  --mode teacher_forcing --task policy \
  --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 64 \
  --output outputs/teacher_episode0

# 从初始观测自主生成
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/causal_cosmos3_edge_1000_hf \
  --mode rollout --task policy --no-kv-cache \
  --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 366 \
  --output outputs/rollout_episode0
```

- 常用覆盖参数：`--steps 20 --shift 3.0 --history 32 --seed 42`；CFG 显式开关 `--cfg` / `--no-cfg`（及 `--guidance`、`--video-guidance`、`--action-guidance`、`--guidance-interval LO HI`、`--normalize-cfg [RHO]` / `--no-normalize-cfg`、`--cfg-diagnostics` / `--no-cfg-diagnostics`）；Text Steering 显式覆盖 `--txt-steering` / `--no-txt-steering`（及 `--txt-steering-method {multiplication,addition}`、`--txt-steering-scale`、`--txt-steering-min-timestep`、`--txt-steering-max-timestep`）；`--max-actions` 为动作步数。
- 初始 NPZ：将 `--dataset ... --episode ... --start ...` 换成 `--input-npz /path/to/initial.npz --fps 30`。内容为物理量 `state[55]`、RGB/HWC uint8 相机图像和非空 prompt；自定义机器人需配置有效通道 mask，详见推理文档。
- 输出包含 `generated.mp4`、`actions.npz`、`actions.svg`、`run.json`、`blocks.jsonl`（同时开启 `--cfg --cfg-diagnostics` 时，`run.json` 附加 `cfg_diagnostics_summary`，`blocks.jsonl` 附加逐时间步归一化前后残差留存诊断 `cfg_diagnostics`）；`--task all` 按任务创建子目录。已完成的输出目录不可重复使用。

## 6. 指令跟随增强（`main-cfg-txt-steering` 分支 目前的Best Practice）

针对多视角 / 长历史后训练中视觉与历史帧先验过强、有效指令 token 被稀释导致的 Policy“不跟指令”问题，本分支提供两套正交互补机制，并遵循 **“训练期无偏对齐、推理期加性引导”** 的分工原则：

- **CFG（外部速度场残差引导）**：训练期按 `caption_dropout_prob=0.15` 将 Policy 样本的任务描述随机置空为同构 JSON（`"actions": []`，保留相机画幅 / FPS 元数据，验证集固定不置空）；推理期分离视频与动作引导强度（默认 `video_guidance=3.0`、`action_guidance=1.5`，防止动作超调抖动），配合 `guidance_interval=[250, 1000]` 与 `normalize_cfg=true`。
- **Text Steering（内部跨模态注意力引导，推理推荐首选 `addition`）**：仅对预测块（`role=1`）在模型时间 $t \in (250, 1000]$ 内增强**纯任务指令区间**（`text_steering_mask=True`）的 `gen -> text` 跨模态注意力。支持两种形式：
  - **`addition`（推荐）**：通过 RoPE 后 `+1` 常数增广通道注入对数偏置 $\ell'_{ij} = \ell_{ij} + \beta(t)\,\mathbf{1}[j \in \text{cmd}]$（峰值 $\beta_{\max} = \ln(\text{txt\_steering\_scale})$），无需物化 2D 掩码即可对任意正负原始 logits 将指令词指数权重一致放大 $\text{scale}$ 倍；
  - **`multiplication`（兼容保留）**：按 $\gamma(t) \in [1.0, \text{scale}]$ 线性缩放指令词 logits（在原始点积为负的注意力头上会产生反向抑制，仅作历史实验对照）。
  对话模板特殊 token（Attention Sink）、固定的多视角 / 分辨率 JSON 壳子、无条件空指令分支（`"actions": []`），以及 $t \le 250$ 低噪细化阶段和所有历史 / 条件 / 状态块均严格保持无偏（`bias=0` / `scale=1`）。

### 推荐训练与评测配方

1. **标准 Policy 后训练 + 推理分层引导（推荐主线）**
   - **核心做法**：训练期**仅开启 `--cfg`（保持 `enable_txt_steering=false` 关闭常驻注意力偏置）**，训练一个无偏对齐的纯净 `Vanilla-CFG` 基座；窗口模式保持 `candidates.mode: segmented`（按子任务边界切窗，避免跨阶段图文错位）。推理期再按算力预算外挂 `addition` 或 `addition + CFG`：
   ```bash
   # 1) 训练：仅开启 Policy CFG 指令置空，保持 enable_txt_steering=false 避免训练期反向吸收
   ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 WANDB_MODE=offline \
   python -m torch.distributed.run --standalone --nproc_per_node=8 \
     tasks/train_causal_cosmos3.py configs/dit/causal_cosmos3_edge_action.yaml \
     --cfg --caption-dropout-prob 0.15 \
     --train.checkpoint.output_dir outputs/causal_cosmos3_vanilla_cfg

   # 2) 导出：同步拷贝 model_assets/config.json
   python scripts/merge_dcp_to_hf.py \
     --load-dir outputs/causal_cosmos3_vanilla_cfg/checkpoints/global_step_10000 \
     --save-dir outputs/causal_cosmos3_vanilla_cfg_10000_hf
   cp outputs/causal_cosmos3_vanilla_cfg/model_assets/config.json \
     outputs/causal_cosmos3_vanilla_cfg_10000_hf/config.json

   # 3a) 推理评测（1x 算力主力模式）：零额外 NFE 开销，单路加性 Text Steering 同时增强视频与动作
   ASCEND_RT_VISIBLE_DEVICES=0 python tasks/infer/infer_causal_cosmos3.py \
     --config configs/infer/causal_cosmos3.yaml \
     --checkpoint outputs/causal_cosmos3_vanilla_cfg_10000_hf \
     --mode rollout --task policy \
     --shift 3.0 --txt-steering --txt-steering-method addition --txt-steering-scale 1.5 \
     --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 160 \
     --output outputs/rollout_addsteer1p5_ep0

   # 3b) 推理评测（2x 算力高难多目标歧义上限）：CFG 外部残差 + 温和加性 Text Steering 内外互补
   ASCEND_RT_VISIBLE_DEVICES=0 python tasks/infer/infer_causal_cosmos3.py \
     --config configs/infer/causal_cosmos3.yaml \
     --checkpoint outputs/causal_cosmos3_vanilla_cfg_10000_hf \
     --mode rollout --task policy \
     --cfg --shift 3.0 --txt-steering --txt-steering-method addition --txt-steering-scale 1.3 \
     --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 160 \
     --output outputs/rollout_cfg_addsteer1p3_ep0
   ```
2. **存量权重（未经 CFG 训练的 `Vanilla` / 已带 Text Steering 训练的权重）推理策略**
   - **未经 CFG 训练的 `Vanilla` 权重**：未学习过空指令无条件分支，不建议开高倍率 `--cfg`；直接开启 `--shift 3.0 --txt-steering --txt-steering-method addition --txt-steering-scale 1.5`（在 `1.3 ~ 2.0` 范围内扫描）即可获得最稳健的零重训指令跟随提升。
   - **已在训练期开启 `addition`（如 `scale=1.3`）的权重**：推理时切勿传 `--no-txt-steering`（否则会暴露被训练期部分对冲下调的基础点积）；除评测原生训练尺度外，建议将推理 `--txt-steering-scale` 适当上调一档（如 `1.6 ~ 2.0`），跨过训练吸收基准线以释放净推理引导增益。

### 为什么推荐“训练无偏对齐 + 推理加性引导（`addition`）”？（机理与实测依据）

对 `Cosmos3-Edge` 全部 `448` 个注意力头（`28 层 × 16 头`）的跨模态原始点积 $s = \frac{q \cdot k}{\sqrt{d}}$ 逐层探针与百余组闭环 Rollout 评测表明，具身因果双流模型与文生图 MM-DiT（如 TACA 针对的 FLUX / SD3）存在本质差异：

1. **为什么推理首选 `addition` 而非 `multiplication`？（避免近半数注意力头反向抑制）**
   - **四段式正负层级结构**：在单向冻结 `und` 文本流、`RMSNorm(128)` 球面约束及跨模态大偏移 `mRoPE`（`temporal_modality_margin=15000`）下，全网仅极浅入口层 `L00–L01`（承担约 `65%` 直接文本读取，其中 `L01` 全头为正）与浅中层 `L06–L09` 的少数专职路由头为正，中深层（`L10–L27`）负责局部时空去噪与关节平滑而天然呈负（`L21–L27` 负值率达 `80%~98%`）。全网约 **`64%`（Video）与 `69%`（Action）** 的原始指令 logits 为负，约 `48%`（Video）和 `56%`（Action）的 Query 满足指令内加权均值 $\mathbb{E}_{\text{cmd}}[s] < 0$（即 $\partial P_{\text{cmd}}/\partial\gamma < 0$）。
   - **乘性内耗 vs 加性同向放大**：乘性缩放（$\gamma > 1$）会将 $s < 0$ 的点积推向更负，导致 **`~203 / 448` 个头及 `L02–L05`、`L21–L27` 整层文本注意力被反向压制**，形成跨层分布撕裂；同时由于 Action 正值头原始幅值较小（均值约 `+0.55`，不到 Video 的一半），$(\gamma - 1)s$ 对动作分支撬动极弱。而加性偏置 $s + \ln(\text{scale})$ 恒满足 $e^{s + \ln(\text{scale})} = \text{scale}\cdot e^s$，全网 **`0 / 448` 头反向抑制**，在 `t=950` 高噪规划期可提供比 `Mult(1.3)` 高 **4~11 倍**且跨层一致的净指令注意力增益。
2. **为什么训练期应关闭常驻 Text Steering？（防止中层语义峰被反向补偿吸收）**
   - **任务信噪比与全参数自适应**：TACA 在文生图中从纯高斯噪声生成图像（100% 依赖文本）且仅挂极低秩短步 LoRA，主干无法回调跨模态点积。而在具身 Policy 训练中，上下文包含多达 32 帧干净历史视频（原始点积均值约 `+1.49`）与 55D 当前状态，单步 Flow-Matching MSE Loss 中超过 `99.8%` 由物理连续性与短时惯性主导（验证集 `loss_uncond - loss_cond` 仅约 `0.16%`）。
   - **实测退化现象**：当全量放开 GEN + Action 参数长程训练（如 10k 步）且常驻注入正向文本偏置时，优化器（`add_q_proj`、`norm_added_q`、`k_norm_und_for_gen`）为保住占绝对主导的物理连续性 Loss，会主动下调原始跨模态点积进行反向对冲——实测带 `Mult(1.3)` 训练 10k 步后，负责“视觉目标—动作意图”跨模态绑定的 **`L06–L09` 第二语义路由峰缩水了 `50%~74%`**；且在 `action_proj_in` 随机初始化起步阶段，乘性缩放还会使落入负半轴的注意力头梯度指数级衰减锁死。
   - **若需从训练侧进一步强化原生指令依赖**：① 若仿照 TACA 做高引导工作点后适应，应在已收敛的无偏 `Vanilla-CFG` 权重上**冻结跨模态 $QK$ 层（`add_q_proj`、`norm_added_q`、`k_norm_und_for_gen`）**，仅微调下游 `to_add_out / mlp_moe_gen / action_proj_out` `500~1000` 步以杜绝点积回调；② 或在数据采样中适当提高短历史（如 `history=1` 仅初帧条件、无历史运动趋势可抄）的比例，从信息源头迫使模型利用文本降低 Loss。

### 实验调参必看注意事项

- **显式主开关机制（防止调参静默失效）**：`--cfg` 与 `--txt-steering` 均设计了显式布尔主开关保护。当 YAML 或 Checkpoint 中对应开关为 `false` 时，**如果命令行只传数值参数（例如仅传 `--guidance 3.0` 或仅传 `--txt-steering-scale 1.5`）而未传 `--cfg` / `--txt-steering`，功能仍保持关闭状态不会生效**。跑消融实验时请务必同时传入主开关，并在输出目录的 `run.json`（`config.sampling`）中核对最终生效值。
- **自定义 `prompt_formatter` 接口边界（Python API 二次开发注意）**：默认配置（`prompt_formatter=None`）与显式传入 `format_prompt` 均已完整支持 `unconditional=True` 空指令模板。若通过 Python API 自定义单参数 `prompt_formatter(sample)` 且同时开启 `enable_cfg=True`，该函数需对 `caption=""` 返回非空同构模板（或直接声明 `*, unconditional: bool = False` 参数），否则拒绝空 `caption` 的单参数函数会导致 dropout 样本被 `__getitem__` 捕获跳过而漏学无条件分支。
- **推理 `--shift` 与时间步区间的强联动（重要）**：训练侧 `configs/model_configs/causal_cosmos3/condition.json` 按分辨率使用时间步偏移（`256` 分辨率为 `shift: 3`，`480` 分辨率为 `shift: 5`），而推理配置为兼容历史默认保留 `shift: 1.0`。由于 `txt_steering` 在 `[250, 1000]` 上是线性爬坡（例如 $t=500$ 时 $\gamma \approx 1.10$，$t=850$ 时才达 $\gamma \approx 1.24$），且 CFG 仅在 `guidance_interval`（默认 `[250, 1000]`）内介入，若推理沿用 `shift=1.0`，约一半采样步会落在 $t < 500$ 的弱引导区间。**正式评测 `256` 分辨率模型时请显式传入 `--shift 3.0`（`480` 分辨率传 `--shift 5.0`）**，既与训练噪声分布严格对齐，也让 CFG 和 Text Steering 在高噪规划阶段充分发力。

### 后续演进与评测 TODO 清单

#### 1. 推理侧零重训评测（代码已支持，待当前训练 Checkpoint 产出后执行）

- [x] **支持 CFG 软归一化 $\rho \in [0, 1]$ 与可选零同步残差留存诊断**：已将 `normalize_cfg` 扩展为 $\tilde{v}=\big[(1-\rho)+\rho\min(1,\|v_c\|/(\|v_{\text{cfg}}\|+\epsilon))\big]v_{\text{cfg}}$（兼容旧布尔配置：`false` 等价 $\rho=0$，`true` 等价 $\rho=1$；CLI 支持 `--normalize-cfg 0.5`、`--normalize-cfg 1.0`、`--no-normalize-cfg`）；诊断默认关闭（`cfg_diagnostics: false`），显式传 `--cfg-diagnostics` 时在设备端异步累积指标并在块末单次搬回导出至 `run.json`（`cfg_diagnostics_summary`）与 `blocks.jsonl`（`cfg_diagnostics`）。
- [ ] **评测 $\rho \in \{0, 0.5, 1\}$ 检验硬归一化是否抵消动作文本增强**：
  - **测试方法**：对同一个导出后的 CFG 训练权重，固定验证集样本、`--seed 42` 与 `--shift 3.0`，分别运行三组 `rollout`（或 `teacher_forcing --task policy`）：
    ```bash
    for RHO in 1.0 0.5 0.0; do
      ASCEND_RT_VISIBLE_DEVICES=0 python tasks/infer/infer_causal_cosmos3.py \
        --config configs/infer/causal_cosmos3.yaml \
        --checkpoint outputs/causal_cosmos3_cfg_steered_10000_hf \
        --mode rollout --task policy \
        --cfg --cfg-diagnostics --shift 3.0 --seed 42 --normalize-cfg "${RHO}" \
        --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 160 \
        --output "outputs/eval_cfg_rho_${RHO}"
    done
    ```
  - **判读指标**：查看各输出目录 `run.json` 中的 `cfg_diagnostics_summary.action`（及 `video`）字段：
    1. `cond_diff_cosine`（$\cos(v_c, v_c - v_u)$）：若明显偏正（如 `> 0.5`），说明动作文本残差主要放大执行幅度而非旋转方向，硬归一化（$\rho=1$）极易压回引导；
    2. `delta_pre_norm` vs `delta_post_norm`（归一化前后 $\|v_{\text{cfg}} - v_c\|_2$ 与 $\|\tilde{v} - v_c\|_2$）、`delta_retention_ratio`（范数留存比）及 `delta_aligned_retention`（沿原引导方向的投影留存率）：定量确认 $\rho=1$ 下动作引导实际留下了多少，对比 $\rho=0.5$ / $0.0$ 的 `actions.svg` 轨迹果断度、超调情况及仿真闭环成功率选定默认 $\rho$（逐时间步曲线可查 `blocks.jsonl` 中的 `cfg_diagnostics.steps`）。
- [ ] **评测 CFG 时间窗口 `guidance_interval`（全高噪 `[250, 1000]` vs 中段窗口）**：
  - **测试方法**：固定选定的 `--normalize-cfg` 与 `--shift 3.0`，对比包含最高噪首步的默认窗口与排除顶端纯噪声步的中段窗口：
    ```bash
    for INTERVAL in "250 1000" "250 850" "200 750"; do
      TAG="${INTERVAL/ /_}"
      ASCEND_RT_VISIBLE_DEVICES=0 python tasks/infer/infer_causal_cosmos3.py \
        --config configs/infer/causal_cosmos3.yaml \
        --checkpoint outputs/causal_cosmos3_cfg_steered_10000_hf \
        --mode rollout --task policy \
        --cfg --shift 3.0 --seed 42 --guidance-interval ${INTERVAL} \
        --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 160 \
        --output "outputs/eval_cfg_interval_${TAG}"
    done
    ```
  - **判读指标**：检查砍掉最高噪 1~3 步后是否会导致双臂/多目标对称性破缺变慢（选错手臂或犹豫），还是在保持指令跟随的同时改善轨迹平滑度并节省无条件前向耗时。

#### 2. 算子与训练侧对照（下一轮训练迭代）

- [x] **新增“加性 bias”版 Text Steering（`txt_steering_method: addition`）并与现有乘性版对照**：
  - 在兼容 `npu_tnd` 变长 FlashAttention（不物化全量 2D 掩码，采用 RoPE 后 `+1` 增广常数通道）的前提下，已新增可选形式 `txt_steering_method: addition`（$\ell'_{ij}=\ell_{ij}+\beta(t)\,\mathbf{1}[j\in\text{任务指令}]$，峰值 $\beta_{\max}=\ln(\text{txt\_steering\_scale})$），消除负跨模态 logits 乘 $\gamma > 1$ 后被进一步压低的问题；
  - **测试方法**：以 `--txt-steering --txt-steering-method addition --txt-steering-scale 1.25 / 1.5 / 2.0`（对应 $\beta \in \{\ln 1.25, \ln 1.5, \ln 2\}$）为起点，在相同数据源、随机种子与 `--cfg` 配置下与现有乘性版（`multiplication`，$\gamma=1.3$）做训练对照，比较 `<output_dir>/validation.jsonl` 中的 `eval/policy/text_gain`（含 `video_text_gain` / `action_text_gain`）、任务指令注意力占比与闭环成功率。

#### 3. Text Steering 层间消融（形式定型后推进）

在完成 Text Steering 形式（乘性 scaling vs 加性 bias）对比定型后，按以下清单推进不同 Transformer 层的引导消融：

- [ ] **固化现有三项核心约束（前置不变量）**：严格保留任务指令区间掩码（`text_steering_mask`）、仅对预测块（`role == 1`）生效、以及按模型时间步退火，防止污染 `t=0` 干净历史视频特征或在低噪细化阶段引入动作抖动。
- [ ] **支持轻量级层区间配置 `txt_steering_layer_range`**：在 `Cosmos3Config` 与训练 / 推理 CLI 中新增左闭右开层范围 `[start_layer, end_layer)`（默认 `null` 等效全层 `[0, num_hidden_layers)`），区间外的层直接复用未缩放的基础 `AttentionPlan`。
- [ ] **对比 `Cosmos3-Edge`（28 层）中段层与全层效果**：依据浅层偏局部时空提取、中深层负责跨模态语义对齐、最末几层直接投射物理动作 / 视频残差的分工，消融中段层（如 `[6, 22]`）对比全层（`[0, 28]`）的验证集 `text_gain`、注意力占比与动作生成质量。
- [ ] **明确排除 per-head 引导权重**：保持层粒度开关，不引入逐 head 超参，避免破坏 GQA（`16 Q / 8 KV heads`）下的 KV 共享路径及超参空间爆炸。

## 7. 详细文档

[训练与验证](docs/usage/causal_cosmos3_training.md) · [网络实现](docs/usage/causal_cosmos3_network.md) · [独立推理](docs/usage/causal_cosmos3_inference.md) · [Checkpoint 导出](docs/usage/checkpoint_conversion.md)

基于 VeOmni；原始项目元信息见 `pyproject.toml`，许可证见 [LICENSE](LICENSE)。Cosmos3 模型代码的声明见 [NOTICE](veomni/models/diffusers/causal_cosmos3/NOTICE.txt)。
