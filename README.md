# Causal-WAM-Veomni

基于 VeOmni 的 Causal Cosmos3 视频 / 动作联合训练与推理。训练支持 FD、ID 和 Policy，在线和离线推理支持 Policy 与逆动力学（IDM）。默认配置为 Cosmos3-Edge、55D 动作 / 状态接口、Ascend NPU。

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
│   ├── client_server/                  # WebSocket 服务端和 RoboTwin 客户端
│   └── infer/infer_causal_cosmos3.py    # 单卡推理 CLI
├── configs/
│   ├── dit/causal_cosmos3_edge_action.yaml     # 模型、优化器、并行、训练参数
│   ├── data/action_datasets.yaml       # 动作数据源、采样、验证集划分
│   ├── data/video_datasets.yaml        # 视频数据源、采样、验证集划分
│   ├── server/causal_cosmos3_server.yaml # 在线服务配置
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
│   │   └── inference/                  # 流式分块推理、离线 Runner、结果导出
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
| `configs/data/action_datasets.yaml` | `sources[].roots` | LeRobot v3 数据集根目录，支持列表和 glob |
| 同上 | `sources[].statistics` | 实测动作归一化统计；支持 `'{root}/meta/causal_action_stats.json'` |
| 同上 | `sources[].cameras` | 可选；省略时按 OpenWAM 命名规则从 `meta/info.json` 自动选 head/left/right，也可显式覆盖 |
| 同上 | `sources[].columns` | state、target、mask 列及 `target_offset`；按机器人数据语义配置 |

数据 YAML 只配置 `sampling / validation / sources`；`stage / geometry / candidates / sample` 在 DiT YAML 的 `data` 块中配置。入口函数组装完整数据配置后显式传给 Trainer；输出目录的 `dataset_config.yaml` 保存组装结果，`veomni_cli.yaml` 保存框架参数。

数据需包含 LeRobot v3 的 `meta/`、`data/`、`videos/`；动作 / 状态统一为 55D，并提供有效通道 mask 和非空任务文本。子任务文本及边界可由 `meta/episodes.jsonl` 提供。

### 常改参数

| 所在配置 | 字段 | 当前默认 / 作用 |
| --- | --- | --- |
| 训练 YAML | `model.optimizer.lr` | `5e-5` |
| 训练 YAML | `model.model_config.train_generation_only` | `true`，选择 GEN 相关训练参数（3-Expert 时同时训练 Video GEN 与 Action GEN） |
| 训练 YAML | `model.config_path` | 选择模型结构 JSON，默认 Edge 的 Video、Action 和 State 共用 GEN |
| 训练 YAML | `model.accelerator.dp_shard_size` | `8`，每个 FSDP 分片组的卡数；4 卡训练改为 `4` |
| 训练 YAML | `train.grad_accum_iter` | `2`，每次更新累积的 pack 数 / DP rank |
| 训练 YAML | `train.max_steps` / `num_train_epochs` | `10000` / `1`；max_steps 为每个 epoch 的优化器更新上限 |
| 训练 YAML | `data.max_seq_len` / `dyn_bsz_buffer_size` | `54000` / `8`，packing 预算 / 候选缓冲数 |
| 训练 YAML | `data.dataloader.num_workers` | `8` |
| 训练 YAML | `train.eval_steps` / `train.checkpoint.save_steps` | 均为 `1000`；设 `0` 关闭对应的 step 触发 |
| 训练 YAML | `train.wandb.enable` | `true`；离线设 `WANDB_MODE=offline`，或将该字段设为 `false` |
| 数据 YAML | `sampling` | `sample_uniform`；`source_weighted` 时使用 `sources[].weight` |
| 训练 YAML | `data.sample.mode` / `data.sample.mode_weights` | `joint` / `[1, 1, 1]`，依次为 FD、ID、Policy；也可固定单任务 |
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

### 独立 Action Expert

通过训练 YAML 的 `model.config_path` 选择网络结构。原有 Edge 配置继续共用 GEN。
独立分支处理 Action 和 State，拥有自己的时间嵌入、Attention、MLP 和归一化参数。
各分支仍遵循任务的因果可见性规则。

| Edge 结构 | 参与交互的层（从 0 开始） | 预训练 | 后训练 |
| --- | --- | --- | --- |
| [28 层，宽度 2048](configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_28l_2048.json) | 所有层 | [复制 Video GEN 权重](configs/dit/pretraining/causal_cosmos3_edge_action_28l_2048.yaml) | [完整加载](configs/dit/posttraining/causal_cosmos3_edge_action_28l_2048.yaml) |
| [28 层，宽度 1024](configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_28l_1024.json) | 所有层 | [随机初始化](configs/dit/pretraining/causal_cosmos3_edge_action_28l_1024.yaml) | [完整加载](configs/dit/posttraining/causal_cosmos3_edge_action_28l_1024.yaml) |
| [15 层，宽度 1024](configs/model_configs/causal_cosmos3/causal_cosmos3_edge_action_15l_1024.json) | 偶数层和第 27 层 | [随机初始化](configs/dit/pretraining/causal_cosmos3_edge_action_15l_1024.yaml) | [完整加载](configs/dit/posttraining/causal_cosmos3_edge_action_15l_1024.yaml) |

模型 JSON 中的 `use_action_expert` 默认为 `false`，此时忽略独立分支的维度和层号。
启用时设置 `"use_action_expert": true`，并填写 `action_hidden_size`、`action_intermediate_size` 和 `action_num_attention_heads`。
省略 `action_layer_indices` 时每层都参与，也可以显式列出层号。例如仅前 14 层参与时填写
`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]`。其余层直接透传 Action 和 State。

配置好数据路径后，可在已安装 `torchrun` 的环境中运行以下命令。

```bash
bash train.sh tasks/train_causal_cosmos3.py \
    configs/dit/pretraining/causal_cosmos3_edge_action_15l_1024.yaml \
    --model.model_path /path/to/Cosmos3-Edge
```

预训练的 `model.model_config.weight_loading.action_expert_init` 只控制本次缺失权重的初始化。
后训练需使用相同结构的完整预训练权重，详见[训练文档](docs/usage/causal_cosmos3_training.md#independent-action-experts)。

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
  --train.max_steps 10 \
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

DCP 恢复模型、优化器、调度器和训练状态；动态数据加载器尚不保证逐样本完全重放。定期验证指标写入 `<output_dir>/validation.jsonl`，按 `eval/fd`、`eval/id`、`eval/policy` 分别记录。

## 5. 推理使用

### 准备完整训练权重

VeOmni DCP 先导出 safetensors，并保留该次训练的实际 `config.json`：

```bash
python scripts/merge_dcp_to_hf.py \
  --load-dir outputs/causal_cosmos3_edge/checkpoints/global_step_1000 \
  --save-dir outputs/causal_cosmos3_edge_1000_hf
cp outputs/causal_cosmos3_edge/model_assets/config.json \
  outputs/causal_cosmos3_edge_1000_hf/config.json
```

已有完整 safetensors 或 `.bin` 权重和配套 `config.json` 的目录可直接使用。旧 Cosmos-framework DCP 使用 [专用转换脚本](scripts/causal_cosmos3/convert_inference_checkpoint.py)，命令见[推理文档](docs/usage/causal_cosmos3_inference.md)。

### 在线推理

在线和离线入口均从训练导出的 `config.json` 读取 `use_action_expert`。共享 GEN 和独立动作专家使用相同的 55 维输入输出。独立专家可以使用不同的隐藏宽度、查询头数和 `action_layer_indices`。请使用训练输出的配置，仓库中的基础模型 JSON 尚未合入训练时的动作接口配置。

```bash
# 在 VeOmni 环境运行，按需将 policy 换成 inverse_dynamics
CHECKPOINT_PATH=/path/to/global_step_N/hf_ckpt \
  bash scripts/causal_cosmos3/server_scripts/server.sh --task policy

# 在 RoboTwin 环境的另一个终端运行
ROBOTWIN_ROOT=/path/to/RoboTwin SERVER_URI=ws://127.0.0.1:8000 \
  bash scripts/causal_cosmos3/client_scripts/robotwin_client.sh
```

RoboTwin 客户端默认按输出目录中的 `metrics.json` 续评，`--episodes` 指累计完成的目标轮数。传入 `--no-resume` 可从头评测。更换模型权重时请使用新的输出目录。

两端使用 v3 协议。默认首个请求传 1 帧，后续每执行 32 步，客户端按步幅 4 选取 8 帧及末步状态。传输依赖、配置与动作坐标约定见 [RoboTwin 闭环推理](docs/usage/causal_cosmos3_robotwin.md)。

### 离线推理配置

编辑 `configs/infer/causal_cosmos3.yaml`；其中现有资源路径为 1030 POC 示例。

| 字段 | 要求 |
| --- | --- |
| `tokenizer` / `vae` | 匹配训练；推理 VAE 为包含 `config.json` 和权重的 Diffusers 目录 |
| `statistics` | 对应机器人、数据源的实测统计 |
| `source.cameras` / `source.columns` | 与输入数据列一致；核对 state / target / mask / offset |
| `geometry` / `source.resolution` / `source.viewpoint` | 与训练一致；默认每块 32 个 action，video stride 为 4 |
| `device` / `dtype` | 单卡 `npu:0` / `bfloat16` |
| `attention_backend` / `ops_implementation` | 与训练一致；当前为 `npu_tnd` + `torch_npu` RoPE / RMSNorm |
| `sampling` | 默认 20 步 UniPC、guidance=1、4 块 RGB 滑窗；蒸馏权重可配置 fixed-step schedule |

### 运行

| 模式 | 行为 |
| --- | --- |
| `teacher_forcing` | 每块使用真实历史与状态，支持 `policy` 和 `inverse_dynamics` |
| `rollout` | 仅用初始图像 / 状态，后续反馈生成像素和预测动作，两种任务均需 `return_video: true` |

```bash
export ASCEND_RT_VISIBLE_DEVICES=0  # 物理卡映射为逻辑 npu:0

# 使用真实历史，预览 Policy 预测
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
  --mode rollout --task policy \
  --dataset /path/to/lerobot_v3 --episode 0 --start 0 --max-actions 366 \
  --output outputs/rollout_episode0
```

- 常用覆盖参数：`--steps 20 --max-blocks 4 --context-mode sliding --window-source rgb --seed 42 --guidance 1`；`--max-actions` 为动作步数。
- 初始 NPZ：将 `--dataset ... --episode ... --start ...` 换成 `--input-npz /path/to/initial.npz --fps 30`。内容为物理量 `state[55]`、RGB/HWC uint8 相机图像和非空 prompt；自定义机器人需配置有效通道 mask，详见推理文档。
- 输出包含 `generated.mp4`、`actions.npz`、`actions.svg`、`run.json`、`blocks.jsonl`。已完成的输出目录不可重复使用。

## 6. 详细文档

[训练与验证](docs/usage/causal_cosmos3_training.md) · [网络实现](docs/usage/causal_cosmos3_network.md) · [独立推理](docs/usage/causal_cosmos3_inference.md) · [Checkpoint 导出](docs/usage/checkpoint_conversion.md)

基于 VeOmni；原始项目元信息见 `pyproject.toml`，许可证见 [LICENSE](LICENSE)。Cosmos3 模型代码的声明见 [NOTICE](veomni/models/diffusers/causal_cosmos3/NOTICE.txt)。
