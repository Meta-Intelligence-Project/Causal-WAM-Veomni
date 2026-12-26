# Causal Cosmos3 离线推理使用说明

[推理命令行工具](../../tasks/infer/infer_causal_cosmos3.py)在单个设备上运行训练好的完整模型。Policy 和逆动力学（IDM）任务共用同一套分块推理流程和流式 Wan VAE。

## 选择反馈模式和推理任务

| 模式 | 下一块使用的观测 |
| --- | --- |
| `teacher_forcing` | 数据集中的 RGB 帧，以及块边界处实测的机器人物理状态 |
| `rollout` | 上一块解码得到的 uint8 RGB 预测帧，以及该块最后一个有效的绝对动作，后者作为下一块的起始状态 |

`--task policy` 联合生成视频和动作。`--task inverse_dynamics` 分两个阶段执行。每块先根据文本和历史视频生成当前块的视频，每个 CFG 分支分别预填充一次生成视频的 KV。随后，每个动作去噪步都使用这段视频的 KV 和当前机器人状态。两个阶段分别执行配置中的完整采样序列。使用数据集时，读取器提供首帧。采用 `teacher_forcing` 时，读取器还提供每个已完成区间的实测反馈。

### 时间维度抽帧

离线 CLI 和在线客户端都保留首帧，然后每执行 `geometry.video_stride` 个动作取一帧。默认每块 32 个动作、步幅 4，首块预测只使用初始观测，下一块使用第 4、8、…、32 步后的 8 帧。

- `teacher_forcing` 的[数据读取器](../../veomni/data/causal_cosmos3/readers/lerobot.py#L405)按相对于 `--start` 的步数查询视频。若 `--start 3`，首帧为 3，下一块的观测为 7、11、…、35。Runner 按块切分已采样的序列，GT 视频只保留真实区间内的采样点。
- `rollout` 从数据集或 NPZ 读取首帧。模型解码的视频已经按 `fps / video_stride` 生成，Runner 直接回馈完整预测块，不再抽帧。

## 加载训练权重

使用 `CausalCosmos3Pipeline.from_pretrained(checkpoint, config)` 创建 Pipeline。每个实例一次处理一个 episode。`reset()`、`predict_next_block()` 和 `get_video_prediction()` 需要串行调用，上一次调用返回后再发起下一次。离线推理时，将 Pipeline 传给 Runner，由 Runner 读取数据集或保存初始观测的 NPZ 文件，并逐块运行整个 episode。

```python
from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline
from veomni.models.diffusers.causal_cosmos3.inference.offline_runner import CausalCosmos3OfflineRunner

pipe = CausalCosmos3Pipeline.from_pretrained(checkpoint, config)
runner = CausalCosmos3OfflineRunner(pipe)
result = runner.teacher_forcing(dataset, episode=5, start=0, horizon=35, task="inverse_dynamics")
```

将 `--checkpoint` 指向包含完整 safetensors 或 `.bin` 权重和匹配的 `config.json` 的目录。加载器支持单文件和 HF 分片权重。推理 YAML 中应省略 `model_config`，非空值会触发报错。

在线服务和离线 Runner 都使用训练时导出的模型配置。请确认其中 `action_interface="shared"`、`action_dim=55`、`state_dim=55`。这里的 `shared` 指所有机器人共用动作投影。Transformer 内部是否使用独立动作专家由 `use_action_expert` 决定。

- 省略 `use_action_expert` 或将它设为 `false` 时，视频、动作和状态共用 GEN。
- 设为 `true` 时，加载器读取动作专家的隐藏宽度、MLP 宽度、查询头数和可选的 `action_layer_indices`。Policy 和 IDM 均使用训练好的专家权重。缺失权重会报错，推理时不会复制或插值初始化。

请使用训练输出的 `model_assets/config.json`。例如 [15 层动作专家训练配置](../../configs/dit/posttraining/causal_cosmos3_edge_action_15l_1024.yaml#L8)会覆盖基础 JSON 中的动作接口和维度。

如果只有 VeOmni DCP，先按 [HF 导出流程](checkpoint_conversion.md)转换。将训练步目录传给转换工具，再把对应训练的模型配置复制到导出目录。

```bash
RUN=outputs/robotwin_adjust_bottle_policy_8npu
STEP_DIR="$RUN/checkpoints/global_step_2300"
python scripts/merge_dcp_to_hf.py --load-dir "$STEP_DIR"
cp "$RUN/model_assets/config.json" "$STEP_DIR/hf_ckpt/config.json"
```

推理时使用导出的 `hf_ckpt` 目录。如果训练开启了 [EMA](causal_cosmos3_training.md#exponential-moving-average-ema)，可将 `--checkpoint` 指向同一步的 `hf_ema_ckpt`。若只有 DCP，可单独导出包含冻结权重和训练配置的 EMA 模型。

```bash
python scripts/merge_dcp_to_hf.py --load-dir "$STEP_DIR" --ema --model-assets-dir "$RUN/model_assets"
```

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config /path/to/matching_robotwin_inference.yaml \
  --checkpoint outputs/robotwin_adjust_bottle_policy_8npu/checkpoints/global_step_2300/hf_ckpt \
  --mode teacher_forcing --task policy \
  --dataset /path/to/lerobot_v3 --episode 5 --start 0 --max-actions 160 \
  --output outputs/teacher_step2300_episode5
```

旧版 Cosmos-framework DCP 需要先用独立的[转换工具](../../scripts/causal_cosmos3/convert_inference_checkpoint.py)处理，再启动推理。

```bash
python scripts/causal_cosmos3/convert_inference_checkpoint.py \
  --checkpoint /path/to/cosmos/checkpoints/iter_000001000 \
  --model-config configs/model_configs/causal_cosmos3/causal_cosmos3_edge.json \
  --output outputs/poc_iter_1000_hf
```

转换工具使用基础 YAML 加载器读取训练任务的 `config.yaml`，也可以通过 `--training-config` 指定其路径。工具将模型架构与训练时的动作、状态维度合并，逐一校验参数名和形状，再按大小分片导出 safetensors 模型权重。转换过程只读取模型数据，保留源文件，输出必须写入新目录。`conversion_report.json` 记录来源标识、参数映射、形状、数据类型和类型转换误差。旧版元数据兼容和参数映射由转换工具处理，推理包直接加载转换后的完整原生/HF checkpoint，无需导入或运行转换工具。

将 `vae` 设为与训练匹配的 Diffusers VAE 目录，其中应包含 `config.json` 和 VAE 权重。加载器使用 `AutoencoderKLWan.from_pretrained` 加载 VAE。视频编码、归一化、相机布局和 RGB 图像缩放均沿用原生训练流程的约定。

## 运行推理

[Policy 启动脚本](../../scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh)沿用训练启动脚本的方式，可在已激活的 torch_npu/CANN 环境中从任意工作目录调用。脚本默认选择物理 NPU 0，直接启动单进程推理，无需 `torchrun`。对应的[推理配置](../../configs/infer/causal_cosmos3_edge_action_policy.yaml)与 RoboTwin 的 adjust_bottle 训练任务一致，使用实测状态和动作列、训练时的 VAE 和统计量、256 分辨率及多相机拼接布局。

```bash
bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh

ASCEND_RT_VISIBLE_DEVICES=0 EPISODE=8 OUTPUT_DIR=outputs/policy_step2300_ep8 \
  bash scripts/causal_cosmos3/infer_scripts/infer_action_policy.sh --seed 123
```

脚本默认以 `teacher_forcing` 模式执行 `policy` 任务，加载 `outputs/robotwin_adjust_bottle_policy_8npu` 下第 2300 步的 `hf_ckpt` 权重目录，从编号为 5 的 episode 的第 0 步开始，最多预测 160 个动作，输出到 `outputs/causal_cosmos3_action_policy_infer`。可通过环境变量 `PYTHON_BIN`、`INFER_CONFIG`、`CHECKPOINT_PATH`、`DATASET_ROOT`、`OUTPUT_DIR`、`EPISODE`、`START`、`MAX_ACTIONS`、`NUM_STEPS`、`CONTEXT_MODE`、`WINDOW_SOURCE`、`MAX_BLOCKS`、`GUIDANCE` 和 `SEED` 覆盖默认设置，脚本末尾追加的命令行参数优先级最高。切换训练任务时，应将该任务的 `config.json` 放入所选 checkpoint 目录，并同步调整数据资源。再次运行时请使用新的输出目录。

在线和离线推理始终使用流式观测和 Transformer KV 缓存。升级时请从启动命令中删除 `--observation-mode` 及其取值、`--kv-cache` 和 `--no-kv-cache`，从 YAML 的 `sampling` 中删除 `observation_mode` 和 `kv_cache`。旧 YAML 中的 `streaming` 和布尔值 `true` 仍可兼容，这两个字段不会写入生效配置。其他取值会在加载权重前报错。推理任务仅支持 `policy` 和 `inverse_dynamics`。

在[推理配置](../../configs/infer/causal_cosmos3.yaml)中指定分词器、VAE、基于实测数据的统计量、相机和设备。示例路径指向已获授权的 1030 POC 资源。导出模型的 `config.json` 应与权重放在同一目录。

```bash
python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode teacher_forcing --task inverse_dynamics \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 64 \
  --output outputs/teacher_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode rollout --task policy \
  --dataset /path/to/lerobot_v3 --episode 2 --start 0 --max-actions 366 \
  --output outputs/rollout_episode2

python tasks/infer/infer_causal_cosmos3.py \
  --config configs/infer/causal_cosmos3.yaml \
  --checkpoint outputs/poc_iter_1000_hf \
  --mode rollout --task policy \
  --input-npz /path/to/initial_observation.npz --fps 30 --max-actions 64 \
  --output outputs/rollout_npz
```

可通过 `--steps`、`--context-mode`、`--window-source`、`--max-blocks`、`--seed`、`--guidance`、`--prompt`、`--device`、`--dtype`、`--attention-backend`、`--guidance-interval LO HI`、`--normalize-cfg` / `--no-normalize-cfg` 和 `--fixed-step-sigmas SIGMA ...` 覆盖配置。命令行工具按 `device` 选择设备，例如指定 `npu:0` 时加载 NPU 运行时并选择该设备。默认配置使用 BF16、20 步 UniPC 采样、引导系数 1，使用 4 块的 RGB 滑窗。训练期间的评估频率单独配置。

`ops_implementation` 必须与训练配置一致。NPU 示例与 `configs/dit/causal_cosmos3_edge_action.yaml` 一样，使用 `torch_npu` 实现的 RoPE 和 RMSNorm。切换为 eager 实现会改变 BF16 的舍入结果，进而影响模型预测。底层 `load_trained_model` 接口接受同一套算子配置。如果省略该配置，该接口使用 eager 实现，便于在 CPU 上独立检查。

Policy 和 IDM 的各个阶段共用同一块采样器，可通过下列选项配置。

| `sampling` 选项 | 行为 |
| --- | --- |
| `guidance_interval: [200, 800]` | 按模型时间（`1000 * sigma`）判断，仅在 `200 < timestep < 800` 时使用 CFG。位于边界或区间外时，只计算条件分支的预测，跳过无条件分支。设为 `null` 时，只要引导系数不等于 1，每一步都使用 CFG。 |
| `normalize_cfg: true` | 将引导后的速度乘以 `min(1, norm(conditional) / (norm(guided) + 1e-8))`。对当前阶段参与采样的视频和动作分量整体计算范数，缩放只会保持或减小幅值。默认值为 `false`。 |
| `fixed_step_sampler_config` | 显式设置 `t_list` 和 `sample_type: sde` 可启用固定步蒸馏采样。此项缺失或为 `null` 时，先读取 checkpoint 配置中的同名字段。两处均未指定时使用 UniPC。 |

对于匹配的 DMD2 蒸馏 checkpoint，可将采样序列保存在其 `config.json` 中，也可在推理配置中显式指定。

```yaml
sampling:
  fixed_step_sampler_config:
    t_list: [0.999, 0.75, 0.5, 0.25]
    sample_type: sde
```

[固定步采样器](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/fixed_step.py)在序列末尾追加 0，每步先预测 `x0 = x_sigma - sigma * velocity`，再采样新的噪声，构造下一个 sigma 对应的状态。`steps` 和 `shift` 不影响该序列。Pipeline 沿用原蒸馏推理入口的设置，将引导系数设为 1，并在 `run.json` 中记录实际生效的值。独立的旧版 checkpoint 转换工具会保留蒸馏采样序列的元数据。

视频和动作的初始噪声、固定步采样中的重新加噪分别使用块内独立的随机数生成器。每块的记录包含参与采样的模态及各固定步 SDE 随机流的种子。每次更新后，条件和无效通道均恢复为约定值。评估固定步采样的生成质量需要匹配的蒸馏权重。用普通流匹配 checkpoint 运行这段代码，只能验证运行兼容性。

## Policy 的 NPU 图回放

[Server 配置](../../configs/server/causal_cosmos3_server.yaml#L35)默认开启 Policy 图回放，离线示例配置默认关闭。使用 `--npu-graph` 或 `--no-npu-graph` 可覆盖 YAML 中的 `sampling.npu_graph`。开启时需要 Ascend NPU、BF16、`attention_backend: npu_tnd` 和有限的 `sampling.max_blocks`。

只捕获一次 Transformer 去噪的层循环。观测预填充、输入和输出投影、采样器及 VAE 继续按原流程执行。首次遇到新形状时，Pipeline 会预热、录图并核对首次回放结果。可在日志中搜索 `Captured Policy NPUGraph` 统计录图次数。

图按 CFG 分支和窗口内的历史长度缓存。以 `max_blocks: 4`、`guidance: 1` 为例，输入形状固定时最多保留 4 张图。满窗后，`sliding` 复用最长历史的图，`reset` 从最短历史的图重新开始。每块采样前会更新图内的文本和视频 KV 以及位置表。换 episode 后，同形状可复用，指令 token 数或分辨率变化时按需替换对应的图。捕获或回放失败会清空图缓存，需重置 episode。

## 观测、采样与反馈约定

在 1030 POC 配置中，状态列和目标列都使用 `action_unified`，掩码都使用 `mask_action`，并设置 `target_offset=1`。`state_unified` 是全零占位列。将预测动作反馈为下一步状态时，动作目标必须表示下一步的物理状态，动作和状态的物理通道映射及实际掩码也必须匹配。用数据集执行 rollout 时，从配置指定的列读取初始状态和掩码。Teacher forcing 则按配置指定的偏移量读取真实动作。

归一化应使用训练时基于实测数据得到的统计量。POC 中 XYZ 坐标的单位为毫米，关节角为弧度，夹爪为米，四元数顺序为 xyzw。为显示结果而做的单位转换应仅作用于显示值。单位标签属于可选元数据，推理时不校验单位白名单，也不转换物理单位。输入值和归一化统计量应沿用训练时的单位约定，Agibot 夹爪可以保留原始量纲。

推理和训练一样，会读取 `meta/episodes.jsonl` 中按 episode 指定的 `source_fps` 覆盖值。该值决定提示词中的帧率和 mRoPE 的位置间隔，实际解码哪些视频帧仍由存储帧率决定。使用初始观测 NPZ 时，帧率取自配置，也可显式覆盖。

初始观测 NPZ 包含以物理单位表示的浮点状态 `state[55]`、按 HWC 排列的 uint8 RGB 相机图像，以及非空的 `prompt`（也可通过 `--prompt` 指定）。`npz_cameras` 定义相机名称映射。自定义机器人需提供 `state_mask[55]` 和 `action_mask[55]`，Piper 也支持其预定义的有效通道布局。可在 `metadata_json` 中注明 RGB/HWC 布局和机器人信息。使用 NPZ 推理时，帧率和预测动作步数（horizon）都必须为正。

## 分块推理接口与输出

每个 episode 开始时调用一次 `pipe.reset(prompt=caption, fps=control_fps)`。离线 Runner 还会传入实际的 `camera_presence`，使缺失腕部相机时的黑色占位和提示词与训练保持一致。每次预测时，将新增观测封装为 `BlockInput`，传给 `pipe.predict_next_block`。输入包括 CPU 上形状为 `[3,T,H,W]` 的 uint8 RGB 帧、块起点处采用 unified55 布局和物理单位的机器人状态、统一通道布局的布尔掩码和任务类型。调用方按时间顺序提交各批观测。Pipeline 通过 `next_latent_index` 维护整个 episode 的绝对 latent 时间。

首次观测只有一帧 RGB，起点为 0。在默认分块配置下，后续每次输入 8 帧 RGB，对应的 latent 起点依次为 1、3、5 等。返回结果包含绝对位置范围、形状为 `[actions_per_block, 55]` 的整块物理动作、整块视频 latent，以及可选的当前块 RGB。离线 Runner 按剩余预测步数裁剪动作，并记录每块的有效步数。要读取所有成功块的视频，在重置前调用 `pipe.get_video_prediction()`。返回的视频快照在重置后仍然可用。

在线和离线示例配置都使用 `sampling.max_blocks: 4`、`context_mode: sliding` 和 `window_source: rgb`。升级时移除 `sampling.history` 和 `--history`。窗口包括当前预测块。第 5 次预测起，每次移动一块，重新编码窗口 RGB 并逐块重建视频 KV。`--window-source latent` 复用流式 VAE 的观测 latent，仍重建视频 KV。`--context-mode reset` 保留原有分段行为，每预测 4 块就从反馈末帧重新开始。省略 `max_blocks` 或设为 `null` 时，视频 KV 随 episode 持续增长。

Teacher forcing 使用实测 RGB，rollout 使用已生成的 RGB。两种模式都保留整段录像和文本 KV。mRoPE 从窗口首帧的 0 开始，输出范围、时间戳和采样种子仍按全局位置计算。`context_reset` 表示本轮重建了视频 KV，`input_pixel_frames` 和 `observation_start_frame` 描述调用方提交的完整反馈区间。

Python 接口的 `return_video` 默认为 false。离线示例配置启用此项，以便 rollout 将预测 RGB 作为下一块的输入。使用自定义配置时，可通过 `--return-video` 启用当前块的 RGB 返回。Teacher forcing 和在线服务即使关闭逐块返回，也能保存完整的预测视频。保存在 CPU 上的 RGB 帧会随成功块数增加而占用更多内存。

两种模式都会写出 `generated.mp4`、`actions.npz`、`actions.svg`、`blocks.jsonl` 和 `run.json`。Teacher forcing 还会写出真实视频 `ground_truth.mp4`，并在 NPZ 中保存以物理单位表示的真实动作和真实视频时间戳 `ground_truth_video_timestamps`。

`blocks.jsonl` 每行的 `seconds` 记录该块的总耗时（秒），`timing` 保存 [Pipeline](../../veomni/models/diffusers/causal_cosmos3/inference/pipeline.py#L383) 返回的三项耗时（毫秒）。`vae_encode_ms` 统计观测编码，`kv_update_ms` 统计视频 KV 更新与重建，`denoise_ms` 统计完整采样。每块独立累计，IDM 的两次采样合计在 `denoise_ms` 中。图像解码等操作只计入总耗时。

预测视频从第一帧生成画面开始，按完整块保存。真实视频从初始观测开始，到视频采样步幅（stride）能整除的最后一个有效源步为止。两份 MP4 的帧率都等于控制帧率除以视频采样步幅，NPZ 中的源时间戳保留数据集的原始时间。以默认分块配置为例，请求 35 个动作时，得到 35 个动作、16 帧预测视频和 9 帧真实视频。请求 3 个动作时，得到 3 个动作、8 帧预测视频和 1 帧真实视频。

每块的随机种子按 `cosmos3-latent-start-v2` 规则，由基础种子、目标块的 latent 起点和随机流共同决定。IDM 分别记录两个阶段的种子。比较多次运行结果时，可核对输出文件中的输入来源、实际生效的选项和各块的位置范围。[KV 缓存与 VAE 流状态的管理](../design/causal_cosmos3_kv_cache.md)
