# Causal Cosmos3：UND 图像条件改动与前后流程

本文整理 Causal Cosmos3 训练中新增的可选 UND 图像条件：通过统一的多模态 processor，把**当前采样窗口的首帧与任务文本**共同编码为 UND 输入；冻结的 SigLIP2 与 projector 提供图像特征，原有 GEN 路径继续完成视频、动作预测。

## 1. 对比范围

整理日期：2026-12-02，分支：`feat/causal-und-image`。

- **修改前**：`HEAD = 625ea8dc4da5433fc9e55ea775ce8f75a5b51cc9`，整理时与本地 `main` 相同。
- **修改后**：整理时 `git diff --cached HEAD` 中的 21 个文件，共 660 行新增、80 行删除。
- Git 状态说明：这组 config、Tokenizer、vision encoder 改动是 **staged（已暂存、尚未 commit）**。因此本文记录的是当前待提交改动，而不是已经存在的分支提交。
- 未暂存的 `inference.py` 修改、未跟踪的 Policy 配置与脚本、client/server 设计文档不属于这组差异。

以下结论来自基线源码、暂存差异及相关测试源码的静态核对。本次只新增说明文档，没有重新运行训练或模型测试；测试章节描述用例覆盖，不代表本次运行结果。源码链接及行号对应整理时版本。

## 2. 核心变化总览

| 方面 | 修改前 | 修改后 | 设计目的 |
| --- | --- | --- | --- |
| 配置 | UND 仅接收文本，无 UND 图像开关 | 数据侧与 condition 侧分别增加 `use_und_image`，默认均为 `false` | 分开控制图像样本构造和模型编码能力 |
| 训练 Tokenizer 入口 | 从 `text_tokenizer/` 加载独立 tokenizer | 从完整 checkpoint 根目录加载 processor，内部继续使用其 tokenizer | 文本与图文共用原生 chat template 和图像预处理协议 |
| Dataset 返回 | `tokenize(prompt)` 返回 token ID 序列 | `tokenize(prompt, image=...)` 返回文本 ID、图像 patches、网格及占位起点 | 把文本与视觉位置关系显式传到模型侧 |
| 条件模型 | 冻结的视频 VAE 编码 | 保留 VAE，按需增加冻结的 `EdgeVisionEncoder` | 为 UND 提供图像特征，同时维持 GEN 的视频 latent 输入 |
| packing / mRoPE | UND 全部按文本坐标处理 | 记录视觉特征对应的 UND 行号，并为图像区域生成空间坐标 | 保证多样本打包后特征、占位行和位置编码一一对应 |
| 主网络入口 | `embed_tokens(input_ids)` 构造 UND | embedding 后用视觉特征覆盖图像占位行 | 复用原有 UND/GEN Transformer 和 attention 机制 |
| 训练目标 | 视频/动作 flow-matching loss | 继续使用原有 loss；是否训练 UND 参数由已有开关控制 | 图像作为条件接入，不引入新的图像或文本监督目标 |

这里的 UND 是联合网络中的理解分支，GEN 是生成分支。新增的 vision encoder 位于冻结的 condition model 中；UND Transformer 仍在主网络中。

## 3. Config：开关、资源路径和训练范围

### 3.1 新增字段及职责

| 配置字段 | 默认值 / 入口行为 | 使用位置 |
| --- | --- | --- |
| `data.sample.use_und_image` | `false` | Dataset 是否选取 `sample["video"][:, 0]` 并交给 processor |
| `model.condition_model_cfg.use_und_image` | `false` | condition model 是否允许编码带 `und_pixels` 的样本 |
| `model.processor_path` | `None` 时由入口设为完整预训练根目录；显式值保留 | 加载 processor 及其 tokenizer、图像预处理资源 |
| `model.condition_model_cfg.vision_encoder_path` | 配置类默认 `None`；模型侧图像开关开启时，入口设为完整预训练根目录 | 读取根目录 `config.json` 和 `vision_encoder/model.safetensors` |

新增字段见 [DiTModelArguments](../../veomni/trainer/dit_trainer.py#L125)、[ConditionConfig](../../veomni/models/diffusers/causal_cosmos3/cosmos3_condition/configuration_cosmos3_condition.py#L23)。[Action 配置](../../configs/dit/causal_cosmos3_edge_action.yaml)、[Video 配置](../../configs/dit/causal_cosmos3_edge_video.yaml) 和 [condition.json](../../configs/model_configs/causal_cosmos3/condition.json) 均显式保留关闭默认值。

### 3.2 两个开关的组合

| 数据侧 | 模型侧 | 行为 |
| --- | --- | --- |
| `false` | `false` | UND 为文本输入，不加载 vision encoder |
| `false` | `true` | 当前 Dataset 仍提供文本；condition 具备图像编码能力，收到像素才加载视觉权重 |
| `true` | `false` | Trainer setup 报错，阻止图像数据与模型能力不匹配 |
| `true` | `true` | 当前窗口首帧与任务文本一起进入 UND |

模型侧开关开启后，即使实际样本没有图像，[训练入口](../../tasks/train_causal_cosmos3.py#L79)也会检查 `vision_encoder/` 目录存在；**目录检查与按需加载权重是两个阶段**。[Trainer](../../veomni/trainer/causal_cosmos3.py#L138)检查开关组合，condition model 还会拒绝在开关关闭时传入 `und_pixels`。

### 3.3 资源路径解析前后

设用户传入的 `model.model_path` 为完整 checkpoint 根目录 `ROOT`：

| 资源 | 修改前 | 修改后 |
| --- | --- | --- |
| 主网络权重 | `ROOT/transformer` | `ROOT/transformer` |
| 文本处理入口 | `model.tokenizer_path = ROOT/text_tokenizer` | `model.processor_path` 默认取 `ROOT` |
| 视频 VAE | `ROOT/vae` | `ROOT/vae` |
| UND 视觉权重 | 无 | 图像模式使用 `ROOT/vision_encoder/model.safetensors` |
| 视觉结构配置 | 无 | 图像模式读取 `ROOT/config.json` |

因此，`vision_encoder_path` 应指向 `ROOT`，而不是 `ROOT/vision_encoder`。主网络结构依旧由独立的 `model.config_path` 与 `model.model_config` 确定。入口只解析这些资源路径；processor 构建和后续模型加载各自执行。详见 [configure_args / main](../../tasks/train_causal_cosmos3.py#L68)。

在已有训练 YAML 中开启功能的最小覆盖如下，其他数据源、模型和优化器配置沿用原 recipe：

```yaml
model:
  condition_model_cfg:
    use_und_image: true
data:
  sample:
    use_und_image: true
```

已有的 `model.model_config.train_generation_only` 是独立控制项：保持 `true` 时，按原 recipe 选择 GEN 相关参数训练；设为 `false` 时，该冻结逻辑不再限制主网络的 UND 参数，允许 UND/GEN 联合训练。两种设置下新增 vision encoder 与 projector 都保持冻结。当前 Action、Video 示例仍为 `train_generation_only: true`，开启图像开关不会自动改变它。

## 4. Tokenizer：统一切换到 processor 接口

### 4.1 修改前的文本编码

基线链路为：

```text
ROOT/text_tokenizer
  → build_prompt_tokenizer → build_tokenizer
  → tokenizer.apply_chat_template(user 的纯文本 content)
  → chat_tokens[:4096] + [eos_token_id, vision_start_id]
  → Dataset 将返回序列转为 text_token_ids
```

此时视频已由独立的 VAE 路径处理，但 UND 前缀没有窗口图像占位 token 或视觉特征。

### 4.2 修改后的统一接口

[tokenization.py](../../veomni/data/causal_cosmos3/transforms/tokenization.py#L27) 将入口换为 `build_prompt_processor`，内部通过 VeOmni 的 `build_processor` 加载 checkpoint processor，并在 `processor.tokenizer` 上注册原有生成边界 token。替换的是训练预处理入口，tokenizer 仍作为 processor 的组成部分参与文本编码。

纯文本和图文均执行 `processor.apply_chat_template`，设置 `tokenize=True`、`add_generation_prompt=True`、`add_vision_id=False`、`return_tensors="pt"`、`return_dict=True`。消息结构为：

```python
# 纯文本
content = [{"type": "text", "text": prompt}]

# 图文：图像在前，任务文本在后
content = [
    {"type": "image", "image": window_first_frame},
    {"type": "text", "text": prompt},
]
```

职责分成两层：checkpoint 的原生 processor 负责 chat template、图像预处理与图像占位展开；项目侧 `tokenize_prompt` 负责从结果中提取元数据、检查边界，并追加生成起点。

图文序列的关键部分可概括为下列形式；角色标记及具体排版由 checkpoint chat template 决定：

```text
chat 前缀
  <|vision_start|> [image token × N] <|vision_end|>
  任务文本与后续 chat 标记
  EOS <|vision_start|>
```

中间的视觉边界属于输入图像；末尾额外追加的 `<|vision_start|>` 是原有生成边界。二者用途不同。

### 4.3 新返回协议与边界检查

| 返回字段 | 内容 | 后续消费者 |
| --- | --- | --- |
| `text_token_ids` | 包含图像占位及最终两个边界 token 的 ID 序列 | Dataset 长度统计、packing、主网络 embedding |
| `und_pixels` | processor 输出的 `pixel_values`，即视觉 patches | `EdgeVisionEncoder` |
| `und_grid` | 合并后的图像 token 网格 `(h, w)` | vision encoder、mRoPE、packing |
| `und_image_start` | 首个图像占位 token 在该样本前缀内的位置 | mRoPE、packing 行号映射 |

无图时后三个字段为 `None`。所有 Dataset callback 都改为接收 `tokenize(prompt, image=...)` 并返回字典，旧的直接返回 ID 列表的接口不再适用。

设 processor 返回 `image_grid_thw = (1, H, W)`，空间合并系数为 `m`，则 `und_grid = (H/m, W/m)`，视觉 token 数 `N = H×W/m²`。`N` 是投影后的视觉特征行数，也是图像占位 token 数；它不等于 `und_pixels` 的元素数或原始 patch 数。

`tokenize_prompt` 检查单张图像、网格可整除、占位数与网格一致且占位连续。chat 前缀最多保留 4096 个 token，然后追加两个边界 token，最终最多 4098 个。图像后的长文本可以被裁剪；若图像结束标记落在索引 4096 及之后，则报错，避免截断视觉区域。

此外，[prepare_sample](../../veomni/data/causal_cosmos3/datasets/dataset.py#L324) 在有图时要求上述四个字段都存在且非 `None`，防止自定义 callback 静默退化为文本输入。这里的错误会抛出；通过 Dataset 的 `__getitem__` 访问时，由既有错误处理记录并跳过该样本。

## 5. 数据处理流程：修改前与修改后

### 5.1 修改前

```mermaid
flowchart TD
    A[LeRobot episode 与任务描述] --> B[采样窗口、读取视频、视角拼接与 resize]
    B --> C[格式化任务 prompt]
    C --> D[独立 tokenizer 与 chat template]
    D --> E[文本 IDs、token 预算与样本打包]
    B --> F[窗口视频]
    F --> G[冻结视频 VAE]
    G --> H[video latents]
    E --> I[condition.prepare 与 packing]
    H --> I
    A --> J[Action 阶段的动作、状态处理]
    J --> I
    I --> K[纯文本 UND 与视频/动作/状态 GEN]
```

### 5.2 修改后

```mermaid
flowchart TD
    A[LeRobot episode 与任务描述] --> B[采样窗口、读取视频、视角拼接与 resize]
    B --> C[当前窗口首帧 C×H×W]
    B --> D[格式化任务 prompt]
    C --> E[原生 processor.apply_chat_template]
    D --> E
    E --> F[包含图像占位的 IDs、grid、start]
    E --> G[und_pixels]
    F --> H[计入 token 预算并组织 pack]
    B --> I[完整窗口视频]
    I --> J[冻结视频 VAE]
    J --> K[video latents]
    G --> L[冻结 EdgeVisionEncoder]
    L --> M[und_image_features]
    H --> N[condition.prepare 与 packing]
    K --> N
    M --> N
    A --> O[Action 阶段的动作、状态处理]
    O --> N
    N --> P[图文 UND 与视频/动作/状态 GEN]
```

图中展示图像模式。关闭开关时，processor 仍处理文本，但不会产生图像特征或触发视觉权重加载。数据依赖图中的 VAE 与视觉分支在当前 `get_condition` 实现里依次执行：先 `video_vae.encode_pack`，再按需 `vision_encoder.encode_pack`。

选帧发生在 ActionDataset、VideoDataset 共用的 `prepare_sample` 中，具体为 `sample["video"][:, 0]`。这帧来自**当前采样窗口**，且已完成读取路径中的视角处理与 resize；采用 `concat_view` 时，它就是供视频路径使用的拼接画布首帧。窗口从 episode 中间开始时，这张图也跟随窗口起点变化。

Dataset 先得到包含图像占位的最终 `text_token_ids`，再计算 token layout，因此图像 token 已进入 pack 预算，不能把它们视为不占序列长度的额外条件。见 [Action 长度统计](../../veomni/data/causal_cosmos3/datasets/dataset.py#L486) 与 [Video 长度统计](../../veomni/data/causal_cosmos3/datasets/dataset.py#L558)。

## 6. Vision encoder：冻结编码与 patch 顺序

新增 [cosmos3_core/vision_encoder.py](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vision_encoder.py#L13)，类名为 `EdgeVisionEncoder`，由 SigLIP2 vision tower 和空间合并 projector 组成。

### 6.1 生命周期与加载范围

[condition.get_condition](../../veomni/models/diffusers/causal_cosmos3/cosmos3_condition/modeling_cosmos3_condition.py#L72) 只有在 pack 中至少一个样本含 `und_pixels` 时才首次加载 encoder，并在后续调用复用实例。加载器读取 Edge 根配置及视觉 safetensors，要求 `model_type == "cosmos3_edge"` 且采用 pre-shuffle normalization 的 projector；这组代码不能据此宣称支持 Nano 图像条件。

权重加载后执行 `eval().requires_grad_(False)`；`get_condition` 和 `encode_pack` 都在 `torch.no_grad()` 下运行。`encode_pack` 接收整个样本列表，但内部逐个编码图像，并未将所有图像合成一次 SigLIP2 forward。它复制每个 sample 字典、移除输出中的 `und_pixels`，有图样本新增 `und_image_features`，其余元数据继续传递。纯文本和图文样本可以出现在同一个 pack。

### 6.2 为什么需要两次空间重排

原生 Edge processor 将 patches 按 `m×m` 合并块排列；SigLIP2 的空间位置需要逐行 raster 顺序。因此 [forward](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/vision_encoder.py#L56) 执行：

```text
und_pixels：按 merge block 排列的原始 patches
  → reshape 为 [h, w, m, m, patch_dim]
  → permute 为 [h, m, w, m, patch_dim]
  → 展平为 raster 顺序 [(h×m)×(w×m), patch_dim]
  → SigLIP2，spatial_shapes = [h×m, w×m]
  → 将输出重新按合并块分组 [h×w, m², vision_hidden]
  → LayerNorm → Flatten → Linear → GELU → Linear
  → und_image_features：[h×w, und_hidden]
```

第一次重排对齐 vision tower 的空间语义；第二次重排对齐 projector 的局部空间合并方式。projector 的输出宽度来自 `projector_config.out_hidden_size`，需要与主网络 UND embedding 宽度匹配。

同一个窗口首帧由此参与两种表示：vision encoder 生成 UND 图像特征，视频 VAE 在完整窗口编码中生成 GEN 使用的视频 latent。关闭 UND 图像开关只影响前一条路径。

## 7. 网络流程：图像如何影响生成结果

### 7.1 packing 与位置编码

[pack_model_inputs](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/packing.py#L444) 在追加样本的 UND 段时，校验视觉特征行数等于 `h×w`，将样本内 `und_image_start` 加上该样本在拼接后 UND buffer 中的起始行，得到 `und_image_rows`；多个样本的视觉特征按相同顺序拼接。

这里的 `und_image_rows` 索引的是**拼接后的 UND embedding buffer**。全模态 packed 序列中的位置由原有 modality indexes 管理，两者不能混用。

[build_position_ids](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/packing.py#L242) 对图文样本改用 [get_3d_mrope_ids_one_image_text_prompt](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/mrope.py#L75)：图像前为文本坐标，图像区域为单帧二维空间网格，图像后继续文本坐标。后续视频/动作仍从 `text_end + temporal_modality_margin` 开始分配位置。

例如，前缀只有一个前置 token、一个 `2×2` 图像网格及一个后置 token 时，三轴坐标为：

```text
token：前置  图00 图01 图10 图11  后置
t：      0    1    1    1    1     3
h：      0    1    1    2    2     3
w：      0    1    2    1    2     3
```

图像四行共享时间坐标，并由另外两轴表达空间位置；后续位置由 mRoPE 函数返回的终点决定，不能直接以图像 token 数线性累加代替。

### 7.2 embedding 替换与 UND/GEN 交互

主网络 [Cosmos3Model.forward](../../veomni/models/diffusers/causal_cosmos3/cosmos3_transformer/modeling_cosmos3_transformer.py#L325) 新增两个可选输入，并要求它们同时出现：

```python
und = self.embed_tokens(input_ids)
und = und.index_copy(0, und_image_rows, und_image_features.to(und))
```

上述替换只在传入图像特征时执行。图像占位行原来的词嵌入被实际视觉特征覆盖，序列长度保持不变。后续走已有网络：

```mermaid
flowchart LR
    A[文本与图像占位 IDs] --> B[embed_tokens]
    C[冻结视觉特征] --> D[按 und_image_rows 替换 embedding]
    B --> D
    D --> E[UND 分支：逐样本 causal attention 与 MLP]
    E --> F[各层 UND K/V]
    G[视频 latent、动作、状态] --> H[GEN 投影与时间/模态 embedding]
    H --> I[GEN attention 与 MLP]
    F --> I
    I --> J[视频/动作预测与原有 loss]
```

图中 UND 与 GEN 的交互在每一层进行。原有 [Cosmos3Attention](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/layers.py#L137) 分别计算 UND/GEN 的 Q/K/V；UND 在本样本前缀内做 causal attention，GEN 的 K/V 包含 UND 条件以及允许访问的生成侧内容。图像行沿用 UND 身份，新增改动没有重写 attention 可见性规则；[原有 mask](../../veomni/models/diffusers/causal_cosmos3/cosmos3_core/attention.py#L60)继续保证样本隔离和生成块的条件访问。

图像放在任务文本之前，因此文本 token 可在 UND causal attention 中读取前面的图像信息；GEN 又可通过 UND 的 K/V 使用这些条件。UND 序列中的图像行也遵循该分支的 causal attention，不能把它与前置 SigLIP2 的视觉编码过程混为一体。

### 7.3 梯度与 loss

| 部分 | `train_generation_only: true` | `train_generation_only: false` |
| --- | --- | --- |
| 视频 VAE | 冻结、无梯度编码 | 冻结、无梯度编码 |
| 新增 vision tower / projector | 冻结、无梯度编码 | 冻结、无梯度编码 |
| 主网络 UND 参数 | 按既有冻结规则冻结 | 可经生成 loss 反向训练 |
| 主网络 GEN 相关参数 | 按 recipe 选择训练参数 | 可训练 |

实际冻结名单见 [freeze_model](../../veomni/models/diffusers/causal_cosmos3/cosmos3_transformer/modeling_cosmos3_transformer.py#L202)。这里的“联合训练”指生成 loss 的梯度可经过 GEN 对 UND K/V 的依赖更新 UND 参数；新增功能没有引入文本自回归 loss、图像重建 loss 或新的文本解码循环。原有 [loss](../../veomni/models/diffusers/causal_cosmos3/cosmos3_transformer/modeling_cosmos3_transformer.py#L376) 仍按阶段、条件 mask 和配置权重计算视频/动作监督。

## 8. 文件改动与测试覆盖

本次暂存的 21 个文件可按职责归为：

| 文件组 | 数量 | 改动内容 |
| --- | --- | --- |
| `configs/dit/causal_cosmos3_edge_{action,video}.yaml`、`configs/model_configs/causal_cosmos3/condition.json` | 3 | 增加默认关闭的 UND 图像开关 |
| `tasks/train_causal_cosmos3.py`、`veomni/trainer/{causal_cosmos3,dit_trainer}.py` | 3 | processor 参数和路径解析、开关校验、验证元数据记录 processor 路径 |
| `datasets/{dataset,pipeline}.py`、`transforms/tokenization.py`（均位于 `veomni/data/causal_cosmos3/`） | 3 | 窗口首帧选择、统一 callback 协议、图文 token 编码与元数据检查 |
| `cosmos3_condition/{configuration,modeling}_cosmos3_condition.py` | 2 | 新字段、冻结视觉编码器的懒加载与 condition 调用链 |
| `cosmos3_core/{vision_encoder,mrope,packing}.py` | 3 | SigLIP2/projector、图像空间坐标、视觉特征与 UND 行映射 |
| `cosmos3_transformer/modeling_cosmos3_transformer.py` | 1 | 主网络接收视觉特征并替换占位 embedding |
| 数据、模型与 checkpoint 测试 | 3 | 新协议、图像条件与回归用例适配 |
| `.agents/knowledge/architecture.md`、`docs/usage/causal_cosmos3_{network,training}.md` | 3 | 同步入口、配置和架构说明 |

模型相关相对路径均位于 `veomni/models/diffusers/causal_cosmos3/`。测试源码覆盖如下：

| 测试文件 | 相关覆盖 |
| --- | --- |
| [test_causal_cosmos3_pipeline.py](../../tests/data/test_causal_cosmos3_pipeline.py#L115) | processor 的纯文本边界、特殊 token、资源解析、两个开关组合；Action/Video 的窗口首帧选择、图像长度计数、元数据缺失与 4096 截断边界 |
| [test_causal_cosmos3_training.py](../../tests/models/diffusers/test_causal_cosmos3_training.py#L1824) | 关闭模型开关时拒绝图像；小型 Edge 权重加载；patch 顺序；纯文本/图文混合 pack；行号和 mRoPE；图像变化影响对应样本动作；冻结与 UND 梯度边界 |
| [test_causal_cosmos3_training.py 的 Video 用例](../../tests/models/diffusers/test_causal_cosmos3_training.py#L309) | 增加有/无 UND 图像的参数化输入，覆盖 Video prepare、packing 和 forward/backward |
| [test_causal_cosmos3_restart.py](../../tests/checkpoints/test_causal_cosmos3_restart.py#L47) | 更新测试 tokenizer callback 为接收 `image=` 并返回字典，使原有预取与恢复用例适配新接口 |

这些用例说明预期行为及回归检查位置；本次文档整理没有重新取得真实大模型权重、GPU/NPU 或端到端训练的验证结果。

## 9. 当前范围与接口衔接

本次核心交付是 **Edge 训练的可选图文 UND 条件链路**，覆盖 Action 和 Video Dataset；一条样本只接入当前窗口的一张图像，后续窗口帧继续由视频 VAE/GEN 路径处理。

需要区分工作区整体状态与暂存快照：暂存中的 `tokenization.py` 已移除 `build_prompt_tokenizer` 并修改 `tokenize_prompt` 签名，但基线 `inference.py` 仍引用旧接口。整理时工作区另有未暂存的 `inference.py` 适配，将推理保留为独立文本 tokenizer 路径。因此，**这 21 个暂存文件本身尚未包含推理入口的接口适配**，也不能把本次训练侧能力描述为推理或 client/server 已支持 UND 图像。

已有训练用法见 [causal_cosmos3_training.md](../usage/causal_cosmos3_training.md)，网络职责见 [causal_cosmos3_network.md](../usage/causal_cosmos3_network.md)。
