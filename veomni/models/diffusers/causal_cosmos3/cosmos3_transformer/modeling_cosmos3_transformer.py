# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Native Cosmos3 video/action network; no dataset or Cosmos runtime dependency."""

from dataclasses import dataclass
from fnmatch import fnmatchcase
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from veomni.models.checkpoint.convert import ConvertedCheckpointTensor
from veomni.utils import logging

from ..cosmos3_core.attention import CausalLayout, prepare_attention
from ..cosmos3_core.flow_matching import TrainTimeWeight, compute_flow_matching_loss
from ..cosmos3_core.layers import Cosmos3DecoderLayer, DomainLinear, RMSNorm, TimeEmbedder, rotary_tables
from ..cosmos3_core.patching import unpatchify_video
from .configuration_cosmos3_transformer import Cosmos3Config


logger = logging.get_logger(__name__)


@dataclass
class Cosmos3Output(ModelOutput):
    """Predictions in modality payload order, including clean/condition positions.

    Targets are optional; training returns a video/action loss dictionary.
    State tokens are inputs only. Text logits are optional to avoid a large
    vocabulary projection during video/action training.
    """

    loss: dict[str, torch.Tensor] | None = None
    video: torch.Tensor | None = None
    action: torch.Tensor | None = None
    text_logits: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None


_ACTION_COPY_EXACT = {
    "norm_moe_action.weight": "norm_moe_gen.weight",
    "action_time_embedder.linear_1.weight": "time_embedder.linear_1.weight",
    "action_time_embedder.linear_1.bias": "time_embedder.linear_1.bias",
    "action_time_embedder.linear_2.weight": "time_embedder.linear_2.weight",
    "action_time_embedder.linear_2.bias": "time_embedder.linear_2.bias",
}

_ACTION_COPY_LAYER_PREFIXES = (
    ("input_layernorm_moe_action.", "input_layernorm_moe_gen."),
    ("post_attention_layernorm_moe_action.", "post_attention_layernorm_moe_gen."),
    ("mlp_moe_action.", "mlp_moe_gen."),
    ("self_attn.action_q_proj.", "self_attn.add_q_proj."),
    ("self_attn.action_k_proj.", "self_attn.add_k_proj."),
    ("self_attn.action_v_proj.", "self_attn.add_v_proj."),
    ("self_attn.to_action_out.", "self_attn.to_add_out."),
    ("self_attn.norm_action_q.", "self_attn.norm_added_q."),
    ("self_attn.norm_action_k.", "self_attn.norm_added_k."),
)


def _action_from_video_gen_source(name: str) -> str | None:
    if name in _ACTION_COPY_EXACT:
        return _ACTION_COPY_EXACT[name]
    if name.startswith("layers."):
        _, rest = name.split(".", 1)
        layer_idx, _, suffix = rest.partition(".")
        for dst_prefix, src_prefix in _ACTION_COPY_LAYER_PREFIXES:
            if suffix.startswith(dst_prefix):
                return f"layers.{layer_idx}.{src_prefix}{suffix[len(dst_prefix) :]}"
    return None


class _WeightAudit:
    """按本次配置筛选并校验参数；缺失参数默认补初始化，也可显式限制范围。"""

    def __init__(self, model):
        self.model = model
        self.expected = {name: tuple(value.shape) for name, value in model.named_parameters()}
        self.loaded, self.skipped = set(), set()
        self._source_to_action_targets: dict[str, list[str]] = {}
        self._copy_cache: dict[str, torch.Tensor] = {}
        if model.config.has_action_expert and model.config.action_expert_init == "copy_video_gen":
            for target in self.expected:
                source = _action_from_video_gen_source(target)
                if source is not None and source in self.expected:
                    self._source_to_action_targets.setdefault(source, []).append(target)
        policy = model.config.weight_loading
        fields = {"skip_patterns", "initialize_missing_patterns"}
        if not isinstance(policy, dict) or set(policy) - fields:
            raise ValueError(f"weight_loading must be a mapping with only {sorted(fields)}")
        for key, patterns in policy.items():
            if not isinstance(patterns, (list, tuple)) or any(not isinstance(p, str) or not p for p in patterns):
                raise ValueError(f"weight_loading.{key} must be a list of nonempty string patterns")
        self.skip_patterns = tuple(policy.get("skip_patterns", ()))
        # 不配置时自动初始化全部缺失参数；显式空列表则要求参数齐全。
        self.initialize_missing_patterns = (
            tuple(policy["initialize_missing_patterns"]) if "initialize_missing_patterns" in policy else None
        )
        # 规则只控制这一次加载；保留调用方训练配置，避免修改传入的字典。
        model.config.weight_loading = {}

    def can_handle(self, name):
        return True

    def should_skip_without_loading(self, name):
        """在读取 Tensor 前匹配参数全名；规则支持 *、? 等 glob 通配符。"""
        return any(fnmatchcase(name, pattern) for pattern in self.skip_patterns)

    def record_skip_without_loading(self, name):
        """保留跳过记录，供最终加载报告和重复参数检查使用。"""
        if not self.should_skip_without_loading(name):
            raise ValueError(f"Cosmos3 checkpoint parameter is not configured to skip: {name}")
        if name in self.loaded or name in self.skipped:
            raise ValueError(f"Duplicate Cosmos3 weight: {name}")
        self.skipped.add(name)

    def convert(self, name, tensor):
        # 同时兼容直接调用 convert 的路径，常规流式加载会在读取前跳过。
        if self.should_skip_without_loading(name):
            self.record_skip_without_loading(name)
            return None
        if name not in self.expected:
            raise ValueError(f"Unexpected Cosmos3 weight: {name}; use the transformer component directory")
        if tuple(tensor.shape) != self.expected[name]:
            raise ValueError(
                f"Shape mismatch for {name}: checkpoint {tuple(tensor.shape)}, model {self.expected[name]}"
            )
        if name in self.loaded:
            raise ValueError(f"Duplicate Cosmos3 weight: {name}")
        self.loaded.add(name)
        if name in self._source_to_action_targets:
            cached = tensor.detach().cpu().clone()
            for target in self._source_to_action_targets[name]:
                self._copy_cache[target] = cached
        return ConvertedCheckpointTensor(name, tensor)

    def finalize(self):
        missing = set(self.expected) - self.loaded
        copied_candidates = {name for name in missing if name in self._copy_cache}
        unloaded_missing = missing - copied_candidates
        if self.initialize_missing_patterns is not None:
            allowed = {
                name
                for name in unloaded_missing
                if any(fnmatchcase(name, pattern) for pattern in self.initialize_missing_patterns)
            }
            if unloaded_missing - allowed:
                raise ValueError(f"Missing Cosmos3 weights: {sorted(unloaded_missing - allowed)}")
        self.model.weight_loading_report = {
            "mode": "partial" if self.skip_patterns or self.initialize_missing_patterns or missing else "complete",
            "loaded_count": len(self.loaded),
            "copied_from_video_gen": sorted(copied_candidates),
            "initialized": sorted(unloaded_missing),
            "skipped": sorted(self.skipped),
        }
        initialized = []
        ha = (
            self.model.config.action_hidden_size
            if self.model.config.has_action_expert
            else self.model.config.hidden_size
        )
        for name in sorted(missing):
            parameter = self.model.get_parameter(name)
            if name in self._copy_cache:
                tensor = self._copy_cache.pop(name).to(dtype=parameter.dtype)
                initialized.append(ConvertedCheckpointTensor(name, tensor))
                continue
            tensor = torch.empty(self.expected[name], dtype=parameter.dtype, device="cpu")
            module_name, _, local_name = name.rpartition(".")
            module = self.model.get_submodule(module_name)
            projection = getattr(self.model, name.split(".")[0])
            if isinstance(projection, DomainLinear):
                if module is projection.bias:
                    nn.init.zeros_(tensor)
                else:
                    # 原 Cosmos3VFMNetwork 对 domain 权重同样使用 ±3σ 截断。
                    std = projection.input_size**-0.5
                    nn.init.trunc_normal_(tensor, std=std, a=-3 * std, b=3 * std)
            elif local_name == "bias":
                nn.init.zeros_(tensor)
            elif name in (
                "proj_in.weight",
                "proj_out.weight",
                "time_embedder.linear_1.weight",
                "time_embedder.linear_2.weight",
                "action_time_embedder.linear_1.weight",
                "action_time_embedder.linear_2.weight",
                "action_proj_in.weight",
                "action_proj_out.weight",
                "state_proj_in.weight",
            ):
                # 视频、时间和 shared action/state 投影均按各自输入宽度缩放。
                std = module.in_features**-0.5
                nn.init.trunc_normal_(tensor, std=std, a=-3 * std, b=3 * std)
            elif name == "action_modality_embed":
                std = ha**-0.5
                nn.init.trunc_normal_(tensor, std=std, a=-3 * std, b=3 * std)
            elif name == "state_modality_embed":
                nn.init.normal_(tensor, std=ha**-0.5)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(tensor)
            else:
                # 原 reasoner 的其余 Linear/Embedding 沿用 HF 的初始化规则。
                nn.init.normal_(tensor, std=self.model.config.initializer_range or 0.02)
            initialized.append(ConvertedCheckpointTensor(name, tensor))
        self._copy_cache.clear()
        if copied_candidates:
            logger.info_rank0(
                "Initialized %d independent Action GEN parameter(s) by copying Video GEN checkpoint weights.",
                len(copied_candidates),
            )
        if unloaded_missing:
            missing_modules = sorted({name.rpartition(".")[0] or "<root>" for name in unloaded_missing})
            logger.warning_rank0(
                "Initialized %d missing Cosmos3 parameter(s) using model initialization rules. "
                "These parameters were not loaded from the checkpoint.\n"
                "Affected modules: %s\nMissing parameters (name, shape):\n%s",
                len(unloaded_missing),
                ", ".join(missing_modules),
                "\n".join(f"  - {name}: {self.expected[name]}" for name in sorted(unloaded_missing)),
            )
        return initialized


class Cosmos3Model(PreTrainedModel):
    config_class = Cosmos3Config
    base_model_prefix = ""
    # This DiT uses non-reentrant checkpointing; frozen text embeddings do not
    # need HF's input_ids hook that forces their outputs to require gradients.
    main_input_name = "video_tokens"
    _no_split_modules = ["Cosmos3DecoderLayer"]
    supports_gradient_checkpointing = True
    _create_checkpoint_tensor_converter = staticmethod(_WeightAudit)

    def __init__(self, config):
        super().__init__(config)
        h = config.hidden_size
        ha = config.action_hidden_size if config.has_action_expert else h
        self.embed_tokens = nn.Embedding(config.vocab_size, h)
        self.layers = nn.ModuleList(
            Cosmos3DecoderLayer(config, has_action_expert=config.has_action_expert_at_layer(i))
            for i in range(config.num_hidden_layers)
        )
        self.norm, self.norm_moe_gen = RMSNorm(h, config), RMSNorm(h, config)
        if config.has_action_expert:
            self.norm_moe_action = RMSNorm(ha, config)
            self.action_time_embedder = TimeEmbedder(ha)
        self.lm_head = nn.Linear(h, config.vocab_size, bias=False)
        self.proj_in, self.proj_out = nn.Linear(config.patch_dim, h), nn.Linear(h, config.patch_dim)
        self.time_embedder = TimeEmbedder(h)
        if config.action_interface != "none":
            self.action_modality_embed = nn.Parameter(torch.empty(ha))
            if config.action_interface == "domain":
                self.action_proj_in = DomainLinear(config.action_dim, ha, config.num_embodiment_domains)
                self.action_proj_out = DomainLinear(ha, config.action_dim, config.num_embodiment_domains)
            else:
                self.action_proj_in, self.action_proj_out = (
                    nn.Linear(config.action_dim, ha),
                    nn.Linear(ha, config.action_dim),
                )
        if config.state_dim:
            self.state_proj_in = nn.Linear(config.state_dim, ha)
            self.state_modality_embed = nn.Parameter(torch.empty(ha))
        self.gradient_checkpointing = False
        self.weight_loading_report = None
        self.post_init()

    def freeze_model(self):
        """Select the source action recipe's GEN parameters before FSDP wrapping."""
        if not self.config.train_generation_only:
            return
        selected = (
            "moe_gen",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
            "norm_added_",
            "k_norm_und_for_gen",
            "time_embedder",
            "proj_in",
            "proj_out",
            "moe_action",
            "action_q_proj",
            "action_k_proj",
            "action_v_proj",
            "to_action_out",
            "norm_action_",
            "action_time_embedder",
            "action_proj_in",
            "action_proj_out",
            "state_proj_in",
            "action_modality_embed",
            "state_modality_embed",
        )
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(any(key in name for key in selected))

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, DomainLinear):
            nn.init.normal_(module.fc.weight, std=module.input_size**-0.5)
            nn.init.zeros_(module.bias.weight)
        elif isinstance(module, Cosmos3Model):
            std = (
                self.config.action_hidden_size if self.config.has_action_expert else self.config.hidden_size
            ) ** -0.5
            if hasattr(module, "action_modality_embed"):
                nn.init.trunc_normal_(module.action_modality_embed, std=std, a=-3 * std, b=3 * std)
            if hasattr(module, "state_modality_embed"):
                nn.init.normal_(module.state_modality_embed, std=std)
            # Match the new shared causal heads' source initialization.
            for name in ("action_proj_in", "action_proj_out", "state_proj_in"):
                projection = getattr(module, name, None)
                if isinstance(projection, nn.Linear):
                    std = projection.in_features**-0.5
                    nn.init.trunc_normal_(projection.weight, std=std, a=-3 * std, b=3 * std)
                    nn.init.zeros_(projection.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        video_tokens: torch.Tensor,
        video_timesteps: torch.Tensor,
        position_ids: torch.Tensor,
        layout: CausalLayout,
        action_tokens: torch.Tensor | None = None,
        action_timesteps: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        action_domains: torch.Tensor | None = None,
        state_tokens: torch.Tensor | None = None,
        state_mask: torch.Tensor | None = None,
        attention_backend: str = "dense",
        output_text_logits: bool = False,
        output_hidden_states: bool = False,
        targets: dict | None = None,
    ) -> Cosmos3Output:
        """Forward prepatchified VAE latents and optional action/state payloads.

        Timesteps use the source 0..1000 convention. Clean/condition/state
        positions receive no time embedding; position_ids [3,N] already include FPS and
        modality offsets. Construct clean/target copies outside the network,
        without detaching them inside the trainable backbone.
        """
        n = len(layout.sample_ids)
        if position_ids.shape != (3, n):
            raise ValueError("position_ids must be [3, packed_length]")
        plan = prepare_attention(
            layout,
            video_tokens.device,
            attention_backend,
            separate_action_expert=self.config.has_action_expert,
            need_video_only_plan=(
                self.config.has_action_expert and len(self.config.action_layer_indices) < self.config.num_hidden_layers
            ),
        )
        ti, vi, ai, si = plan.modality_indexes
        if (
            input_ids.shape != (len(ti),)
            or video_tokens.shape != (len(vi), self.config.patch_dim)
            or video_timesteps.shape != (len(vi),)
        ):
            raise ValueError("Text/video payload shapes do not match the layout/config")
        for label, indexes, payload, mask, width in (
            ("action", ai, action_tokens, action_mask, self.config.action_dim),
            ("state", si, state_tokens, state_mask, self.config.state_dim),
        ):
            if len(indexes) and (
                payload is None
                or payload.shape != (len(indexes), width)
                or mask is None
                or mask.shape != payload.shape
                or mask.dtype != torch.bool
            ):
                raise ValueError(f"{label} tokens and a boolean valid-dimension mask must match the layout/config")
            if not len(indexes) and payload is not None:
                raise ValueError(f"{label} payload supplied without corresponding layout entries")
        if len(ai) and (
            self.config.action_interface == "none" or action_timesteps is None or action_timesteps.shape != (len(ai),)
        ):
            raise ValueError("Action payload requires an enabled interface and one timestep per action")
        if len(si) and not self.config.state_dim:
            raise ValueError("State payload requires state_dim > 0")
        if (
            len(ai)
            and self.config.action_interface == "domain"
            and (action_domains is None or action_domains.shape != (len(ai),))
        ):
            raise ValueError("Domain action projections require one domain ID per action token")
        roles = torch.tensor(layout.roles, device=video_tokens.device)

        def time_embedding(times, indexes, embedder):
            # Match the source: only targets receive time conditioning, even at t=0.
            is_target = roles[indexes] == 1
            times = times.masked_fill(~is_target, 0)
            embeddings = embedder(times * self.config.timestep_scale)
            return embeddings.masked_fill(~is_target[:, None], 0)

        und = self.embed_tokens(input_ids)
        video = self.proj_in(video_tokens) + time_embedding(video_timesteps, vi, self.time_embedder)

        if not self.config.has_action_expert:
            # GEN rows retain their original packed order, independently of UND.
            video_rows, action_rows, state_rows = (
                torch.searchsorted(plan.gen_indexes, indexes) for indexes in (vi, ai, si)
            )
            gen = video.new_zeros(len(plan.gen_indexes), self.config.hidden_size).index_copy(0, video_rows, video)
            if len(ai):
                action = action_tokens.masked_fill(~action_mask, 0)
                action = (
                    self.action_proj_in(action, action_domains)
                    if self.config.action_interface == "domain"
                    else self.action_proj_in(action)
                )
                action = action + self.action_modality_embed + time_embedding(action_timesteps, ai, self.time_embedder)
                gen = gen.index_copy(0, action_rows, action)
            if len(si):
                state = self.state_proj_in(state_tokens.masked_fill(~state_mask, 0)) + self.state_modality_embed
                gen = gen.index_copy(0, state_rows, state)
            cos, sin = rotary_tables(position_ids, self.config, gen.dtype)
            tables = ((cos[ti], sin[ti]), (cos[plan.gen_indexes], sin[plan.gen_indexes]))
            for layer in self.layers:
                if self.gradient_checkpointing and self.training:
                    und, gen = checkpoint(layer, und, gen, tables, plan, use_reentrant=False)
                else:
                    und, gen = layer(und, gen, tables, plan)
            und, gen = self.norm(und), self.norm_moe_gen(gen)
            action_prediction = None
            if len(ai):
                action_prediction = (
                    self.action_proj_out(gen[action_rows], action_domains)
                    if self.config.action_interface == "domain"
                    else self.action_proj_out(gen[action_rows])
                )
                action_prediction = action_prediction.masked_fill(~action_mask, 0)
            normalized = None
            if output_hidden_states:
                normalized = (
                    gen.new_zeros(n, self.config.hidden_size)
                    .index_copy(0, ti, und)
                    .index_copy(0, plan.gen_indexes, gen)
                )
            video_prediction = self.proj_out(gen[video_rows])
        else:
            asi = plan.action_state_indexes
            action_rows, state_rows = torch.searchsorted(asi, ai), torch.searchsorted(asi, si)
            vid = video
            act = vid.new_zeros(len(asi), self.config.action_hidden_size)
            if len(ai):
                action = action_tokens.masked_fill(~action_mask, 0)
                action = (
                    self.action_proj_in(action, action_domains)
                    if self.config.action_interface == "domain"
                    else self.action_proj_in(action)
                )
                action = (
                    action
                    + self.action_modality_embed
                    + time_embedding(action_timesteps, ai, self.action_time_embedder)
                )
                act = act.index_copy(0, action_rows, action)
            if len(si):
                state = self.state_proj_in(state_tokens.masked_fill(~state_mask, 0)) + self.state_modality_embed
                act = act.index_copy(0, state_rows, state)
            cos, sin = rotary_tables(position_ids, self.config, vid.dtype)
            tables = ((cos[ti], sin[ti]), (cos[vi], sin[vi]), (cos[asi], sin[asi]))
            for layer in self.layers:
                if self.gradient_checkpointing and self.training:
                    und, vid, act = checkpoint(layer, und, vid, tables, plan, act, use_reentrant=False)
                else:
                    und, vid, act = layer(und, vid, tables, plan, act)
            und, vid, act = self.norm(und), self.norm_moe_gen(vid), self.norm_moe_action(act)
            action_prediction = None
            if len(ai):
                action_prediction = (
                    self.action_proj_out(act[action_rows], action_domains)
                    if self.config.action_interface == "domain"
                    else self.action_proj_out(act[action_rows])
                )
                action_prediction = action_prediction.masked_fill(~action_mask, 0)
            normalized = None
            if output_hidden_states:
                if self.config.action_hidden_size != self.config.hidden_size:
                    raise ValueError("output_hidden_states requires action_hidden_size == hidden_size")
                normalized = (
                    vid.new_zeros(n, self.config.hidden_size)
                    .index_copy(0, ti, und)
                    .index_copy(0, vi, vid)
                    .index_copy(0, asi, act)
                )
            video_prediction = self.proj_out(vid)

        outputs = Cosmos3Output(
            video=video_prediction,
            action=action_prediction,
            text_logits=self.lm_head(und) if output_text_logits else None,
            last_hidden_state=normalized,
        )
        if targets is not None:
            outputs["loss"] = self.loss(outputs, targets)
        return outputs

    def loss(self, outputs, targets):
        """用 packing 登记的模态输出切片计算 FP32 video/action loss。

        视频预测和 patch 监督 mask 一起还原到原始空间尺寸，排除 patch padding；
        动作直接保留 [A,D]。只转换已有 mask 的表示，不重算条件、有效帧或有效维度规则。
        仅存在 action target 时处理动作监督；纯视频只返回 video_loss。
        每个样本按有效元素数归一化，再对 pack 内样本平均；全条件样本贡献零但仍计数。
        本层不做 microbatch/DP 缩放，也不修改预测或切断其梯度。
        """
        has_action = "action" in targets
        predictions = {"video": [], "action": []}
        condition_masks = {"video": [], "action": []}
        for span, target_video in zip(targets["spans"], targets["video"], strict=True):
            if span.current_video_rows is None or (
                has_action and span.action_rows is None and span.action.start != span.action.stop
            ):
                raise ValueError("Loss requires modality output rows registered by pack_model_inputs")
            shape = tuple(target_video.shape)
            predictions["video"].append(
                unpatchify_video(outputs.video[span.current_video_rows], shape, self.config.patch_size).float()
            )
            # 一维 patch mask 广播到 patch 内的空间点，再复用同一还原/裁剪逻辑。
            # 这样空间补齐不会扩大有效元素分母，也支持后续按空间 patch 屏蔽。
            video_mask = targets["loss_masks"]["video_loss_mask"][span.current_video_rows]
            video_mask = unpatchify_video(
                video_mask[:, None].expand(-1, self.config.patch_size**2),
                (1, *shape[1:]),
                self.config.patch_size,
            ).squeeze(0)
            # 原 loss 接口使用 1=排除；当前 packing 使用 True=监督，仅在这里反转一次。
            condition_masks["video"].append((~video_mask).float())
            if has_action and span.action_rows is not None:
                if outputs.action is None:
                    raise ValueError("Action targets require action predictions")
                predictions["action"].append(outputs.action[span.action_rows].float())
                action_mask = targets["loss_masks"]["action_loss_mask"][span.action_rows]
                condition_masks["action"].append((~action_mask).float())

        losses = {}
        for name, weight in (("video", self.config.video_loss_weight), ("action", self.config.action_loss_weight)):
            if name not in targets:
                continue
            if len(predictions[name]) != len(targets[name]):
                raise ValueError("Target count must match supervised modality spans")
            value, per_sample = compute_flow_matching_loss(
                predictions[name],
                targets[name],
                condition_masks[name],
                torch.nn.utils.rnn.pad_sequence(targets[name + "_times"], batch_first=True),
                has_valid_tokens=True,
                rectified_flow=SimpleNamespace(train_time_weight=TrainTimeWeight(None, "uniform")),
                tensor_kwargs_fp32={"device": outputs.video.device, "dtype": torch.float32},
                normalize_by_active=True,
            )
            if "sources" in targets:
                outputs[name + "_per_sample"] = per_sample.detach()
            losses[name + "_loss"] = value * weight
        return losses
