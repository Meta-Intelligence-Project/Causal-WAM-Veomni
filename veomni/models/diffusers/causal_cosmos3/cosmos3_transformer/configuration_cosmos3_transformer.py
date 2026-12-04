# SPDX-License-Identifier: OpenMDW-1.1
"""Native Cosmos3 network configuration."""

from transformers import PretrainedConfig


_ACTION_EXPERT_OVERRIDE_FIELDS = (
    "action_hidden_size",
    "action_intermediate_size",
    "action_num_attention_heads",
    "action_layer_stride",
    "action_include_last_layer",
    "action_expert_init",
)


class Cosmos3Config(PretrainedConfig):
    model_type = "cosmos3"
    condition_model_type = "causal_cosmos3_condition"

    def __init__(
        self,
        variant="edge",
        vocab_size=131072,
        hidden_size=2048,
        intermediate_size=9216,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="relu2",
        attention_bias=False,
        rms_norm_eps=1e-5,
        qk_norm_for_text=False,
        use_und_k_norm_for_gen=True,
        norm_scale_in_fp32=True,
        rope_theta=100000000.0,
        mrope_section=None,
        latent_channels=48,
        patch_size=2,
        timestep_scale=0.001,
        action_interface="domain",
        action_dim=64,
        state_dim=0,
        num_embodiment_domains=32,
        initializer_range=0.02,
        video_loss_weight=10.0,
        action_loss_weight=10.0,
        weight_loading=None,
        train_generation_only=False,
        fixed_step_sampler_config=None,
        action_expert_mode="shared",
        action_hidden_size=None,
        action_intermediate_size=None,
        action_num_attention_heads=None,
        action_layer_stride=None,
        action_include_last_layer=None,
        action_expert_init=None,
        **kwargs,
    ):
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("architectures", ["Cosmos3Model"])
        super().__init__(**kwargs)
        self.variant = variant
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm_for_text = qk_norm_for_text
        self.use_und_k_norm_for_gen = use_und_k_norm_for_gen
        self.norm_scale_in_fp32 = norm_scale_in_fp32
        self.rope_theta = rope_theta
        self.mrope_section = list(mrope_section if mrope_section is not None else [24, 20, 20])
        self.latent_channels = latent_channels
        self.patch_size = patch_size
        self.timestep_scale = timestep_scale
        self.action_interface = action_interface
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.num_embodiment_domains = num_embodiment_domains
        self.initializer_range = initializer_range
        self.video_loss_weight = video_loss_weight
        self.action_loss_weight = action_loss_weight
        self.train_generation_only = train_generation_only
        self.fixed_step_sampler_config = fixed_step_sampler_config
        # 本次加载的筛选与补初始化规则，由 _WeightAudit 消费。
        self.weight_loading = {} if weight_loading is None else weight_loading
        if (
            min(
                hidden_size,
                intermediate_size,
                num_hidden_layers,
                num_attention_heads,
                num_key_value_heads,
                head_dim,
                latent_channels,
                patch_size,
                vocab_size,
            )
            <= 0
        ):
            raise ValueError("Network dimensions must be positive")
        if num_attention_heads % num_key_value_heads or head_dim % 2:
            raise ValueError("GQA requires divisible head counts and an even head_dim")
        if len(self.mrope_section) != 3 or sum(self.mrope_section) != head_dim // 2:
            raise ValueError("mrope_section must contain three sections summing to head_dim / 2")
        if hidden_act not in ("relu2", "silu") or action_interface not in ("none", "domain", "shared"):
            raise ValueError("Supported activations: relu2/silu; action interfaces: none/domain/shared")
        if state_dim and action_interface != "shared":
            raise ValueError("Causal state projections require the shared action interface")
        if use_und_k_norm_for_gen and qk_norm_for_text:
            raise ValueError("Separate UND K normalization is only used with unnormalized text Q/K")
        self.action_expert_mode = action_expert_mode
        self.action_hidden_size = action_hidden_size
        self.action_intermediate_size = action_intermediate_size
        self.action_num_attention_heads = action_num_attention_heads
        self.action_layer_stride = action_layer_stride
        self.action_include_last_layer = action_include_last_layer
        self.action_expert_init = action_expert_init
        self._resolve_and_validate_action_expert()

    def _resolve_and_validate_action_expert(self):
        if self.action_expert_mode not in ("shared", "full", "strided"):
            raise ValueError("action_expert_mode must be shared, full, or strided")
        if self.action_expert_mode == "shared":
            return
        if self.action_interface == "none":
            raise ValueError("Independent action expert requires action_interface != 'none'")
        is_strided = self.action_expert_mode == "strided"
        if self.action_num_attention_heads is None:
            half_heads = self.num_attention_heads // 2
            if is_strided:
                self.action_num_attention_heads = (
                    half_heads
                    if half_heads >= self.num_key_value_heads and half_heads % self.num_key_value_heads == 0
                    else self.num_key_value_heads
                )
            else:
                self.action_num_attention_heads = self.num_attention_heads
        if self.action_hidden_size is None:
            self.action_hidden_size = self.hidden_size // 2 if is_strided else self.hidden_size
        if self.action_intermediate_size is None:
            self.action_intermediate_size = self.intermediate_size // 2 if is_strided else self.intermediate_size
        if self.action_layer_stride is None:
            self.action_layer_stride = 2 if is_strided else 1
        if self.action_include_last_layer is None:
            self.action_include_last_layer = True
        if self.action_expert_init is None:
            self.action_expert_init = "random" if is_strided else "copy_video_gen"
        if not isinstance(self.action_include_last_layer, bool):
            raise ValueError("action_include_last_layer must be a boolean")
        if (
            min(
                self.action_hidden_size,
                self.action_intermediate_size,
                self.action_num_attention_heads,
                self.action_layer_stride,
            )
            <= 0
        ):
            raise ValueError("Action expert dimensions and layer stride must be positive")
        if self.action_layer_stride > self.num_hidden_layers:
            raise ValueError("action_layer_stride must not exceed num_hidden_layers")
        if self.action_num_attention_heads % self.num_key_value_heads:
            raise ValueError("action_num_attention_heads must be divisible by num_key_value_heads")
        if self.action_expert_init not in ("copy_video_gen", "random"):
            raise ValueError("action_expert_init must be copy_video_gen or random")
        if self.action_expert_init == "copy_video_gen" and (
            self.action_hidden_size != self.hidden_size
            or self.action_intermediate_size != self.intermediate_size
            or self.action_num_attention_heads != self.num_attention_heads
        ):
            raise ValueError("copy_video_gen initialization requires action expert width and heads to match Video GEN")

    def update(self, config_dict):
        super().update(config_dict)
        if any(
            k in config_dict
            for k in (
                "action_expert_mode",
                "action_hidden_size",
                "action_intermediate_size",
                "action_num_attention_heads",
                "action_layer_stride",
                "action_include_last_layer",
                "action_expert_init",
                "action_interface",
                "num_hidden_layers",
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "num_key_value_heads",
            )
        ):
            if "action_expert_mode" in config_dict:
                for field in _ACTION_EXPERT_OVERRIDE_FIELDS:
                    if field not in config_dict:
                        setattr(self, field, None)
            self._resolve_and_validate_action_expert()

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return_unused_kwargs = kwargs.get("return_unused_kwargs", False)
        result = super().from_dict(config_dict, **kwargs)
        config = result[0] if return_unused_kwargs else result
        if "action_expert_mode" in kwargs:
            for field in _ACTION_EXPERT_OVERRIDE_FIELDS:
                if field not in kwargs:
                    setattr(config, field, None)
        config._resolve_and_validate_action_expert()
        return result

    def to_dict(self):
        # 导出的模型不应继承首次训练的跳过或缺失参数范围限制。
        config = super().to_dict()
        config.pop("weight_loading", None)
        return config

    @property
    def patch_dim(self):
        return self.latent_channels * self.patch_size**2

    @property
    def has_action_expert(self) -> bool:
        return self.action_expert_mode != "shared"

    def has_action_expert_at_layer(self, layer_idx: int) -> bool:
        return self.has_action_expert and (
            layer_idx % self.action_layer_stride == 0
            or (bool(self.action_include_last_layer) and layer_idx == self.num_hidden_layers - 1)
        )

    @property
    def action_layer_indices(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if self.has_action_expert_at_layer(i))
