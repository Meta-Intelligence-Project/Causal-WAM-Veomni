# SPDX-License-Identifier: OpenMDW-1.1
"""Session-owned Observation KV cache for live observations and offline measured replay."""

import math
from dataclasses import dataclass

import torch

from . import mrope
from .attention import _compressed_causal_mask, sdpa
from .layers import rotary_tables
from .patching import patchify_video, unpatchify_video


def compile_generation_layers(model):
    """Attach dynamic-shape torch.compile helpers for generation pre/post-attention on CUDA."""
    for layer in model.layers:
        attn = layer.self_attn

        def _pre(gen, cos, sin, _ln=layer.input_layernorm_moe_gen, _proj=attn.project_generation):
            return _proj(_ln(gen), (cos, sin))

        def _post(
            gen,
            output,
            _out=attn.to_add_out,
            _ln2=layer.post_attention_layernorm_moe_gen,
            _mlp=layer.mlp_moe_gen,
        ):
            gen = gen + _out(output.flatten(1))
            return gen + _mlp(_ln2(gen))

        layer._compiled_gen_pre = torch.compile(_pre, dynamic=True)
        layer._compiled_gen_post = torch.compile(_post, dynamic=True)


def _run_gen_pre(layer, gen, tables):
    compiled = getattr(layer, "_compiled_gen_pre", None)
    if compiled is not None:
        return compiled(gen, tables[0], tables[1])
    return layer.self_attn.project_generation(layer.input_layernorm_moe_gen(gen), tables)


def _run_gen_post(layer, gen, output):
    compiled = getattr(layer, "_compiled_gen_post", None)
    if compiled is not None:
        return compiled(gen, output)
    gen = gen + layer.self_attn.to_add_out(output.flatten(1))
    return gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))


def residual_refresh_steps(full_steps, steps):
    """Resolve a refresh count or explicit indices without changing solver updates."""
    if isinstance(full_steps, (list, tuple)):
        refresh_steps = full_steps
        if (
            type(steps) is not int
            or steps < 1
            or not refresh_steps
            or any(type(index) is not int for index in refresh_steps)
            or refresh_steps[0] != 0
            or any(index < 0 or index >= steps for index in refresh_steps)
            or any(a >= b for a, b in zip(refresh_steps, refresh_steps[1:]))
        ):
            raise ValueError(
                "Residual reuse refresh steps must be increasing unique integers starting at 0 within solver steps"
            )
        return tuple(refresh_steps)
    if full_steps is None:
        return ()
    if type(steps) is not int or type(full_steps) is not int or not 1 <= full_steps <= steps:
        raise ValueError("Residual reuse refresh count must be an integer in [1, solver steps]")
    if full_steps == 4 and steps == 10:
        return (0, 3, 6, 9)
    return tuple(i * steps // full_steps for i in range(full_steps))


@dataclass
class ResidualCache:
    """Owned by one sample_block call; FP32 residual before final GEN norm."""

    residual: torch.Tensor | None = None
    signature: tuple | None = None

    def update(self, before, after, owner, layout):
        self.residual = (after.float() - before.float()).detach()
        self.signature = (id(owner), layout, before.shape, before.dtype, before.device)

    def apply(self, current, owner, layout):
        if self.residual is None or self.signature != (
            id(owner),
            layout,
            current.shape,
            current.dtype,
            current.device,
        ):
            raise ValueError("Residual cache is empty or does not match this block layout/model/precision")
        return (current.float() + self.residual).to(current.dtype)

    def run(self, current, forward, *, refresh, owner, layout):
        """Run the decoder normally, refresh its residual, or reuse the previous one."""
        if refresh is False:
            return self.apply(current, owner, layout)
        output = forward(current)
        if refresh:
            self.update(current, output, owner, layout)
        return output


@dataclass
class LayerKV:
    text_k: torch.Tensor
    text_v: torch.Tensor
    video_k: torch.Tensor
    video_v: torch.Tensor


class ObservationKVCache:
    """Own immutable text/geometry and measured KV, independently of predictions.

    Initialization consumes exactly one real latent and no prediction sample.
    Updates append complete measured blocks. Each predict call supplies noisy
    targets, the current measured state and masks without retaining them.
    """

    def __init__(
        self,
        model,
        initial_latent,
        *,
        text_ids,
        block_size,
        actions_per_block,
        history,
        conditioning_fps,
        conditioning_fps_action,
        attention_backend="grouped",
        position_options=None,
    ):
        self.model = model
        self.check_inference()
        if model.config.action_interface != "shared":
            raise ValueError("Observation KV cache requires shared action projections")
        if initial_latent.ndim != 4 or initial_latent.shape[1] != 1 or min(initial_latent.shape) < 1:
            raise ValueError("Online cache initialization requires exactly one real latent [C,1,H,W]")
        if initial_latent.shape[0] != model.config.latent_channels or not initial_latent.is_floating_point():
            raise ValueError("Initial latent must have floating-point model latent channels")
        if initial_latent.device != next(model.parameters()).device:
            raise ValueError("Initial latent must be on the model device")
        if any(type(value) is not int or value < 1 for value in (block_size, actions_per_block, history)):
            raise ValueError("Cache block size, actions per block and history must be positive integers")
        if actions_per_block % block_size:
            raise ValueError("Cache requires a whole number of actions per latent")
        if text_ids.ndim != 1 or not text_ids.numel() or text_ids.dtype != torch.long:
            raise ValueError("Cache text IDs must be a nonempty one-dimensional long tensor")
        if attention_backend not in ("dense", "grouped", "npu_tnd"):
            raise ValueError("Unknown cached attention backend")
        if attention_backend == "npu_tnd" and initial_latent.device.type != "npu":
            raise ValueError("npu_tnd requires an Ascend NPU")
        self.backend = attention_backend
        self.position_options = dict(position_options or {})
        if self.position_options.keys() - {"base_fps", "temporal_compression", "temporal_modality_margin"}:
            raise ValueError("Unknown cache position options")
        self.base_fps = self.position_options.get("base_fps", 24.0)
        self.temporal_compression = self.position_options.get("temporal_compression", 4)
        margin = self.position_options.get("temporal_modality_margin", 15000)
        if any(
            not math.isfinite(value) or value <= 0
            for value in (
                conditioning_fps,
                conditioning_fps_action,
                self.base_fps,
                self.temporal_compression,
            )
        ) or not math.isfinite(margin):
            raise ValueError("Cache FPS/temporal compression must be finite and positive, with finite position margin")
        self.block_size = block_size
        self.actions_per_block = actions_per_block
        self.history = history
        self.conditioning_fps = conditioning_fps
        self.conditioning_fps_action = conditioning_fps_action
        self.dtype = next(model.parameters()).dtype
        self.device = initial_latent.device
        self.frame_shape = (initial_latent.shape[0], *initial_latent.shape[2:])
        self.patch_size = model.config.patch_size
        self.grid_height = (initial_latent.shape[2] + self.patch_size - 1) // self.patch_size
        self.grid_width = (initial_latent.shape[3] + self.patch_size - 1) // self.patch_size
        self.patches = self.grid_height * self.grid_width
        self.text_ids = text_ids.detach().cpu().clone()
        self.position_offset = len(self.text_ids) + margin
        self.layers = []
        self.next_frame = 0
        self.frame_ids = ()
        self.revision = 0
        self._prefill_text()
        self._append_clean(
            patchify_video(initial_latent, self.patch_size).to(self.dtype),
            self._video_positions(0, 1),
            (0,),
        )
        self.prediction_tables = self._prediction_tables(0)

    def validate_branch(self, model, sample, *, attention_backend, position_options, text_ids, mode="policy"):
        """Validate current prediction metadata without binding or retaining a sample."""
        if mode != "policy":
            raise ValueError("Observation cache supports policy only")
        if self.model is not model:
            raise ValueError("A Observation KV cache cannot be reused across models")
        ids = sample["text_token_ids"] if text_ids is None else text_ids
        if (
            self.backend != attention_backend
            or self.position_options != dict(position_options or {})
            or not torch.equal(self.text_ids, ids.detach().cpu())
        ):
            raise ValueError("A Observation KV cache requires unchanged text, position options and attention backend")
        if tuple(sample["action"].shape) != (self.actions_per_block, model.config.action_dim):
            raise ValueError("Prediction action must match the configured block")
        if tuple(sample["states"].shape) != (1, model.config.state_dim):
            raise ValueError("Prediction requires one current measured state")
        for name, width in (("action_mask", model.config.action_dim), ("state_mask", model.config.state_dim)):
            mask = sample[name]
            if mask.dtype != torch.bool or tuple(mask.shape) != (width,):
                raise ValueError("Prediction masks must be one-dimensional boolean valid-feature masks")
        video = sample["video_latents"]
        expected_shape = (self.frame_shape[0], 1 + self.block_size, *self.frame_shape[1:])
        expected_action_frames = tuple(
            1 + i // (self.actions_per_block // self.block_size) for i in range(self.actions_per_block)
        )
        action_cond = list(sample["condition_frame_indexes_action"])
        valid_action_prefix = (
            len(action_cond) < self.actions_per_block
            and all(type(idx) is int for idx in action_cond)
            and action_cond == list(range(len(action_cond)))
        )
        if (
            sample.get("mode") != mode
            or list(sample["condition_frame_indexes_vision"]) != [0]
            or not valid_action_prefix
            or tuple(video.shape) != expected_shape
            or video.device != self.device
            or sample["block_size"] != self.block_size
            or sample["history_blocks"] != self.history
            or sample["conditioning_fps"] != self.conditioning_fps
            or sample["conditioning_fps_action"] != self.conditioning_fps_action
            or tuple(int(frame) for frame in sample["action_frame_ids"]) != expected_action_frames
            or list(sample["state_latent_indexes"]) != [0]
            or sample.get("cache_revision") != self.revision
        ):
            raise ValueError(
                "Observation KV cache prediction requires matching geometry, task conditions and current revision"
            )

    def check_inference(self):
        """Validate the shared execution contract for history and condition caches."""
        if self.model.training or torch.is_grad_enabled():
            raise RuntimeError("Observation KV cache requires eval() and no_grad()")
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
            raise RuntimeError("Observation KV cache supports single-process inference only")

    def attend(self, q, k, v, *, causal=False):
        """Shared inference attention primitive; preserves backend and Q/K normalization."""
        if self.backend != "npu_tnd":
            return sdpa(q, k, v, causal=causal)
        import torch_npu

        return torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            head_num=q.shape[1],
            input_layout="TND",
            scale=q.shape[-1] ** -0.5,
            keep_prob=1.0,
            atten_mask=_compressed_causal_mask(q.device) if causal else None,
            sparse_mode=2 if causal else 0,
            actual_seq_qlen=(len(q),),
            actual_seq_kvlen=(len(k),),
        )[0]

    def _tables(self, positions):
        return rotary_tables(positions, self.model.config, self.dtype)

    def _prefill_text(self):
        und = self.model.embed_tokens(self.text_ids.to(self.device))
        with torch.device("cpu"):
            positions, _ = mrope.get_3d_mrope_ids_text_tokens(
                len(self.text_ids), temporal_offset=0, use_float_positions=True
            )
        tables = self._tables(positions.to(self.device))
        staged = []
        for layer in self.model.layers:
            attn = layer.self_attn
            q, k, v, cross_k = attn.project_text(layer.input_layernorm(und), tables)
            output = attn.to_out(self.attend(q, k, v, causal=True).flatten(1))
            und = und + output
            und = und + layer.mlp(layer.post_attention_layernorm(und))
            staged.append(LayerKV(cross_k.detach().clone(), v.detach().clone(), k[:0].clone(), v[:0].clone()))
        self.layers = staged

    def _append_clean(self, tokens, positions, frame_ids):
        """Jointly prefill one measured block, then atomically commit all layers."""
        self.check_inference()
        gen = self.model.proj_in(tokens)
        tables = self._tables(positions)
        staged = []
        keep = self.history * self.patches
        for layer, entry in zip(self.model.layers, self.layers, strict=True):
            q, k, v = _run_gen_pre(layer, gen, tables)
            keys = torch.cat((entry.text_k, entry.video_k, k))
            values = torch.cat((entry.text_v, entry.video_v, v))
            gen = _run_gen_post(layer, gen, self.attend(q, keys, values))
            staged.append(
                LayerKV(
                    entry.text_k,
                    entry.text_v,
                    torch.cat((entry.video_k, k))[-keep:].detach().clone(),
                    torch.cat((entry.video_v, v))[-keep:].detach().clone(),
                )
            )
        # No partial layer updates survive a failed prefill.
        self.layers = staged
        self.frame_ids = (*self.frame_ids, *frame_ids)[-self.history :]
        self.next_frame = frame_ids[-1] + 1

    def predict(self, video, action, state, timestep, *, action_mask, state_mask, revision):
        """Predict velocities for explicit current targets; measured history is read-only."""
        self.check_inference()
        if revision != self.revision:
            raise ValueError("Observation KV cache prediction requires the current revision")
        expected_shape = (self.frame_shape[0], self.block_size, *self.frame_shape[1:])
        if tuple(video.shape) != expected_shape or video.device != self.device:
            raise ValueError("Prediction video must contain only the current noisy block on the model device")
        if (
            tuple(action.shape) != (self.actions_per_block, self.model.config.action_dim)
            or action.device != self.device
        ):
            raise ValueError("Prediction action must match the configured block and model device")
        if tuple(state.shape) != (1, self.model.config.state_dim):
            raise ValueError("Prediction requires one current measured state")
        for mask, width in ((action_mask, action.shape[1]), (state_mask, state.shape[1])):
            if mask.dtype != torch.bool or tuple(mask.shape) != (width,):
                raise ValueError("Prediction masks must be one-dimensional boolean valid-feature masks")
        model = self.model
        action_mask, state_mask = action_mask.to(self.device), state_mask.to(self.device)
        vt = patchify_video(video, self.patch_size).to(self.dtype)
        at = action.to(self.dtype).masked_fill(~action_mask, 0)
        st = state.to(device=self.device, dtype=self.dtype).masked_fill(~state_mask, 0)
        tv = timestep.float().expand(len(vt))
        ta = timestep.float().expand(len(at))
        gv = model.proj_in(vt) + model.time_embedder(tv * model.config.timestep_scale)
        ga = (
            model.action_proj_in(at)
            + model.action_modality_embed
            + model.time_embedder(ta * model.config.timestep_scale)
        )
        gs = model.state_proj_in(st) + model.state_modality_embed
        gen = torch.cat((gv, ga, gs))
        tables = self.prediction_tables
        for layer, entry in zip(model.layers, self.layers, strict=True):
            attn = layer.self_attn
            q, k, v = attn.project_generation(layer.input_layernorm_moe_gen(gen), tables)
            # Preserve packed key order: text, clean history, video, action, state.
            target = self.attend(
                q[:-1], torch.cat((entry.text_k, entry.video_k, k)), torch.cat((entry.text_v, entry.video_v, v))
            )
            state = self.attend(q[-1:], torch.cat((entry.text_k, k[-1:])), torch.cat((entry.text_v, v[-1:])))
            gen = gen + attn.to_add_out(torch.cat((target, state)).flatten(1))
            gen = gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))
        gen = model.norm_moe_gen(gen)
        pred_v = unpatchify_video(model.proj_out(gen[: len(vt)]), video.shape, self.patch_size)
        pred_a = model.action_proj_out(gen[len(vt) : -1]).masked_fill(~action_mask, 0)
        return pred_v, pred_a

    def update(self, measured, *, revision):
        """Append one new complete real latent block, independently of prediction inputs."""
        self.check_inference()
        if type(revision) is not int or revision != self.revision + 1:
            raise ValueError("Online cache revisions must advance by one")
        expected_shape = (self.frame_shape[0], self.block_size, *self.frame_shape[1:])
        if (
            tuple(measured.shape) != expected_shape
            or measured.device != self.device
            or not measured.is_floating_point()
        ):
            raise ValueError("Online cache requires a complete measured latent block on the model device")
        # Prepare metadata first; a failed prefill leaves tables, revision and all layers unchanged.
        tables = self._prediction_tables(revision)
        first = self.next_frame
        self._append_clean(
            patchify_video(measured, self.patch_size).to(self.dtype),
            self._video_positions(first, self.block_size),
            tuple(range(first, first + self.block_size)),
        )
        self.prediction_tables = tables
        self.revision = revision

    def _video_positions(self, start, count):
        """Use the full-pack FP32 mRoPE arithmetic for absolute latent indexes."""
        with torch.device("cpu"):
            positions, _ = mrope.get_3d_mrope_ids_vae_tokens(
                count,
                self.grid_height,
                self.grid_width,
                self.position_offset,
                fps=self.conditioning_fps,
                base_fps=self.base_fps,
                temporal_compression_factor=self.temporal_compression,
                start_frame_offset=start,
            )
        return positions.to(self.device)

    def _prediction_tables(self, revision):
        """Build target video/action/state RoPE tables once per observation revision."""
        video = self._video_positions(1 + revision * self.block_size, self.block_size)
        state = self._video_positions(revision * self.block_size, 1)[:, :1]
        with torch.device("cpu"):
            action, _ = mrope.get_3d_mrope_ids_vae_tokens(
                self.actions_per_block,
                1,
                1,
                self.position_offset,
                fps=self.conditioning_fps_action,
                base_fps=self.base_fps,
                temporal_compression_factor=1,
                base_temporal_compression_factor=self.temporal_compression,
                start_frame_offset=1 + revision * self.actions_per_block,
            )
        return self._tables(torch.cat((video, action.to(self.device), state), dim=1))


@dataclass
class PredictionKV:
    """Pass-owned packed KV; only noisy target spans are overwritten."""

    key: torch.Tensor
    value: torch.Tensor
    video_start: int
    video_stop: int
    action_start: int
    action_stop: int

    @classmethod
    def prepare(cls, entry, key, value, *, video_len, prefix_len):
        start = len(entry.text_k) + len(entry.video_k)
        total = len(key) - 1  # Exclude trailing state token.
        return cls(
            torch.cat((entry.text_k, entry.video_k, key)),
            torch.cat((entry.text_v, entry.video_v, value)),
            start,
            start + video_len,
            start + video_len + prefix_len,
            start + total,
        )

    def update(self, key, value):
        video_len = self.video_stop - self.video_start
        if self.video_stop == self.action_start:
            self.key[self.video_start : self.action_stop].copy_(key)
            self.value[self.video_start : self.action_stop].copy_(value)
        else:
            self.key[self.video_start : self.video_stop].copy_(key[:video_len])
            self.value[self.video_start : self.video_stop].copy_(value[:video_len])
            self.key[self.action_start : self.action_stop].copy_(key[video_len:])
            self.value[self.action_start : self.action_stop].copy_(value[video_len:])
        return self.key, self.value


class PolicyBlockKVCache:
    """One policy denoising pass; state, action prefix and packed KV never survive this request.

    The first step evaluates noisy targets, optional clean action prefix (role 2)
    and state (role 3) jointly with exact packed key order. Subsequent steps
    evaluate only noisy video and unconditioned target action rows.
    Measured episode history remains read-only, including on failed sampling.
    """

    def __init__(self, history, sample):
        history.check_inference()
        self.history, self.revision = history, history.revision
        self.action_mask = sample["action_mask"].to(history.device).clone()
        self.state = (
            sample["states"].to(history.device, history.dtype).masked_fill(~sample["state_mask"].to(history.device), 0)
        )
        cond_indices = list(sample["condition_frame_indexes_action"])
        self.prefix_len = len(cond_indices)
        if cond_indices != list(range(self.prefix_len)) or self.prefix_len >= history.actions_per_block:
            raise ValueError(
                "PolicyBlockKVCache requires condition_frame_indexes_action to be a contiguous prefix "
                f"[0..d-1] with d < {history.actions_per_block}, got {cond_indices}"
            )
        self.video_len = history.block_size * history.patches
        self.prefix_action = (
            sample["action"][: self.prefix_len].to(history.device, history.dtype).masked_fill(~self.action_mask, 0)
            if self.prefix_len
            else None
        )
        self.layers = []
        self.residual = ResidualCache()
        if self.prefix_len:
            v_end = self.video_len
            p_end = v_end + self.prefix_len
            self.tables = tuple(
                torch.cat((table[:v_end], table[p_end:-1]), dim=0) for table in history.prediction_tables
            )
        else:
            self.tables = tuple(table[:-1] for table in history.prediction_tables)

    def predict(self, video, action, timestep, *, residual_refresh=None):
        history = self.history
        history.check_inference()
        if history.revision != self.revision:
            raise ValueError("Policy condition cache expired after history advanced")
        model = history.model
        vt = patchify_video(video, history.patch_size).to(history.dtype)
        target_action = action[self.prefix_len :].to(history.dtype).masked_fill(~self.action_mask, 0)
        gv = model.proj_in(vt) + model.time_embedder(timestep.float().expand(len(vt)) * model.config.timestep_scale)
        ga = (
            model.action_proj_in(target_action)
            + model.action_modality_embed
            + model.time_embedder(timestep.float().expand(len(target_action)) * model.config.timestep_scale)
        )
        gen = torch.cat((gv, ga))
        gen = self.residual.run(
            gen,
            self._forward_layers,
            refresh=residual_refresh,
            owner=self,
            layout=(self.revision, self.prefix_len),
        )
        gen = model.norm_moe_gen(gen)
        pred_v = unpatchify_video(model.proj_out(gen[: len(vt)]), video.shape, history.patch_size)
        pred_target_a = model.action_proj_out(gen[len(vt) :]).masked_fill(~self.action_mask, 0)
        if self.prefix_len:
            pred_a = pred_target_a.new_zeros((history.actions_per_block, pred_target_a.shape[1]))
            pred_a[self.prefix_len :] = pred_target_a
        else:
            pred_a = pred_target_a
        return pred_v, pred_a

    def _forward_layers(self, gen):
        history = self.history
        model = history.model
        cold = not self.layers
        v_end = self.video_len
        p_len = self.prefix_len
        if cold:
            state = model.state_proj_in(self.state) + model.state_modality_embed
            if p_len:
                # Match Cosmos3Model.forward: only role-1 targets receive time_embedder, never role-2 conditions.
                prefix = model.action_proj_in(self.prefix_action) + model.action_modality_embed
                gen = torch.cat((gen[:v_end], prefix, gen[v_end:], state))
            else:
                gen = torch.cat((gen, state))
        tables = history.prediction_tables if cold else self.tables
        staged = []
        for index, (layer, entry) in enumerate(zip(model.layers, history.layers, strict=True)):
            q, k, v = _run_gen_pre(layer, gen, tables)
            if cold:
                packed = PredictionKV.prepare(entry, k, v, video_len=v_end, prefix_len=p_len)
                if p_len:
                    p_end = v_end + p_len
                    q_target = torch.cat((q[:v_end], q[p_end:-1]))
                    target_out = history.attend(q_target, packed.key, packed.value)
                    # Role 2 (conditioned action prefix) attends only to text, clean history, role 2 and state.
                    prefix_k = torch.cat((entry.text_k, entry.video_k, k[v_end:p_end], k[-1:]))
                    prefix_v = torch.cat((entry.text_v, entry.video_v, v[v_end:p_end], v[-1:]))
                    prefix_out = history.attend(q[v_end:p_end], prefix_k, prefix_v)
                    state_out = history.attend(
                        q[-1:], torch.cat((entry.text_k, k[-1:])), torch.cat((entry.text_v, v[-1:]))
                    )
                    output = torch.cat((target_out[:v_end], prefix_out, target_out[v_end:], state_out))
                else:
                    target = history.attend(q[:-1], packed.key, packed.value)
                    state = history.attend(
                        q[-1:], torch.cat((entry.text_k, k[-1:])), torch.cat((entry.text_v, v[-1:]))
                    )
                    output = torch.cat((target, state))
                staged.append(packed)
            else:
                key, value = self.layers[index].update(k, v)
                output = history.attend(q, key, value)
            gen = _run_gen_post(layer, gen, output)
        if cold:
            self.layers = staged
            gen = torch.cat((gen[:v_end], gen[v_end + p_len : -1])) if p_len else gen[:-1]
        return gen
