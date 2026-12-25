# SPDX-License-Identifier: OpenMDW-1.1
"""Pipeline-owned Observation KV cache for live observations and offline measured replay."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from ..cosmos3_transformer.configuration_cosmos3_transformer import ExpertMode
from . import mrope
from .attention import _compressed_causal_mask, sdpa
from .layers import rotary_tables
from .patching import patchify_video, unpatchify_video


@dataclass
class LayerKV:
    text_k: torch.Tensor
    text_v: torch.Tensor
    video_k: torch.Tensor
    video_v: torch.Tensor


class CachedInference:
    """Maintain measured text/video KV and encode denoising inputs for one CFG branch."""

    # TND must join its auxiliary stream during NPU graph capture.
    _sync_attention = False  # 仅在录图用的缓存副本上设为 True。

    def __init__(
        self,
        model,
        frame_shape,
        *,
        text_ids,
        block_size,
        actions_per_block,
        conditioning_fps,
        conditioning_fps_action,
        attention_backend="grouped",
        position_options=None,
    ):
        self.model = model
        self.check_inference()
        if model.config.action_interface != "shared":
            raise ValueError("Observation KV cache requires shared action projections")
        if len(frame_shape) != 3 or min(frame_shape) < 1 or frame_shape[0] != model.config.latent_channels:
            raise ValueError("Cache requires model-aligned latent frame geometry [C,H,W]")
        if any(type(value) is not int or value < 1 for value in (block_size, actions_per_block)):
            raise ValueError("Cache block size and actions per block must be positive integers")
        if actions_per_block % block_size:
            raise ValueError("Cache requires a whole number of actions per latent")
        if text_ids.ndim != 1 or not text_ids.numel() or text_ids.dtype != torch.long:
            raise ValueError("Cache text IDs must be a nonempty one-dimensional long tensor")
        if attention_backend not in ("dense", "grouped", "npu_tnd"):
            raise ValueError("Unknown cached attention backend")
        if attention_backend == "npu_tnd" and next(model.parameters()).device.type != "npu":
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
        self.conditioning_fps = conditioning_fps
        self.conditioning_fps_action = conditioning_fps_action
        self.dtype = next(model.parameters()).dtype
        self.device = next(model.parameters()).device
        self.frame_shape = tuple(frame_shape)
        self.patch_size = model.config.patch_size
        self.grid_height = (frame_shape[1] + self.patch_size - 1) // self.patch_size
        self.grid_width = (frame_shape[2] + self.patch_size - 1) // self.patch_size
        self.patches = self.grid_height * self.grid_width
        self.text_ids = text_ids.detach().cpu().clone()
        self.position_offset = len(self.text_ids) + margin
        self.layers = []
        # frame_ids stay episode-global. mRoPE starts at the first retained frame.
        self.frame_ids = ()
        self._prefill_text()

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
            sync=self._sync_attention,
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

    def _prefill_video(self, gen, tables, *, reanchor=False):
        """Build the video KV for history plus one clean block without committing it."""
        staged = []
        for layer, entry in zip(self.model.layers, self.layers, strict=True):
            attn = layer.self_attn
            q, k, v = attn.project_generation(layer.input_layernorm_moe_gen(gen), tables)
            video_k = k.clone() if reanchor else torch.cat((entry.video_k, k))
            video_v = v.clone() if reanchor else torch.cat((entry.video_v, v))
            keys = torch.cat((entry.text_k, video_k))
            values = torch.cat((entry.text_v, video_v))
            gen = gen + attn.to_add_out(self.attend(q, keys, values).flatten(1))
            gen = gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))
            staged.append(LayerKV(entry.text_k, entry.text_v, video_k, video_v))
        return staged

    def _video_tokens(self, video, time_embed=None):
        patches = patchify_video(video, self.patch_size).to(self.dtype)
        tokens = self.model.proj_in(patches)
        # Clean video and state receive no timestep embedding in Cosmos3Model.forward.
        return tokens if time_embed is None else tokens + time_embed

    def _action_state_tokens(self, action, action_mask, state, state_mask, times, video_time=None):
        model = self.model
        if model.config.use_action_expert:
            time_embed = model.action_time_embedder(times)
        else:
            time_embed = model.time_embedder(times) if video_time is None else video_time
        action = action.to(self.dtype).masked_fill(~action_mask, 0)
        state = state.to(device=self.device, dtype=self.dtype).masked_fill(~state_mask, 0)
        actions = model.action_proj_in(action) + model.action_modality_embed + time_embed
        anchor = model.state_proj_in(state) + model.state_modality_embed
        return torch.cat((actions, anchor))

    def _attend_with_state(self, q, keys, values, entry):
        # State is always last and may only attend to text and itself.
        targets = self.attend(q[:-1], keys, values)
        state = self.attend(q[-1:], torch.cat((entry.text_k, keys[-1:])), torch.cat((entry.text_v, values[-1:])))
        return torch.cat((targets, state))

    def _denoise_tokens(self, video, action_state, tables):
        """Run Policy (both streams), IDM video, or IDM action against the cached prefix."""
        video_len = len(video) if video is not None else 0
        shared = not self.model.config.use_action_expert
        gen = video
        if shared and action_state is not None:
            gen = action_state if video is None else torch.cat((video, action_state))
        gen_tables = tables if shared else tuple(t[:video_len] for t in tables)
        act_tables = tuple(t[video_len:] for t in tables) if not shared and action_state is not None else None

        for layer, entry in zip(self.model.layers, self.layers, strict=True):
            joint = action_state is not None and layer.expert_mode is ExpertMode.JOINT_ACTION
            if gen is None and not joint:
                # IDM action-only stage: skipped layers pass the action stream through.
                continue
            attn = layer.self_attn
            keys, values = [entry.text_k, entry.video_k], [entry.text_v, entry.video_v]
            if gen is not None:
                qg, kg, vg = attn.project_generation(layer.input_layernorm_moe_gen(gen), gen_tables)
                keys.append(kg)
                values.append(vg)
            if joint:
                qa, ka, va = attn.project_action(layer.input_layernorm_moe_action(action_state), act_tables)
                keys.append(ka)
                values.append(va)
            # Project both streams before updating either. Only K/V share the head layout.
            k, v = torch.cat(keys), torch.cat(values)
            if gen is not None:
                if shared and action_state is not None:
                    output = self._attend_with_state(qg, k, v, entry)
                else:
                    output = self.attend(qg, k, v)
                gen = gen + attn.to_add_out(output.flatten(1))
                gen = gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))
            if joint:
                output = self._attend_with_state(qa, k, v, entry)
                action_state = action_state + attn.to_action_out(output.flatten(1))
                action_state = action_state + layer.mlp_moe_action(
                    layer.post_attention_layernorm_moe_action(action_state)
                )

        video_out = self.model.norm_moe_gen(gen[:video_len]) if video is not None else None
        action_out = None
        if action_state is not None:
            if shared:
                action_out = self.model.norm_moe_gen(gen[video_len:-1])
            else:
                action_out = self.model.norm_moe_action(action_state[:-1])
        return video_out, action_out

    def update(self, measured, *, start_frame, reanchor=False):
        """Start a fresh video prefix or append a complete observed block."""
        self.check_inference()
        if reanchor:
            if not self.frame_ids:
                raise ValueError("Re-anchoring requires an existing video prefix")
            # Either advance the window by one block or restart at the newest endpoint.
            expected = (self.frame_ids[0] + self.block_size, self.frame_ids[-1] + self.block_size)
        else:
            expected = (self.frame_ids[-1] + 1,) if self.frame_ids else (0,)
        if type(start_frame) is not int or start_frame not in expected:
            raise ValueError(f"Expected measured start_frame in {expected}, got {start_frame!r}")
        count = 1 if reanchor or not self.frame_ids else self.block_size
        if (
            tuple(measured.shape) != (self.frame_shape[0], count, *self.frame_shape[1:])
            or measured.device != self.device
            or not measured.is_floating_point()
        ):
            raise ValueError("Measured latent block differs from the bound cache geometry")
        local_start = 0 if reanchor or not self.frame_ids else start_frame - self.frame_ids[0]
        tables = self._tables(self._video_positions(local_start, count))
        tokens = self._video_tokens(measured)
        if reanchor:
            self.layers = self._prefill_video(tokens, tables, reanchor=True)
            self.frame_ids = (start_frame,)
            return
        self.layers = self._prefill_video(tokens, tables)
        self.frame_ids = (*self.frame_ids, *range(start_frame, start_frame + count))

    def _video_positions(self, start, count):
        """Use the full-pack FP32 mRoPE arithmetic for segment-local latent indexes."""
        with torch.device("cpu"):
            positions, _ = mrope.get_3d_mrope_ids_vae_tokens(
                count,
                self.grid_height,
                self.grid_width,
                self.position_offset,
                fps=self.conditioning_fps,
                base_fps=self.base_fps,
                temporal_compression_factor=self.temporal_compression,
                base_temporal_compression_factor=self.temporal_compression,
                start_frame_offset=start,
            )
        return positions.to(self.device)

    def prediction_tables(self, start_frame):
        """Map the absolute prediction start to segment-local video/action/state positions."""
        local_start = start_frame - self.frame_ids[0]
        video = self._video_positions(local_start, self.block_size)
        state = self._video_positions(local_start - 1, 1)[:, :1]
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
                start_frame_offset=1 + (local_start - 1) * (self.actions_per_block // self.block_size),
            )
        return self._tables(torch.cat((video, action.to(self.device), state), dim=1))


class CachedPolicyInference(CachedInference):
    """Denoise video and actions jointly, conditioned on the current state."""

    def predict_video_action(self, video, action, timestep, *, state, state_mask, action_mask, tables, graph=None):
        self.check_inference()
        if not self.frame_ids:
            raise RuntimeError("Joint prediction requires measured history")
        times = (timestep.float() * self.model.config.timestep_scale).reshape(1)
        video_time = self.model.time_embedder(times)
        video_tokens = self._video_tokens(video, video_time)
        action_state = self._action_state_tokens(action, action_mask, state, state_mask, times, video_time)
        if graph is None:
            video_output, action_output = self._denoise_tokens(video_tokens, action_state, tables)
        else:
            video_output, action_output = graph.run(self, video_tokens, action_state)
        return (
            unpatchify_video(self.model.proj_out(video_output), video.shape, self.patch_size),
            self.model.action_proj_out(action_output).masked_fill(~action_mask, 0),
        )


class CachedIDMInference(CachedInference):
    """Denoise video first, then condition action denoising on its temporary KV."""

    _condition = None

    def predict_video(self, video, timestep, *, tables):
        self.check_inference()
        if not self.frame_ids or self._condition is not None:
            raise RuntimeError("Video prediction requires measured history and no temporary suffix")
        time_embed = self.model.time_embedder((timestep.float() * self.model.config.timestep_scale).reshape(1))
        tokens = self._video_tokens(video, time_embed)
        video_tables = tuple(table[: len(tokens)] for table in tables)
        output, _ = self._denoise_tokens(tokens, None, video_tables)
        return unpatchify_video(self.model.proj_out(output), video.shape, self.patch_size)

    def update(self, measured, *, start_frame, reanchor=False):
        if self._condition is not None:
            raise ValueError("Cannot update measured history with a temporary video suffix")
        super().update(measured, start_frame=start_frame, reanchor=reanchor)

    @contextmanager
    def temporary_video(self, video_latents, tables, start_frame):
        """Prefill the generated video alone and restore the measured prefix on exit."""
        self.check_inference()
        if self._condition is not None or not self.frame_ids or start_frame != self.frame_ids[-1] + 1:
            raise RuntimeError("Temporary video requires the current observed prefix")
        tokens = self._video_tokens(video_latents)
        video_tables = tuple(table[: len(tokens)] for table in tables)
        action_state_tables = tuple(table[len(tokens) :] for table in tables)
        original = self.layers
        try:
            self.layers = self._prefill_video(tokens, video_tables)
            self._condition = start_frame, action_state_tables
            yield
        finally:
            self.layers = original
            self._condition = None

    def has_temporary_video(self, start_frame):
        return self._condition is not None and self._condition[0] == start_frame

    def predict_action(self, action, timestep, *, state, state_mask, start_frame, action_mask):
        self.check_inference()
        if not self.has_temporary_video(start_frame):
            raise RuntimeError("Action prediction requires the current temporary video suffix")
        _, tables = self._condition
        model = self.model
        times = (timestep.float() * model.config.timestep_scale).reshape(1)
        action_state = self._action_state_tokens(action, action_mask, state, state_mask, times)
        _, output = self._denoise_tokens(None, action_state, tables)
        return model.action_proj_out(output).masked_fill(~action_mask, 0)
