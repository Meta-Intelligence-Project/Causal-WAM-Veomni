# SPDX-License-Identifier: OpenMDW-1.1
"""Pipeline-owned Observation KV cache for live observations and offline measured replay."""

import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch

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

    def __init__(
        self,
        model,
        frame_shape,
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
        if len(frame_shape) != 3 or min(frame_shape) < 1 or frame_shape[0] != model.config.latent_channels:
            raise ValueError("Cache requires model-aligned latent frame geometry [C,H,W]")
        if any(type(value) is not int or value < 1 for value in (block_size, actions_per_block, history)):
            raise ValueError("Cache block size, actions per block and history must be positive integers")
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
        self.history = history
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
        self.frame_ids = ()
        # frame_ids stay episode-global even after the segment anchor is evicted.
        self._segment_start_frame = 0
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

    def _prefill_video(self, gen, tables, *, max_tokens=None, reanchor=False):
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
            if max_tokens is not None and len(video_k) > max_tokens:
                video_k = video_k[-max_tokens:].clone()
                video_v = video_v[-max_tokens:].clone()
            staged.append(LayerKV(entry.text_k, entry.text_v, video_k, video_v))
        return staged

    def _video_tokens(self, video, time_embed=None):
        patches = patchify_video(video, self.patch_size).to(self.dtype)
        if time_embed is None:
            time_embed = self.model.time_embedder(torch.zeros(len(patches), device=self.device))
        return self.model.proj_in(patches) + time_embed

    def _action_tokens(self, action, action_mask, time_embed):
        action = action.to(self.dtype).masked_fill(~action_mask, 0)
        return self.model.action_proj_in(action) + self.model.action_modality_embed + time_embed

    def _state_token(self, state, state_mask):
        st = state.to(device=self.device, dtype=self.dtype).masked_fill(~state_mask, 0)
        return (
            self.model.state_proj_in(st)
            + self.model.state_modality_embed
            + self.model.time_embedder(torch.zeros(1, device=self.device))
        )

    def _denoise_tokens(self, targets, tables, *, state_token=None):
        gen = targets if state_token is None else torch.cat((targets, state_token))
        for layer, entry in zip(self.model.layers, self.layers, strict=True):
            attn = layer.self_attn
            q, k, v = attn.project_generation(layer.input_layernorm_moe_gen(gen), tables)
            output = self.attend(
                q[: len(targets)],
                torch.cat((entry.text_k, entry.video_k, k)),
                torch.cat((entry.text_v, entry.video_v, v)),
            )
            if state_token is not None:
                state_out = self.attend(q[-1:], torch.cat((entry.text_k, k[-1:])), torch.cat((entry.text_v, v[-1:])))
                output = torch.cat((output, state_out))
            gen = gen + attn.to_add_out(output.flatten(1))
            gen = gen + layer.mlp_moe_gen(layer.post_attention_layernorm_moe_gen(gen))
        return self.model.norm_moe_gen(gen[: len(targets)])

    def update(self, measured, *, start_frame, reanchor=False):
        """Replace the video prefix at a segment boundary, otherwise append with bounded eviction."""
        self.check_inference()
        expected = self.frame_ids[-1] + 1 if self.frame_ids else 0
        count = self.block_size if expected else 1
        if reanchor:
            expected += count - 1
            count = 1
        if type(start_frame) is not int or start_frame != expected:
            raise ValueError(f"Expected measured start_frame={expected}, got {start_frame!r}")
        if (
            tuple(measured.shape) != (self.frame_shape[0], count, *self.frame_shape[1:])
            or measured.device != self.device
            or not measured.is_floating_point()
        ):
            raise ValueError("Measured latent block differs from the bound cache geometry")
        local_start = 0 if reanchor else start_frame - self._segment_start_frame
        tables = self._tables(self._video_positions(local_start, count))
        tokens = self._video_tokens(measured)
        if reanchor:
            # max_blocks takes precedence. The single new anchor always fits.
            self.layers = self._prefill_video(tokens, tables, reanchor=True)
            self._segment_start_frame = start_frame
            self.frame_ids = (start_frame,)
            return
        self.layers = self._prefill_video(tokens, tables, max_tokens=self.history * self.patches)
        self.frame_ids = (*self.frame_ids, *range(start_frame, start_frame + count))[-self.history :]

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
        local_start = start_frame - self._segment_start_frame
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

    def predict_video_action(self, video, action, timestep, *, state, state_mask, action_mask, tables):
        self.check_inference()
        if not self.frame_ids:
            raise RuntimeError("Joint prediction requires measured history")
        time_embed = self.model.time_embedder((timestep.float() * self.model.config.timestep_scale).reshape(1))
        video_tokens = self._video_tokens(video, time_embed)
        action_tokens = self._action_tokens(action, action_mask, time_embed)
        output = self._denoise_tokens(
            torch.cat((video_tokens, action_tokens)), tables, state_token=self._state_token(state, state_mask)
        )
        video_output, action_output = output.split((len(video_tokens), len(action_tokens)))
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
        output = self._denoise_tokens(tokens, video_tables)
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
        times = timestep.float().expand(len(action)) * model.config.timestep_scale
        targets = self._action_tokens(action, action_mask, model.time_embedder(times))
        output = self._denoise_tokens(targets, tables, state_token=self._state_token(state, state_mask))
        return model.action_proj_out(output).masked_fill(~action_mask, 0)
