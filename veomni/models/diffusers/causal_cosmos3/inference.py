# SPDX-License-Identifier: OpenMDW-1.1
"""Independent causal Cosmos3 video/action inference with direct block packing.

CausalCosmos3Pipeline loads complete native/HF weights and native data assets.
The same block sampler serves video/FD/ID/Policy teacher forcing and video/Policy
rollout. Result helpers export RGB video, optional actions and feedback records.
Legacy checkpoint conversion is a separate tool executed before inference.
"""

import copy
import hashlib
import json
import math
import pathlib
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import torch

from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.causal_cosmos3.readers.observation import (
    VideoGeometry,
    read_initial_observation,
    read_npz_observation,
    read_teacher_window,
)
from veomni.data.causal_cosmos3.transforms.layout import VIEW_DESCRIPTION, format_prompt
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry
from veomni.data.causal_cosmos3.transforms.tokenization import build_prompt_tokenizer, tokenize_prompt
from veomni.models import build_foundation_model
from veomni.models.checkpoint.weights import load_model_weights

from .cosmos3_core.fixed_step import FixedStepSampler
from .cosmos3_core.inference_packing import (
    ActionBlock,
    InferenceBlock,
    pack_inference_inputs,
)
from .cosmos3_core.patching import unpatchify_video
from .cosmos3_core.unipc import FlowUniPCMultistepScheduler
from .cosmos3_core.vae import Cosmos3VideoVAE
from .cosmos3_transformer.configuration_cosmos3_transformer import Cosmos3Config


__all__ = ["CausalCosmos3Pipeline", "InferenceResult", "save_result"]


# Model loading


def _empty_model(config, dtype, ops_implementation=None):
    config.weight_loading = {"initialize_missing_patterns": []}
    ops = dict(attn_implementation="eager", rotary_pos_emb_implementation="eager", rms_norm_implementation="eager")
    ops.update(ops_implementation or {})
    return build_foundation_model(
        config,
        torch_dtype=str(dtype).split(".")[-1],
        init_device="meta",
        ops_implementation=OpsImplementationConfig(**ops),
    )


def load_trained_model(checkpoint, *, config_path=None, device="cpu", dtype=torch.bfloat16, ops_implementation=None):
    """Missing trained parameters, including action/state, are always errors."""
    checkpoint = pathlib.Path(checkpoint)
    config = Cosmos3Config.from_json_file(str(config_path or checkpoint / "config.json"))
    model = _empty_model(config, dtype, ops_implementation)
    load_model_weights(model, str(checkpoint), init_device=device)
    if model.weight_loading_report["mode"] != "complete":
        raise ValueError("Inference requires complete trained weights")
    return model.eval().requires_grad_(False)


# Inference pipeline


class CausalCosmos3Pipeline:
    """Reuse native weights, preprocessing and packing for explicit generation."""

    def __init__(self, model, vae, processor, tokenize, config, *, device="cpu"):
        self.model = model.eval().requires_grad_(False)
        self.vae, self.processor, self.tokenize = vae, processor, tokenize
        self.config, self.device = copy.deepcopy(config), torch.device(device)
        self.source = self.config["source"]
        self.video_only = config.get("task") == "video"
        self.geometry = (
            VideoGeometry(**config.get("video_geometry", {}))
            if self.video_only
            else Geometry(**config.get("geometry", {}))
        )
        options = self.config.setdefault("sampling", {})
        fixed_step = options.get("fixed_step_sampler_config") or getattr(
            model.config, "fixed_step_sampler_config", None
        )
        if fixed_step is not None:
            options["fixed_step_sampler_config"] = copy.deepcopy(fixed_step)
            # The source inference entry uses distilled guidance, already learned by the student.
            options["guidance"] = 1.0
        self.history = options.get("history", 32)
        if type(self.history) is not int or self.history < 1:
            raise ValueError("history must be a positive integer")
        self.sampling_options = dict(
            steps=options.get("steps", 20),
            shift=float(options.get("shift", 1.0)),
            guidance=float(options.get("guidance", 1.0)),
            guidance_interval=options.get("guidance_interval"),
            normalize_cfg=options.get("normalize_cfg", False),
            fixed_step_sampler_config=fixed_step,
            seed=options.get("seed", 42),
            attention_backend=config.get("attention_backend", "grouped"),
            negative_text_ids=torch.as_tensor(tokenize(options.get("negative_prompt", "")), dtype=torch.long),
            position_options=dict(
                base_fps=config.get("base_fps", 24.0),
                temporal_compression=self.geometry.temporal_compression,
                temporal_modality_margin=config.get("temporal_modality_margin", 15000),
            ),
        )
        if model.config.patch_size != self.geometry.patch_size:
            raise ValueError("Model and source patch sizes differ")

    @classmethod
    def from_pretrained(cls, checkpoint, config):
        device = config.get("device", "cpu")
        dtype = getattr(torch, config.get("dtype", "bfloat16"))
        model = load_trained_model(
            checkpoint,
            config_path=config.get("model_config"),
            device=device,
            dtype=dtype,
            ops_implementation=config.get("ops_implementation"),
        )
        vae = Cosmos3VideoVAE(config["vae"], device=device, dtype=dtype)
        processor = (
            None
            if config.get("task") == "video"
            else ActionProcessor(
                config["statistics"],
                state_mapping=config["source"].get("state_mapping"),
                action_mapping=config["source"].get("action_mapping"),
            )
        )
        tokenizer = build_prompt_tokenizer(config["tokenizer"])
        pipe = cls(model, vae, processor, partial(tokenize_prompt, tokenizer=tokenizer), config, device=device)
        pipe.loading_report = {
            **model.weight_loading_report,
            "vae": dict(source=config["vae"], loader="diffusers_pretrained", dtype=str(dtype)),
        }
        return pipe

    def teacher_forcing(self, dataset, episode, start, horizon, *, task="policy", prompt=None):
        sample = read_teacher_window(
            dataset,
            episode,
            start,
            horizon,
            source=self.source,
            processor=self.processor,
            geometry=self.geometry,
            tokenize=self.tokenize,
            task=task,
            history=self.history,
            prompt=prompt,
        )
        return video_teacher_forcing(self, sample) if self.video_only else teacher_forcing(self, sample)

    def rollout(self, *, dataset=None, input_npz=None, episode=0, start=0, horizon=32, fps=None, prompt=None):
        common = dict(
            source=self.source,
            processor=self.processor,
            geometry=self.geometry,
            prompt=prompt,
            video_only=self.video_only,
        )
        if input_npz is not None:
            if fps is None:
                raise ValueError("An initial NPZ requires explicit --fps")
            initial = read_npz_observation(input_npz, fps=fps, horizon=horizon, **common)
        else:
            initial = read_initial_observation(dataset, episode, start, horizon, **common)
        result = video_rollout(self, initial) if self.video_only else rollout(self, initial)
        self.last_input_identity = initial.identity
        return result


# Block sampling


def noise_seed(seed, block, stream):
    return int(hashlib.sha256(f"cosmos3-inference-v1:{seed}:{block}:{stream}".encode()).hexdigest()[:16], 16) % 2**63


def prepare_inference_block(sample, index):
    """Select context and current payloads before packing; preserve window indexes."""
    size = sample["block_size"]
    video = sample["video_latents"]
    start, stop = 1 + index * size, min(1 + (index + 1) * size, video.shape[1])
    action = None
    if sample["mode"] != "video":
        frame_ids = sample["action_frame_ids"]
        if isinstance(frame_ids, torch.Tensor):
            frame_ids = frame_ids.tolist()
        steps = [i for i, frame in enumerate(frame_ids) if start <= frame < stop]
        first, last = steps[0], steps[-1] + 1
        action = ActionBlock(
            num_steps=last - first,
            action_condition=sample["action"][first:last] if sample["mode"] == "forward_dynamics" else None,
            state=sample["states"][index : index + 1],
            action_mask=sample["action_mask"],
            state_mask=sample["state_mask"],
            fps=sample["conditioning_fps_action"],
            start_step=first,
            state_frame=int(sample["state_latent_indexes"][index]),
        )
    return InferenceBlock(
        mode=sample["mode"],
        text_ids=sample["text_token_ids"],
        history_video=video[:, :start],
        video_shape=tuple(video[:, start:stop].shape),
        video_condition=video[:, start:stop] if sample["mode"] == "inverse_dynamics" else None,
        index=index,
        block_size=size,
        history_frames=sample["history_blocks"],
        video_fps=sample["conditioning_fps"],
        action=action,
    )


@torch.no_grad()
def sample_block(
    model,
    block: InferenceBlock,
    *,
    steps=20,
    shift=1.0,
    guidance=1.0,
    guidance_interval=None,
    normalize_cfg=False,
    fixed_step_sampler_config=None,
    seed=42,
    seed_block=None,
    negative_text_ids=None,
    attention_backend="grouped",
    initial_noise=None,
    position_options=None,
):
    """Denoise only current-block targets; fixed context never enters the solver.

    initial_noise supplies current-block tensors, not full-window tensors. Policy
    samples video/actions, IDM only actions, FD and pure video only video.
    Returned video_latents/action contain exactly the current block.
    """
    if steps < 1 or not all(math.isfinite(x) and x > 0 for x in (shift, guidance)):
        raise ValueError("steps, shift and guidance must be finite and positive")
    if guidance_interval is not None and (
        len(guidance_interval) != 2
        or not all(math.isfinite(t) for t in guidance_interval)
        or not 0 <= guidance_interval[0] < guidance_interval[1]
    ):
        raise ValueError("guidance_interval must be finite nonnegative [lo, hi] in model time with lo < hi")
    mode = block.mode
    device = block.history_video.device
    action = block.action
    if action is not None:
        action_shape = (action.num_steps, len(action.action_mask))
        action_mask = action.action_mask.to(device).expand(action_shape)
    sid = block.index if seed_block is None else seed_block
    seeds = {}

    def make_noise(shape, stream):
        seeds[stream] = noise_seed(seed, sid, stream)
        if initial_noise is not None:
            return initial_noise[stream].to(device=device, dtype=torch.float32)
        return torch.randn(
            shape,
            dtype=torch.float32,
            generator=torch.Generator(device=device).manual_seed(seeds[stream]),
            device=device,
        )

    # 求解器只接收待生成部分；动作只包含有效通道。
    if mode == "policy":
        latent = torch.cat(
            (make_noise(block.video_shape, "video").flatten(), make_noise(action_shape, "action")[action_mask])
        )
    elif mode == "inverse_dynamics":
        latent = make_noise(action_shape, "action")[action_mask]
    elif mode in ("forward_dynamics", "video"):
        latent = make_noise(block.video_shape, "video").flatten()

    if guidance != 1 and negative_text_ids is None:
        raise ValueError("CFG requires explicit negative/empty-prompt token IDs")
    dtype = next(model.parameters()).dtype

    def payloads(current):
        # 固定排列：Policy [视频 | 动作]，IDM [动作]，FDM / video [视频]。
        if mode == "policy":
            video_size = math.prod(block.video_shape)
            current_action = current.new_zeros(action_shape).masked_scatter(action_mask, current[video_size:])
            return current[:video_size].reshape(block.video_shape), current_action
        if mode == "inverse_dynamics":
            current_action = current.new_zeros(action_shape).masked_scatter(action_mask, current)
            return block.video_condition.float(), current_action
        if mode == "forward_dynamics":
            current_action = action.action_condition.to(device).float().masked_fill(~action_mask, 0)
            return current.reshape(block.video_shape), current_action
        return current.reshape(block.video_shape), None

    def predict(current, timestep, text_ids):
        current_video, current_action = payloads(current)
        branch = block if text_ids is None else replace(block, text_ids=text_ids)
        inputs, spans = pack_inference_inputs(
            branch,
            current_video,
            current_action,
            timestep=timestep.float(),
            patch_size=model.config.patch_size,
            **(position_options or {}),
        )
        inputs["video_tokens"] = inputs["video_tokens"].to(dtype=dtype)
        if block.action is not None:
            for key in ("action_tokens", "state_tokens"):
                inputs[key] = inputs[key].to(dtype=dtype)
        outputs = model(**inputs, attention_backend=attention_backend)
        if mode == "inverse_dynamics":
            return outputs.action[spans.action_rows].float()[action_mask]
        video_prediction = (
            unpatchify_video(outputs.video[spans.current_video_rows], block.video_shape, model.config.patch_size)
            .float()
            .flatten()
        )
        if mode == "policy":
            return torch.cat((video_prediction, outputs.action[spans.action_rows].float()[action_mask]))
        return video_prediction

    if fixed_step_sampler_config is None:
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        step_options = {}
    else:
        scheduler = FixedStepSampler(**fixed_step_sampler_config)
        seeds["sampler"] = noise_seed(seed, sid, "sampler")
        step_options = dict(generator=torch.Generator(device=device).manual_seed(seeds["sampler"]))
    scheduler.set_timesteps(steps, device=device, shift=float(shift))
    for timestep in scheduler.timesteps:
        velocity = predict(latent, timestep, None)
        use_cfg = guidance != 1 and (
            guidance_interval is None or guidance_interval[0] < float(timestep) < guidance_interval[1]
        )
        if use_cfg:
            unconditional = predict(latent, timestep, negative_text_ids)
            conditional = velocity
            velocity = unconditional + guidance * (conditional - unconditional)
            if normalize_cfg:
                velocity *= (torch.norm(conditional) / (torch.norm(velocity) + 1e-8)).clamp(0, 1)
        latent = (
            scheduler.step(velocity, timestep, latent.unsqueeze(0), return_dict=False, **step_options)[0]
            .squeeze(0)
            .float()
        )
        if not torch.isfinite(latent).all():
            raise ValueError("Nonfinite sampling state")
    current_video, current_action = payloads(latent)
    result = dict(video_latents=current_video, seeds=seeds)
    if block.action is not None:
        result["action"] = current_action
    return result


# Teacher forcing and rollout


@dataclass
class InferenceResult:
    video: torch.Tensor
    actions: torch.Tensor | None
    action_mask: torch.Tensor | None
    action_timestamps: torch.Tensor | None
    video_timestamps: torch.Tensor
    semantics: str
    blocks: list[dict] = field(default_factory=list)
    ground_truth_video: torch.Tensor | None = None
    ground_truth_actions: torch.Tensor | None = None
    reconstruction: torch.Tensor | None = None
    video_fps: float | None = None
    identity: dict = field(default_factory=dict)


def _times(count, fps, stride, offset):
    return offset + torch.arange(count, dtype=torch.float64) * stride / fps


@torch.no_grad()
def teacher_forcing(pipe, sample):
    """Generate each block using measured clean history and measured block state."""
    encoded = pipe.vae.encode_pack([sample])[0]
    for key in ("video_latents", "action", "states", "action_mask", "state_mask"):
        encoded[key] = encoded[key].to(pipe.device)
    block = pipe.geometry.actions_per_block
    frames = block // pipe.geometry.video_stride
    real = sample["real_action_steps"]
    actions, videos, records = [], [sample["video"][:, :1].cpu()], []
    for index in range((real + block - 1) // block):
        begin = time.monotonic()
        block_input = prepare_inference_block(encoded, index)
        generated = sample_block(pipe.model, block_input, seed_block=index, **pipe.sampling_options)
        physical = pipe.processor.decode(
            generated["action"].cpu(),
            sample["anchors"][index].expand(len(generated["action"]), -1),
            sample["action_mask"],
        )
        valid = min(block, real - index * block)
        actions.append(physical[:valid])
        pixels = pipe.vae.decode(torch.cat((block_input.history_video, generated["video_latents"]), dim=1))
        videos.append(pixels[:, 1 + index * frames : 1 + index * frames + valid // pipe.geometry.video_stride])
        records.append(
            dict(
                block=index,
                valid_steps=valid,
                seeds=generated["seeds"],
                anchor=sample["anchors"][index].tolist(),
                history_blocks=min(1 + index * encoded["block_size"], pipe.history),
                input_pixel_frames=sample["video"].shape[1],
                latent_shape=list(encoded["video_latents"].shape),
                padded_action_steps=len(sample["action"]) - real,
                temporal_padding_frames=sample["video"].shape[1] - (1 + real // pipe.geometry.video_stride),
                seconds=time.monotonic() - begin,
                feedback="measured history and measured block state",
            )
        )
    fps = sample["conditioning_fps_action"]
    offset = float(sample["timestamps"][0])
    actions = torch.cat(actions)
    video = torch.cat(videos, dim=1)
    # Preserve measured targets before normalization clipping for honest GT curves.
    gt = sample["ground_truth_actions"][:real].cpu()
    reconstruction = pipe.vae.decode(encoded["video_latents"])[:, : video.shape[1]]
    return InferenceResult(
        video,
        actions,
        sample["action_mask"].cpu(),
        _times(real, fps, 1, offset + 1 / fps),
        _times(video.shape[1], fps, pipe.geometry.video_stride, offset),
        f"teacher_forcing_{sample['mode']}_measured_history_and_state",
        records,
        sample["video"][:, : video.shape[1]].cpu(),
        gt,
        reconstruction,
        video_fps=fps / pipe.geometry.video_stride,
        identity=sample.get("identity", {}),
    )


def rollout_text_ids(pipe, initial):
    """Use the training prompt format for the fixed rollout instruction."""
    viewpoint = pipe.source.get("viewpoint", "concat_view")
    prompt = format_prompt(
        dict(
            caption=initial.caption,
            image_size=initial.image.shape[-2:],
            conditioning_fps=initial.fps / pipe.geometry.video_stride,
            viewpoint=viewpoint,
            resolution=str(pipe.source.get("resolution", "256")),
            additional_view_description=VIEW_DESCRIPTION[viewpoint],
        )
    )
    return torch.as_tensor(pipe.tokenize(prompt), dtype=torch.long)


@torch.no_grad()
def rollout(pipe, initial):
    """Model-only open-loop rollout: generated pixels and absolute action feedback."""
    size = pipe.geometry.actions_per_block
    new_frames = size // pipe.geometry.video_stride
    latent_block = size // pipe.geometry.actions_per_latent
    context_limit = (pipe.history + latent_block - 1) // latent_block
    history_pixel_limit = 1 + context_limit * new_frames
    state = initial.state.cpu().clone()
    history = initial.image.cpu().clone()
    videos, actions, records = [history.clone()], [], []
    # 计算文本token (包含结构化)
    text_ids = rollout_text_ids(pipe, initial)
    for index, start in enumerate(range(0, initial.horizon, size)):
        begin = time.monotonic()
        valid = min(size, initial.horizon - start)
        history_latents = pipe.vae(history).to(pipe.device)
        context = (history_latents.shape[1] - 1) // latent_block
        # State is already in template channel order; normalize this one anchor.
        # 前处理state，mask乘0，然后归一化
        state = pipe.processor.template.sanitize(state, initial.state_mask)
        normalized_state, state_clip = pipe.processor.normalize(state[None], initial.state_mask, "state")
        # 构造输入类
        block_input = InferenceBlock(
            mode="policy",
            text_ids=text_ids,
            history_video=history_latents,
            video_shape=(history_latents.shape[0], latent_block, *history_latents.shape[2:]),
            index=context,
            block_size=latent_block,
            history_frames=pipe.history,
            video_fps=initial.fps / pipe.geometry.video_stride,
            action=ActionBlock(
                num_steps=size,
                state=normalized_state.to(pipe.device),
                action_mask=initial.action_mask.to(pipe.device),
                state_mask=initial.state_mask.to(pipe.device),
                fps=initial.fps,
                start_step=context * size,
                state_frame=context * latent_block,
            ),
        )
        # 获取采样结果
        generated = sample_block(pipe.model, block_input, seed_block=index, **pipe.sampling_options)
        normalized = generated["action"].cpu()
        absolute = pipe.processor.decode(normalized, state.expand(size, -1), initial.action_mask)
        if not torch.isfinite(absolute).all():
            raise ValueError("Nonfinite decoded action")
        anchor = state.clone()
        actions.append(absolute[:valid])
        # Feedback always selects the final valid action, never a padded tail.
        state = absolute[valid - 1].clone()
        pixels = pipe.vae.decode(torch.cat((block_input.history_video, generated["video_latents"]), dim=1))
        added = pixels[:, -new_frames:]
        videos.append(added[:, : valid // pipe.geometry.video_stride])
        history = torch.cat((history, added), dim=1)
        history = history[:, -history_pixel_limit:].contiguous()
        records.append(
            dict(
                block=index,
                valid_steps=valid,
                seeds=generated["seeds"],
                anchor=anchor.tolist(),
                feedback_state=state.tolist(),
                history_blocks=min(1 + context * latent_block, pipe.history),
                context_blocks=context,
                history_pixel_frames=history.shape[1],
                input_pixel_frames=1 + context * new_frames,
                latent_shape=list(history_latents.shape),
                padded_action_steps=size - valid,
                temporal_padding_frames=new_frames - valid // pipe.geometry.video_stride,
                state_clip_fraction=state_clip.tolist(),
                seconds=time.monotonic() - begin,
                feedback="generated uint8 pixels and final valid absolute action",
            )
        )
    video = torch.cat(videos, dim=1)
    return InferenceResult(
        video,
        torch.cat(actions),
        initial.action_mask.cpu(),
        _times(initial.horizon, initial.fps, 1, initial.timestamp + 1 / initial.fps),
        _times(video.shape[1], initial.fps, pipe.geometry.video_stride, initial.timestamp),
        "model_only_open_loop_action_as_state_pixel_feedback",
        records,
        video_fps=initial.fps / pipe.geometry.video_stride,
        identity=initial.identity,
    )


@torch.no_grad()
def video_teacher_forcing(pipe, sample):
    """Predict video blocks using measured video history, with no robot fields."""
    encoded = pipe.vae.encode_pack([sample])[0]
    encoded["video_latents"] = encoded["video_latents"].to(pipe.device)
    real_frames = sample["real_video_frames"]
    frames_per_block = pipe.geometry.latent_frames_per_block * pipe.geometry.temporal_compression
    videos, records = [sample["video"][:, :1].cpu()], []
    for index, start in enumerate(range(1, real_frames, frames_per_block)):
        begin = time.monotonic()
        block = prepare_inference_block(encoded, index)
        generated = sample_block(pipe.model, block, seed_block=index, **pipe.sampling_options)
        # Decode with the original historical prefix; a block is not a fresh VAE video.
        pixels = pipe.vae.decode(torch.cat((block.history_video, generated["video_latents"]), dim=1))
        valid = min(frames_per_block, real_frames - start)
        videos.append(pixels[:, start : start + valid])
        records.append(
            dict(
                block=index,
                valid_video_frames=valid,
                seeds=generated["seeds"],
                seconds=time.monotonic() - begin,
                feedback="measured video history",
            )
        )
    video = torch.cat(videos, dim=1)
    fps = sample["conditioning_fps"]
    offset = float(sample["timestamps"][0])
    return InferenceResult(
        video=video,
        actions=None,
        action_mask=None,
        action_timestamps=None,
        video_timestamps=_times(video.shape[1], fps, 1, offset),
        semantics="teacher_forcing_video_measured_history",
        blocks=records,
        ground_truth_video=sample["video"][:, :real_frames].cpu(),
        reconstruction=pipe.vae.decode(encoded["video_latents"])[:, :real_frames],
        video_fps=fps,
        identity=sample.get("identity", {}),
    )


@torch.no_grad()
def video_rollout(pipe, initial):
    """Pure-video pixel feedback from one observed image and a fixed prompt."""
    geometry = pipe.geometry
    frames_per_block = geometry.latent_frames_per_block * geometry.temporal_compression
    context_limit = (pipe.history + geometry.latent_frames_per_block - 1) // geometry.latent_frames_per_block
    history_limit = 1 + context_limit * frames_per_block
    history = initial.image.cpu().clone()
    videos, records = [history.clone()], []
    text_ids = rollout_text_ids(pipe, initial)
    new_frames = initial.horizon // geometry.video_stride
    for index, start in enumerate(range(0, new_frames, frames_per_block)):
        begin = time.monotonic()
        history_latents = pipe.vae(history).to(pipe.device)
        context = (history_latents.shape[1] - 1) // geometry.latent_frames_per_block
        block = InferenceBlock(
            mode="video",
            text_ids=text_ids,
            history_video=history_latents,
            video_shape=(history_latents.shape[0], geometry.latent_frames_per_block, *history_latents.shape[2:]),
            index=context,
            block_size=geometry.latent_frames_per_block,
            history_frames=pipe.history,
            video_fps=initial.fps / geometry.video_stride,
        )
        generated = sample_block(pipe.model, block, seed_block=index, **pipe.sampling_options)
        pixels = pipe.vae.decode(torch.cat((history_latents, generated["video_latents"]), dim=1))
        added = pixels[:, -frames_per_block:]
        valid = min(frames_per_block, new_frames - start)
        videos.append(added[:, :valid])
        history = torch.cat((history, added), dim=1)[:, -history_limit:].contiguous()
        records.append(
            dict(
                block=index,
                context_blocks=context,
                valid_video_frames=valid,
                seeds=generated["seeds"],
                seconds=time.monotonic() - begin,
                feedback="generated uint8 pixels",
            )
        )
    video = torch.cat(videos, dim=1)
    return InferenceResult(
        video=video,
        actions=None,
        action_mask=None,
        action_timestamps=None,
        video_timestamps=_times(video.shape[1], initial.fps, geometry.video_stride, initial.timestamp),
        semantics="model_only_open_loop_video_pixel_feedback",
        blocks=records,
        video_fps=initial.fps / geometry.video_stride,
        identity=initial.identity,
    )


# Output artifacts


def write_video(path, video, fps):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(float(fps)).limit_denominator(10000))
        stream.height, stream.width = video.shape[-2:]
        stream.pix_fmt = "yuv420p"
        for pixels in video.permute(1, 2, 3, 0).numpy():
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def action_plot(path, actions, mask, timestamps, truth=None):
    """Write a portable SVG with one physical-unit curve per valid channel."""
    channels = np.flatnonzero(mask)
    rows = (len(channels) + 3) // 4
    width, height = 1200, 150 * rows
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for plot, channel in enumerate(channels):
        x, y = 300 * (plot % 4) + 38, 150 * (plot // 4) + 25
        values = actions[:, channel]
        bounds = values if truth is None else np.concatenate((values, truth[:, channel]))
        lo, hi = float(bounds.min()), float(bounds.max())
        scale = max(hi - lo, 1e-6)
        parts.append(f'<text x="{x}" y="{y - 7}" font-size="12">channel {channel}: {lo:.4g} .. {hi:.4g}</text>')
        parts.append(f'<path d="M{x},{y}v100h240" fill="none" stroke="#aaa"/>')
        for array, color in ((values, "#1261a0"), (None if truth is None else truth[:, channel], "#e38225")):
            if array is None:
                continue
            points = " ".join(
                f"{x + 240 * i / max(1, len(array) - 1):.2f},{y + 100 - 100 * (float(v) - lo) / scale:.2f}"
                for i, v in enumerate(array)
            )
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.2"/>')
        parts.append(
            f'<text x="{x}" y="{y + 118}" font-size="10">{timestamps[0]:.3f} .. {timestamps[-1]:.3f} seconds</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def save_result(result, output, *, config, checkpoint, identity, loading_report=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        raise FileExistsError(f"Inference output already exists: {output}")
    arrays = dict(video_timestamps=result.video_timestamps.numpy())
    if result.actions is not None:
        arrays.update(
            actions=result.actions.numpy(),
            action_mask=result.action_mask.numpy(),
            action_timestamps=result.action_timestamps.numpy(),
        )
        if result.ground_truth_actions is not None:
            arrays["ground_truth_actions"] = result.ground_truth_actions.numpy()
        np.savez_compressed(output / "actions.npz", **arrays)
    else:
        np.savez_compressed(output / "video.npz", **arrays)
    fps = result.video_fps
    if fps is None and result.video.shape[1] > 1:
        fps = 1 / float(result.video_timestamps[1] - result.video_timestamps[0])
    if fps is None:
        raise ValueError("A one-frame result requires explicit video FPS")
    write_video(output / "generated.mp4", result.video, fps)
    for name, video in (("ground_truth", result.ground_truth_video), ("vae_reconstruction", result.reconstruction)):
        if video is not None:
            write_video(output / f"{name}.mp4", video, fps)
    if result.actions is not None:
        action_plot(
            output / "actions.svg",
            arrays["actions"],
            arrays["action_mask"],
            arrays["action_timestamps"],
            arrays.get("ground_truth_actions"),
        )
    (output / "blocks.jsonl").write_text("".join(json.dumps(block, allow_nan=False) + "\n" for block in result.blocks))
    metadata = dict(
        semantics=result.semantics,
        checkpoint=str(Path(checkpoint).resolve()),
        config=config,
        identity={**identity, **result.identity},
        weight_loading=loading_report,
        valid_actions=0 if result.actions is None else len(result.actions),
        video_frames=result.video.shape[1],
        image_size=list(result.video.shape[-2:]),
        video_fps=fps,
        duration_seconds=sum(block.get("seconds", 0) for block in result.blocks),
        preprocessing="native VeOmni resolution buckets, camera rectangles and bicubic resize",
        evaluation_scope="training-data replay unless the selected input is explicitly held out",
    )
    (output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return output
