# SPDX-License-Identifier: OpenMDW-1.1
"""Independent causal Cosmos3 teacher forcing and pixel-feedback policy rollout.

CausalCosmos3Pipeline loads complete native/HF weights and native data assets.
The same block sampler serves FD/ID/Policy teacher forcing and Policy rollout.
Result helpers export physical actions, RGB video and block feedback records.
Legacy checkpoint conversion is a separate tool executed before inference.
"""

import copy
import hashlib
import json
import math
import pathlib
import time
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
import torch

from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.causal_cosmos3.readers.observation import (
    make_sample,
    make_video_sample,
    read_initial_observation,
    read_initial_video_observation,
    read_npz_observation,
    read_teacher_window,
    read_video_teacher_window,
)
from veomni.data.causal_cosmos3.transforms.layout import format_prompt
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry, VideoGeometry
from veomni.data.causal_cosmos3.transforms.tokenization import build_prompt_tokenizer, tokenize_prompt
from veomni.models import build_foundation_model
from veomni.models.checkpoint.weights import load_model_weights

from .cosmos3_core.fixed_step import FixedStepSampler
from .cosmos3_core.packing import pack_model_inputs
from .cosmos3_core.patching import unpatchify_video
from .cosmos3_core.unipc import FlowUniPCMultistepScheduler
from .cosmos3_core.vae import Cosmos3VideoVAE
from .cosmos3_transformer.configuration_cosmos3_transformer import Cosmos3Config


__all__ = [
    "CausalCosmos3Pipeline",
    "InferenceResult",
    "save_result",
    "video_rollout",
    "video_rollout_pixel",
    "video_teacher_forcing",
]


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


def load_trained_model(
    checkpoint, *, config_path=None, device="cpu", dtype=torch.bfloat16, ops_implementation=None, stage="action"
):
    """Load complete stage-matched weights; never initialize missing trained parameters."""
    checkpoint = pathlib.Path(checkpoint)
    config = Cosmos3Config.from_json_file(str(config_path or checkpoint / "config.json"))
    if stage not in ("action", "video"):
        raise ValueError("Inference stage must be action or video")
    if stage == "video" and (config.action_interface != "none" or config.state_dim != 0):
        raise ValueError("Video inference requires action_interface=none and state_dim=0")
    if stage == "action" and (
        config.action_interface != "shared" or config.action_dim != 55 or config.state_dim != 55
    ):
        raise ValueError("Causal action inference requires the trained shared 55D action/state configuration")
    model = _empty_model(config, dtype, ops_implementation)
    load_model_weights(model, str(checkpoint), init_device=device)
    if model.weight_loading_report["mode"] != "complete":
        raise ValueError("Inference requires complete trained weights")
    return model.eval().requires_grad_(False)


# Inference pipeline


def _resolve_normalize_cfg(value):
    """Accept legacy bool (False->0.0, True->1.0) or soft interpolation rho in [0, 1]."""
    if type(value) is bool:
        return value, (1.0 if value else 0.0)
    if isinstance(value, (int, float)) and math.isfinite(value) and 0.0 <= float(value) <= 1.0:
        rho = float(value)
        return rho, rho
    raise ValueError("normalize_cfg must be a boolean or a finite float in [0, 1]")


def _apply_cfg_modality(cond, uncond, guidance_scale, rho, collect_stats):
    """Apply per-modality CFG with soft norm interpolation and queue async device stats (zero .item() syncs)."""
    diff = cond - uncond
    vel_cfg = uncond + guidance_scale * diff
    cond_norm = pre_norm = None
    if rho == 0.0:
        scale_t = None
        vel_out = vel_cfg
    else:
        cond_norm = torch.norm(cond)
        pre_norm = torch.norm(vel_cfg)
        hard_scale = (cond_norm / (pre_norm + 1e-8)).clamp(0.0, 1.0)
        scale_t = hard_scale if rho == 1.0 else (1.0 - rho) + rho * hard_scale
        vel_out = vel_cfg * scale_t
    if not collect_stats:
        return vel_out, None
    if cond_norm is None:
        cond_norm = torch.norm(cond)
        pre_norm = torch.norm(vel_cfg)
    scale_tensor = cond.new_ones(()) if scale_t is None else scale_t
    raw_delta = vel_cfg - cond
    post_delta = vel_out - cond
    device_stats = torch.stack(
        (
            cond_norm,
            pre_norm,
            scale_tensor,
            torch.dot(raw_delta, raw_delta),
            torch.norm(post_delta),
            torch.dot(post_delta, raw_delta),
            torch.norm(diff),
            torch.dot(cond, diff),
        )
    )
    return vel_out, device_stats


def _unpack_cfg_modality_stats(values):
    (
        cond_norm,
        pre_norm,
        scale_val,
        delta_pre_sq,
        delta_post_norm,
        post_dot_raw,
        diff_norm,
        cond_dot_diff,
    ) = (float(x) for x in values)
    post_norm = pre_norm * scale_val
    delta_pre_norm = math.sqrt(max(0.0, delta_pre_sq))
    if delta_pre_sq > 1e-20:
        retention_ratio = delta_post_norm / delta_pre_norm
        aligned_retention = post_dot_raw / delta_pre_sq
    else:
        retention_ratio = 1.0
        aligned_retention = 1.0
    cond_diff_denom = cond_norm * diff_norm
    cond_diff_cos = max(-1.0, min(1.0, cond_dot_diff / cond_diff_denom)) if cond_diff_denom > 1e-20 else 0.0
    return dict(
        cond_norm=cond_norm,
        pre_cfg_norm=pre_norm,
        post_cfg_norm=post_norm,
        scale_factor=scale_val,
        delta_pre_norm=delta_pre_norm,
        delta_post_norm=delta_post_norm,
        delta_retention_ratio=retention_ratio,
        delta_aligned_retention=aligned_retention,
        cond_diff_cosine=cond_diff_cos,
    )


def _summarize_cfg_modality(items, modality):
    rows = [item[modality] for item in items if item.get(modality) is not None]
    if not rows:
        return None
    keys = rows[0].keys()
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


class CausalCosmos3Pipeline:
    """Reuse native weights, preprocessing and packing for explicit generation."""

    def __init__(self, model, vae, processor, tokenize, config, *, device="cpu"):
        self.model = model.eval().requires_grad_(False)
        self.vae, self.processor, self.tokenize = vae, processor, tokenize
        self.config, self.device = copy.deepcopy(config), torch.device(device)
        self.source = self.config["source"]
        self.stage = config.get("stage", "action")
        if self.stage not in ("action", "video"):
            raise ValueError("Inference stage must be action or video")
        feedback_mode = config.get("feedback_mode", "latent")
        if feedback_mode not in ("latent", "pixel"):
            raise ValueError("feedback_mode must be 'latent' or 'pixel'")
        if self.stage == "action" and feedback_mode != "latent":
            raise ValueError("Action rollout only supports feedback_mode='latent'")
        self.feedback_mode = feedback_mode
        self.config["stage"] = self.stage
        self.config["feedback_mode"] = self.feedback_mode
        self.geometry = (VideoGeometry if self.stage == "video" else Geometry)(**config.get("geometry", {}))
        options = self.config.setdefault("sampling", {})
        enable_cfg = options.get("enable_cfg", False)
        if type(enable_cfg) is not bool:
            raise ValueError("sampling.enable_cfg must be a boolean")
        fixed_step = options.get("fixed_step_sampler_config") or getattr(
            model.config, "fixed_step_sampler_config", None
        )
        if fixed_step is not None:
            options["fixed_step_sampler_config"] = copy.deepcopy(fixed_step)
        if not enable_cfg:
            # CFG is off by default (effective guidance = 1.0), including distilled checkpoints.
            guidance = video_guidance = action_guidance = 1.0
        else:
            guidance = float(3.0 if options.get("guidance") is None else options["guidance"])
            video_guidance = float(guidance if options.get("video_guidance") is None else options["video_guidance"])
            action_guidance = float(guidance if options.get("action_guidance") is None else options["action_guidance"])
        options.update(
            enable_cfg=enable_cfg,
            guidance=guidance,
            video_guidance=video_guidance,
            action_guidance=action_guidance,
        )
        raw_enable_txt_steering = options.get("enable_txt_steering")
        if raw_enable_txt_steering is None:
            enable_txt_steering = bool(getattr(model.config, "enable_txt_steering", False))
        elif type(raw_enable_txt_steering) is bool:
            enable_txt_steering = raw_enable_txt_steering
        else:
            raise ValueError("sampling.enable_txt_steering must be None or a boolean")
        txt_steering_method = (
            getattr(model.config, "txt_steering_method", "multiplication")
            if options.get("txt_steering_method") is None
            else options["txt_steering_method"]
        )
        if txt_steering_method not in ("multiplication", "addition"):
            raise ValueError("txt_steering_method must be 'multiplication' or 'addition'")
        txt_steering_scale = (
            getattr(model.config, "txt_steering_scale", 1.3)
            if options.get("txt_steering_scale") is None
            else options["txt_steering_scale"]
        )
        txt_steering_min_timestep = (
            getattr(model.config, "txt_steering_min_timestep", 250.0)
            if options.get("txt_steering_min_timestep") is None
            else options["txt_steering_min_timestep"]
        )
        txt_steering_max_timestep = (
            getattr(model.config, "txt_steering_max_timestep", 1000.0)
            if options.get("txt_steering_max_timestep") is None
            else options["txt_steering_max_timestep"]
        )
        if (
            any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                for x in (txt_steering_scale, txt_steering_min_timestep, txt_steering_max_timestep)
            )
            or float(txt_steering_scale) <= 0.0
            or not 0.0 <= float(txt_steering_min_timestep) < float(txt_steering_max_timestep) <= 1000.0
        ):
            raise ValueError(
                "txt_steering_scale must be finite positive and 0 <= txt_steering_min_timestep < txt_steering_max_timestep <= 1000"
            )
        txt_steering_scale = float(txt_steering_scale)
        txt_steering_min_timestep = float(txt_steering_min_timestep)
        txt_steering_max_timestep = float(txt_steering_max_timestep)
        txt_steering_layer_range = (
            getattr(model.config, "txt_steering_layer_range", None)
            if options.get("txt_steering_layer_range") is None
            else options["txt_steering_layer_range"]
        )
        if txt_steering_layer_range is not None:
            num_layers = getattr(model.config, "num_hidden_layers", None)
            if (
                not isinstance(txt_steering_layer_range, (list, tuple))
                or len(txt_steering_layer_range) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in txt_steering_layer_range)
                or txt_steering_layer_range[0] < 0
                or txt_steering_layer_range[0] >= txt_steering_layer_range[1]
                or (num_layers is not None and txt_steering_layer_range[1] > num_layers)
            ):
                raise ValueError("txt_steering_layer_range must be None or valid [start, end) layer ints")
            txt_steering_layer_range = [int(txt_steering_layer_range[0]), int(txt_steering_layer_range[1])]
        options.update(
            enable_txt_steering=enable_txt_steering,
            txt_steering_method=txt_steering_method,
            txt_steering_scale=txt_steering_scale,
            txt_steering_min_timestep=txt_steering_min_timestep,
            txt_steering_max_timestep=txt_steering_max_timestep,
            txt_steering_layer_range=txt_steering_layer_range,
        )
        negative_prompt = options.get("negative_prompt")
        if negative_prompt is not None and not isinstance(negative_prompt, str):
            raise ValueError("sampling.negative_prompt must be None or a string")
        negative_text_ids = (
            torch.as_tensor(tokenize(negative_prompt), dtype=torch.long)
            if enable_cfg and negative_prompt is not None and negative_prompt.strip()
            else None
        )
        normalize_cfg, _ = _resolve_normalize_cfg(options.get("normalize_cfg", False))
        options["normalize_cfg"] = normalize_cfg
        cfg_diagnostics = options.get("cfg_diagnostics", False)
        if type(cfg_diagnostics) is not bool:
            raise ValueError("sampling.cfg_diagnostics must be a boolean")
        options["cfg_diagnostics"] = cfg_diagnostics
        self.history = options.get("history", 32)
        if type(self.history) is not int or self.history < 1:
            raise ValueError("history must be a positive integer")
        truncate_history = options.get("truncate_history", False if self.stage == "video" else True)
        if type(truncate_history) is not bool:
            raise ValueError("sampling.truncate_history must be a boolean")
        self.truncate_history = truncate_history
        options["truncate_history"] = truncate_history
        self.sampling_options = dict(
            steps=options.get("steps", 20),
            shift=float(options.get("shift", 1.0)),
            enable_cfg=enable_cfg,
            guidance=guidance,
            video_guidance=video_guidance,
            action_guidance=action_guidance,
            guidance_interval=options.get("guidance_interval"),
            normalize_cfg=normalize_cfg,
            cfg_diagnostics=cfg_diagnostics,
            enable_txt_steering=enable_txt_steering,
            txt_steering_method=txt_steering_method,
            txt_steering_scale=txt_steering_scale,
            txt_steering_min_timestep=txt_steering_min_timestep,
            txt_steering_max_timestep=txt_steering_max_timestep,
            txt_steering_layer_range=txt_steering_layer_range,
            fixed_step_sampler_config=fixed_step,
            seed=options.get("seed", 42),
            attention_backend=config.get("attention_backend", "grouped"),
            negative_text_ids=negative_text_ids,
            tokenize=tokenize,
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
        stage = config.get("stage", "action")
        model = load_trained_model(
            checkpoint,
            config_path=config.get("model_config"),
            device=device,
            dtype=dtype,
            ops_implementation=config.get("ops_implementation"),
            stage=stage,
        )
        vae = Cosmos3VideoVAE(config["vae"], device=device, dtype=dtype)
        processor = (
            None
            if stage == "video"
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

    def teacher_forcing(self, dataset, episode, start, horizon, *, task=None, prompt=None):
        if self.stage == "video":
            if task not in (None, "video"):
                raise ValueError("Video inference supports task=video")
            if type(horizon) is not int or horizon < 1:
                raise ValueError("Video frame count must be a positive integer")
            sample = read_video_teacher_window(
                dataset,
                episode,
                start,
                horizon,
                source=self.source,
                geometry=self.geometry,
                tokenize=self.tokenize,
                history=self.history,
                prompt=prompt,
            )
            return video_teacher_forcing(self, sample)
        sample = read_teacher_window(
            dataset,
            episode,
            start,
            horizon,
            source=self.source,
            processor=self.processor,
            geometry=self.geometry,
            tokenize=self.tokenize,
            task=task or "policy",
            history=self.history,
            prompt=prompt,
        )
        return teacher_forcing(self, sample)

    def rollout(self, *, dataset=None, input_npz=None, episode=0, start=0, horizon=32, fps=None, prompt=None):
        if (dataset is None) == (input_npz is None):
            raise ValueError("Choose exactly one dataset or initial NPZ input")
        if self.stage == "video" and (type(horizon) is not int or horizon < 1):
            raise ValueError("Video frame count must be a positive integer")
        common = dict(source=self.source, geometry=self.geometry, prompt=prompt)
        if input_npz is not None:
            if fps is None:
                raise ValueError("An initial NPZ requires explicit --fps")
            initial = read_npz_observation(
                input_npz,
                fps=fps,
                horizon=horizon,
                processor=self.processor,
                video_only=self.stage == "video",
                **common,
            )
        else:
            if self.stage == "video":
                initial = read_initial_video_observation(dataset, episode, start, horizon, **common)
            else:
                initial = read_initial_observation(
                    dataset, episode, start, horizon, processor=self.processor, **common
                )
        if self.stage == "video":
            result = (
                video_rollout_pixel(self, initial) if self.feedback_mode == "pixel" else video_rollout(self, initial)
            )
        else:
            result = rollout(self, initial)
        self.last_input_identity = initial.identity
        return result


# Block sampling


def noise_seed(seed, block, stream):
    return int(hashlib.sha256(f"cosmos3-inference-v1:{seed}:{block}:{stream}".encode()).hexdigest()[:16], 16) % 2**63


@torch.no_grad()
def sample_block(
    model,
    sample,
    block,
    *,
    steps=20,
    shift=1.0,
    enable_cfg=None,
    guidance=1.0,
    video_guidance=None,
    action_guidance=None,
    guidance_interval=None,
    normalize_cfg=False,
    cfg_diagnostics=False,
    enable_txt_steering=None,
    txt_steering_method=None,
    txt_steering_scale=None,
    txt_steering_min_timestep=None,
    txt_steering_max_timestep=None,
    txt_steering_layer_range=None,
    fixed_step_sampler_config=None,
    seed=42,
    seed_block=None,
    negative_text_ids=None,
    tokenize=None,
    attention_backend="grouped",
    initial_noise=None,
    position_options=None,
):
    """Sample one block; the clean sample supplies only causally visible context.

    Teacher forcing keeps the original clean video across calls. Rollout supplies
    decoded/re-encoded historical pixels and zero future pixels instead.
    ``initial_noise`` contains actual FP32 video/action tensors for strict oracles.
    """
    if enable_cfg is not None and type(enable_cfg) is not bool:
        raise ValueError("enable_cfg must be a boolean")
    if type(cfg_diagnostics) is not bool:
        raise ValueError("cfg_diagnostics must be a boolean")
    if enable_txt_steering is not None and type(enable_txt_steering) is not bool:
        raise ValueError("enable_txt_steering must be a boolean")
    txt_steering_overrides = {}
    if enable_txt_steering is not None:
        txt_steering_overrides["enable_txt_steering"] = enable_txt_steering
    if txt_steering_method is not None:
        if txt_steering_method not in ("multiplication", "addition"):
            raise ValueError("txt_steering_method must be 'multiplication' or 'addition'")
        txt_steering_overrides["txt_steering_method"] = txt_steering_method
    for key, raw in (
        ("txt_steering_scale", txt_steering_scale),
        ("txt_steering_min_timestep", txt_steering_min_timestep),
        ("txt_steering_max_timestep", txt_steering_max_timestep),
    ):
        if raw is not None:
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
                raise ValueError(f"{key} must be a finite number")
            txt_steering_overrides[key] = float(raw)
    if txt_steering_layer_range is not None:
        if (
            not isinstance(txt_steering_layer_range, (list, tuple))
            or len(txt_steering_layer_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in txt_steering_layer_range)
            or txt_steering_layer_range[0] < 0
            or txt_steering_layer_range[0] >= txt_steering_layer_range[1]
        ):
            raise ValueError("txt_steering_layer_range must be None or valid [start, end) layer ints")
        txt_steering_overrides["txt_steering_layer_range"] = [
            int(txt_steering_layer_range[0]),
            int(txt_steering_layer_range[1]),
        ]
    if txt_steering_overrides:
        eff_scale = txt_steering_overrides.get(
            "txt_steering_scale", float(getattr(model.config, "txt_steering_scale", 1.3))
        )
        eff_min = txt_steering_overrides.get(
            "txt_steering_min_timestep", float(getattr(model.config, "txt_steering_min_timestep", 250.0))
        )
        eff_max = txt_steering_overrides.get(
            "txt_steering_max_timestep", float(getattr(model.config, "txt_steering_max_timestep", 1000.0))
        )
        if eff_scale <= 0.0 or not 0.0 <= eff_min < eff_max <= 1000.0:
            raise ValueError(
                "txt_steering_scale must be finite positive and 0 <= txt_steering_min_timestep < txt_steering_max_timestep <= 1000"
            )
    _, cfg_norm_rho = _resolve_normalize_cfg(normalize_cfg)
    vg = 1.0 if enable_cfg is False else float(guidance if video_guidance is None else video_guidance)
    ag = 1.0 if enable_cfg is False else float(guidance if action_guidance is None else action_guidance)
    if steps < 1 or not all(math.isfinite(x) and x > 0 for x in (shift, guidance, vg, ag)):
        raise ValueError("steps, shift and guidance must be finite and positive")
    if guidance_interval is not None and (
        len(guidance_interval) != 2
        or not all(math.isfinite(t) for t in guidance_interval)
        or not 0 <= guidance_interval[0] < guidance_interval[1]
    ):
        raise ValueError("guidance_interval must be finite nonnegative [lo, hi] in model time with lo < hi")
    video = sample["video_latents"].float()
    has_action = sample.get("mode") != "video"
    action = sample["action"].to(video.device).float() if has_action else None
    size = sample["block_size"]
    start, stop = 1 + block * size, min(1 + (block + 1) * size, video.shape[1])
    if block < 0 or start >= stop:
        raise ValueError("Requested prediction block is outside the sample")
    vm = torch.zeros_like(video, dtype=torch.bool)
    vm[:, start:stop] = True
    vm[:, sample["condition_frame_indexes_vision"]] = False
    tensors = dict(video=video)
    masks, references = [vm.flatten()], [video.flatten()]
    channels = am = None
    if has_action:
        channels = sample["action_mask"].to(video.device).bool().expand_as(action)
        af = torch.as_tensor(sample["action_frame_ids"], device=video.device)
        am = ((af >= start) & (af < stop))[:, None] & channels
        am[sample["condition_frame_indexes_action"]] = False
        tensors["action"] = action
        masks.append(am.flatten())
        references.append(action.masked_fill(~channels, 0).flatten())
    active, reference = torch.cat(masks), torch.cat(references)
    sid = block if seed_block is None else seed_block
    seeds = {name: noise_seed(seed, sid, name) for name in tensors}
    if initial_noise is None:
        noises = [
            torch.randn(t.shape, generator=torch.Generator(device=t.device).manual_seed(seeds[name]), device=t.device)
            for name, t in tensors.items()
        ]
    else:
        noises = [initial_noise[name].to(device=video.device, dtype=torch.float32) for name in tensors]
        if any(n.shape != t.shape for n, t in zip(noises, tensors.values(), strict=True)):
            raise ValueError("Initial noise shapes must match video/action")
    latent = torch.where(active, torch.cat([n.flatten() for n in noises]), reference)

    def _pack_result(current, diagnostics=None):
        output = dict(
            video_latents=current[: video.numel()].reshape_as(video),
            seeds=seeds,
            cfg_diagnostics=diagnostics,
        )
        if has_action:
            output["action"] = current[video.numel() :].reshape_as(action).masked_fill(~channels, 0)
        return output

    if not active.any():
        return _pack_result(reference.clone())
    has_guided_scale = (vg != 1.0 or ag != 1.0) if has_action else (vg != 1.0)
    cfg_enabled = has_guided_scale if enable_cfg is None else (enable_cfg and has_guided_scale)
    if cfg_enabled and negative_text_ids is None:
        if tokenize is None:
            raise ValueError("CFG requires explicit negative/empty-prompt token IDs or a tokenize callback")
        negative_text_ids = torch.as_tensor(tokenize(format_prompt(sample, unconditional=True)), dtype=torch.long)
    dtype = next(model.parameters()).dtype
    v_len = video.numel()

    def predict(current, timestep, text_ids):
        branch = dict(sample)
        if text_ids is not None:
            branch["text_token_ids"] = text_ids
            branch["token_length"] += len(text_ids) - len(sample["text_token_ids"])
            if "text_steering_mask" in sample:
                branch["text_steering_mask"] = torch.zeros(len(text_ids), dtype=torch.bool, device=text_ids.device)
        frame_times = torch.zeros(video.shape[1], device=video.device, dtype=torch.float32)
        frame_times[start:stop] = timestep.float()
        inputs, spans, _ = pack_model_inputs(
            [branch],
            [current[:v_len].reshape_as(video)],
            [current[v_len:].reshape_as(action)] if has_action else None,
            timesteps=[frame_times],
            has_action=has_action,
            patch_size=model.config.patch_size,
            **(position_options or {}),
        )
        for key in ("video_tokens", "action_tokens", "state_tokens"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=dtype)
        if has_action:
            inputs["action_tokens"] = inputs["action_tokens"].masked_fill(~inputs["action_mask"], 0)
        outputs = model(**inputs, attention_backend=attention_backend, **txt_steering_overrides)
        pred_v = unpatchify_video(outputs.video[spans[0].current_video_rows], video.shape, model.config.patch_size)
        predictions = [pred_v.float().flatten()]
        if has_action:
            pred_a = outputs.action[spans[0].action_rows].masked_fill(~channels, 0)
            predictions.append(pred_a.float().flatten())
        return torch.cat(predictions).masked_fill(~active, 0)

    if fixed_step_sampler_config is None:
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        step_options = {}
    else:
        scheduler = FixedStepSampler(**fixed_step_sampler_config)
        seeds["sampler"] = noise_seed(seed, sid, "sampler")
        step_options = dict(generator=torch.Generator(device=video.device).manual_seed(seeds["sampler"]))
    scheduler.set_timesteps(steps, device=video.device, shift=float(shift))
    timesteps_cpu = scheduler.timesteps.detach().float().cpu().tolist()
    collect_video_diag = collect_action_diag = False
    if cfg_diagnostics and cfg_enabled:
        if has_action:
            has_active_video, has_active_action = (bool(x) for x in torch.stack((vm.any(), am.any())).cpu().tolist())
            collect_video_diag = has_active_video
            collect_action_diag = has_active_action
        else:
            collect_video_diag = bool(vm.any().cpu().item())
    pending_cfg_steps = []
    for timestep, timestep_val in zip(scheduler.timesteps, timesteps_cpu, strict=True):
        current = torch.where(active, latent, reference)
        velocity = predict(current, timestep, None)
        use_cfg = cfg_enabled and (
            guidance_interval is None or guidance_interval[0] < timestep_val < guidance_interval[1]
        )
        if use_cfg:
            unconditional = predict(current, timestep, negative_text_ids)
            conditional = velocity
            vel_v, stats_v = _apply_cfg_modality(
                conditional[:v_len], unconditional[:v_len], vg, cfg_norm_rho, collect_video_diag
            )
            if has_action:
                vel_a, stats_a = _apply_cfg_modality(
                    conditional[v_len:], unconditional[v_len:], ag, cfg_norm_rho, collect_action_diag
                )
                velocity = torch.cat((vel_v, vel_a))
            else:
                stats_a = None
                velocity = vel_v
            if cfg_diagnostics:
                pending_cfg_steps.append((timestep_val, stats_v, stats_a))
        latent = scheduler.step(velocity, timestep, current.unsqueeze(0), return_dict=False, **step_options)[0]
        latent = latent.squeeze(0).float()
        latent = torch.where(active, latent, reference)
        if not torch.isfinite(latent).all():
            raise ValueError("Nonfinite sampling state")
    cfg_step_records = []
    if pending_cfg_steps:
        flat_tensors = [t for _, sv, sa in pending_cfg_steps for t in (sv, sa) if t is not None]
        flat_values = iter(torch.stack(flat_tensors).float().cpu().tolist()) if flat_tensors else iter(())
        for timestep_val, sv, sa in pending_cfg_steps:
            cfg_step_records.append(
                dict(
                    timestep=timestep_val,
                    video=_unpack_cfg_modality_stats(next(flat_values)) if sv is not None else None,
                    action=_unpack_cfg_modality_stats(next(flat_values)) if sa is not None else None,
                )
            )
    diagnostics_payload = (
        dict(
            normalize_cfg_rho=cfg_norm_rho,
            guided_steps=len(cfg_step_records),
            video=_summarize_cfg_modality(cfg_step_records, "video"),
            action=_summarize_cfg_modality(cfg_step_records, "action"),
            steps=cfg_step_records,
        )
        if cfg_step_records
        else None
    )
    return _pack_result(latent, diagnostics_payload)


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
        generated = sample_block(pipe.model, encoded, index, seed_block=index, **pipe.sampling_options)
        physical = pipe.processor.decode(
            generated["action"].cpu(), sample["anchors"].repeat_interleave(block, 0), sample["action_mask"]
        )
        valid = min(block, real - index * block)
        actions.append(physical[index * block : index * block + valid])
        pixels = pipe.vae.decode(generated["video_latents"])
        videos.append(pixels[:, 1 + index * frames : 1 + index * frames + valid // pipe.geometry.video_stride])
        record = dict(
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
        if generated.get("cfg_diagnostics") is not None:
            record["cfg_diagnostics"] = generated["cfg_diagnostics"]
        records.append(record)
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


def rollout_sample(initial, state, latent_history, *, source, processor, geometry, tokenize, history_blocks, valid):
    """Build synthetic unknown targets directly from historical video latents."""
    latent_block = geometry.actions_per_block // geometry.actions_per_latent
    if latent_history.ndim != 4 or latent_history.shape[1] < 1:
        raise ValueError("Latent history must be a [C, T, H, W] tensor with at least the initial latent")
    context, remainder = divmod(latent_history.shape[1] - 1, latent_block)
    if remainder or not 1 <= valid <= geometry.actions_per_block:
        raise ValueError("Latent history must end on a complete action-block boundary")
    total = (context + 1) * geometry.actions_per_block
    state = processor.template.sanitize(state.cpu(), initial.state_mask)
    if not torch.isfinite(state).all():
        raise ValueError("Nonfinite physical feedback state")
    raw = dict(
        video=initial.image[:, :0],
        state=state.expand(total + 1, -1).clone(),
        action=state.expand(total, -1).clone(),
        state_mask=initial.state_mask,
        action_mask=initial.action_mask,
        real_action_steps=context * geometry.actions_per_block + valid,
    )
    # Initial observations and decoded actions are already in template channel order.
    canonical_processor = copy.copy(processor)
    canonical_processor.state_mapping = canonical_processor.action_mapping = None
    sample = make_sample(
        raw,
        source=source,
        processor=canonical_processor,
        geometry=geometry,
        tokenize=tokenize,
        caption=initial.caption,
        fps=initial.fps,
        task="policy",
        history=history_blocks,
    )
    sample.pop("video")
    future_latents = latent_history.new_zeros((latent_history.shape[0], latent_block, *latent_history.shape[2:]))
    sample["video_latents"] = torch.cat((latent_history, future_latents), dim=1)
    sample["condition_frame_indexes_vision"] = list(range(1 + context * latent_block))
    return sample, context


@torch.no_grad()
def rollout(pipe, initial):
    """Model-only open-loop rollout: generated video latents and absolute action feedback."""
    size = pipe.geometry.actions_per_block
    new_frames = size // pipe.geometry.video_stride
    latent_block = size // pipe.geometry.actions_per_latent
    context_limit = (pipe.history + latent_block - 1) // latent_block
    history_latent_limit = 1 + context_limit * latent_block
    state = initial.state.cpu().clone()
    initial_image = initial.image.cpu().clone()
    if initial_image.ndim != 4 or initial_image.shape[:2] != (3, 1):
        raise ValueError("Initial rollout observation requires a single RGB frame [3, 1, H, W]")
    encode_begin = time.monotonic()
    initial_latent = pipe.vae.encode_pack([{"video": initial_image}])[0]["video_latents"].to(pipe.device)
    encode_seconds = time.monotonic() - encode_begin
    if initial_latent.ndim != 4 or initial_latent.shape[1] != 1:
        raise ValueError("Encoded initial observation must contain exactly one video latent frame")
    latent_history = initial_latent
    full_latents = [initial_latent.cpu()]
    actions, records = [], []
    for index, start in enumerate(range(0, initial.horizon, size)):
        begin = time.monotonic()
        valid = min(size, initial.horizon - start)
        sample, context = rollout_sample(
            initial,
            state,
            latent_history,
            source=pipe.source,
            processor=pipe.processor,
            geometry=pipe.geometry,
            tokenize=pipe.tokenize,
            history_blocks=pipe.history,
            valid=valid,
        )
        for key in ("action", "states", "action_mask", "state_mask"):
            sample[key] = sample[key].to(pipe.device)
        generated = sample_block(pipe.model, sample, context, seed_block=index, **pipe.sampling_options)
        normalized = generated["action"][-size:].cpu()
        absolute = pipe.processor.decode(normalized, state.expand(size, -1), initial.action_mask)
        if not torch.isfinite(absolute).all():
            raise ValueError("Nonfinite decoded action")
        anchor = state.clone()
        actions.append(absolute[:valid])
        # Feedback always selects the final valid action, never a padded tail.
        state = absolute[valid - 1].clone()
        added_latents = generated["video_latents"][:, -latent_block:]
        if not torch.isfinite(added_latents).all():
            raise ValueError("Nonfinite generated video latents")
        full_latents.append(added_latents.cpu())
        latent_history = torch.cat((latent_history, added_latents), dim=1)
        if getattr(pipe, "truncate_history", True):
            latent_history = latent_history[:, -history_latent_limit:]
        latent_history = latent_history.contiguous()
        step_seconds = time.monotonic() - begin + (encode_seconds if index == 0 else 0.0)
        record = dict(
            block=index,
            valid_steps=valid,
            seeds=generated["seeds"],
            anchor=anchor.tolist(),
            feedback_state=state.tolist(),
            history_blocks=min(1 + context * latent_block, pipe.history),
            context_blocks=context,
            history_latent_frames=latent_history.shape[1],
            history_pixel_frames=1 + (latent_history.shape[1] - 1) * pipe.geometry.temporal_compression,
            latent_shape=list(sample["video_latents"].shape),
            padded_action_steps=size - valid,
            temporal_padding_frames=new_frames - valid // pipe.geometry.video_stride,
            state_clip_fraction=sample["state_clip_fraction"].tolist(),
            seconds=step_seconds,
            feedback="generated video latents and final valid absolute action",
        )
        if generated.get("cfg_diagnostics") is not None:
            record["cfg_diagnostics"] = generated["cfg_diagnostics"]
        records.append(record)
    decode_begin = time.monotonic()
    pixels = pipe.vae.decode(torch.cat(full_latents, dim=1))
    decode_seconds = time.monotonic() - decode_begin
    if records:
        records[-1]["vae_decode_seconds"] = decode_seconds
        records[-1]["seconds"] += decode_seconds
    if pixels.shape != (3, 1 + len(records) * new_frames, *initial_image.shape[-2:]):
        raise ValueError("Decoded pixels do not match the native input geometry")
    video = torch.cat((initial_image, pixels[:, 1 : 1 + initial.horizon // pipe.geometry.video_stride]), dim=1)
    return InferenceResult(
        video,
        torch.cat(actions),
        initial.action_mask.cpu(),
        _times(initial.horizon, initial.fps, 1, initial.timestamp + 1 / initial.fps),
        _times(video.shape[1], initial.fps, pipe.geometry.video_stride, initial.timestamp),
        "model_only_open_loop_action_as_state_latent_feedback",
        records,
        video_fps=initial.fps / pipe.geometry.video_stride,
        identity=initial.identity,
    )


@torch.no_grad()
def video_teacher_forcing(pipe, sample):
    """Generate video blocks with measured history, without any action/state input."""
    encoded = pipe.vae.encode_pack([sample])[0]
    encoded["video_latents"] = encoded["video_latents"].to(pipe.device)
    size, real = pipe.geometry.frames_per_block, sample["real_video_frames"]
    videos, records = [sample["video"][:, :1].cpu()], []
    for index, start in enumerate(range(1, real, size)):
        begin = time.monotonic()
        valid = min(size, real - start)
        generated = sample_block(pipe.model, encoded, index, seed_block=index, **pipe.sampling_options)
        pixels = pipe.vae.decode(generated["video_latents"])
        videos.append(pixels[:, start : start + valid])
        record = dict(
            block=index,
            valid_frames=valid,
            seeds=generated["seeds"],
            history_blocks=min(1 + index * pipe.geometry.latent_block_size, pipe.history),
            input_pixel_frames=sample["video"].shape[1],
            latent_shape=list(encoded["video_latents"].shape),
            temporal_padding_frames=max(0, start + size - real),
            seconds=time.monotonic() - begin,
            feedback="measured video history",
        )
        if generated.get("cfg_diagnostics") is not None:
            record["cfg_diagnostics"] = generated["cfg_diagnostics"]
        records.append(record)
    video = torch.cat(videos, dim=1)
    return InferenceResult(
        video,
        None,
        None,
        None,
        _times(real, sample["conditioning_fps"], 1, float(sample["timestamps"][0])),
        "teacher_forcing_video_measured_history",
        records,
        ground_truth_video=sample["video"][:, :real].cpu(),
        reconstruction=pipe.vae.decode(encoded["video_latents"])[:, :real],
        video_fps=sample["conditioning_fps"],
        identity=sample.get("identity", {}),
    )


def video_rollout_sample(initial, latent_history, *, source, geometry, tokenize, history_blocks, valid):
    """Build video-only unknown target latents directly from historical video latents."""
    latent_block = geometry.latent_block_size
    size = geometry.frames_per_block
    if latent_history.ndim != 4 or latent_history.shape[1] < 1:
        raise ValueError("Latent history must be a [C, T, H, W] tensor with at least the initial latent")
    context, remainder = divmod(latent_history.shape[1] - 1, latent_block)
    if remainder or not 1 <= valid <= size:
        raise ValueError("Latent history must end on a complete video-block boundary")
    padded_frames = 1 + (context + 1) * size
    real_frames = 1 + context * size + valid
    sample = make_video_sample(
        None,
        source=source,
        geometry=geometry,
        tokenize=tokenize,
        caption=initial.caption,
        fps=initial.fps,
        history=history_blocks,
        real_frames=real_frames,
        padded_frames=padded_frames,
        image_size=tuple(initial.image.shape[-2:]),
    )
    future_latents = latent_history.new_zeros((latent_history.shape[0], latent_block, *latent_history.shape[2:]))
    sample["video_latents"] = torch.cat((latent_history, future_latents), dim=1)
    sample["condition_frame_indexes_vision"] = list(range(1 + context * latent_block))
    return sample, context


@torch.no_grad()
def video_rollout(pipe, initial):
    """Encode initial frame once, feed generated video latents directly, and decode once at the end."""
    size = pipe.geometry.frames_per_block
    latent_block = pipe.geometry.latent_block_size
    context_limit = (pipe.history + latent_block - 1) // latent_block
    history_latent_limit = 1 + context_limit * latent_block
    initial_image = initial.image.cpu().clone()
    if initial_image.ndim != 4 or initial_image.shape[:2] != (3, 1):
        raise ValueError("Initial video rollout observation requires a single RGB frame [3, 1, H, W]")
    fps = initial.fps / pipe.geometry.video_stride(initial.fps)
    if initial.horizon == 1:
        return InferenceResult(
            initial_image,
            None,
            None,
            None,
            _times(1, fps, 1, initial.timestamp),
            "video_open_loop_latent_feedback",
            [],
            video_fps=fps,
            identity=initial.identity,
        )
    encode_begin = time.monotonic()
    initial_latent = pipe.vae.encode_pack([{"video": initial_image}])[0]["video_latents"].to(pipe.device)
    encode_seconds = time.monotonic() - encode_begin
    if initial_latent.ndim != 4 or initial_latent.shape[1] != 1:
        raise ValueError("Encoded initial observation must contain exactly one video latent frame")
    latent_history = initial_latent
    full_latents = [initial_latent.cpu()]
    records = []
    for index, start in enumerate(range(1, initial.horizon, size)):
        begin = time.monotonic()
        valid = min(size, initial.horizon - start)
        sample, context = video_rollout_sample(
            initial,
            latent_history,
            source=pipe.source,
            geometry=pipe.geometry,
            tokenize=pipe.tokenize,
            history_blocks=pipe.history,
            valid=valid,
        )
        generated = sample_block(pipe.model, sample, context, seed_block=index, **pipe.sampling_options)
        added_latents = generated["video_latents"][:, -latent_block:]
        if not torch.isfinite(added_latents).all():
            raise ValueError("Nonfinite generated video latents")
        full_latents.append(added_latents.cpu())
        truncate_history = getattr(pipe, "truncate_history", False)
        latent_history = torch.cat((latent_history, added_latents), dim=1)
        if truncate_history:
            latent_history = latent_history[:, -history_latent_limit:]
        latent_history = latent_history.contiguous()
        step_seconds = time.monotonic() - begin + (encode_seconds if index == 0 else 0.0)
        record = dict(
            block=index,
            valid_frames=valid,
            seeds=generated["seeds"],
            history_blocks=min(1 + context * latent_block, pipe.history),
            context_blocks=context,
            truncate_history=truncate_history,
            history_latent_frames=latent_history.shape[1],
            history_pixel_frames=1 + (latent_history.shape[1] - 1) * pipe.geometry.temporal_compression,
            latent_shape=list(sample["video_latents"].shape),
            temporal_padding_frames=size - valid,
            seconds=step_seconds,
            feedback="generated video latents",
        )
        if generated.get("cfg_diagnostics") is not None:
            record["cfg_diagnostics"] = generated["cfg_diagnostics"]
        records.append(record)
    decode_begin = time.monotonic()
    pixels = pipe.vae.decode(torch.cat(full_latents, dim=1))
    decode_seconds = time.monotonic() - decode_begin
    if records:
        records[-1]["vae_decode_seconds"] = decode_seconds
        records[-1]["seconds"] += decode_seconds
    if pixels.shape != (3, 1 + len(records) * size, *initial_image.shape[-2:]):
        raise ValueError("Decoded pixels do not match the native input geometry")
    video = torch.cat((initial_image, pixels[:, 1 : initial.horizon]), dim=1)
    return InferenceResult(
        video,
        None,
        None,
        None,
        _times(video.shape[1], fps, 1, initial.timestamp),
        "video_open_loop_latent_feedback",
        records,
        video_fps=fps,
        identity=initial.identity,
    )


@torch.no_grad()
def video_rollout_pixel(pipe, initial):
    """Feed generated uint8 pixels back through the VAE, reading no future observations."""
    size = pipe.geometry.frames_per_block
    latent_block = pipe.geometry.latent_block_size
    context_limit = (pipe.history + latent_block - 1) // latent_block
    history_pixel_limit = 1 + context_limit * size
    history = initial.image.cpu().clone()
    videos, records = [history.clone()], []
    for index, start in enumerate(range(1, initial.horizon, size)):
        begin = time.monotonic()
        valid = min(size, initial.horizon - start)
        context = (history.shape[1] - 1) // size
        future = torch.zeros((3, size, *history.shape[-2:]), dtype=torch.uint8)
        sample = make_video_sample(
            torch.cat((history, future), dim=1),
            source=pipe.source,
            geometry=pipe.geometry,
            tokenize=pipe.tokenize,
            caption=initial.caption,
            fps=initial.fps,
            history=pipe.history,
            real_frames=history.shape[1] + valid,
        )
        sample["condition_frame_indexes_vision"] = list(range(1 + context * latent_block))
        encoded = pipe.vae.encode_pack([sample])[0]
        encoded["video_latents"] = encoded["video_latents"].to(pipe.device)
        generated = sample_block(pipe.model, encoded, context, seed_block=index, **pipe.sampling_options)
        pixels = pipe.vae.decode(generated["video_latents"])
        if pixels.shape != (3, history.shape[1] + size, *history.shape[-2:]):
            raise ValueError("Decoded pixels do not match the native input geometry")
        added = pixels[:, -size:]
        videos.append(added[:, :valid])
        history = torch.cat((history, added), dim=1)[:, -history_pixel_limit:].contiguous()
        record = dict(
            block=index,
            valid_frames=valid,
            seeds=generated["seeds"],
            history_blocks=min(1 + context * latent_block, pipe.history),
            context_blocks=context,
            history_pixel_frames=history.shape[1],
            input_pixel_frames=sample["video"].shape[1],
            latent_shape=list(encoded["video_latents"].shape),
            temporal_padding_frames=size - valid,
            seconds=time.monotonic() - begin,
            feedback="generated uint8 video pixels",
        )
        if generated.get("cfg_diagnostics") is not None:
            record["cfg_diagnostics"] = generated["cfg_diagnostics"]
        records.append(record)
    video = torch.cat(videos, dim=1)
    fps = initial.fps / pipe.geometry.video_stride(initial.fps)
    return InferenceResult(
        video,
        None,
        None,
        None,
        _times(video.shape[1], fps, 1, initial.timestamp),
        "video_open_loop_pixel_feedback",
        records,
        video_fps=fps,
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
    np.savez_compressed(output / ("actions.npz" if result.actions is not None else "video.npz"), **arrays)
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
    cfg_blocks = [block["cfg_diagnostics"] for block in result.blocks if block.get("cfg_diagnostics") is not None]
    if cfg_blocks:
        metadata["cfg_diagnostics_summary"] = dict(
            normalize_cfg_rho=cfg_blocks[0]["normalize_cfg_rho"],
            blocks_recorded=len(cfg_blocks),
            guided_steps_per_block=[block["guided_steps"] for block in cfg_blocks],
            video=_summarize_cfg_modality(cfg_blocks, "video"),
            action=_summarize_cfg_modality(cfg_blocks, "action"),
        )
    (output / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return output
