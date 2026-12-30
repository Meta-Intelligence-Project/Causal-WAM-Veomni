# SPDX-License-Identifier: OpenMDW-1.1
"""Streaming causal Cosmos3 inference for one serial episode."""

import copy
import math
import pathlib
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
from time import perf_counter

import torch

from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.causal_cosmos3.transforms.layout import VIEW_ROLES, format_prompt, view_description
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry
from veomni.data.causal_cosmos3.transforms.tokenization import build_prompt_tokenizer, tokenize_prompt
from veomni.models import build_foundation_model
from veomni.models.checkpoint.weights import load_model_weights
from veomni.utils.device import create_event

from ..cosmos3_core.inference_cache import CachedIDMInference, CachedPolicyInference
from ..cosmos3_core.vae import Cosmos3VideoVAE
from ..cosmos3_transformer.configuration_cosmos3_transformer import Cosmos3Config
from . import sampling
from .types import BlockInput, BlockPrediction


_DEFAULT_OPS = dict(
    attn_implementation="eager", rotary_pos_emb_implementation="eager", rms_norm_implementation="eager"
)

# Model loading


def _empty_model(config, dtype, ops_implementation=None):
    config.weight_loading = {"initialize_missing_patterns": []}
    ops = {**_DEFAULT_OPS, **(ops_implementation or {})}
    return build_foundation_model(
        config,
        torch_dtype=str(dtype).split(".")[-1],
        init_device="meta",
        ops_implementation=OpsImplementationConfig(**ops),
    )


def load_trained_model(checkpoint, *, device="cpu", dtype=torch.bfloat16, ops_implementation=None):
    """Load complete trained weights using the checkpoint's own config.json."""
    checkpoint = pathlib.Path(checkpoint)
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing trained model configuration: {config_path}. "
            "Copy the matching training run's model_assets/config.json into the checkpoint directory."
        )
    config = Cosmos3Config.from_json_file(str(config_path))
    if config.action_interface != "shared" or config.action_dim != 55 or config.state_dim != 55:
        raise ValueError("Causal action inference requires the trained shared 55D action/state configuration")
    model = _empty_model(config, dtype, ops_implementation)
    load_model_weights(model, str(checkpoint), init_device=device)
    if model.weight_loading_report["mode"] != "complete":
        raise ValueError("Inference requires complete trained weights")
    return model.eval().requires_grad_(False)


def validate_task(task):
    if task not in ("policy", "inverse_dynamics"):
        raise ValueError(f"Expected policy or inverse_dynamics, got {task!r}")


def validate_inference_config(config):
    options = config.get("sampling", {})
    if "history" in options or "history" in config:
        raise ValueError("Remove history from inference config. Use sampling.max_blocks and sampling.context_mode.")
    if options.get("context_mode", "sliding") not in ("reset", "sliding"):
        raise ValueError("context_mode must be reset or sliding")
    if options.get("window_source", "rgb") not in ("rgb", "latent"):
        raise ValueError("window_source must be rgb or latent")
    if "max_blocks" in options and "max_blocks" in config:
        raise ValueError("Specify max_blocks only once, preferably under sampling")
    max_blocks = options.get("max_blocks", config.get("max_blocks"))
    if max_blocks is not None and (type(max_blocks) is not int or max_blocks < 1):
        raise ValueError("max_blocks must be a positive integer or null")
    if type(options.get("npu_graph", False)) is not bool:
        raise ValueError("sampling.npu_graph must be a boolean")
    if options.get("npu_graph"):
        if max_blocks is None:
            raise ValueError("sampling.npu_graph requires a finite max_blocks")
        if str(config.get("device", "cpu")).split(":", 1)[0] != "npu":
            raise ValueError("sampling.npu_graph requires an Ascend NPU")
        if config.get("attention_backend") != "npu_tnd" or config.get("dtype", "bfloat16") != "bfloat16":
            raise ValueError("sampling.npu_graph requires npu_tnd attention and bfloat16")
    if options.get("kv_cache", True) is not True:
        raise ValueError("Remove sampling.kv_cache from the YAML. Inference always uses KV caching.")
    if options.get("observation_mode", "streaming") != "streaming":
        raise ValueError("Remove sampling.observation_mode from the YAML. Inference always streams observations.")
    if "initial_noise" in config or "initial_noise" in options:
        raise ValueError("initial_noise is no longer supported")
    if type(config.get("return_video", False)) is not bool:
        raise ValueError("return_video must be a boolean")
    validate_task(config.get("task", "policy"))


# Inference pipeline


class CausalCosmos3Pipeline:
    """Run one episode at a time. Callers serialize resets, predictions and video reads."""

    def __init__(self, model, vae, processor, tokenize, config, *, device="cpu"):
        self.model = model.eval().requires_grad_(False)
        self.vae, self.processor, self.tokenize = vae, processor, tokenize
        self.config, self.device = copy.deepcopy(config), torch.device(device)
        self.timing = _PredictionTiming(self.device)
        self.source = self.config["source"]
        self.geometry = Geometry(**config.get("geometry", {}))
        if any(type(value) is not int for value in asdict(self.geometry).values()):
            raise ValueError("Inference geometry must contain positive integers")
        options = self.config.setdefault("sampling", {})
        validate_inference_config(dict(config, device=self.device))
        self.return_video = self.config.setdefault("return_video", False)
        # Accept matching legacy YAML without exporting fixed behavior as sampling options.
        options.pop("kv_cache", None)
        options.pop("observation_mode", None)
        fixed_step = options.get("fixed_step_sampler_config") or getattr(
            model.config, "fixed_step_sampler_config", None
        )
        if fixed_step is not None:
            options["fixed_step_sampler_config"] = copy.deepcopy(fixed_step)
            # The source inference entry uses distilled guidance, already learned by the student.
            options["guidance"] = 1.0
        self.context_mode = options.setdefault("context_mode", "sliding")
        self.window_source = options.setdefault("window_source", "rgb")
        # Also accept the top-level setting used by the segmented Policy server.
        self.max_blocks = options.setdefault("max_blocks", self.config.pop("max_blocks", None))
        # 按 CFG 分支和历史长度缓存图，跨 episode 复用时重新写入当前块的条件。
        self._policy_graphs = {} if options.setdefault("npu_graph", False) else None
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
        self.config["geometry"] = asdict(self.geometry)
        self.config.setdefault("attention_backend", self.sampling_options["attention_backend"])
        options.setdefault("seed", self.sampling_options["seed"])
        options.setdefault("steps", self.sampling_options["steps"])
        if model.config.patch_size != self.geometry.patch_size:
            raise ValueError("Model and source patch sizes differ")

        self.reset()

    @classmethod
    def from_pretrained(cls, checkpoint, config):
        if config.get("model_config") is not None:
            raise ValueError(
                "model_config is no longer supported in the inference YAML. "
                "Save the trained configuration as config.json inside the checkpoint directory."
            )
        validate_inference_config(config)
        device = config.get("device", "cpu")
        dtype = getattr(torch, config.get("dtype", "bfloat16"))
        model = load_trained_model(
            checkpoint,
            device=device,
            dtype=dtype,
            ops_implementation=config.get("ops_implementation"),
        )
        vae = Cosmos3VideoVAE(config["vae"], device=device, dtype=dtype)
        processor = ActionProcessor(
            config["statistics"],
            template=config["source"].get("action_template"),
            state_mapping=config["source"].get("state_mapping"),
            action_mapping=config["source"].get("action_mapping"),
        )
        tokenizer = build_prompt_tokenizer(config["tokenizer"])
        pipe = cls(model, vae, processor, partial(tokenize_prompt, tokenizer=tokenizer), config, device=device)
        pipe.config.update(
            dtype=str(dtype).removeprefix("torch."),
            device=str(pipe.device),
            ops_implementation={**_DEFAULT_OPS, **(config.get("ops_implementation") or {})},
        )
        pipe.loading_report = {
            **model.weight_loading_report,
            "vae": dict(source=config["vae"], loader="diffusers_pretrained", dtype=str(dtype)),
        }
        return pipe

    def bind_execution_device(self):
        if self.device.type != "cpu":
            torch.get_device_module(self.device).set_device(self.device)

    def reset(self, prompt=None, fps=None, *, camera_presence=None):
        """Clear the episode, optionally binding its caption and control FPS."""
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError(f"Expected nonempty prompt, got {prompt!r}")
        if fps is not None and (type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0):
            raise ValueError(f"Expected finite positive fps, got {fps!r}")
        # Once clearing starts, an unsuccessful device reset invalidates the old prefix.
        self.needs_reset = True
        self.timing.reset()
        self.caches = {}
        self._feedback = deque()
        self.vae.reset_stream()
        self.caption, self.fps = prompt, float(fps) if fps is not None else None
        self.camera_presence = camera_presence
        self.next_latent_index = 0
        self.video_prediction = []
        self.structured_prompt = self.image_size = self._masks = self._task = None
        self.needs_reset = False

    def get_video_prediction(self):
        """Return an independent CPU uint8 snapshot of every successful block."""
        return torch.cat(self.video_prediction, dim=1) if self.video_prediction else None

    def _validate_input(self, block):
        if self.needs_reset:
            raise RuntimeError("Episode requires reset")
        if self.caption is None or self.fps is None:
            raise ValueError("Bind both prompt and fps with reset before inference")
        if not isinstance(block, BlockInput):
            raise TypeError("Expected BlockInput")
        validate_task(block.task)
        if self._task is not None and block.task != self._task:
            raise ValueError(f"Expected task {self._task!r}, got {block.task!r}")
        frames = self.geometry.video_frames_per_block if self.next_latent_index else 1
        pixels = block.pixels
        if (
            not isinstance(pixels, torch.Tensor)
            or pixels.device.type != "cpu"
            or pixels.dtype != torch.uint8
            or pixels.ndim != 4
            or tuple(pixels.shape[:2]) != (3, frames)
        ):
            raise ValueError(
                f"Expected CPU uint8 pixels [3,{frames},H,W], got {getattr(pixels, 'shape', None)} {getattr(pixels, 'dtype', None)}"
            )
        hw = tuple(pixels.shape[-2:])
        if min(hw) < 1 or any(x % self.geometry.spatial_compression for x in hw) or self.image_size not in (None, hw):
            raise ValueError(f"Expected aligned pixels of fixed geometry {self.image_size}, got {hw}")
        for name, mask in (("state", block.state_mask), ("action", block.action_mask)):
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.device.type != "cpu":
                raise ValueError(f"Expected CPU bool {name}_mask")
            self.processor.template.validate_valid_mask(mask)
            if not mask.any() or (self.processor.statistics and (mask & ~self.processor.statistics[name][2]).any()):
                raise ValueError(f"Empty or uncovered {name}_mask")
        if self._masks is not None and not all(
            torch.equal(a, b) for a, b in zip(self._masks, (block.state_mask, block.action_mask), strict=True)
        ):
            raise ValueError("Episode state_mask/action_mask changed")
        if (self.processor.template.required_anchor_mask(block.action_mask) & ~block.state_mask).any():
            raise ValueError("Action channels require measured anchor channels")
        anchor = block.anchor_state
        if not isinstance(anchor, torch.Tensor) or anchor.shape != (55,) or anchor.device.type != "cpu":
            raise ValueError("Expected CPU physical anchor_state [55]")
        return self.processor.template.sanitize(anchor, block.state_mask)

    def update_und_cache(self, *, image_size, task=None):
        if self.caches:
            raise RuntimeError("Text already prepared")
        viewpoint = self.source.get("viewpoint", "concat_view")
        presence = self.camera_presence or (True,) * len(VIEW_ROLES[viewpoint])
        self.structured_prompt = format_prompt(
            dict(
                caption=self.caption,
                image_size=image_size,
                viewpoint=viewpoint,
                camera_presence=presence,
                additional_view_description=view_description(viewpoint, presence),
                conditioning_fps=self.fps / self.geometry.video_stride,
            )
        )
        branches = {"cond": torch.as_tensor(self.tokenize(self.structured_prompt), dtype=torch.long)}
        options = self.sampling_options
        if options["guidance"] != 1:
            branches["uncond"] = options["negative_text_ids"]
        self.image_size = image_size
        frame_shape = (
            self.model.config.latent_channels,
            *(v // self.geometry.spatial_compression for v in image_size),
        )
        task = self.config.get("task", "policy") if task is None else task
        cache_type = {"policy": CachedPolicyInference, "inverse_dynamics": CachedIDMInference}[task]
        self.caches = {
            name: cache_type(
                self.model,
                frame_shape,
                text_ids=ids,
                block_size=self.geometry.actions_per_block // self.geometry.actions_per_latent,
                actions_per_block=self.geometry.actions_per_block,
                conditioning_fps=self.fps / self.geometry.video_stride,
                conditioning_fps_action=self.fps,
                attention_backend=options["attention_backend"],
                position_options=options["position_options"],
            )
            for name, ids in branches.items()
        }
        self._task = task

    def _encode_observation(self, pixels):
        """Advance both VAE streams once for a single observation chunk."""
        with self.timing.measure("vae_encode_ms"):
            observed = self.vae.encode_stream(pixels).to(self.device)
        decoded = self.vae.decode_stream(observed)
        if decoded.shape != pixels.shape or decoded.dtype != torch.uint8 or decoded.device.type != "cpu":
            raise ValueError(
                f"Observed decoder returned {decoded.shape} {decoded.dtype}, expected CPU uint8 {pixels.shape}"
            )
        return observed

    def update_video_cache(self, pixels, *, task=None):
        if not self.caches:
            self.update_und_cache(image_size=tuple(pixels.shape[-2:]), task=task)
        start = self.next_latent_index
        block_size = self.geometry.actions_per_block // self.geometry.actions_per_latent
        chunks = (pixels,)
        reanchor = False
        reuse_latents = False
        if start and self.max_blocks is not None:
            endpoint = start + block_size - 1
            if self.context_mode == "sliding":
                # Store only complete feedback blocks. The oldest endpoint becomes
                # the next anchor, followed by max_blocks - 1 causal updates.
                reuse_latents = self.window_source == "latent"
                chunk = self._encode_observation(pixels) if reuse_latents else pixels.clone()
                self._feedback.append(chunk)
                chunks = (chunk,)
                if len(self._feedback) == self.max_blocks:
                    anchor = self._feedback.popleft()[:, -1:]
                    chunks = (anchor, *self._feedback)
                    start = endpoint - len(self._feedback) * block_size
                    reanchor = True
            elif endpoint % (self.max_blocks * block_size) == 0:
                chunks = (pixels[:, -1:],)
                start = endpoint
                reanchor = True

        if reanchor and not reuse_latents:
            self.vae.reset_stream()
        # Preserve the clean block attention boundaries during replay. Concatenating
        # all latents into one prefill would expose later frames to earlier blocks.
        for index, chunk in enumerate(chunks):
            observed = chunk if reuse_latents else self._encode_observation(chunk)
            with self.timing.measure("kv_update_ms"):
                for cache in self.caches.values():
                    cache.update(observed, start_frame=start, reanchor=reanchor and index == 0)
            start += observed.shape[1]
        self.next_latent_index = start
        return reanchor

    def _sample_stage(self, *, stage, start_frame, tables_by_branch, action_mask, state=None, state_mask=None):
        if self.next_latent_index != start_frame:
            raise RuntimeError("Stale prediction range")
        options = {
            key: value
            for key, value in self.sampling_options.items()
            if key not in ("negative_text_ids", "attention_backend", "position_options")
        }
        with self.timing.measure("denoise_ms"):
            return sampling.sample_block(
                self.caches,
                tables_by_branch,
                predict=stage,
                policy_graphs=self._policy_graphs,
                start_frame=start_frame,
                state=state,
                state_mask=state_mask,
                action_mask=action_mask,
                **options,
            )

    @torch.no_grad()
    def predict_next_block(self, block_input: BlockInput) -> BlockPrediction:
        """Commit one observed prefix update and return one prediction with per-block timings."""
        block = block_input
        anchor = self._validate_input(block)
        state, _ = self.processor.normalize(anchor[None].float(), block.state_mask, "state")
        try:
            self.timing.begin()
            context_reset = self.update_video_cache(block.pixels, task=block.task)
            n = self.next_latent_index
            tables_by_branch = {name: cache.prediction_tables(n) for name, cache in self.caches.items()}
            args = dict(
                start_frame=n,
                tables_by_branch=tables_by_branch,
                action_mask=block.action_mask.to(self.device),
            )
            state = state.to(self.device)
            state_mask = block.state_mask.to(self.device)
            if block.task == "policy":
                video, actions, seeds = self._sample_stage(
                    stage="video_action", state=state, state_mask=state_mask, **args
                )
            else:
                video, _, video_seeds = self._sample_stage(stage="video", **args)
                with ExitStack() as stack:
                    with self.timing.measure("kv_update_ms"):
                        for name, cache in self.caches.items():
                            stack.enter_context(cache.temporary_video(video, tables_by_branch[name], n))
                    _, actions, action_seeds = self._sample_stage(
                        stage="action", state=state, state_mask=state_mask, **args
                    )
                    seeds = dict(video=video_seeds, action=action_seeds)
            size = self.geometry.actions_per_block
            count = size // self.geometry.actions_per_latent
            frames = self.geometry.video_frames_per_block
            cache = self.caches["cond"]
            channels, height, width = cache.frame_shape
            if n != self.next_latent_index or video.shape != (channels, count, height, width):
                raise RuntimeError("Prediction latent range or geometry changed before decode")
            physical = self.processor.decode(actions.cpu(), anchor.expand(size, -1), block.action_mask)
            if not torch.isfinite(physical).all():
                raise ValueError("Nonfinite physical action")
            pixels = self.vae.decode_stream(video, commit_cache=False)
            if (
                pixels.shape != (3, frames, *self.image_size)
                or pixels.dtype != torch.uint8
                or pixels.device.type != "cpu"
            ):
                raise ValueError("Decoded block differs from expected CPU RGB geometry")
            action_start = (n - 1) * self.geometry.actions_per_latent
            video_start = 1 + (n - 1) * self.geometry.temporal_compression
            result = BlockPrediction(
                actions=physical,
                video_latents=video,
                video=pixels.clone() if self.return_video else None,
                action_mask=block.action_mask.clone(),
                valid_video_frames=frames,
                seeds=seeds,
                latent_range=(n, n + count),
                action_range=(action_start, action_start + size),
                video_range=(video_start, video_start + frames),
                structured_prompt=self.structured_prompt,
                geometry=asdict(self.geometry),
                context_reset=context_reset,
                timing=self.timing.finish(),
            )
            self._masks = block.state_mask.clone(), block.action_mask.clone()
            self.video_prediction.append(pixels)
            return result
        except Exception:
            self.needs_reset = True
            self.timing.reset()
            self.caches.clear()
            if self._policy_graphs is not None:
                self._policy_graphs.clear()
            self._feedback.clear()
            self.vae.reset_stream()
            raise


class _PredictionTiming:
    """Collect stage intervals only while a single prediction is in progress."""

    def __init__(self, device):
        self.cpu = device.type == "cpu"
        self.events = []
        self.totals = None

    def reset(self):
        self.events.clear()
        self.totals = None

    def begin(self):
        self.events.clear()
        self.totals = dict(vae_encode_ms=0.0, kv_update_ms=0.0, denoise_ms=0.0)

    @contextmanager
    def measure(self, name):
        if self.totals is None:
            # Standalone cache updates do not belong to a prediction.
            yield
        elif self.cpu:
            started = perf_counter()
            yield
            self.totals[name] += (perf_counter() - started) * 1000
        else:
            start, end = create_event(enable_timing=True), create_event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events.append((name, start, end))

    def finish(self):
        # All markers are on the prediction stream. Wait once after CPU transfers.
        if self.events:
            self.events[-1][2].synchronize()
            for name, start, end in self.events:
                self.totals[name] += start.elapsed_time(end)
        snapshot = self.totals
        self.reset()
        return snapshot
