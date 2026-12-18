# SPDX-License-Identifier: OpenMDW-1.1
"""Causal Cosmos3 Policy inference session with unified55 actions and session-owned VAE/KV caches."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from veomni.data.causal_cosmos3.readers.observation import InitialObservation
from veomni.data.causal_cosmos3.transforms.layout import camera_layout
from veomni.models.diffusers.causal_cosmos3.inference import (
    ObservationSequence,
    rollout_sample,
    sample_rollout_block,
    sample_window_block,
    validate_rollout_task,
    write_video,
)

from .adapter import Unified55Adapter


CAMERA_KEYS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def build_adapter(pipe):
    """Resolve exact source masks; group-statistics validity is not an execution mask."""
    config = dict(pipe.config.get("adapter", {}))
    if ("state_mask" in config) != ("action_mask" in config):
        raise ValueError("adapter must specify both state_mask and action_mask")
    if "state_mask" not in config:
        statistics = pipe.config["statistics"]
        if isinstance(statistics, (str, Path)):
            statistics = json.loads(Path(statistics).read_text())
        sources = statistics.get("provenance", {}).get("sources", [])
        pairs = {(tuple(s["state_mask"]), tuple(s["action_mask"])) for s in sources}
        if len(pairs) != 1:
            raise ValueError("Statistics need identical source masks, or configure adapter.state_mask/action_mask")
        sm, am = pairs.pop()
        config.update(state_mask=sm, action_mask=am)
    adapter = Unified55Adapter(pipe.processor.template, **config)
    if pipe.processor.statistics is None:
        raise ValueError("Serving requires measured training statistics")
    for name, mask in (("state", adapter.state_mask), ("action", adapter.action_mask)):
        if (mask & ~pipe.processor.statistics[name][2]).any():
            raise ValueError(f"{name} statistics do not cover the adapter mask")
    for key, expected in (
        ("actions_per_block", pipe.geometry.actions_per_block),
        ("video_stride", pipe.geometry.video_stride),
        ("temporal_compression_factor", pipe.geometry.temporal_compression),
    ):
        if pipe.processor.statistics_geometry.get(key, expected) != expected:
            raise ValueError(f"Statistics geometry differs for {key}")
    return adapter


class CausalInferenceSession:
    """One session per connection, with full-block real camera/state feedback."""

    def __init__(self, pipe, *, fps, adapter=None, task="policy", max_blocks=None):
        validate_rollout_task(task)
        if max_blocks is not None and (type(max_blocks) is not int or max_blocks < 1):
            raise ValueError("max_blocks must be None or a positive integer matching training candidates.max_blocks")
        self.task = task
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Action/control FPS must be finite and positive")
        if pipe.source.get("viewpoint", "concat_view") != "concat_view":
            raise ValueError("Online inference serving requires concat_view")
        self.pipe, self.fps, self.max_blocks = pipe, float(fps), max_blocks
        self.adapter = adapter or build_adapter(pipe)
        self.size = pipe.geometry.actions_per_block
        latent_block = self.size // pipe.geometry.actions_per_latent
        self.history_latents = (
            min(pipe.history, 1 + (max_blocks - 1) * latent_block) if max_blocks is not None else pipe.history
        )
        self.history_limit = 1 + math.ceil(self.history_latents / latent_block) * self.size // pipe.geometry.video_stride
        self.reset()

    @property
    def metadata(self):
        return dict(
            protocol="cosmos-causal-action-v2",
            implementation="veomni-observation-kv" if self.pipe.kv_cache else "veomni-full-pack",
            observation_mode=self.pipe.observation_mode,
            observation_streaming=self.observations is not None,
            observation_chunk_steps=self.pipe.geometry.actions_per_latent,
            kv_cache=self.pipe.kv_cache,
            mode=self.task,
            action_dim=55,
            actions_per_block=self.size,
            execute_steps=self.size,
            steps=self.pipe.sampling_options["steps"],
            seed=self.pipe.sampling_options["seed"],
            fps=self.fps,
            video_stride=self.pipe.geometry.video_stride,
            video_fps=self.fps / self.pipe.geometry.video_stride,
            video_decode_mode="whole_sequence",
            prediction_video_fps=self.fps / self.pipe.geometry.video_stride,
            camera_keys=list(CAMERA_KEYS),
            history_latents=self.history_latents,
            max_blocks=self.max_blocks,
            **self.adapter.metadata,
        )

    def _reset_segment(self, start_step=0):
        """Reset VAE stream, KV cache, and local RoPE positions while keeping global episode state."""
        self.observations = ObservationSequence(self.pipe) if self.pipe.observation_mode == "streaming" else None
        self.kv_caches = self.observations.caches if self.observations is not None else {}
        self.history = None
        self.segment_block = 0
        self.segment_start_step = start_step

    def reset(self):
        self._reset_segment(0)
        self.prompt = self.control_mode = self.camera_shapes = None
        self.revision = self.observation_step = 0
        self.needs_reset = self.record_video = False
        self.video_latents = []
        self.pending_frame = None
        self.pending_latents = []
        self.pending_steps = 0

    def _observe(self, request):
        """Preencode arrived camera groups while the client executes the current block."""
        if self.observations is None or not self.revision:
            raise ValueError("Observation streaming requires streaming mode and an initial inference")
        step = request.get("observation_step")
        previous = self.observation_step + self.pending_steps
        group = self.pipe.geometry.actions_per_latent
        if type(step) is not int or not previous < step <= self.observation_step + self.size:
            raise ValueError("Observations must advance within the current action block")
        count = step - previous
        if count % group:
            raise ValueError(f"Observations require complete groups of {group} control steps")
        cameras, shapes = self._observation_cameras(request, count)
        pixels = self._compose(cameras)
        will_reset = self.max_blocks is not None and self.segment_block >= self.max_blocks
        if will_reset:
            # Keep the latest arrived RGB frame so the next segment starts from the current observation.
            self.pending_frame = pixels[:, -1:].clone()
        else:
            try:
                latent = self.observations.encoder.encode(pixels)
            except Exception:
                self.reset()
                self.needs_reset = True
                raise
            if self.pending_frame is None:
                # Own only one frame for sample geometry; a view would retain the whole RGB group.
                self.pending_frame = pixels[:, :1].clone()
            self.pending_latents.append(latent)
        self.pending_steps += count
        self.camera_shapes = shapes
        return dict(observed=True, observation_step=step, pending_steps=self.pending_steps)

    def _observation_cameras(self, request, count, *, initial=False):
        """Accept full-rate feedback or explicitly sampled control-step endpoints."""
        stride = request.get("observation_stride", 1)
        video_stride = self.pipe.geometry.video_stride
        if type(stride) is not int or stride not in (1, video_stride) or (initial and stride != 1):
            raise ValueError("observation_stride must be 1 for the initial frame, otherwise 1 or video_stride")
        if count % stride:
            raise ValueError("Observations must contain complete observation_stride groups")
        cameras, shapes = self._cameras(request.get("obs"), count // stride)
        if not initial:
            remaining_stride = video_stride // stride
            cameras = {key: value[remaining_stride - 1 :: remaining_stride] for key, value in cameras.items()}
        return cameras, shapes

    def _cameras(self, obs, count):
        if isinstance(obs, dict):
            cameras = {key: np.asarray(obs[key]) for key in CAMERA_KEYS}
            cameras = {key: value[None] if value.ndim == 3 else value for key, value in cameras.items()}
        elif isinstance(obs, list) and len(obs) == count and all(isinstance(frame, dict) for frame in obs):
            cameras = {key: np.stack([frame[key] for frame in obs]) for key in CAMERA_KEYS}
        else:
            raise ValueError(f"obs must contain {count} RGB frames for each camera")
        for key, value in cameras.items():
            if (
                value.dtype != np.uint8
                or value.ndim != 4
                or value.shape[0] != count
                or value.shape[-1] != 3
                or min(value.shape[1:3]) < 2
            ):
                raise ValueError(f"{key} must be RGB uint8 [{count},H,W,3]")
        shapes = {key: value.shape[1:] for key, value in cameras.items()}
        if self.camera_shapes is not None and shapes != self.camera_shapes:
            raise ValueError("Camera shapes changed; reset before changing camera geometry")
        return cameras, shapes

    def _compose(self, cameras):
        """Match the training bucket/rectangles and PyAV BICUBIC camera resize."""
        import av
        from av.video.reformatter import Interpolation

        head = cameras[CAMERA_KEYS[0]]
        roles = dict(zip(("head", "left", "right"), CAMERA_KEYS, strict=True))
        info = dict(features={CAMERA_KEYS[0]: dict(shape=head.shape[1:], names=["height", "width", "channels"])})
        layout = camera_layout(info, roles, self.pipe.source.get("resolution", "256"), "concat_view")
        height = max(c.top + c.height for c in layout)
        width = max(c.left + c.width for c in layout)
        result = np.zeros((3, len(head), height, width), dtype=np.uint8)
        for camera in layout:
            for index, pixels in enumerate(cameras[camera.key]):
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")
                resized = frame.reformat(
                    height=camera.height, width=camera.width, format="rgb24", interpolation=Interpolation.BICUBIC
                ).to_ndarray()
                result[:, index, camera.top : camera.top + camera.height, camera.left : camera.left + camera.width] = (
                    resized.transpose(2, 0, 1)
                )
        return torch.from_numpy(result)

    def finish_video(self):
        if not self.record_video or len(self.video_latents) < 2:
            raise ValueError("No prediction video recorded; reset with record_video=True before inference")
        pixels = self.pipe.vae.decode(torch.cat(self.video_latents, dim=1))
        fps = self.fps / self.pipe.geometry.video_stride
        with TemporaryDirectory(prefix="veomni-inference-") as directory:
            path = Path(directory) / "prediction.mp4"
            write_video(path, pixels.cpu(), fps)
            result = dict(video_mp4=path.read_bytes(), video_frames=pixels.shape[1], video_fps=fps)
        self.video_latents.clear()
        self.record_video = False
        return result

    @torch.no_grad()
    def infer(self, request):
        if not isinstance(request, dict):
            raise ValueError("Request must be a dictionary")
        if "state_mask" in request or "action_mask" in request:
            raise ValueError("Masks are configured on the server")
        if request.get("reset", False):
            self.reset()
            self.prompt = request.get("prompt")
            self.control_mode = request.get("control_mode")
            self.record_video = bool(request.get("record_video", False))
            if "obs" not in request:
                return dict(reset=True, observation_step=0)
        if self.needs_reset:
            raise ValueError("Previous inference failed; send reset before continuing")
        if request.get("finish_video", False):
            return self.finish_video()
        prompt = request.get("prompt", self.prompt)
        mode = request.get("control_mode", self.control_mode)
        if mode is not None and mode not in self.adapter.available_control_modes:
            raise ValueError(f"Unsupported control_mode={mode!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty prompt is required")
        if self.revision and (prompt != self.prompt or mode != self.control_mode):
            raise ValueError("Changing prompt/control_mode requires reset")
        if request.get("observe_only", False):
            return self._observe(request)
        expected = self.observation_step + (self.size if self.revision else 0)
        step = request.get("observation_step")
        if type(step) is not int or step != expected:
            raise ValueError(f"Expected observation_step={expected}; duplicate/out-of-order feedback")
        if self.revision and (
            type(request.get("executed_steps")) is not int or request["executed_steps"] != self.size
        ):
            raise ValueError(f"Feedback requires exactly {self.size} executed actions")
        if self.pending_steps:
            if "obs" in request:
                raise ValueError("Do not resend obs after streaming observations")
            if self.pending_steps != self.size:
                raise ValueError("Complete the streamed observation block before inference")
            shapes = self.camera_shapes
            pixels = self.pending_frame
        else:
            cameras, shapes = self._observation_cameras(
                request, self.size if self.revision else 1, initial=not self.revision
            )
            pixels = self._compose(cameras)
        context_reset = bool(self.max_blocks is not None and self.segment_block >= self.max_blocks)
        if context_reset:
            # Restart VAE stream, KV cache, and RoPE positions from the latest RGB frame so
            # temporal context stays strictly within training candidates.max_blocks.
            self._reset_segment(step)
            pixels = pixels[:, -1:].contiguous()
            self.pending_latents.clear()
        state = torch.from_numpy(self.adapter.assemble_state(request.get("state")))
        state = self.pipe.processor.template.sanitize(state, self.adapter.state_mask)
        # Streaming keeps history in VAE/KV; one RGB frame suffices to build the sample.
        history = pixels[:, :1]
        if self.observations is None:
            history = pixels if self.history is None else torch.cat((self.history, pixels), dim=1)
            history = history[:, -self.history_limit :].contiguous()
        initial = InitialObservation(
            history[:, :1],
            state,
            self.adapter.state_mask,
            self.adapter.action_mask,
            prompt,
            self.fps,
            self.size,
            0.0,
            {},
        )
        try:
            sample, context = rollout_sample(
                initial,
                state,
                history,
                source=self.pipe.source,
                processor=self.pipe.processor,
                geometry=self.pipe.geometry,
                tokenize=self.pipe.tokenize,
                history_blocks=self.pipe.history,
                valid=self.size,
                task=self.task,
            )
            if self.observations is not None:
                observed = torch.cat(self.pending_latents, dim=1) if self.pending_latents else None
                encoded, block = self.observations.prepare(sample, pixels, self.segment_block, observed=observed)
                generated = sample_rollout_block(
                    self.pipe,
                    encoded,
                    block,
                    revision=self.revision,
                    task=self.task,
                    kv_cache=self.kv_caches if self.pipe.kv_cache else None,
                )
            else:
                encoded = self.pipe.vae.encode_pack([sample])[0]
                for key in ("video_latents", "action", "states", "action_mask", "state_mask"):
                    encoded[key] = encoded[key].to(self.pipe.device)
                generated = sample_window_block(
                    self.pipe, encoded, context, revision=self.revision, rollout_task=self.task
                )
            action = self.pipe.processor.decode(
                generated["action"][-self.size :].cpu(), state.expand(self.size, -1), self.adapter.action_mask
            ).numpy()
            split = self.adapter.split_actions(action)
            if self.record_video:
                latent = generated["video_latents"].cpu()
                if not self.video_latents:
                    self.video_latents.append(encoded["video_latents"][:, :1].cpu().clone())
                keep = self.size // self.pipe.geometry.actions_per_latent
                self.video_latents.append(latent[:, -keep:].clone())
        except Exception:
            self.reset()
            self.needs_reset = True
            raise
        self.history = history if self.observations is None else None
        self.camera_shapes = shapes
        self.prompt, self.control_mode, self.observation_step = prompt, mode, step
        self.segment_block += 1
        self.revision += 1
        self.pending_frame = None
        self.pending_latents.clear()
        self.pending_steps = 0
        response = dict(
            action=split,
            available_control_modes=self.adapter.available_control_modes,
            execute_steps=self.size,
            observation_step=step,
            revision=self.revision,
            segment_start_step=self.segment_start_step,
            segment_block=self.segment_block - 1,
            context_reset=context_reset,
        )
        if self.revision == 1:
            response["structured_prompt"] = json.loads(sample["prompt"])
        return response
