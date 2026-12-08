# SPDX-License-Identifier: OpenMDW-1.1
"""Measured-feedback Policy serving with a sliding-window RGB ring buffer."""

import json
import math
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from veomni.data.causal_cosmos3.readers.observation import InitialObservation
from veomni.data.causal_cosmos3.transforms.layout import camera_layout
from veomni.models.diffusers.causal_cosmos3.inference import observation_sample, sample_block, write_video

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
    """Sliding-window RGB ring-buffer session with full-window VAE re-encoding.

    Maintains a ``(max_blocks - 1) * actions_per_block + 1`` frame composed-RGB
    ring buffer at control FPS (97 frames for ``max_blocks=4``,
    ``actions_per_block=32``) and re-encodes stride-aligned historical blocks
    with the stateless VAE on each request for configurable receding-horizon
    control without 128-step hard context resets.
    """

    def __init__(self, pipe, *, fps, max_blocks=4, receding_horizon=None, adapter=None):
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Action/control FPS must be finite and positive")
        if type(max_blocks) is not int or max_blocks < 1:
            raise ValueError("max_blocks must be a positive integer matching the training window")
        if pipe.source.get("viewpoint", "concat_view") != "concat_view":
            raise ValueError("Online inference serving requires concat_view")
        self.pipe, self.fps, self.max_blocks = pipe, float(fps), max_blocks
        self.adapter = adapter or build_adapter(pipe)
        self.size = pipe.geometry.actions_per_block
        self.video_stride = pipe.geometry.video_stride
        self.temporal_compression = pipe.geometry.temporal_compression
        self.latent_block = self.size // pipe.geometry.actions_per_latent
        self.history_latents = 1 + (max_blocks - 1) * self.latent_block
        receding_horizon = self.size if receding_horizon is None else receding_horizon
        if type(receding_horizon) is not int or not 1 <= receding_horizon <= self.size:
            raise ValueError(f"receding_horizon must be an integer in [1, {self.size}]")
        self.receding_horizon = receding_horizon
        self.rgb_buffer_capacity = (max_blocks - 1) * self.size + 1
        self.reset()

    @property
    def metadata(self):
        return dict(
            protocol="cosmos-causal-action-v2",
            implementation="veomni-full-pack",
            observation_mode="window",
            kv_cache=False,
            mode="policy",
            action_dim=55,
            actions_per_block=self.size,
            execute_steps=self.receding_horizon,
            receding_horizon=self.receding_horizon,
            rgb_buffer_capacity=self.rgb_buffer_capacity,
            max_blocks=self.max_blocks,
            segment_steps=self.size * self.max_blocks,
            context_reset="sliding_window",
            history_latents=self.history_latents,
            steps=self.pipe.sampling_options["steps"],
            seed=self.pipe.sampling_options["seed"],
            fps=self.fps,
            video_stride=self.video_stride,
            video_fps=self.fps / self.video_stride,
            video_decode_mode="whole_sequence",
            prediction_video_fps=self.fps / self.video_stride,
            camera_keys=list(CAMERA_KEYS),
            **self.adapter.metadata,
        )

    def reset(self):
        self.rgb_buffer = deque(maxlen=self.rgb_buffer_capacity)
        self.latents = None
        self.prompt = self.control_mode = self.camera_shapes = None
        self.revision = self.observation_step = 0
        self.needs_reset = False
        self.record_video = False
        self.video_clips = []

    @torch.no_grad()
    def finish_video(self, final_executed_steps=None):
        """Return an episode MP4 by decoding each step's predicted horizon."""
        if not self.record_video or not self.video_clips:
            raise ValueError("No prediction video recorded; reset with record_video=True before inference")
        if self.receding_horizon % self.video_stride != 0:
            raise ValueError(
                f"record_video=True requires receding_horizon ({self.receding_horizon}) "
                f"to be a multiple of video_stride ({self.video_stride})"
            )
        if final_executed_steps is not None and (
            type(final_executed_steps) is not int or not 0 <= final_executed_steps <= self.receding_horizon
        ):
            raise ValueError(f"final_executed_steps must be an integer in [0, {self.receding_horizon}]")
        frames = []
        last_index = len(self.video_clips) - 1
        for index, (history, predicted) in enumerate(self.video_clips):
            clip_steps = (
                final_executed_steps
                if index == last_index and final_executed_steps is not None
                else self.receding_horizon
            )
            step_frames = clip_steps // self.video_stride
            if index > 0 and step_frames == 0:
                continue
            pixels = self.pipe.vae.decode(torch.cat((history, predicted), dim=1)).cpu()
            history_frames = 1 + self.temporal_compression * (history.shape[1] - 1)
            step_frames = min(step_frames, pixels.shape[1] - history_frames)
            if index == 0:
                frames.append(pixels[:, : history_frames + step_frames])
            elif step_frames > 0:
                frames.append(pixels[:, history_frames : history_frames + step_frames])
        pixels = torch.cat(frames, dim=1)
        fps = self.fps / self.video_stride
        with TemporaryDirectory(prefix="veomni-inference-") as directory:
            path = Path(directory) / "prediction.mp4"
            write_video(path, pixels, fps)
            result = dict(video_mp4=path.read_bytes(), video_frames=pixels.shape[1], video_fps=fps)
        # Release recording only after export succeeds; failed export is retryable.
        self.video_clips.clear()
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
            record_video = bool(request.get("record_video", False))
            if record_video and self.receding_horizon % self.video_stride != 0:
                raise ValueError(
                    f"record_video=True requires receding_horizon ({self.receding_horizon}) "
                    f"to be a multiple of video_stride ({self.video_stride})"
                )
            self.record_video = record_video
            if "obs" not in request:
                return dict(reset=True, observation_step=0)
        if self.needs_reset:
            raise ValueError("Previous inference failed; send reset before continuing")
        if request.get("finish_video", False):
            return self.finish_video(final_executed_steps=request.get("final_executed_steps"))
        prompt = request.get("prompt", self.prompt)
        mode = request.get("control_mode", self.control_mode)
        if mode is not None and mode not in self.adapter.available_control_modes:
            raise ValueError(f"Unsupported control_mode={mode!r}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty prompt is required")
        if self.revision and (prompt != self.prompt or mode != self.control_mode):
            raise ValueError("Changing prompt/control_mode requires reset")
        expected = self.observation_step + (self.receding_horizon if self.revision else 0)
        step = request.get("observation_step")
        if type(step) is not int or step != expected:
            raise ValueError(f"Expected observation_step={expected}; duplicate/out-of-order feedback")
        if self.revision and (
            type(request.get("executed_steps")) is not int or request["executed_steps"] != self.receding_horizon
        ):
            raise ValueError(f"Feedback requires exactly {self.receding_horizon} executed actions")
        expected_frames = self.receding_horizon if self.revision else 1
        cameras, shapes = self._cameras(request.get("obs"), expected_frames)
        state = torch.from_numpy(self.adapter.assemble_state(request.get("state")))
        state = self.pipe.processor.template.sanitize(state, self.adapter.state_mask)
        new_pixels = self._compose(cameras)
        try:
            for index in range(new_pixels.shape[1]):
                self.rgb_buffer.append(new_pixels[:, index])
            block = min(self.max_blocks - 1, (len(self.rgb_buffer) - 1) // self.size)
            span = block * self.size
            start_idx = len(self.rgb_buffer) - 1 - span
            window_pixels = torch.stack(
                [self.rgb_buffer[i] for i in range(start_idx, len(self.rgb_buffer), self.video_stride)],
                dim=1,
            )
            latents = self.pipe.vae(window_pixels).to(self.pipe.device)
            expected_latents = 1 + block * self.latent_block
            if latents.shape[1] != expected_latents:
                raise ValueError(f"Expected {expected_latents} observed latents, got {latents.shape[1]}")
            self.latents = latents
            initial = InitialObservation(
                window_pixels[:, -1:],
                state,
                self.adapter.state_mask,
                self.adapter.action_mask,
                prompt,
                self.fps,
                self.size,
                step / self.fps,
                {},
            )
            sample, sampled_block = observation_sample(
                self.pipe, initial, latents, history_blocks=self.history_latents
            )
            if sampled_block != block:
                raise ValueError("Observation history and sliding window position disagree")
            generated = sample_block(
                self.pipe.model, sample, block, seed_block=self.revision, **self.pipe.sampling_options
            )
            action = self.pipe.processor.decode(
                generated["action"][-self.size :].cpu(), state.expand(self.size, -1), self.adapter.action_mask
            ).numpy()
            split = self.adapter.split_actions(action)
            if self.record_video:
                self.video_clips.append(
                    (
                        latents.detach().cpu().clone(),
                        generated["video_latents"][:, -self.latent_block :].detach().cpu().clone(),
                    )
                )
        except Exception:
            self.reset()
            self.needs_reset = True
            raise
        self.camera_shapes = shapes
        self.prompt, self.control_mode, self.observation_step = prompt, mode, step
        self.revision += 1
        response = dict(
            action=split,
            available_control_modes=self.adapter.available_control_modes,
            execute_steps=self.receding_horizon,
            receding_horizon=self.receding_horizon,
            observation_step=step,
            revision=self.revision,
            segment_start_step=step - span,
            block_index=block,
            context_reset=False,
        )
        if self.revision == 1:
            response["structured_prompt"] = json.loads(sample["prompt"])
        return response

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
