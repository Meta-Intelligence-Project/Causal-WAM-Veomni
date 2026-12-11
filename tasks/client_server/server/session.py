# SPDX-License-Identifier: OpenMDW-1.1
"""Measured-feedback Policy/IDM serving with streaming VAE and bounded segments."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from veomni.data.causal_cosmos3.readers.observation import InitialObservation
from veomni.data.causal_cosmos3.transforms.layout import camera_layout
from veomni.models.diffusers.causal_cosmos3.inference import (
    observation_sample,
    sample_block,
    sample_idm_block,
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
    """One full-block feedback session; restart temporal context after max_blocks.

    Global observation steps/revisions survive segment restarts. Each segment
    retains VAE convolution state and measured latents, but recomputes the
    Transformer using the existing non-KV sampler.
    """

    def __init__(self, pipe, *, fps, max_blocks=4, adapter=None):
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Action/control FPS must be finite and positive")
        if type(max_blocks) is not int or max_blocks < 1:
            raise ValueError("max_blocks must be a positive integer matching the training window")
        if pipe.source.get("viewpoint", "concat_view") != "concat_view":
            raise ValueError("Online inference serving requires concat_view")
        self.pipe, self.fps, self.max_blocks = pipe, float(fps), max_blocks
        self.mode = pipe.config.get("task", "policy")
        if self.mode not in ("policy", "inverse_dynamics"):
            raise ValueError("Serving supports policy or inverse_dynamics")
        self.adapter = adapter or build_adapter(pipe)
        self.size = pipe.geometry.actions_per_block
        self.latent_block = self.size // pipe.geometry.actions_per_latent
        self.history_latents = 1 + (max_blocks - 1) * self.latent_block
        self.encoder = pipe.vae.stream_encoder()
        self.reset()

    @property
    def metadata(self):
        return dict(
            protocol="cosmos-causal-action-v2",
            implementation="veomni-full-pack",
            observation_mode="streaming",
            kv_cache=False,
            mode=self.mode,
            action_dim=55,
            actions_per_block=self.size,
            execute_steps=self.size,
            max_blocks=self.max_blocks,
            segment_steps=self.size * self.max_blocks,
            context_reset="latest_observation",
            history_latents=self.history_latents,
            steps=self.pipe.sampling_options["steps"],
            seed=self.pipe.sampling_options["seed"],
            fps=self.fps,
            video_stride=self.pipe.geometry.video_stride,
            video_fps=self.fps / self.pipe.geometry.video_stride,
            video_decode_mode="whole_sequence",
            prediction_video_fps=self.fps / self.pipe.geometry.video_stride,
            camera_keys=list(CAMERA_KEYS),
            **self.adapter.metadata,
        )

    def _reset_context(self, step):
        self.encoder.reset()
        self.latents = None
        self.segment_block = 0
        self.segment_start_step = step

    def reset(self):
        self._reset_context(0)
        self.prompt = self.control_mode = self.camera_shapes = None
        self.revision = self.observation_step = 0
        self.needs_reset = False
        self.record_video = False
        self.video_segments = []

    @torch.no_grad()
    def finish_video(self):
        """Return an episode MP4, decoding each independently anchored segment."""
        if not self.record_video or not self.video_segments:
            raise ValueError("No prediction video recorded; reset with record_video=True before inference")
        frames = []
        for index, segment in enumerate(self.video_segments):
            pixels = self.pipe.vae.decode(torch.cat(segment, dim=1)).cpu()
            # Every new segment starts at the previous segment's endpoint.
            # Its measured anchor conditions decoding but must not add a frame.
            frames.append(pixels[:, 1:] if index else pixels)
        pixels = torch.cat(frames, dim=1)
        fps = self.fps / self.pipe.geometry.video_stride
        with TemporaryDirectory(prefix="veomni-inference-") as directory:
            path = Path(directory) / "prediction.mp4"
            write_video(path, pixels, fps)
            result = dict(video_mp4=path.read_bytes(), video_frames=pixels.shape[1], video_fps=fps)
        # Release recording only after export succeeds; failed export is retryable.
        self.video_segments.clear()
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
        expected = self.observation_step + (self.size if self.revision else 0)
        step = request.get("observation_step")
        if type(step) is not int or step != expected:
            raise ValueError(f"Expected observation_step={expected}; duplicate/out-of-order feedback")
        if self.revision and (
            type(request.get("executed_steps")) is not int or request["executed_steps"] != self.size
        ):
            raise ValueError(f"Feedback requires exactly {self.size} executed actions")
        cameras, shapes = self._cameras(request.get("obs"), self.size if self.revision else 1)
        state = torch.from_numpy(self.adapter.assemble_state(request.get("state")))
        state = self.pipe.processor.template.sanitize(state, self.adapter.state_mask)
        context_reset = self.segment_block == self.max_blocks
        # At a boundary, discard the old segment's final feedback block before
        # encoding. Re-anchor image and state at the same current environment step.
        if context_reset:
            cameras = {key: value[-1:] for key, value in cameras.items()}
        elif self.revision:
            cameras = {
                key: value[self.pipe.geometry.video_stride - 1 :: self.pipe.geometry.video_stride]
                for key, value in cameras.items()
            }
        pixels = self._compose(cameras)
        initial = InitialObservation(
            pixels[:, :1],
            state,
            self.adapter.state_mask,
            self.adapter.action_mask,
            prompt,
            self.fps,
            self.size,
            step / self.fps,
            {},
        )
        try:
            if context_reset:
                self._reset_context(step)
            observed = self.encoder.encode(pixels).to(self.pipe.device)
            expected_latents = self.latent_block if self.segment_block else 1
            if observed.shape[1] != expected_latents:
                raise ValueError(f"Expected {expected_latents} observed latents, got {observed.shape[1]}")
            self.latents = observed if self.latents is None else torch.cat((self.latents, observed), dim=1)
            sample, block = observation_sample(self.pipe, initial, self.latents, history_blocks=self.history_latents)
            if block != self.segment_block:
                raise ValueError("Observation history and segment position disagree")
            if self.mode == "inverse_dynamics":
                generated = sample_idm_block(
                    self.pipe.model,
                    sample,
                    block,
                    seed_block=self.revision,
                    video_options=self.pipe.idm_sampling_options["video"],
                    action_options=self.pipe.idm_sampling_options["action"],
                )
            else:
                generated = sample_block(
                    self.pipe.model, sample, block, seed_block=self.revision, **self.pipe.sampling_options
                )
            action = self.pipe.processor.decode(
                generated["action"][-self.size :].cpu(), state.expand(self.size, -1), self.adapter.action_mask
            ).numpy()
            split = self.adapter.split_actions(action)
            if self.record_video:
                if self.segment_block == 0:
                    self.video_segments.append([self.latents[:, :1].detach().cpu().clone()])
                self.video_segments[-1].append(
                    generated["video_latents"][:, -self.latent_block :].detach().cpu().clone()
                )
        except Exception:
            self.reset()
            self.needs_reset = True
            raise
        self.camera_shapes = shapes
        self.prompt, self.control_mode, self.observation_step = prompt, mode, step
        self.segment_block += 1
        self.revision += 1
        response = dict(
            action=split,
            available_control_modes=self.adapter.available_control_modes,
            execute_steps=self.size,
            observation_step=step,
            revision=self.revision,
            segment_start_step=self.segment_start_step,
            block_index=block,
            context_reset=context_reset,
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
