# SPDX-License-Identifier: OpenMDW-1.1
"""Causal Cosmos3 Policy/IDM inference session with unified55 actions and streaming block prediction."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from veomni.data.causal_cosmos3.transforms.layout import camera_layout
from veomni.models.diffusers.causal_cosmos3.inference import BlockInput, validate_task
from veomni.models.diffusers.causal_cosmos3.inference.io import write_video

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


class CausalCosmos3ServerSession:
    """One session per connection, with full-block real camera/state feedback."""

    def __init__(self, pipe, *, fps, adapter=None, task="policy"):
        validate_task(task)
        self.task = task
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Action/control FPS must be finite and positive")
        if pipe.source.get("viewpoint", "concat_view") != "concat_view":
            raise ValueError("Online inference serving requires concat_view")
        self.pipe, self.fps = pipe, float(fps)
        self.adapter = adapter or build_adapter(pipe)
        self.size = pipe.geometry.actions_per_block
        self.reset()

    @property
    def needs_reset(self):
        return self.pipe.needs_reset

    @property
    def metadata(self):
        return dict(
            protocol="cosmos-causal-action-v2",
            implementation="veomni-observation-kv",
            observation_mode=self.pipe.observation_mode,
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
            return_video=self.pipe.return_video,
            video_layout="THWC",
            video_includes_initial_observation=False,
            seed_scheme="cosmos3-latent-start-v2",
            video_decode_mode="whole_sequence",
            prediction_video_fps=self.fps / self.pipe.geometry.video_stride,
            camera_keys=list(CAMERA_KEYS),
            history_latents=self.pipe.history,
            **self.adapter.metadata,
        )

    def reset(self, prompt=None, control_mode=None):
        if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError(f"Expected nonempty prompt, got {prompt!r}")
        self.stage = "episode reset"
        self.pipe.reset(prompt=prompt, fps=self.fps if prompt is not None else None)
        self.prompt = prompt
        self.control_mode = control_mode
        self.camera_shapes = None
        self.observation_step = 0
        self.stage = "validation"

    def _cameras(self, obs, count):
        if isinstance(obs, dict):
            cameras = {key: np.asarray(obs[key]) for key in CAMERA_KEYS}
            cameras = {key: value[None] if value.ndim == 3 else value for key, value in cameras.items()}
        elif isinstance(obs, list) and len(obs) == count and all(isinstance(frame, dict) for frame in obs):
            cameras = {key: np.stack([frame[key] for frame in obs]) for key in CAMERA_KEYS}
        else:
            raise ValueError(
                f"obs expected {count} RGB frames per camera, got {len(obs) if isinstance(obs, list) else type(obs).__name__}"
            )
        for key, value in cameras.items():
            if (
                value.dtype != np.uint8
                or value.ndim != 4
                or value.shape[0] != count
                or value.shape[-1] != 3
                or min(value.shape[1:3]) < 2
            ):
                raise ValueError(f"{key} expected RGB uint8 [{count},H,W,3], got {value.shape} {value.dtype}")
        shapes = {key: value.shape[1:] for key, value in cameras.items()}
        if self.camera_shapes is not None and shapes != self.camera_shapes:
            raise ValueError(f"Expected camera shapes {self.camera_shapes}, got {shapes}")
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
        pixels = self.pipe.get_video_prediction()
        if pixels is None:
            raise ValueError("No prediction video available")
        self.stage = "MP4 encoding"
        fps = self.fps / self.pipe.geometry.video_stride
        with TemporaryDirectory(prefix="veomni-inference-") as directory:
            path = Path(directory) / "prediction.mp4"
            write_video(path, pixels.cpu(), fps)
            result = dict(video_mp4=path.read_bytes(), video_frames=pixels.shape[1], video_fps=fps)
        return result

    @torch.no_grad()
    def infer(self, request):
        self.stage = "validation"
        if not isinstance(request, dict):
            raise ValueError(f"Expected request dictionary, got {type(request).__name__}")
        for field in ("state_mask", "action_mask", "task", "fps", "start_frame", "condition_video", "initial_noise"):
            if field in request:
                raise ValueError(f"{field} is not a per-request option")
        for field in ("reset", "finish_video", "record_video"):
            if field in request and type(request[field]) is not bool:
                raise ValueError(f"Expected boolean {field}, got {type(request[field]).__name__}")
        mode = request.get("control_mode", None if request.get("reset") else self.control_mode)
        if mode is not None and mode not in self.adapter.available_control_modes:
            raise ValueError(f"Expected control_mode in {self.adapter.available_control_modes}, got {mode!r}")
        if request.get("reset", False):
            self.reset(request.get("prompt"), mode)
            if "obs" not in request:
                return dict(reset=True, observation_step=0)
        if request.get("finish_video", False):
            return self.finish_video()
        prompt = request.get("prompt", self.prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Expected nonempty prompt, got {prompt!r}")
        expected = self.observation_step
        if expected and (prompt != self.prompt or mode != self.control_mode):
            raise ValueError("Changing prompt/control_mode requires reset")
        step = request.get("observation_step")
        if type(step) is not int or step != expected:
            raise ValueError(f"Expected observation_step={expected}, got {step!r}")
        if step and (type(request.get("executed_steps")) is not int or request["executed_steps"] != self.size):
            raise ValueError(f"Expected executed_steps={self.size}, got {request.get('executed_steps')!r}")
        cameras, shapes = self._cameras(request.get("obs"), self.size if step else 1)
        state = torch.from_numpy(self.adapter.assemble_state(request.get("state")))
        state = self.pipe.processor.template.sanitize(state, self.adapter.state_mask)
        # Select the initial frame, then measured endpoints stride, 2*stride, ...
        if step:
            cameras = {
                key: value[self.pipe.geometry.video_stride - 1 :: self.pipe.geometry.video_stride]
                for key, value in cameras.items()
            }
        self.stage = "camera composition"
        pixels = self._compose(cameras)
        if not step and self.pipe.caption != prompt:
            self.reset(prompt, mode)
        start_frame = 1 + (step - self.size) // self.pipe.geometry.actions_per_latent if step else 0
        block = BlockInput(pixels, state, self.adapter.state_mask, self.adapter.action_mask, self.task, start_frame)
        self.stage = "prediction"
        try:
            result = self.pipe.predict_next_block(block)
        except (TypeError, ValueError):
            if not self.pipe.needs_reset:
                self.stage = "validation"
            raise
        self.stage = "action conversion"
        response = dict(
            action=self.adapter.split_actions(result.actions.numpy()),
            available_control_modes=self.adapter.available_control_modes,
            execute_steps=self.size,
            observation_step=step,
            revision=result.action_range[1] // self.size,
        )
        if result.video is not None:
            response.update(
                video=result.video.permute(1, 2, 3, 0).contiguous().numpy(),
                video_fps=self.fps / self.pipe.geometry.video_stride,
            )
        if start_frame == 0:
            response["structured_prompt"] = json.loads(result.structured_prompt)
        self.camera_shapes = shapes
        self.prompt, self.control_mode, self.observation_step = prompt, mode, result.action_range[1]
        return response


CausalPolicy = CausalInferenceSession = CausalCosmos3ServerSession
