# SPDX-License-Identifier: OpenMDW-1.1
"""Causal Cosmos3 Policy inference session with unified55 actions and session-owned VAE/KV caches."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from tasks.common.causal_cosmos3_args import FORBIDDEN_CLIENT_RTC_KEYS, parse_async_infer
from veomni.data.causal_cosmos3.readers.observation import InitialObservation
from veomni.data.causal_cosmos3.transforms.layout import camera_layout
from veomni.models.diffusers.causal_cosmos3.inference import (
    ObservationSequence,
    compact_prediction_sample,
    create_observation_caches,
    rollout_sample,
    sample_block,
    sample_rollout_block,
    sample_window_block,
    validate_rollout_task,
    write_video,
)
from veomni.utils.device import is_nvidia_cuda_device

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


class _RtcParityStream:
    """One parity lane (even or odd half-block steps) for streaming RTC visual KV."""

    def __init__(self, pipe, start_step):
        self.observations = ObservationSequence(pipe)
        self.segment_block = 0
        self.segment_start_step = start_step
        self.pending_latents = []


class CausalInferenceSession:
    """One session per connection, with full-block real camera/state feedback."""

    def __init__(self, pipe, *, fps, adapter=None, task="policy", max_blocks=None):
        async_infer = parse_async_infer(pipe.config.get("async_infer", {}))
        self.rtc_enabled = async_infer["rtc_enabled"]
        self.rtc_delay = async_infer["rtc_delay"]
        self.rtc_action_prefix = async_infer["rtc_action_prefix"]
        self.rtc_history_blocks = async_infer["rtc_history_blocks"]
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
        if self.rtc_enabled and self.rtc_delay > self.size // 2:
            raise ValueError("async_infer.rtc_delay must not exceed actions_per_block / 2")
        if self.rtc_enabled and self.rtc_history_blocks > 0:
            if self.max_blocks is not None and self.rtc_history_blocks >= self.max_blocks:
                raise ValueError("async_infer.rtc_history_blocks must be smaller than max_blocks")
            if (self.size // 2) % pipe.geometry.actions_per_latent != 0:
                raise ValueError(
                    "async_infer.rtc_history_blocks > 0 requires (actions_per_block / 2) "
                    "to be a multiple of actions_per_latent"
                )
        latent_block = self.size // pipe.geometry.actions_per_latent
        self.history_latents = (
            min(pipe.history, 1 + (max_blocks - 1) * latent_block) if max_blocks is not None else pipe.history
        )
        self.history_limit = (
            1 + math.ceil(self.history_latents / latent_block) * self.size // pipe.geometry.video_stride
        )
        self.prediction_recordings = []
        self.reset()
        if self.rtc_enabled and not self.metadata["rtc_async"]:
            raise ValueError(
                "async_infer.rtc_enabled requires a Policy session on CPU/CUDA, "
                "an even actions_per_block horizon and grouped/dense attention"
            )

    @property
    def metadata(self):
        return dict(
            protocol="cosmos-causal-action-v2",
            implementation="veomni-observation-kv" if self.pipe.kv_cache else "veomni-full-pack",
            observation_mode=self.pipe.observation_mode,
            observation_streaming=self.observations is not None,
            observation_chunk_steps=self.pipe.geometry.actions_per_latent,
            kv_cache=self.pipe.kv_cache,
            async_infer=dict(
                rtc_enabled=self.rtc_enabled,
                rtc_delay=self.rtc_delay,
                rtc_action_prefix=self.rtc_action_prefix,
                rtc_history_blocks=self.rtc_history_blocks,
            ),
            rtc_async=self.task == "policy"
            and self.size % 2 == 0
            and (self.pipe.device.type == "cpu" or is_nvidia_cuda_device(self.pipe.device))
            and self.pipe.sampling_options.get("attention_backend", "grouped") in ("grouped", "dense"),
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
            rtc_prediction_video="per_request_on_disconnect",
            rtc_history=(
                ("streaming_blocks" if self.rtc_history_blocks > 0 else "current_frame") if self.rtc_enabled else None
            ),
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
        self.prediction_recording = None
        self.pending_frame = None
        self.pending_latents = []
        self.pending_steps = 0
        self.prev_state = None
        self.rtc_streams = [None, None]
        self._post_infer_tasks = []

    def _sanitize_state(self, raw_state):
        """Sanitize incoming state and keep quaternion sign continuous across steps."""
        template = self.pipe.processor.template
        state = template.sanitize(raw_state, self.adapter.state_mask)
        if self.prev_state is not None:
            state = template.align_quaternion_hemisphere(state, self.prev_state, self.adapter.state_mask)
        self.prev_state = state.clone()
        return state

    @torch.no_grad()
    def run_post_infer(self):
        """Run deferred post-response work (such as off-lane RTC VAE encoding) outside reply latency."""
        while self._post_infer_tasks:
            stream, pixels = self._post_infer_tasks.pop(0)
            stream.pending_latents.append(stream.observations.encoder.encode(pixels))

    @torch.no_grad()
    def warmup(self, *, image_shape=(480, 640, 3)):
        """Pre-trigger CUDA torch.compile and cuDNN autotune before accepting the first client."""
        if not self.rtc_enabled or "joint" not in self.adapter.available_control_modes:
            return
        frame = {key: np.zeros(image_shape, dtype=np.uint8) for key in CAMERA_KEYS}
        state = dict(joint_action={}, endpose={})
        for side, dof in self.adapter.dofs.items():
            state["joint_action"][f"{side}_arm"] = [0.0] * dof
            state["joint_action"][f"{side}_gripper"] = 0.0
            state["endpose"][f"{side}_endpose"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        stride = self.size // 2
        steps = [0, stride]
        if self.rtc_history_blocks > 0:
            # Cover b=0, b=1 (and b=2 when rtc_history_blocks >= 2) plus 4-frame post_infer VAE autotune.
            num_steps = 1 + 2 * min(self.rtc_history_blocks, 2)
            steps = [i * stride for i in range(num_steps)]
        try:
            self.infer(dict(reset=True, prompt="warmup", control_mode="joint"))
            prev_action = None
            for step in steps:
                if step == 0 or self.rtc_history_blocks == 0:
                    req = dict(obs=frame, state=state, observation_step=step)
                else:
                    n_frames = stride // self.pipe.geometry.video_stride
                    req = dict(
                        obs=[frame] * n_frames,
                        state=state,
                        observation_step=step,
                        observation_stride=self.pipe.geometry.video_stride,
                    )
                if step > 0 and self.rtc_action_prefix and prev_action is not None:
                    req["action_prefix"] = {
                        key: np.asarray(val)[stride : stride + self.rtc_delay]
                        for key, val in prev_action.items()
                        if val is not None
                    }
                out = self.infer(req)
                self.run_post_infer()
                prev_action = out["action"]
            if self.pipe.device.type == "cuda":
                torch.cuda.synchronize(self.pipe.device)
        finally:
            self.reset()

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
            # Keep the latest arrived RGB frame on CPU so the next segment starts from the current observation.
            self.pending_frame = pixels[:, -1:].cpu().clone()
        else:
            try:
                latent = self.observations.encoder.encode(pixels)
            except Exception:
                self.reset()
                self.needs_reset = True
                raise
            if self.pending_frame is None:
                # Own only one CPU frame for sample geometry; a view would retain the whole RGB group.
                self.pending_frame = pixels[:, :1].cpu().clone()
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
        """Match the training bucket/rectangles with fast GPU bicubic resize on CUDA (PyAV fallback on CPU/NPU)."""
        head = cameras[CAMERA_KEYS[0]]
        roles = dict(zip(("head", "left", "right"), CAMERA_KEYS, strict=True))
        info = dict(features={CAMERA_KEYS[0]: dict(shape=head.shape[1:], names=["height", "width", "channels"])})
        layout = camera_layout(info, roles, self.pipe.source.get("resolution", "256"), "concat_view")
        height = max(c.top + c.height for c in layout)
        width = max(c.left + c.width for c in layout)
        if self.pipe.device.type == "cuda":
            canvas = torch.zeros((3, len(head), height, width), dtype=torch.uint8, device=self.pipe.device)
            for camera in layout:
                src = torch.from_numpy(np.ascontiguousarray(cameras[camera.key])).to(
                    device=self.pipe.device, non_blocking=True
                )
                src = src.permute(0, 3, 1, 2)  # [T, 3, H, W]
                if (src.shape[2], src.shape[3]) != (camera.height, camera.width):
                    src = (
                        torch.nn.functional.interpolate(
                            src.float(),
                            size=(camera.height, camera.width),
                            mode="bicubic",
                            align_corners=False,
                            antialias=True,
                        )
                        .clamp_(0, 255)
                        .round_()
                        .byte()
                    )
                canvas[:, :, camera.top : camera.top + camera.height, camera.left : camera.left + camera.width] = (
                    src.permute(1, 0, 2, 3)
                )
            return canvas

        import av
        from av.video.reformatter import Interpolation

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
        if self.rtc_enabled:
            raise ValueError("RTC prediction recordings are decoded on disconnect; do not call finish_video")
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

    def finish_prediction_recordings(self):
        """Decode all RTC recordings collected during this client connection."""
        try:
            for recording in self.prediction_recordings:
                recording.finish(self.pipe.vae)
        finally:
            self.prediction_recordings.clear()

    def _prepare_rtc_streaming(self, sample, pixels, latest_frame, step):
        """Advance the dual-parity streaming visual KV lane and schedule off-lane VAE encoding."""
        # Flush any deferred off-lane VAE encode (for direct callers without the server loop).
        self.run_post_infer()
        # Dual-parity streaming KV: even (0, 32, 64, ...) and odd (16, 48, 80, ...) lanes each
        # advance in exact full-block increments (actions_per_block) matching training geometry.
        parity = self.revision % 2
        other = self.rtc_streams[1 - parity]
        if other is not None and other.segment_block <= self.rtc_history_blocks:
            self._post_infer_tasks.append((other, pixels))
        stream = self.rtc_streams[parity]
        context_reset = stream is not None and stream.segment_block > self.rtc_history_blocks
        if stream is None or context_reset:
            stream = _RtcParityStream(self.pipe, step)
            self.rtc_streams[parity] = stream
            encoded, block = stream.observations.prepare(sample, latest_frame, 0)
            measured = encoded["video_latents"][:, :1]
        else:
            stream.pending_latents.append(stream.observations.encoder.encode(pixels))
            observed = torch.cat(stream.pending_latents, dim=1)
            stream.pending_latents.clear()
            encoded, block = stream.observations.prepare(sample, latest_frame, stream.segment_block, observed=observed)
            measured = observed[:, -1:]
        caches = stream.observations.caches if self.pipe.kv_cache else None
        segment_start_step = stream.segment_start_step
        segment_block = stream.segment_block
        stream.segment_block += 1
        return encoded, block, measured, caches, context_reset, segment_start_step, segment_block

    def _prepare_rtc_stateless(self, sample, latest_frame, step):
        """Encode only the current frame as a fresh initial latent (block 0)."""
        measured = self.pipe.vae.encode_pack([dict(video=latest_frame)])[0]["video_latents"].to(self.pipe.device)
        if measured.shape[1] != 1:
            raise ValueError("RTC current-frame VAE encoding must produce one initial latent")
        caches = (
            create_observation_caches(
                self.pipe,
                measured,
                text_ids=sample["text_token_ids"],
                conditioning_fps=sample["conditioning_fps"],
                conditioning_fps_action=sample["conditioning_fps_action"],
            )
            if self.pipe.kv_cache
            else None
        )
        encoded = compact_prediction_sample(
            sample, measured, 0, actions_per_block=self.size, patch_size=self.pipe.model.config.patch_size
        )
        for key in ("action", "states", "action_mask", "state_mask"):
            encoded[key] = encoded[key].to(self.pipe.device)
        return encoded, 0, measured, caches, bool(self.revision), step, 0

    def _rtc(self, request, prompt, mode):
        """Run one RTC forecast using either dual-parity streaming KV or stateless current-frame mode."""
        if (
            not self.metadata["rtc_async"]
            or mode != "joint"
            or self.pending_steps
            or request.get("observe_only", False)
        ):
            raise ValueError("RTC requires a fresh joint Policy session on CPU/CUDA with an even horizon")
        step = request.get("observation_step")
        stride = self.size // 2
        if type(step) is not int or step != (self.observation_step + stride if self.revision else 0):
            raise ValueError("Out-of-order RTC decision")
        raw_prefix = request.get("action_prefix")
        if self.rtc_action_prefix:
            if self.revision == 0 and raw_prefix is not None:
                raise ValueError("Initial RTC request must not include action_prefix")
            if self.revision > 0 and raw_prefix is None:
                raise ValueError("RTC with rtc_action_prefix=true requires action_prefix after the initial step")
        elif raw_prefix is not None:
            raise ValueError("Server has rtc_action_prefix=false; do not send action_prefix")
        use_history = self.rtc_history_blocks > 0
        if use_history and self.revision > 0:
            cameras, shapes = self._observation_cameras(request, stride, initial=False)
        else:
            cameras, shapes = self._observation_cameras(request, 1, initial=True)
        pixels = self._compose(cameras)
        latest_frame = pixels[:, -1:].contiguous()
        latest_frame_cpu = latest_frame.cpu()
        state = torch.from_numpy(self.adapter.assemble_state(request.get("state")))
        state = self._sanitize_state(state)
        mask = self.adapter.action_mask
        initial = InitialObservation(
            latest_frame_cpu, state, self.adapter.state_mask, mask, prompt, self.fps, self.size, 0.0, {}
        )
        sample, block = rollout_sample(
            initial,
            state,
            latest_frame_cpu,
            source=self.pipe.source,
            processor=self.pipe.processor,
            geometry=self.pipe.geometry,
            tokenize=self.pipe.tokenize,
            history_blocks=self.pipe.history,
            valid=self.size,
            task=self.task,
        )
        prefix_len = 0
        if raw_prefix is not None:
            prefix_phys = torch.from_numpy(self.adapter.assemble_actions(raw_prefix))
            if len(prefix_phys) != self.rtc_delay:
                raise ValueError(f"action_prefix length ({len(prefix_phys)}) must equal rtc_delay ({self.rtc_delay})")
            prefix_phys = self.pipe.processor.template.sanitize(prefix_phys, mask)
            prefix_delta = self.pipe.processor.template.encode_action_delta(
                prefix_phys, state.expand(self.rtc_delay, -1), mask
            )
            prefix_norm, _ = self.pipe.processor.normalize(prefix_delta, mask, "action")
            sample["action"][: self.rtc_delay] = prefix_norm
            sample["condition_frame_indexes_action"] = list(range(self.rtc_delay))
            prefix_len = self.rtc_delay
        latent_block = self.size // self.pipe.geometry.actions_per_latent
        if use_history:
            encoded, block, measured, caches, context_reset, segment_start_step, segment_block = (
                self._prepare_rtc_streaming(sample, pixels, latest_frame, step)
            )
        else:
            encoded, block, measured, caches, context_reset, segment_start_step, segment_block = (
                self._prepare_rtc_stateless(sample, latest_frame, step)
            )
        generated = sample_block(
            self.pipe.model,
            encoded,
            block,
            seed_block=self.revision,
            kv_cache=caches,
            **self.pipe.sampling_options,
        )
        action = self.pipe.processor.decode(generated["action"][-self.size :].cpu(), state.expand(self.size, -1), mask)
        split = self.adapter.split_actions(action.numpy())
        if self.prediction_recording is not None:
            # In streaming_blocks mode with segment_block > 0, `measured` is a temporally compressed
            # streaming latent; re-encode latest_frame as a fresh initial latent so standalone decode matches.
            record_measured = (
                self.pipe.vae.encode_pack([dict(video=latest_frame)])[0]["video_latents"].to(self.pipe.device)
                if (use_history and segment_block > 0)
                else measured
            )
            self.prediction_recording.capture(
                step=step,
                latents=torch.cat((record_measured, generated["video_latents"][:, -latent_block:]), dim=1),
                pixels=latest_frame_cpu,
                state=state,
                actions=split,
                action_prefix_steps=prefix_len,
            )
        self.camera_shapes = shapes
        self.prompt, self.control_mode, self.observation_step = prompt, mode, step
        self.segment_start_step = segment_start_step
        self.segment_block = segment_block + 1
        self.revision += 1
        response = dict(
            action=split,
            execute_steps=self.size,
            observation_step=step,
            revision=self.revision,
            available_control_modes=self.adapter.available_control_modes,
            segment_start_step=segment_start_step,
            segment_block=segment_block,
            context_reset=context_reset,
            action_prefix_steps=prefix_len,
        )
        if self.revision == 1:
            response["structured_prompt"] = json.loads(sample["prompt"])
        return response

    @torch.no_grad()
    def infer(self, request):
        if not isinstance(request, dict):
            raise ValueError("Request must be a dictionary")
        if "state_mask" in request or "action_mask" in request:
            raise ValueError("Masks are configured on the server")
        if FORBIDDEN_CLIENT_RTC_KEYS & request.keys():
            raise ValueError("RTC is configured by the server YAML async_infer; client overrides are not supported")
        if request.get("reset", False):
            self.reset()
            self.prompt = request.get("prompt")
            self.control_mode = request.get("control_mode")
            self.record_video = bool(request.get("record_video", False))
            if self.record_video and self.rtc_enabled:
                from .prediction_video import PredictionRecording

                self.prediction_recording = PredictionRecording(
                    self.pipe.config.get("prediction_debug_root", "outputs/predictions"),
                    request.get("prediction_run_id"),
                    fps=self.fps,
                    video_stride=self.pipe.geometry.video_stride,
                    horizon=self.size,
                    delay=self.rtc_delay,
                    prompt=self.prompt,
                    action_prefix=self.rtc_action_prefix,
                    history="streaming_blocks" if self.rtc_history_blocks > 0 else "current_frame",
                )
                self.prediction_recordings.append(self.prediction_recording)
            if "obs" not in request:
                response = dict(reset=True, observation_step=0)
                if self.prediction_recording is not None:
                    response["prediction_debug_dir"] = str(self.prediction_recording.directory)
                return response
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
        if self.rtc_enabled:
            try:
                return self._rtc(request, prompt, mode)
            except Exception:
                self.reset()
                self.needs_reset = True
                raise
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
        state = self._sanitize_state(state)
        # Streaming keeps history in VAE/KV; one CPU RGB frame suffices to build the sample.
        history = pixels[:, :1].cpu()
        if self.observations is None:
            pixels_cpu = pixels.cpu()
            history = pixels_cpu if self.history is None else torch.cat((self.history, pixels_cpu), dim=1)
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
