# SPDX-License-Identifier: OpenMDW-1.1
"""Dataset replay and autonomous RGB/action feedback over one block pipeline."""

import time

import torch

from veomni.data.causal_cosmos3.readers.observation import (
    read_initial_observation,
    read_npz_observation,
    read_teacher_window,
)

from .io import InferenceResult
from .pipeline import CausalCosmos3Pipeline, validate_task
from .types import BlockInput


class CausalCosmos3OfflineRunner:
    def __init__(self, pipeline: CausalCosmos3Pipeline):
        self.pipe = pipeline

    def _result(self, actions, records, mask, timestamp, semantics, identity, **truth):
        pipe = self.pipe
        video = pipe.get_video_prediction()
        actions = torch.cat(actions)
        video_fps = pipe.fps / pipe.geometry.video_stride
        video_times = timestamp + torch.arange(1, video.shape[1] + 1, dtype=torch.float64) / video_fps
        for record in records:
            start, end = record["video_range"]
            record["video_timestamps"] = video_times[start - 1 : end - 1].tolist()
        return InferenceResult(
            video=video,
            actions=actions,
            action_mask=mask.clone(),
            blocks=records,
            action_timestamps=timestamp + torch.arange(1, len(actions) + 1, dtype=torch.float64) / pipe.fps,
            video_timestamps=video_times,
            semantics=semantics,
            video_fps=video_fps,
            identity=identity,
            **truth,
        )

    def _step(self, block, actions, records, feedback, *, valid_actions):
        observation_start_frame = self.pipe.next_latent_index
        begin = time.monotonic()
        result = self.pipe.predict_next_block(block)
        actions.append(result.actions[:valid_actions])
        records.append(
            dict(
                block=len(records),
                task=block.task,
                observation_start_frame=observation_start_frame,
                context_reset=result.context_reset,
                valid_steps=valid_actions,
                seeds=result.seeds,
                anchor=block.anchor_state.tolist(),
                input_pixel_frames=block.pixels.shape[1],
                latent_range=result.latent_range,
                video_range=result.video_range,
                action_range=result.action_range,
                valid_video_frames=result.valid_video_frames,
                latent_shape=list(result.video_latents.shape),
                geometry=dict(result.geometry, padded_action_steps=len(result.actions) - valid_actions),
                structured_prompt=result.structured_prompt,
                seconds=time.monotonic() - begin,
                feedback=feedback,
            )
        )
        return result

    def teacher_forcing(self, dataset, episode, start, horizon, *, task="policy", prompt=None):
        validate_task(task)
        pipe = self.pipe
        pipe.bind_execution_device()
        try:
            sample = read_teacher_window(
                dataset,
                episode,
                start,
                horizon,
                source=pipe.source,
                processor=pipe.processor,
                geometry=pipe.geometry,
                tokenize=pipe.tokenize,
                task=task,
                history=pipe.history,
                prompt=prompt,
            )
            pipe.reset(
                prompt=sample["caption"],
                fps=sample["conditioning_fps_action"],
                camera_presence=sample.get("camera_presence"),
            )
            real = sample["real_action_steps"]
            size, stride = pipe.geometry.actions_per_block, pipe.geometry.video_stride
            # The reader already queried stride endpoints relative to the CLI window start.
            frames = pipe.geometry.video_frames_per_block
            measured = sample["video"][:, : 1 + real // stride]
            actions, records = [], []
            for index, offset in enumerate(range(0, real, size)):
                left = 1 + (index - 1) * frames if index else 0
                right = 1 + index * frames
                block = BlockInput(
                    measured[:, left:right],
                    sample["anchors"][index],
                    sample["state_mask"],
                    sample["action_mask"],
                    task,
                )
                self._step(
                    block,
                    actions,
                    records,
                    "measured RGB and physical block anchor",
                    valid_actions=min(size, real - offset),
                )
            return self._result(
                actions,
                records,
                sample["action_mask"],
                float(sample["timestamps"][0]),
                f"teacher_forcing_{task}_measured_history_and_state",
                sample["identity"],
                ground_truth_video=measured.cpu(),
                ground_truth_actions=sample["ground_truth_actions"][:real].cpu(),
                ground_truth_video_timestamps=sample["timestamps"][: real + 1 : stride].cpu().clone(),
            )
        finally:
            pipe.reset()

    def rollout(
        self, *, dataset=None, input_npz=None, episode=0, start=0, horizon=32, fps=None, prompt=None, task="policy"
    ):
        validate_task(task)
        pipe = self.pipe
        if not pipe.return_video:
            raise ValueError("Rollout requires return_video=true for RGB feedback")
        if (dataset is None) == (input_npz is None):
            raise ValueError("Choose exactly one dataset or initial NPZ input")
        common = dict(source=pipe.source, processor=pipe.processor, geometry=pipe.geometry, prompt=prompt)
        pipe.bind_execution_device()
        try:
            if input_npz is not None:
                fps = pipe.config.get("fps") if fps is None else fps
                initial = read_npz_observation(input_npz, fps=fps, horizon=horizon, **common)
            else:
                initial = read_initial_observation(dataset, episode, start, horizon, **common)
            pipe.reset(prompt=initial.caption, fps=initial.fps, camera_presence=initial.camera_presence)
            size = pipe.geometry.actions_per_block
            pixels, state = initial.image, initial.state
            actions, records = [], []
            for offset in range(0, initial.horizon, size):
                block = BlockInput(
                    pixels,
                    state,
                    initial.state_mask,
                    initial.action_mask,
                    task,
                )
                valid_actions = min(size, initial.horizon - offset)
                prediction = self._step(
                    block,
                    actions,
                    records,
                    "generated uint8 RGB and final valid absolute action",
                    valid_actions=valid_actions,
                )
                # Decoded RGB already has one frame per video_stride actions.
                pixels = prediction.video
                state = prediction.actions[valid_actions - 1]
                records[-1]["feedback_state"] = state.tolist()
            return self._result(
                actions,
                records,
                initial.action_mask,
                initial.timestamp,
                f"{task}_open_loop_action_as_state_pixel_feedback",
                initial.identity,
            )
        finally:
            pipe.reset()
