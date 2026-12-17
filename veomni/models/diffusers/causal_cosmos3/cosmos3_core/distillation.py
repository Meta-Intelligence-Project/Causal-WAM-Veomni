# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""4-step ODE trajectory distillation via full 20-step FlowUniPC teacher unroll.

Unrolls the frozen teacher across the full shifted FlowUniPC schedule (e.g., 20
steps with shift=5.0) starting from pure Gaussian noise, recording trajectory
knots z_0, z_M, z_{2M}, ..., z_{KM} (K=4, M=5). All K segments are supervised
against their exact teacher trajectory chord velocities:
    v_target(p) = (z_{(p+1)M} - z_{pM}) / (sigma_{(p+1)M} - sigma_{pM})
This eliminates both Euler-vs-UniPC solver mismatch and train/inference state
distribution mismatch while keeping the amortized teacher cost at M=5 forwards
per student backward pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .packing import cast_packed_payload_inputs, pack_model_inputs, validate_pack_samples
from .patching import unpatchify_video
from .unipc import FlowUniPCMultistepScheduler


@dataclass(frozen=True)
class TrajectoryDistillSchedule:
    """Discrete sigma grid shared by teacher FlowUniPC unrolling and student ODE inference."""

    teacher_steps: int
    student_steps: int
    shift: float
    num_train_timesteps: int
    teacher_sigmas: tuple[float, ...]
    student_sigmas: tuple[float, ...]

    @property
    def substeps(self) -> int:
        return self.teacher_steps // self.student_steps

    def fixed_step_sampler_config(self, sample_type: str = "ode") -> dict:
        if sample_type not in ("ode", "sde"):
            raise ValueError("sample_type must be 'ode' or 'sde'")
        return {
            "t_list": list(self.student_sigmas),
            "sample_type": sample_type,
            "num_train_timesteps": self.num_train_timesteps,
        }


def build_distill_schedule(
    *,
    teacher_steps: int = 20,
    student_steps: int = 4,
    shift: float = 5.0,
    num_train_timesteps: int = 1000,
) -> TrajectoryDistillSchedule:
    """Build the shifted sigma grid matching FlowUniPCMultistepScheduler.set_timesteps."""
    if type(teacher_steps) is not int or teacher_steps < 2:
        raise ValueError("teacher_steps must be an integer >= 2")
    if type(student_steps) is not int or student_steps < 1:
        raise ValueError("student_steps must be a positive integer")
    if teacher_steps % student_steps != 0:
        raise ValueError(f"teacher_steps ({teacher_steps}) must be divisible by student_steps ({student_steps})")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be finite and positive")
    if type(num_train_timesteps) is not int or num_train_timesteps < 1:
        raise ValueError("num_train_timesteps must be a positive integer")

    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=num_train_timesteps,
        shift=1.0,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(teacher_steps, device="cpu", shift=float(shift))
    teacher_sigmas = tuple(float(s) for s in scheduler.sigmas.tolist())
    substeps = teacher_steps // student_steps
    student_sigmas = tuple(teacher_sigmas[i * substeps] for i in range(student_steps))
    return TrajectoryDistillSchedule(
        teacher_steps=teacher_steps,
        student_steps=student_steps,
        shift=float(shift),
        num_train_timesteps=num_train_timesteps,
        teacher_sigmas=teacher_sigmas,
        student_sigmas=student_sigmas,
    )


def _clone_state_list(tensors: list[torch.Tensor] | None) -> list[torch.Tensor] | None:
    return None if tensors is None else [t.clone() for t in tensors]


def _flatten_active(
    videos: list[torch.Tensor],
    video_masks: list[torch.Tensor],
    actions: list[torch.Tensor] | None,
    action_masks: list[torch.Tensor] | None,
) -> tuple[torch.Tensor, list[tuple[int, int]], list[tuple[int, int]]]:
    """Gather all active video and action scalars across a pack into a [1, N] FP32 tensor."""
    parts, v_slices, a_slices = [], [], []
    offset = 0
    for v, m in zip(videos, video_masks, strict=True):
        vals = v[m]
        parts.append(vals)
        v_slices.append((offset, offset + vals.numel()))
        offset += vals.numel()
    if actions is not None and action_masks is not None:
        for a, m in zip(actions, action_masks, strict=True):
            vals = a[m]
            parts.append(vals)
            a_slices.append((offset, offset + vals.numel()))
            offset += vals.numel()
    flat = torch.cat(parts, dim=0) if parts else videos[0].new_empty(0, dtype=torch.float32)
    return flat.unsqueeze(0), v_slices, a_slices


def _scatter_active(
    flat: torch.Tensor,
    v_slices: list[tuple[int, int]],
    a_slices: list[tuple[int, int]],
    clean_videos: list[torch.Tensor],
    video_masks: list[torch.Tensor],
    clean_actions: list[torch.Tensor] | None,
    action_masks: list[torch.Tensor] | None,
    valid_action_masks: list[torch.Tensor] | None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Scatter a [1, N] FP32 active vector back into per-sample video/action tensors."""
    vec = flat.squeeze(0).float()
    videos = []
    for clean, mask, (lo, hi) in zip(clean_videos, video_masks, v_slices, strict=True):
        out = clean.clone()
        if hi > lo:
            out[mask] = vec[lo:hi]
        videos.append(out)
    actions = None
    if clean_actions is not None and action_masks is not None and valid_action_masks is not None:
        actions = []
        for clean, active_mask, valid_mask, (lo, hi) in zip(
            clean_actions, action_masks, valid_action_masks, a_slices, strict=True
        ):
            out = clean.masked_fill(~valid_mask, 0).clone()
            if hi > lo:
                out[active_mask] = vec[lo:hi]
            actions.append(out)
    return videos, actions


@torch.no_grad()
def prepare_trajectory_distill_batches(
    condition_model,
    teacher_model,
    samples: list[dict],
    *,
    schedule: TrajectoryDistillSchedule,
    attention_backend: str | None = None,
    epsilon_video: list[torch.Tensor] | None = None,
    epsilon_action: list[torch.Tensor] | None = None,
    noise_generator: torch.Generator | None = None,
) -> list[dict]:
    """Unroll the frozen teacher for all ``teacher_steps`` via FlowUniPC and return K student segment batches.

    Each returned dict (one per segment ``p = 0 .. student_steps - 1``) is directly
    consumable by ``Cosmos3Model.forward(**batch)`` and supervises the student on the
    exact teacher trajectory chord:
        x_start = z_{p*M},  x_end = z_{(p+1)*M},  v_target = (x_end - x_start) / (sigma_end - sigma_start)
    """
    has_action = condition_model.config.stage == "action"
    validate_pack_samples(
        samples,
        has_action=has_action,
        epsilon_video=epsilon_video,
        epsilon_action=epsilon_action,
    )

    device = condition_model.device
    backend = condition_model.config.attention_backend if attention_backend is None else attention_backend
    teacher_dtype = next(teacher_model.parameters()).dtype
    student_dtype = condition_model.dtype
    n_gen = condition_model.generator if noise_generator is None else noise_generator

    prepared_samples = [
        {**s, "video_latents": s["video_latents"].to(device=device, dtype=torch.float32)} for s in samples
    ]
    clean_videos = [s["video_latents"] for s in prepared_samples]
    if epsilon_video is None:
        epsilon_video = [torch.randn(v.shape, dtype=torch.float32, device=device, generator=n_gen) for v in clean_videos]

    z_videos, video_active_masks = [], []
    for sample, video, noise in zip(prepared_samples, clean_videos, epsilon_video, strict=True):
        if noise.dtype != torch.float32 or noise.shape != video.shape:
            raise ValueError("epsilon_video must be float32 and match the clean payload shape")
        noise = noise.to(device=device)
        active = torch.ones(video.shape, dtype=torch.bool, device=device)
        cond_idx = sample["condition_frame_indexes_vision"]
        if cond_idx:
            active[:, cond_idx, :, :] = False
        # Start from pure Gaussian noise on active targets, matching inference.py::sample_block.
        z_videos.append(torch.where(active, noise, video))
        video_active_masks.append(active)

    clean_actions = None
    z_actions = None
    action_active_masks = None
    action_masks = None
    if has_action:
        clean_actions = [s["action"].to(device=device, dtype=torch.float32) for s in samples]
        all_actions_conditioned = all(len(s["condition_frame_indexes_action"]) == len(s["action"]) for s in samples)
        if epsilon_action is None:
            epsilon_action = [
                torch.zeros_like(a)
                if all_actions_conditioned
                else torch.randn(a.shape, dtype=torch.float32, device=device, generator=n_gen)
                for a in clean_actions
            ]
        z_actions, action_active_masks, action_masks = [], [], []
        for sample, action, noise in zip(prepared_samples, clean_actions, epsilon_action, strict=True):
            if noise.dtype != torch.float32 or noise.shape != action.shape:
                raise ValueError("epsilon_action must be float32 and match the clean payload shape")
            noise = noise.to(device=device)
            mask = sample["action_mask"].to(device=device, non_blocking=True).bool()
            if mask.ndim == 1:
                mask = mask[None, :].expand_as(action)
            active = mask.clone()
            cond_a = sample["condition_frame_indexes_action"]
            if cond_a:
                active[cond_a, :] = False
            clean_masked = action.masked_fill(~mask, 0)
            z_actions.append(torch.where(active, noise, clean_masked))
            action_active_masks.append(active)
            action_masks.append(mask)
            sample["action"] = action

    # Unroll frozen teacher for all teacher_steps using the exact inference FlowUniPC scheduler.
    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=schedule.num_train_timesteps,
        shift=1.0,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(schedule.teacher_steps, device=device, shift=float(schedule.shift))
    substeps = schedule.substeps

    latent_active, v_slices, a_slices = _flatten_active(z_videos, video_active_masks, z_actions, action_active_masks)
    has_active = latent_active.numel() > 0

    knots_video: list[list[torch.Tensor]] = [_clone_state_list(z_videos)]
    knots_action: list[list[torch.Tensor] | None] = [_clone_state_list(z_actions)]

    for step_index, timestep in enumerate(scheduler.timesteps):
        t_float = timestep.float()
        cur_times_v = [
            torch.full((v.shape[1],), t_float, device=device, dtype=torch.float32) for v in clean_videos
        ]
        teacher_inputs, spans, _ = pack_model_inputs(
            prepared_samples,
            z_videos,
            z_actions,
            timesteps=cur_times_v,
            has_action=has_action,
            patch_size=condition_model.patch_size,
            **condition_model.position_options,
        )
        cast_packed_payload_inputs(teacher_inputs, teacher_dtype)
        # Always run the teacher forward on every rank to keep FSDP2 collectives synchronized.
        teacher_out = teacher_model(**teacher_inputs, attention_backend=backend)
        if has_active:
            pred_videos = [
                unpatchify_video(
                    teacher_out.video[span.current_video_rows],
                    clean_videos[i].shape,
                    condition_model.patch_size,
                ).float()
                for i, span in enumerate(spans)
            ]
            pred_actions = (
                [teacher_out.action[span.action_rows].float() for span in spans] if has_action else None
            )
            vel_active, _, _ = _flatten_active(pred_videos, video_active_masks, pred_actions, action_active_masks)
            latent_active = scheduler.step(vel_active, timestep, latent_active, return_dict=False)[0].float()
            z_videos, z_actions = _scatter_active(
                latent_active,
                v_slices,
                a_slices,
                clean_videos,
                video_active_masks,
                clean_actions,
                action_active_masks,
                action_masks,
            )

        if (step_index + 1) % substeps == 0:
            knots_video.append(_clone_state_list(z_videos))
            knots_action.append(_clone_state_list(z_actions))

    # Build K student segment batches from the K+1 exact UniPC trajectory knots.
    segment_batches: list[dict] = []
    for seg_idx in range(schedule.student_steps):
        s_start = schedule.teacher_sigmas[seg_idx * substeps]
        s_end = schedule.teacher_sigmas[(seg_idx + 1) * substeps]
        delta = s_end - s_start
        t_start = s_start * schedule.num_train_timesteps

        x_start_v = knots_video[seg_idx]
        x_end_v = knots_video[seg_idx + 1]
        targets_video = [
            torch.where(active, (end - start) / delta, torch.zeros_like(start))
            for start, end, active in zip(x_start_v, x_end_v, video_active_masks, strict=True)
        ]
        video_times = [torch.full((v.shape[1],), t_start, device=device, dtype=torch.float32) for v in clean_videos]
        targets: dict = {"video": targets_video, "video_times": video_times}

        x_start_a = knots_action[seg_idx]
        if has_action:
            x_end_a = knots_action[seg_idx + 1]
            targets_action = [
                torch.where(active, (end - start) / delta, torch.zeros_like(start))
                for start, end, active in zip(x_start_a, x_end_a, action_active_masks, strict=True)
            ]
            action_times = [
                torch.full((len(a),), t_start, device=device, dtype=torch.float32) for a in clean_actions
            ]
            targets.update(action=targets_action, action_times=action_times)

        student_inputs, spans, loss_masks = pack_model_inputs(
            prepared_samples,
            x_start_v,
            x_start_a,
            timesteps=video_times,
            has_action=has_action,
            patch_size=condition_model.patch_size,
            **condition_model.position_options,
        )
        cast_packed_payload_inputs(student_inputs, student_dtype)
        targets.update(spans=spans, loss_masks=loss_masks)
        segment_batches.append({**student_inputs, "targets": targets, "attention_backend": backend})

    return segment_batches
