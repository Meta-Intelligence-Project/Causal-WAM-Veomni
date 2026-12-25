# SPDX-License-Identifier: OpenMDW-1.1
"""Canonical block boundaries shared by online and offline inference."""

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class BlockInput:
    """One observation to append at the pipeline's current latent index."""

    pixels: torch.Tensor
    anchor_state: torch.Tensor
    state_mask: torch.Tensor
    action_mask: torch.Tensor
    task: str


@dataclass(frozen=True)
class BlockPrediction:
    actions: torch.Tensor
    video_latents: torch.Tensor
    video: torch.Tensor | None
    action_mask: torch.Tensor
    valid_video_frames: int
    seeds: dict
    latent_range: tuple[int, int]
    action_range: tuple[int, int]
    video_range: tuple[int, int]
    structured_prompt: str
    geometry: dict
    context_reset: bool = False
    timing: dict[str, float] = field(default_factory=dict)
