# SPDX-License-Identifier: OpenMDW-1.1
"""Random per-block action prefix conditioning for training-time RTC alignment."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ActionPrefixConfig:
    """Configure random per-block action prefix conditioning and optional prefix noise.

    For each policy action block of length ``actions_per_block``:
    - With probability ``1 - prob``, keep ``d = 0`` (no prefix conditioning).
    - With probability ``prob``, sample ``d`` uniformly from ``[min_steps, max_steps]``
      (clamped so at least one valid action step in the block remains supervised).
    - When ``noise_std > 0``, each conditioned prefix block receives i.i.d. Gaussian noise
      in normalized action space with probability ``prob`` (on valid channels only), and
      stays clean with probability ``1 - prob``. Set ``noise_std = 0.0`` to disable noise.
    """

    enabled: bool = False
    prob: float = 0.5
    min_steps: int = 4
    max_steps: int = 16
    noise_std: float = 0.01

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("action_prefix.enabled must be a boolean")
        if type(self.prob) not in (int, float) or not math.isfinite(self.prob) or not 0.0 <= self.prob <= 1.0:
            raise ValueError("action_prefix.prob must be a finite number in [0, 1]")
        if type(self.min_steps) is not int or self.min_steps < 1:
            raise ValueError("action_prefix.min_steps must be a positive integer")
        if type(self.max_steps) is not int or self.max_steps < self.min_steps:
            raise ValueError("action_prefix.max_steps must be an integer >= action_prefix.min_steps")
        if type(self.noise_std) not in (int, float) or not math.isfinite(self.noise_std) or self.noise_std < 0.0:
            raise ValueError("action_prefix.noise_std must be a finite nonnegative number")

    @classmethod
    def from_value(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        raise ValueError("action_prefix must be a mapping, ActionPrefixConfig, or null")

    def validate_geometry(self, actions_per_block):
        if self.enabled and self.max_steps >= actions_per_block:
            raise ValueError(
                f"action_prefix.max_steps ({self.max_steps}) must be smaller than "
                f"actions_per_block ({actions_per_block})"
            )

    def apply(self, sample, *, actions_per_block, rng):
        """Populate per-block ``condition_frame_indexes_action`` and optional prefix noise in place."""
        if not self.enabled or sample.get("mode") != "policy" or self.prob <= 0.0:
            return sample
        action = sample["action"]
        total = len(action)
        valid_steps = sample["action_valid_steps"]
        condition_indices = []
        noisy_indices = []
        add_noise = self.noise_std > 0.0
        for start in range(0, total, actions_per_block):
            stop = min(start + actions_per_block, total)
            block_valid = valid_steps[start:stop]
            # Condition only on a contiguous valid prefix and leave >= 1 valid target step.
            leading_valid = 0
            for is_valid in block_valid.tolist():
                if not is_valid:
                    break
                leading_valid += 1
            upper = min(self.max_steps, leading_valid - 1)
            if upper < self.min_steps:
                continue
            if float(rng.random()) >= self.prob:
                continue
            prefix_len = int(rng.integers(self.min_steps, upper + 1))
            block_indices = range(start, start + prefix_len)
            condition_indices.extend(block_indices)
            if add_noise and float(rng.random()) < self.prob:
                noisy_indices.extend(block_indices)
        sample["condition_frame_indexes_action"] = condition_indices
        if noisy_indices:
            perturbed = action.clone()
            noise = torch.as_tensor(
                rng.normal(0.0, self.noise_std, size=(len(noisy_indices), action.shape[1])),
                dtype=perturbed.dtype,
                device=perturbed.device,
            )
            mask = sample["action_mask"].to(device=perturbed.device, dtype=torch.bool)
            idx = torch.as_tensor(noisy_indices, dtype=torch.long, device=perturbed.device)
            perturbed[idx] = (perturbed[idx] + noise).masked_fill(~mask, 0)
            sample["action"] = perturbed
        return sample
