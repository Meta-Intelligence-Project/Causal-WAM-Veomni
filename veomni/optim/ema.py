"""FP32 moving averages of trainable DiT weights, sharded like the optimizer parameters."""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch.distributed.tensor import DTensor


@dataclass
class EMAConfig:
    enable: bool = False
    type: Literal["power", "constant"] = "constant"
    rate: float = 0.1
    iteration_shift: int = 0
    decay: float = 0.999
    eval_with_ema: bool = False
    save_hf_weights: bool = True

    def __post_init__(self):
        if self.type not in ("power", "constant"):
            raise ValueError("train.ema.type must be power or constant")
        if not 0 < self.rate < 1 or not 0 <= self.decay < 1:
            raise ValueError("train.ema requires 0 < rate < 1 and 0 <= decay < 1")
        if type(self.iteration_shift) is not int or self.iteration_shift < 0:
            raise ValueError("train.ema.iteration_shift must be a non-negative integer")
        if self.eval_with_ema and not self.enable:
            raise ValueError("train.ema.eval_with_ema requires train.ema.enable")


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class ModelEMA:
    """Keep DTensor placement for DCP, doing arithmetic on local shards only."""

    def __init__(self, model, config: EMAConfig):
        self.config = config
        self.num_updates = 0
        self.params = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not self.params:
            raise ValueError("EMA requires trainable parameters")
        self.shadow = {name: p.detach().to(dtype=torch.float32, copy=True) for name, p in self.params.items()}
        if config.type == "power":
            # Cosmos Power EMA: convert the relative standard deviation to a power law.
            s = config.rate**-2
            self.exponent = float(np.roots([1, 7, 16 - s, 12 - s]).real.max()) + 1
            if self.exponent <= 0:
                raise ValueError("train.ema.rate gives a non-positive Power EMA exponent")

    @torch.no_grad()
    def reset(self):
        """Start averaging from a checkpoint that predates EMA."""
        for name, param in self.params.items():
            _local(self.shadow[name]).copy_(_local(param))
        self.num_updates = 0

    @torch.no_grad()
    def update(self):
        if self.config.type == "power":
            iteration = self.num_updates + self.config.iteration_shift
            decay = (iteration / (iteration + 1)) ** self.exponent
        else:
            decay = self.config.decay

        targets, sources = [], []
        for name, param in self.params.items():
            target, source = _local(self.shadow[name]), _local(param)
            if source.dtype == torch.float32:
                targets.append(target)
                sources.append(source)
            else:
                # Bound conversion scratch space to one shard for low-precision masters.
                target.lerp_(source.float(), 1 - decay)
        if targets:
            torch._foreach_lerp_(targets, sources, 1 - decay)
        self.num_updates += 1

    def state_dict(self):
        # Offline export needs the names to distinguish frozen weights from missing shards.
        return {"weights": self.shadow.copy(), "num_updates": self.num_updates, "names": sorted(self.shadow)}

    def load_state_dict(self, state):
        if state["names"] != sorted(self.shadow) or state["weights"].keys() != self.shadow.keys():
            raise ValueError("EMA trainable parameter names differ from the checkpoint")
        if type(state["num_updates"]) is not int or state["num_updates"] < 0:
            raise ValueError("Invalid EMA update count")
        self.num_updates = state["num_updates"]
        for name, weight in state["weights"].items():
            if weight is not self.shadow[name]:
                self.shadow[name].copy_(weight)

    @contextmanager
    def apply_to_model(self):
        """Restore in place after validation has resharded the model, even on error."""
        backup = {}
        try:
            with torch.no_grad():
                for name, param in self.params.items():
                    local = _local(param)
                    # Keep the validation backup off the accelerator, even for FP32 masters.
                    backup[name] = local.to(device="cpu", copy=True)
                    local.copy_(_local(self.shadow[name]))
            yield
        finally:
            with torch.no_grad():
                for name, original in backup.items():
                    _local(self.params[name]).copy_(original)
