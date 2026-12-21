# SPDX-License-Identifier: OpenMDW-1.1
"""Finite, source-weighted frame epochs. Each DP rank follows the same pack quotas."""

import math
import random
from fractions import Fraction
from itertools import islice

import numpy as np
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

from .dataset import StatefulConcatDataset


class ReplayDataset(StatefulConcatDataset):
    """Index independent source pools by source, candidate and augmentation seed."""

    def __init__(self, groups, config):
        super().__init__(groups)
        sources = config["sources"]
        self.names = [s["name"] for s in sources]
        if len(set(self.names)) != len(sources) or not all(isinstance(n, str) and n for n in self.names):
            raise ValueError("Fixed weighted packs require unique nonempty source names")
        self.weights = np.asarray([s.get("weight", 1.0) for s in sources], dtype=np.float64)
        if not np.isfinite(self.weights).all() or min(self.weights) < 0 or not 0 < sum(self.weights) < math.inf:
            raise ValueError("Invalid source weights")
        exact = [Fraction(str(w)) for w in self.weights]
        self.raw_weights = self.weights.copy()
        self.weights /= self.weights.sum()
        default = "policy" if config.get("stage", "action") == "action" else "video"
        self.policy = np.array([s.get("objective", default) == "policy" for s in sources])
        self.policy_fraction = sum(w for w, policy in zip(exact, self.policy) if policy) / sum(exact)
        if default == "policy" and self.policy_fraction * config["samples_per_pack"] < 1:
            raise ValueError("Increase policy weight or samples_per_pack to guarantee a policy sample on every rank")
        refs = config.get("epoch_reference_sources", [n for n, w in zip(self.names, self.weights) if w])
        if not isinstance(refs, list) or not refs or len(set(refs)) != len(refs) or not set(refs) <= set(self.names):
            raise ValueError("epoch_reference_sources must list unique configured sources")
        self.epoch_reference_sources = tuple(refs)
        ids = [self.names.index(name) for name in refs]
        if any(self.weights[i] <= 0 for i in ids):
            raise ValueError("Epoch reference weights must be positive")
        self.epoch_size = math.ceil(sum(len(groups[i]) for i in ids) * sum(exact) / sum(exact[i] for i in ids))

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, index):
        source, candidate, seed = index
        # Worker Python RNG isn't part of StatefulDataLoader snapshots. Isolate both
        # color transforms from worker scheduling and unrelated random consumers.
        state = random.getstate()
        try:
            random.seed(seed)
            sample = self.datasets[source][candidate]
        finally:
            random.setstate(state)
        return dict(sample, replay_objective="policy" if self.policy[source] else "video")


def _choices(weights, mask, start):
    """Split a cumulative draw count recursively. Keep fractional quotas across epochs."""
    ids = np.flatnonzero(mask & (weights > 0)).tolist()
    ratios = [weights[i] / weights[ids[j:]].sum() for j, i in enumerate(ids[:-1])]
    while True:
        previous = start
        start += 1
        for i, ratio in zip(ids, ratios):
            assigned = math.floor(previous * ratio + 0.5)
            if math.floor((previous + 1) * ratio + 0.5) > assigned:
                yield i
                break
            previous -= assigned
        else:
            yield ids[-1]


def _sparse_permutation(size, rng):
    """Lazy Fisher-Yates. Only store displaced entries in the unconsumed suffix."""
    moved = {}
    for i in range(size):
        j = int(rng.integers(i, size))
        current = moved.pop(i, i)
        if j == i:
            yield current
        else:
            selected = moved.get(j, j)
            moved[j] = current
            yield selected


class ReplaySampler(StatefulDistributedSampler):
    def __init__(self, dataset, samples_per_rank_step, *, pack_size, **kwargs):
        super().__init__(dataset, drop_last=False, **kwargs)
        self.pack_size = pack_size
        self._dense_epoch = None
        self.num_samples = (
            math.ceil(len(dataset) / (self.num_replicas * samples_per_rank_step)) * samples_per_rank_step
        )
        self.total_size = self.num_samples * self.num_replicas

    def _indices(self, source):
        size = len(self.dataset.datasets[source])
        rng = np.random.default_rng([self.seed, self.epoch, source])
        # Draw a shared stream without replacement and shard *across* cycle boundaries.
        start = self.rank
        # A Python mapping costs considerably more per draw than a dense int64 array.
        # Estimate global draws, including a whole DP slot for quota rounding.
        draws = self.total_size * self.dataset.weights[source] + self.num_replicas
        sparse = self.shuffle and self.epoch != self._dense_epoch and size >= 100_000 and draws * 32 < size
        while True:
            if sparse:
                yield from islice(_sparse_permutation(size, rng), start, None, self.num_replicas)
            else:
                order = rng.permutation(size) if self.shuffle else range(size)
                for j in range(start, size, self.num_replicas):
                    yield int(order[j])
            start = (start - size) % self.num_replicas

    def __iter__(self):
        ds = self.dataset
        streams = [self._indices(i) for i in range(len(ds.names))]
        offset = self.epoch * self.num_samples
        policy_start = round(offset * ds.policy_fraction)
        policy = _choices(ds.weights, ds.policy, policy_start)
        video = _choices(ds.weights, ~ds.policy, offset - policy_start)
        self.yielded = self.next_yielded or 0
        self.next_yielded = None
        quota = self.pack_size * ds.policy_fraction
        for pack in range(self.num_samples // self.pack_size):
            n = offset // self.pack_size + pack
            count = round((n + 1) * quota) - round(n * quota)
            for slot in range(self.pack_size):
                i = next(policy if slot < count else video)
                index = next(streams[i])
                if pack * self.pack_size + slot >= self.yielded:
                    self.yielded += 1
                    yield i, index, f"{self.seed}/{self.epoch}/{self.rank}/{self.yielded}"

    def state_dict(self):
        return {**super().state_dict(), "epoch": self.epoch, "allow_sparse": self.epoch != self._dense_epoch}

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.epoch = state_dict["epoch"]
        # Finish a pre-sparse checkpoint's partially consumed permutation in its original order.
        self._dense_epoch = None if state_dict.get("allow_sparse", False) else self.epoch
