"""Select episode IDs for mask coverage when preparing an action source."""

import numpy as np

from veomni.data.causal_cosmos3.datasets.split import _select_validation


def required_train_episodes_for_masks(episode_masks, *, split_ratio, seed, max_episodes_per_source=None):
    """Choose train guards for one source using its (root, episode) -> boolean channel mask mapping."""
    capabilities = {}
    universe = 0
    shape = None
    for identity, values in episode_masks.items():
        mask = np.asarray(values, dtype=bool)
        if shape is not None and mask.shape != shape:
            raise ValueError("Episode masks must have a common channel layout")
        shape = mask.shape
        bits = int.from_bytes(np.packbits(mask).tobytes(), "little")
        capabilities[identity] = bits
        universe |= bits
    protected = set()
    while True:
        held = _select_validation(list(capabilities), split_ratio, seed, max_episodes_per_source, protected)
        covered = 0
        for identity in capabilities.keys() - held:
            covered |= capabilities[identity]
        missing = universe & ~covered
        if not missing:
            return protected
        # Promote the held-out episode covering the most missing channels; break ties by identity.
        protected.add(min(held, key=lambda key: (-(capabilities[key] & missing).bit_count(), key)))
