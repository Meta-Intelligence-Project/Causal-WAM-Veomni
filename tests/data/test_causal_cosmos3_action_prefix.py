"""Unit tests for training-time action prefix conditioning and optional prefix noise."""

import numpy as np
import pytest
import torch

from veomni.data.causal_cosmos3.transforms.action_prefix import ActionPrefixConfig
from veomni.models.diffusers.causal_cosmos3.cosmos3_condition.modeling_cosmos3_condition import (
    CausalCosmos3ConditionModel,
)


def _make_policy_sample(blocks=4, actions_per_block=32, action_dim=55, valid_last=None):
    total = blocks * actions_per_block
    action = torch.linspace(-0.5, 0.5, total * action_dim, dtype=torch.float32).reshape(total, action_dim)
    action_mask = torch.zeros(action_dim, dtype=torch.bool)
    action_mask[:14] = True
    action = action.masked_fill(~action_mask, 0)
    valid_steps = torch.ones(total, dtype=torch.bool)
    if valid_last is not None:
        valid_steps[total - (actions_per_block - valid_last) :] = False
    return dict(
        mode="policy",
        action=action,
        action_mask=action_mask,
        action_valid_steps=valid_steps,
        condition_frame_indexes_action=[],
    )


def test_action_prefix_config_validation():
    cfg = ActionPrefixConfig(enabled=True, prob=0.5, min_steps=1, max_steps=16, noise_std=0.01)
    cfg.validate_geometry(32)
    with pytest.raises(ValueError, match="must be smaller than actions_per_block"):
        cfg.validate_geometry(16)
    for bad in (
        dict(enabled="yes"),
        dict(prob=-0.1),
        dict(prob=1.5),
        dict(min_steps=0),
        dict(min_steps=10, max_steps=5),
        dict(noise_std=-0.01),
    ):
        with pytest.raises(ValueError):
            ActionPrefixConfig(**bad)


def test_action_prefix_samples_zero_and_random_range_per_block():
    cfg = ActionPrefixConfig(enabled=True, prob=0.5, min_steps=1, max_steps=16, noise_std=0.0)
    rng = np.random.default_rng(123)
    block_lengths = []
    for _ in range(200):
        sample = _make_policy_sample(blocks=4, actions_per_block=32)
        orig_action = sample["action"].clone()
        cfg.apply(sample, actions_per_block=32, rng=rng)
        # With noise_std=0.0, action values must be untouched.
        torch.testing.assert_close(sample["action"], orig_action, atol=0, rtol=0)
        idx_set = set(sample["condition_frame_indexes_action"])
        for b in range(4):
            start = b * 32
            block_idx = sorted(i - start for i in idx_set if start <= i < start + 32)
            assert block_idx == list(range(len(block_idx)))
            block_lengths.append(len(block_idx))

    zero_ratio = sum(length == 0 for length in block_lengths) / len(block_lengths)
    nonzero = [length for length in block_lengths if length > 0]
    assert 0.40 <= zero_ratio <= 0.60
    assert min(nonzero) == 1 and max(nonzero) == 16
    assert len(set(nonzero)) == 16


def test_action_prefix_respects_valid_steps_and_mode():
    cfg = ActionPrefixConfig(enabled=True, prob=1.0, min_steps=1, max_steps=16)
    rng = np.random.default_rng(7)
    # Last block has only 5 valid steps -> prefix length must be at most 4 (leave >= 1 valid target).
    sample = _make_policy_sample(blocks=2, actions_per_block=32, valid_last=5)
    cfg.apply(sample, actions_per_block=32, rng=rng)
    last_block = [i - 32 for i in sample["condition_frame_indexes_action"] if i >= 32]
    assert 1 <= len(last_block) <= 4
    assert last_block == list(range(len(last_block)))

    # Non-policy modes must remain untouched.
    fd_sample = _make_policy_sample(blocks=1, actions_per_block=32)
    fd_sample["mode"] = "forward_dynamics"
    fd_sample["condition_frame_indexes_action"] = list(range(32))
    cfg.apply(fd_sample, actions_per_block=32, rng=rng)
    assert fd_sample["condition_frame_indexes_action"] == list(range(32))


@pytest.mark.parametrize("noise_std", [0.0, 0.02])
def test_action_prefix_noise_and_masking(noise_std):
    cfg = ActionPrefixConfig(
        enabled=True,
        prob=1.0,
        min_steps=8,
        max_steps=8,
        noise_std=noise_std,
    )
    rng = np.random.default_rng(99)
    sample = _make_policy_sample(blocks=2, actions_per_block=32)
    orig = sample["action"].clone()
    cfg.apply(sample, actions_per_block=32, rng=rng)
    cond_idx = sample["condition_frame_indexes_action"]
    assert cond_idx == list(range(8)) + list(range(32, 40))

    suffix_idx = [i for i in range(64) if i not in set(cond_idx)]
    # Suffix targets must never be perturbed.
    torch.testing.assert_close(sample["action"][suffix_idx], orig[suffix_idx], atol=0, rtol=0)
    # Masked-out channels must remain zero everywhere.
    assert torch.all(sample["action"][:, ~sample["action_mask"]] == 0)

    if noise_std > 0.0:
        diff = (sample["action"][cond_idx][:, sample["action_mask"]] - orig[cond_idx][:, sample["action_mask"]]).abs()
        assert diff.max().item() > 0.0
        assert diff.mean().item() < 0.05
    else:
        torch.testing.assert_close(sample["action"][cond_idx], orig[cond_idx], atol=0, rtol=0)


def test_action_prefix_noise_follows_prob():
    cfg = ActionPrefixConfig(enabled=True, prob=0.5, min_steps=8, max_steps=8, noise_std=0.02)
    rng = np.random.default_rng(2026)
    noisy_blocks = 0
    clean_prefix_blocks = 0
    for _ in range(250):
        sample = _make_policy_sample(blocks=4, actions_per_block=32)
        orig = sample["action"].clone()
        cfg.apply(sample, actions_per_block=32, rng=rng)
        idx_set = set(sample["condition_frame_indexes_action"])
        assert torch.all(sample["action"][:, ~sample["action_mask"]] == 0)
        for b in range(4):
            start = b * 32
            block_idx = [i for i in range(start, start + 32) if i in idx_set]
            suffix_idx = [i for i in range(start, start + 32) if i not in idx_set]
            torch.testing.assert_close(sample["action"][suffix_idx], orig[suffix_idx], atol=0, rtol=0)
            if not block_idx:
                continue
            if torch.equal(sample["action"][block_idx], orig[block_idx]):
                clean_prefix_blocks += 1
            else:
                noisy_blocks += 1

    total_prefix_blocks = noisy_blocks + clean_prefix_blocks
    assert total_prefix_blocks > 0
    noisy_ratio = noisy_blocks / total_prefix_blocks
    assert 0.40 <= noisy_ratio <= 0.60


def test_action_prefix_integrates_with_condition_model_and_packing():
    cfg = ActionPrefixConfig(enabled=True, prob=1.0, min_steps=6, max_steps=6, noise_std=0.01)
    rng = np.random.default_rng(42)
    sample = _make_policy_sample(blocks=1, actions_per_block=32, action_dim=55)
    # Add minimal fields required by CausalCosmos3ConditionModel.prepare + pack_model_inputs.
    video_latents = torch.randn(16, 3, 4, 4, dtype=torch.float32)  # 1 initial + 2 target latents (1 block)
    action_frame_ids = [1] * 16 + [2] * 16
    states = torch.zeros(1, 55, dtype=torch.float32)
    state_mask = sample["action_mask"].clone()
    patches = (4 // 2) * (4 // 2)
    text_ids = torch.tensor([1, 2], dtype=torch.long)
    sample.update(
        video_latents=video_latents,
        block_size=2,
        history_blocks=2,
        resolution="256",
        text_token_ids=text_ids,
        conditioning_fps=24.0,
        conditioning_fps_action=30.0,
        action_frame_ids=action_frame_ids,
        states=states,
        state_mask=state_mask,
        state_latent_indexes=[0],
        num_valid_video_latents=3,
        condition_frame_indexes_vision=[0],
        token_length=len(text_ids) + 2 * 3 * patches + 32 + 1,
    )
    cfg.apply(sample, actions_per_block=32, rng=rng)
    assert sample["condition_frame_indexes_action"] == [0, 1, 2, 3, 4, 5]

    cond_model = CausalCosmos3ConditionModel(device="cpu", dtype="float32", seed=0)
    inputs, targets = cond_model.prepare([sample])

    # Conditioned prefix steps must have timestep=0, loss_mask=False, and match the conditioned action values.
    action_loss_mask = targets["loss_masks"]["action_loss_mask"]
    assert torch.all(inputs["action_timesteps"][:6] == 0)
    assert torch.all(inputs["action_timesteps"][6:] > 0)
    assert not action_loss_mask[:6].any()
    assert action_loss_mask[6:, :14].all()
    torch.testing.assert_close(inputs["action_tokens"][:6], sample["action"][:6], atol=0, rtol=0)

    # In CausalLayout, action modality=2 must assign role=2 to prefix and role=1 to suffix.
    layout = inputs["layout"]
    action_roles = [r for m, r in zip(layout.modalities, layout.roles, strict=True) if m == 2]
    assert action_roles == [2] * 6 + [1] * 26


def test_explicit_mode_make_sample_skips_action_prefix_and_rng():
    from types import SimpleNamespace

    from veomni.data.causal_cosmos3.datasets.frame_dataset import ActionFrameDataset
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    ds = ActionFrameDataset.__new__(ActionFrameDataset)
    ds.geometry = Geometry(actions_per_block=32)
    ds.action_prefix = ActionPrefixConfig(enabled=True, prob=1.0, min_steps=8, max_steps=8, noise_std=0.02)
    ds.mode = "policy"
    ds.mode_weights = np.array([0.0, 0.0, 1.0])
    ds.full_history = True
    ds.rng = None
    ds.seed = 0
    ds.rank = 0
    ds.tokenize = lambda text: [1, 2]

    base_sample = _make_policy_sample(blocks=1, actions_per_block=32, action_dim=55)
    raw_action = base_sample["action"].clone()
    ds.read_sample = lambda index, video=False: dict(
        action=raw_action.clone(),
        state=torch.zeros(1, 55),
        real_action_steps=32,
        source_fps=30.0,
        image_size=(64, 64),
    )
    ds._decode_sample_video = lambda raw, real_steps: None

    class _StubProcessor:
        template = SimpleNamespace(template_id="test")

        def __call__(self, raw, geom):
            return dict(
                action=raw["action"],
                action_mask=base_sample["action_mask"].clone(),
                action_valid_steps=base_sample["action_valid_steps"].clone(),
            )

    ds.processor = _StubProcessor()
    ds.prepare_sample = lambda sample: {**sample, "text_token_ids": torch.tensor([1, 2], dtype=torch.long)}

    # Explicit mode="policy" must neither apply action_prefix nor initialize RNG.
    explicit = ds.make_sample(0, mode="policy", history=2)
    assert explicit["condition_frame_indexes_action"] == []
    assert ds.rng is None
    torch.testing.assert_close(explicit["action"], raw_action, atol=0, rtol=0)

    # Implicit mode=None (training path) must apply action_prefix.
    implicit = ds.make_sample(0)
    assert implicit["condition_frame_indexes_action"] == list(range(8))
    assert ds.rng is not None
