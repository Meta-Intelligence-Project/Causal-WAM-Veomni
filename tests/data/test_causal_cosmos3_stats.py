import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from veomni.data.causal_cosmos3.readers.lerobot import ActionColumns
from veomni.data.causal_cosmos3.stats import (
    STATS_RELATIVE_PATH,
    QuantileAccumulator,
    aggregate_statistics,
    compute_dataset_statistics,
    discover_dataset_roots,
)
from veomni.data.causal_cosmos3.transforms.action_template import ActionTemplate55
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry


def _make_fake_lerobot_root(root: Path, *, num_episodes=2, ep_len=40, seed=0):
    rng = np.random.default_rng(seed)
    (root / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": "v3.0",
        "fps": 30,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "total_episodes": num_episodes,
        "total_frames": num_episodes * ep_len,
        "features": {},
    }
    (root / "meta/info.json").write_text(json.dumps(info))

    mask = np.zeros(55, dtype=np.int64)
    mask[[0, 1, 2, 14, 15, 16, 17, 18, 19, 20, 28]] = 1

    states, actions, state_masks, action_masks, timestamps = [], [], [], [], []
    ep_rows = []
    offset = 0
    for ep in range(num_episodes):
        s = np.zeros((ep_len, 55), dtype=np.float32)
        a = np.zeros((ep_len, 55), dtype=np.float32)
        s[:, [0, 1, 2, 14, 15, 16, 28]] = rng.normal(0.0, 0.5, size=(ep_len, 7)).astype(np.float32)
        a[:, [0, 1, 2, 14, 15, 16, 28]] = s[:, [0, 1, 2, 14, 15, 16, 28]] + rng.normal(
            0.0, 0.05, size=(ep_len, 7)
        ).astype(np.float32)
        q_s = rng.normal(0.0, 1.0, size=(ep_len, 4)).astype(np.float32)
        q_s[:, 3] = np.abs(q_s[:, 3]) + 0.5
        q_s /= np.linalg.norm(q_s, axis=1, keepdims=True)
        q_a = q_s + rng.normal(0.0, 0.02, size=(ep_len, 4)).astype(np.float32)
        q_a /= np.linalg.norm(q_a, axis=1, keepdims=True)
        s[:, 17:21] = q_s
        a[:, 17:21] = q_a

        states.append(s)
        actions.append(a)
        state_masks.append(np.broadcast_to(mask, (ep_len, 55)).copy())
        action_masks.append(np.broadcast_to(mask, (ep_len, 55)).copy())
        timestamps.append((np.arange(ep_len, dtype=np.float64) / 30.0).astype(np.float32))
        ep_rows.append(
            {
                "episode_index": ep,
                "dataset_from_index": offset,
                "dataset_to_index": offset + ep_len,
                "data/chunk_index": 0,
                "data/file_index": 0,
            }
        )
        offset += ep_len

    table = pa.table(
        {
            "state_unified": pa.array(np.concatenate(states).tolist(), type=pa.list_(pa.float32(), 55)),
            "action_unified": pa.array(np.concatenate(actions).tolist(), type=pa.list_(pa.float32(), 55)),
            "mask_state": pa.array(np.concatenate(state_masks).tolist(), type=pa.list_(pa.int64(), 55)),
            "mask_action": pa.array(np.concatenate(action_masks).tolist(), type=pa.list_(pa.int64(), 55)),
            "timestamp": pa.array(np.concatenate(timestamps), type=pa.float32()),
        }
    )
    pq.write_table(table, root / "data/chunk-000/file-000.parquet")
    pq.write_table(pa.Table.from_pylist(ep_rows), root / "meta/episodes/chunk-000/file-000.parquet")
    return root


def test_discover_dataset_roots(tmp_path):
    ds_a = _make_fake_lerobot_root(tmp_path / "a", num_episodes=1, ep_len=35, seed=1)
    ds_b = _make_fake_lerobot_root(tmp_path / "nested/b", num_episodes=1, ep_len=35, seed=2)
    found = discover_dataset_roots([tmp_path])
    assert found == sorted([ds_a.resolve(), ds_b.resolve()])


def test_quantile_accumulator_exact_and_bounds():
    acc = QuantileAccumulator(method="exact", capacity=100, seed=42)
    x = torch.arange(100, dtype=torch.float32).unsqueeze(1).repeat(1, 5)
    mask = torch.ones_like(x, dtype=torch.bool)
    mask[:, 0] = False
    acc.update(x[:40], mask[:40])
    acc.update(x[40:], mask[40:])
    q = acc.finalize(rotation_groups=((1, 2, 3, 4),), bounds="q01_q99")
    assert q.valid.tolist() == [False, True, True, True, True]
    assert q.low[1:5].tolist() == [-1.0, -1.0, -1.0, -1.0]
    assert q.high[1:5].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert pytest.approx(q.metrics["mean"][1], abs=1e-5) == 49.5
    assert pytest.approx(q.metrics["min"][1], abs=1e-5) == 0.0
    assert pytest.approx(q.metrics["max"][1], abs=1e-5) == 99.0


def test_compute_and_aggregate_and_load_in_action_processor(tmp_path):
    ds_a = _make_fake_lerobot_root(tmp_path / "ds_a", num_episodes=2, ep_len=40, seed=10)
    ds_b = _make_fake_lerobot_root(tmp_path / "ds_b", num_episodes=2, ep_len=42, seed=20)

    stats_a = compute_dataset_statistics(
        [ds_a],
        columns=ActionColumns(),
        template=ActionTemplate55(),
        geometry=Geometry(),
        method="exact",
        bounds="q01_q99",
        batch_size=4,
        num_workers=2,
    )
    stats_b = compute_dataset_statistics(
        [ds_b],
        columns=ActionColumns(),
        template=ActionTemplate55(),
        geometry=Geometry(),
        method="exact",
        bounds="q01_q99",
        batch_size=4,
        num_workers=1,
    )
    path_a = ds_a / STATS_RELATIVE_PATH
    path_b = ds_b / STATS_RELATIVE_PATH
    stats_a.save(path_a)
    stats_b.save(path_b)

    agg = aggregate_statistics([path_a, path_b], bounds="q01_q99")
    agg_path = tmp_path / "stats.json"
    agg.save(agg_path)

    # Expected blocks: (40 - 32) * 2 + (42 - 32) * 2 = 16 + 20 = 36
    assert agg.provenance["blocks"] == 36
    assert agg.provenance["partial"] is False
    assert agg.provenance["method"] == "source_quantile_envelope"

    # Merged directly should match exact moments (min/max/mean/std/count) of aggregated stats
    merged = compute_dataset_statistics(
        [ds_a, ds_b],
        method="exact",
        bounds="q01_q99",
        batch_size=4,
        num_workers=2,
    )
    for kind in ("state", "action"):
        a_dict = getattr(agg, kind).as_dict()
        m_dict = getattr(merged, kind).as_dict()
        assert a_dict["count"] == m_dict["count"]
        assert a_dict["valid_counts"] == m_dict["valid_counts"]
        np.testing.assert_allclose(a_dict["min"], m_dict["min"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(a_dict["max"], m_dict["max"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(a_dict["mean"], m_dict["mean"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(a_dict["std"], m_dict["std"], rtol=1e-6, atol=1e-6)

    # Verify ActionProcessor can load the saved stats.json directly
    processor = ActionProcessor(agg_path)
    assert processor.statistics is not None


def test_continuous_quaternion_hemisphere_across_qw_zero():
    """State crossing qw = 0 must not flip hemisphere in sanitize or decode."""
    template = ActionTemplate55()
    mask = torch.zeros(55, dtype=torch.bool)
    mask[17:21] = True

    # Smooth trajectory around 180 deg Y rotation: qy ~ +1, qw crosses from +0.05 to -0.05
    q0 = torch.tensor([0.0, 0.99875, 0.0, 0.05], dtype=torch.float32)
    q1 = torch.tensor([0.0, 0.99875, 0.0, -0.05], dtype=torch.float32)
    q0 /= torch.linalg.vector_norm(q0)
    q1 /= torch.linalg.vector_norm(q1)

    anchor = torch.zeros(55, dtype=torch.float32)
    target = torch.zeros(55, dtype=torch.float32)
    anchor[17:21] = q0
    target[17:21] = q1

    sanitized_target = template.sanitize(target, mask)
    assert sanitized_target[18].item() > 0.99
    assert sanitized_target[20].item() < 0.0

    delta = template.encode_action_delta(target, anchor, mask)
    assert delta[20].item() > 0.99  # relative delta stays near identity with qw > 0

    decoded = template.decode_action_delta(delta, anchor, mask)
    torch.testing.assert_close(decoded[17:21], q1, atol=1e-6, rtol=1e-5)

    # Aligning an antipodal observation (-q1) against previous q0 restores +q1
    antipodal = torch.zeros(55, dtype=torch.float32)
    antipodal[17:21] = -q1
    aligned = template.align_quaternion_hemisphere(antipodal, anchor, mask)
    torch.testing.assert_close(aligned[17:21], q1, atol=1e-6, rtol=1e-5)
