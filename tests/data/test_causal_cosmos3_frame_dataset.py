"""Frame identities, boundaries, annotations and shared processing on CPU."""

import copy
import json
import pickle
import random
from contextlib import nullcontext
from dataclasses import asdict, replace
from itertools import islice
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.arguments.arguments_types import DataloaderConfig
from veomni.data.causal_cosmos3 import (
    ActionColumns,
    ActionDataset,
    ActionFrameDataset,
    ActionProcessor,
    CandidateConfig,
    EgoSuiteFrameDataset,
    FrameCandidateConfig,
    FrameLabelConfig,
    LeRobotFrameDataset,
    VideoFrameDataset,
    build_action_dataloader,
    build_dataset,
    iter_frame_samples,
)
from veomni.data.causal_cosmos3.datasets.frame_dataset import NoValidSampleError
from veomni.data.causal_cosmos3.datasets.pipeline import (
    FrameEpochSampler,
    build_fixed_sample_dataloader,
    collate_action_pack,
    get_samples_per_pack,
)
from veomni.data.causal_cosmos3.datasets.split import split_dataset_config
from veomni.data.causal_cosmos3.datasets.validation import (
    build_validation_indices,
    dataset_subsets,
    iter_validation_batches,
)
from veomni.data.causal_cosmos3.readers.lerobot import (
    EmptyTemporalSampleError,
    sample_multi_anchor_indices,
    sample_multi_anchor_indices_with_subtask,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def inline_dataset_pool(monkeypatch):
    """Keep semantic cases local; dedicated round-trip cases use the real pool."""
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    monkeypatch.setattr(
        pipeline,
        "get_context",
        lambda method: SimpleNamespace(Pool=lambda **kwargs: nullcontext(SimpleNamespace(imap=map))),
    )


@pytest.fixture(autouse=True)
def inline_validation_pool(monkeypatch):
    """Keep read-count/error probes in process; pool-specific cases restore fork."""
    import veomni.data.causal_cosmos3.datasets.validation as validation

    def pool(*, initializer, initargs, **kwargs):
        initializer(*initargs)
        return nullcontext(SimpleNamespace(imap=map))

    monkeypatch.setattr(validation, "_VALIDATION_SUBSETS", ())
    monkeypatch.setattr(validation, "get_context", lambda method: SimpleNamespace(Pool=pool))


def multi_anchor(anchor, length, **kwargs):
    options = dict(block_span=32, video_stride=4, max_blocks=4, task_labels=None) | kwargs
    return sample_multi_anchor_indices(anchor, length, **options)


@pytest.mark.parametrize("count,starts", [(1, [64]), (2, [32, 64]), (3, [32, 64, 96]), (4, [0, 32, 64, 96])])
def test_multi_anchor_expands_earlier_before_later_and_sorts(count, starts):
    result = multi_anchor(64, 200, max_blocks=count)
    assert result.anchor == 64 and result.num_blocks == count
    np.testing.assert_array_equal(result.block_starts, starts)
    np.testing.assert_array_equal(result.state_indices, starts)
    np.testing.assert_array_equal(result.video_indices, np.arange(starts[0], starts[-1] + 33, 4))
    np.testing.assert_array_equal(result.action_indices, np.arange(starts[0], starts[-1] + 32))


@pytest.mark.parametrize(
    "length,anchor,starts",
    [(33, 0, [0]), (33, 32, [0]), (64, 32, [0]), (128, 96, [0, 32, 64]), (141, 140, [12, 44, 76, 108])],
)
def test_multi_anchor_terminal_anchors_and_endpoint_rollback(length, anchor, starts):
    result = multi_anchor(anchor, length)
    np.testing.assert_array_equal(result.block_starts, starts)
    np.testing.assert_array_equal(result.video_indices, np.arange(starts[0], starts[-1] + 33, 4))
    assert result.video_indices[-1] < length
    assert len(result.action_indices) == len(starts) * 32


@pytest.mark.parametrize("length,anchor", [(20, 0), (32, 0), (33, 1)])
def test_multi_anchor_rejects_unusable_starts_without_padding(length, anchor):
    with pytest.raises(EmptyTemporalSampleError):
        multi_anchor(anchor, length)


@pytest.mark.parametrize("side,starts", [("earlier", [64, 96, 128, 160]), ("later", [0, 32, 64]), ("both", [64])])
def test_multi_anchor_raw_task_boundary_stops_only_that_side(side, starts):
    labels = np.zeros(200, dtype=np.int64)
    if side in ("earlier", "both"):
        labels[:64] = 1
    if side in ("later", "both"):
        labels[96:] = 1
    result = multi_anchor(64, len(labels), task_labels=labels)
    np.testing.assert_array_equal(result.block_starts, starts)


def test_multi_anchor_checks_only_raw_task_at_block_starts():
    labels = np.zeros(200, dtype=np.int64)
    labels[65:80] = 1  # A task change inside a block must not add a new rejection rule.
    visited = []

    class Labels:
        def __getitem__(self, frame):
            visited.append(frame)
            return labels[frame]

    result = multi_anchor(64, len(labels), task_labels=Labels())
    np.testing.assert_array_equal(result.block_starts, [0, 32, 64, 96])
    assert visited == [64, 32, 96, 0]


@pytest.mark.parametrize("side,starts", [("earlier", [64, 96, 128, 160]), ("later", [0, 32, 64]), ("both", [64])])
@pytest.mark.parametrize("target_offset", [None, 0, 3])
def test_subtask_multi_anchor_stops_only_the_changed_side(side, starts, target_offset):
    labels = np.zeros(200, dtype=np.int64)
    if side in ("earlier", "both"):
        labels[:64] = 1
    if side in ("later", "both"):
        labels[96:] = 1
    result = sample_multi_anchor_indices_with_subtask(
        64,
        len(labels),
        block_span=32,
        video_stride=4,
        max_blocks=4,
        task_labels=None,
        subtask_labels=labels,
        target_offset=target_offset,
    )
    np.testing.assert_array_equal(result.block_starts, starts)
    np.testing.assert_array_equal(result.video_indices, np.arange(starts[0], starts[-1] + 33, 4))
    if target_offset is None:
        assert result.action_indices is result.state_indices is None
    else:
        np.testing.assert_array_equal(result.action_indices, np.arange(starts[0], starts[-1] + 32) + target_offset)
        np.testing.assert_array_equal(result.state_indices, starts)


@pytest.mark.parametrize("change", ["inside_block", "endpoint"])
def test_subtask_multi_anchor_checks_starts_without_clipping_whole_blocks(change):
    labels = np.zeros(200, dtype=np.int64)
    if change == "inside_block":
        labels[65:80] = 1
    else:
        labels[128] = 1
    result = sample_multi_anchor_indices_with_subtask(
        64,
        len(labels),
        block_span=32,
        video_stride=4,
        max_blocks=4,
        task_labels=None,
        subtask_labels=labels,
    )
    np.testing.assert_array_equal(result.block_starts, [0, 32, 64, 96])
    np.testing.assert_array_equal(result.video_indices, np.arange(0, 129, 4))


def test_subtask_multi_anchor_preserves_raw_task_restriction():
    tasks = np.zeros(200, dtype=np.int64)
    tasks[:64] = 1
    result = sample_multi_anchor_indices_with_subtask(
        64,
        len(tasks),
        block_span=32,
        video_stride=4,
        max_blocks=4,
        task_labels=tasks,
        subtask_labels=np.zeros_like(tasks),
    )
    np.testing.assert_array_equal(result.block_starts, [64, 96, 128, 160])


def test_multi_anchor_language_strings_and_task_boundary_can_leave_no_block():
    labels = ["task A"] * 64 + ["task B"] * 32
    with pytest.raises(EmptyTemporalSampleError):
        multi_anchor(70, len(labels), task_labels=labels)
    result = multi_anchor(63, len(labels), task_labels=labels)
    assert result.num_blocks > 0  # The accepted block may cross the task boundary internally.


@pytest.mark.parametrize("span,stride", [(8, 1), (16, 2), (32, 4), (32, 2), (32, 8), (4, 4)])
@pytest.mark.parametrize("action", [False, True])
def test_multi_anchor_geometry_controls_video_count(span, stride, action):
    # Video derives span from stride * temporal_compression * latent_block_size;
    # action derives it from actions_per_block. Neither hard-codes 8 video samples.
    result = multi_anchor(
        2 * span, 5 * span + 1, block_span=span, video_stride=stride, target_offset=0 if action else None
    )
    np.testing.assert_array_equal(result.block_starts, np.arange(4) * span)
    np.testing.assert_array_equal(result.video_indices, np.arange(0, 4 * span + 1, stride))
    assert len(result.video_indices) == 4 * (span // stride) + 1
    if action:
        np.testing.assert_array_equal(result.action_indices, np.arange(4 * span))
        np.testing.assert_array_equal(result.state_indices, np.arange(4) * span)
    else:
        assert result.action_indices is result.state_indices is None


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_multi_anchor_generalized_endpoint_rollback(stride):
    result = multi_anchor(4, 8, block_span=4, video_stride=stride, target_offset=None)
    np.testing.assert_array_equal(result.block_starts, [0])
    np.testing.assert_array_equal(result.video_indices, np.arange(0, 5, stride))


@pytest.mark.parametrize("offset", [0, 1, 3, -2])
def test_multi_anchor_target_offsets_keep_same_blocks(offset):
    result = multi_anchor(64, 200, max_blocks=2, target_offset=offset)
    np.testing.assert_array_equal(result.block_starts, [32, 64])
    np.testing.assert_array_equal(result.action_indices, np.arange(32, 96) + offset)


@pytest.mark.parametrize(
    "anchor,length,offset", [(32, 65, 3), (64, 200, -2), (64, 200, 2**63 - 64), (64, 200, -(2**63) - 64)]
)
def test_multi_anchor_rejects_misaligned_action_targets(anchor, length, offset):
    with pytest.raises(EmptyTemporalSampleError, match="Action targets outside"):
        multi_anchor(anchor, length, target_offset=offset)


@pytest.mark.parametrize("label", [None, True, 1.0, [0]])
def test_multi_anchor_rejects_invalid_raw_task_labels(label):
    with pytest.raises(ValueError, match="Raw task/language"):
        multi_anchor(64, 200, task_labels={64: label})


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.data.data_loader as loader
    import veomni.data.dataset as datasets

    state = SimpleNamespace(dp_rank=0, dp_size=1, sp_size=1)
    for module in (pipeline, loader, datasets):
        monkeypatch.setattr(module, "get_parallel_state", lambda: state)


def tokenize(text):
    return [1, *text.encode(), 2]


@pytest.fixture
def root(tmp_path):
    for directory in ("meta/episodes/chunk-000", "data/chunk-000"):
        (tmp_path / directory).mkdir(parents=True)
    info = dict(
        codebase_version="v3.0",
        fps=30,
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        features={
            key: dict(dtype="float32", shape=[55])
            for key in ("state_unified", "action_unified", "mask_state", "mask_action")
        },
    )
    info["features"].update(
        cam=dict(dtype="video", shape=[32, 32, 3], names=["height", "width", "channels"]),
        task_index=dict(dtype="int64", shape=[1]),
        subtask_index=dict(dtype="int64", shape=[1]),
    )
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table(
            dict(
                episode_index=[7, 30, 99],
                dataset_from_index=[100, 106, 107],
                dataset_to_index=[106, 107, 111],
                **{
                    "data/chunk_index": [0, 0, 0],
                    "data/file_index": [0, 0, 0],
                    "data/file_from_offset": [0, 6, 7],
                    "videos/cam/chunk_index": [0, 0, 0],
                    "videos/cam/file_index": [0, 0, 0],
                    "videos/cam/from_timestamp": [0.0, 0.2, 7 / 30],
                },
            )
        ),
        tmp_path / "meta/episodes/chunk-000/file-000.parquet",
    )
    (tmp_path / "meta/episodes.jsonl").write_text(
        json.dumps(dict(episode_index=7, source_fps=15, action_config="unused")) + "\n"
    )
    pq.write_table(pa.table(dict(task_index=[0], task=["full task"])), tmp_path / "meta/tasks.parquet")
    pq.write_table(
        pa.table(dict(subtask_index=[0, 1], subtask=["first", "second"])), tmp_path / "meta/subtasks.parquet"
    )
    state = np.arange(11 * 55, dtype=np.float32).reshape(11, 55)
    mask = np.zeros_like(state)
    mask[:, 0] = 1

    def vector(values):
        return pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), 55)

    pq.write_table(
        pa.table(
            dict(
                timestamp=np.concatenate((np.arange(6), [0], np.arange(4))) / 30,
                task_index=[0] * 11,
                subtask_index=[0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1],
                state_unified=vector(state),
                action_unified=vector(state + 1000),
                mask_state=vector(mask),
                mask_action=vector(mask),
            )
        ),
        tmp_path / "data/chunk-000/file-000.parquet",
        row_group_size=3,
    )
    return tmp_path


class RawActionProbe(LeRobotFrameDataset):
    """Test-only fixed plans exercise low-level reader boundaries without training geometry."""

    def __init__(self, *args, columns, past, future, **kwargs):
        self.columns = columns
        self.reader_span = past, future
        super().__init__(*args, **kwargs)

    def plan_read_window(self, index):
        window = super().plan_read_window(index, columns=self.columns)
        return replace(window, past=self.reader_span[0], future=self.reader_span[1])


def dataset(root, **kwargs):
    options = (
        dict(
            columns=ActionColumns(),
            video=False,
            video_stride=2,
            past=8,
            future=4,
            subtask_mode="subtask_single",
        )
        | kwargs
    )
    return RawActionProbe(root, source="fixture", viewpoint="ego_view", tokenize=tokenize, **options)


def rewrite_labels(root, values):
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index("subtask_index"), "subtask_index", pa.array(values))
    pq.write_table(table, path, row_group_size=3)


@pytest.mark.parametrize("t", [0, 2, 5])
@pytest.mark.parametrize("from_state,offset", [(False, 0), (True, -3), (True, 0), (True, 1), (True, 3)])
def test_exact_window_offsets_and_boundaries(root, t, from_state, offset):
    columns = ActionColumns(
        target="state_unified" if from_state else "action_unified",
        target_mask="mask_state" if from_state else "mask_action",
        target_offset=offset,
    )
    ds = dataset(root, columns=columns)
    sample = ds.read_sample(t)
    requested = np.arange(t - 8, t + 5)
    observations = requested.clip(0, 5)
    targets = requested[:-1] + offset
    np.testing.assert_array_equal(sample["state"][:, 0], observations * 55)
    np.testing.assert_array_equal(sample["action"][:, 0], targets.clip(0, 5) * 55 + (0 if from_state else 1000))
    np.testing.assert_array_equal(sample["observation_valid_steps"], (requested >= 0) & (requested < 6))
    np.testing.assert_array_equal(
        sample["action_valid_steps"], (requested[:-1] >= 0) & (requested[1:] < 6) & (targets >= 0) & (targets < 6)
    )
    assert sample["anchor_index"] == 8
    video_frames = np.arange(t - 8, t + 5, 2)
    np.testing.assert_array_equal(sample["video_valid_steps"], (video_frames >= 0) & (video_frames < 6))
    assert sample["source_fps"] == 15 and sample["storage_fps"] == 30
    assert sample["caption"] == ("first" if t < 2 else "second")


def test_all_anchors_sparse_ids_and_single_frame(root):
    ds = dataset(root)
    assert len(ds) == 11
    assert [ds.locate(i) for i in range(11)] == [(0, t) for t in range(6)] + [(1, 0)] + [(2, t) for t in range(4)]
    sample = ds.read_sample(6)
    assert sample["episode"] == 30
    assert sample["observation_valid_steps"].tolist() == [False] * 8 + [True] + [False] * 4
    assert not sample["action_valid_steps"].any()
    assert torch.unique(sample["state"][:, 0]).tolist() == [330]
    selected = dataset(root, episodes=[99, 7], past=0, future=0, candidates=FrameCandidateConfig(anchor_stride=2))
    assert len(selected) == 5
    sample = selected[len(selected) - 1]
    assert sample["window"].anchor == 2 and sample["episode"] == 99
    assert sample["state"].shape == (1, 55) and sample["action"].shape == (0, 55)
    assert sample["caption"] == "full task"  # A lone endpoint has no caption votes.
    assert ds.state_dict() == selected.state_dict() == {"rng": None}
    with pytest.raises(ValueError, match="Unknown episodes"):
        dataset(root, episodes=[1])


def test_compact_index_and_initialization_do_not_read_payload(root, monkeypatch):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as module

    original = module.read_metadata

    def metadata(*args, **kwargs):
        info, ep = original(*args, **kwargs)
        ep["dataset_to_index"] = ep["dataset_from_index"] + 100_000_000
        return info, ep

    monkeypatch.setattr(module, "read_metadata", metadata)

    def forbidden(*args, **kwargs):
        pytest.fail("Initialization read a frame payload")

    monkeypatch.setattr(module, "read_frame_window", forbidden)
    ds = dataset(root)
    assert len(ds) == 300_000_000
    assert ds.cumulative.nbytes + ds.episode_rows.nbytes + ds.anchor_starts.nbytes == 80
    assert ds.locate(100_000_003) == (1, 3)
    assert not hasattr(ds, "windows") and not hasattr(ds, "subtasks")


def test_one_projected_read_anchor_labels_and_output_ownership(root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as module

    original, calls = module.read_rows, []

    def read(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "read_rows", read)
    ds = dataset(root)
    first = ds.read_sample(2)
    assert len(calls) == 1
    assert {"subtask_index", "task_index", "state_unified"}.issubset(calls[0][0][3])
    assert first["caption"] == "second"  # Window begins in the previous subtask.
    first["state"].zero_()
    assert ds.read_sample(2)["state"][8, 0] == 110


@pytest.mark.parametrize("texts", [[""], ["first", "second", ""]])
def test_trailing_empty_subtask_is_not_a_label(root, texts):
    ids = list(range(len(texts)))
    pq.write_table(pa.table(dict(subtask_index=ids, subtask=texts)), root / "meta/subtasks.parquet")
    ds = dataset(root)
    assert ds.subtask_texts == dict(enumerate(texts[:-1]))
    assert ds._caption(0, [-1, -1], [0]) == ("full task", 0, None, "task")
    with pytest.raises(ValueError, match="Unknown subtask ID"):
        ds._validate_label_ids(0, [ids[-1]])


@pytest.mark.parametrize(
    "kind,ids,texts",
    [
        ("subtask", [0, 1, 2], ["first", "", "last"]),
        ("subtask", [0, 1], ["", ""]),
        ("subtask", [0, 1], ["first", "  "]),
        ("subtask", [0, 1], ["first", None]),
        ("subtask", [0, 0], ["first", ""]),
        ("task", [0, 1], ["full task", ""]),
    ],
)
def test_invalid_label_table_still_rejected(root, kind, ids, texts):
    table = pa.table({f"{kind}_index": ids, kind: texts})
    pq.write_table(table, root / f"meta/{kind}s.parquet", row_group_size=1)
    with pytest.raises(ValueError, match=f"(invalid|duplicate) {kind} ID"):
        dataset(root)


@pytest.mark.parametrize("subtask_id", [-2, 99])
def test_unknown_subtask_id(root, subtask_id):
    rewrite_labels(root, [subtask_id] * 11)
    ds = dataset(root)
    with pytest.raises(ValueError, match="Unknown subtask"):
        ds.make_sample(0)


def test_root_scoped_labels_and_source_column_names(root):
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.rename_columns(["subtask_id" if name == "subtask_index" else name for name in table.column_names])
    table = table.set_column(
        table.schema.get_field_index("subtask_id"), "subtask_id", pa.array([0, 0, 1, 1, 1, 1, 2, 3, 3, 3, 3])
    )
    pq.write_table(table, path)
    pq.write_table(
        pa.table(dict(id=[0, 1, 2, 3], text=["zero", "one", "solo", "last"])),
        root / "meta/subtasks.parquet",
    )
    ds = dataset(
        root,
        subtask_mode="subtask_single",
        labels=FrameLabelConfig(
            subtask_column="subtask_id",
            subtask_id_column="id",
            subtask_text_column="text",
        ),
    )
    assert ds[0]["caption"] == "zero" and ds[6]["caption"] == "solo" and ds[7]["caption"] == "last"


def test_video_only_read_and_anchor_centered_decoding(root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as module

    seen = []

    def decode(path, queries, output, **kwargs):
        seen.append(queries.copy())
        output[:] = np.rint(queries * 30).astype(np.uint8)[None, :, None, None]

    monkeypatch.setattr(module, "decode_into", decode)
    ds = dataset(root, columns=None, video=True)
    sample = ds[0]
    assert "action" not in sample and "state" not in sample
    assert len(seen) == 1
    np.testing.assert_allclose(seen[0], [0, 0, 0, 0, 0, 2 / 30, 4 / 30])
    assert sample["video"][0, :, 0, 0].tolist() == [0, 0, 0, 0, 0, 2, 4]
    assert sample["video_valid_steps"].tolist() == [False] * 4 + [True] * 3


@pytest.mark.parametrize(
    "options",
    [
        dict(anchor_stride=0),
        dict(anchor_stride=True),
        dict(mode="frame_window"),
        dict(max_blocks=0),
        dict(max_blocks=-1),
        dict(max_blocks=True),
        dict(max_blocks=1.5),
    ],
)
def test_frame_config_validation(options):
    with pytest.raises(ValueError):
        FrameCandidateConfig(**options)


@pytest.mark.parametrize("mode", [True, False, "unknown", "concat", "majority", None])
@pytest.mark.parametrize("stage", ["action", "video"])
def test_frame_dataset_rejects_invalid_subtask_mode(root, stage, mode):
    factory = action_dataset if stage == "action" else video_dataset
    with pytest.raises(ValueError, match="subtask_mode"):
        factory(root, subtask_mode=mode)


@pytest.mark.parametrize("name", ["past_frames", "future_frames"])
def test_frame_candidates_reject_window_limits(name):
    with pytest.raises(TypeError, match=name):
        FrameCandidateConfig(**{name: 32})


def config(root):
    return dict(
        stage="video",
        candidates=dict(mode="frame_anchor", max_blocks=1, anchor_stride=32),
        sample=dict(full_history=False, history_range=(2, 5)),
        sources=[dict(name="fixture", roots=[str(root)], viewpoint="ego_view", read=dict(video=False))],
    )


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("subtask_mode", ["task", "subtask_concat", "subtask_single"])
def test_frame_factory_pool_matches_serial_samples(long_root, tmp_path_factory, monkeypatch, stage, subtask_mode):
    import multiprocessing as mp
    import shutil

    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    other_root = tmp_path_factory.mktemp("frame-pool")
    shutil.copytree(long_root, other_root, dirs_exist_ok=True)
    cfg = config(long_root)
    cfg["stage"], cfg["seed"] = stage, 17
    cfg["candidates"]["max_blocks"] = 4
    cfg["sample"]["subtask_mode"] = subtask_mode
    source = cfg["sources"][0]
    source["roots"] = [str(other_root), str(long_root)]
    source["episodes"] = {str(root): [7] for root in (other_root, long_root)}
    source["labels"] = dict(subtask_text_column="instruction")
    for root in (other_root, long_root):
        path = root / "meta/subtasks.parquet"
        pq.write_table(pq.read_table(path).rename_columns(["subtask_index", "instruction"]), path)
    if stage == "action":
        source["statistics"] = block_statistics()
    original = copy.deepcopy(cfg)

    def local_tokenize(text):
        return tokenize(text)

    def local_formatter(sample):
        return sample["caption"]

    # The inline fixture supplies the serial reference before restoring the real pool.
    reference = build_dataset(cfg, local_tokenize, prompt_formatter=local_formatter)
    monkeypatch.setattr(pipeline, "get_context", mp.get_context)
    children = {child.pid for child in mp.active_children()}
    actual = build_dataset(cfg, local_tokenize, prompt_formatter=local_formatter)
    assert {child.pid for child in mp.active_children()} == children
    assert cfg == original
    for expected, subset in zip(reference.datasets, actual.datasets, strict=True):
        assert type(subset) is (ActionFrameDataset if stage == "action" else VideoFrameDataset)
        assert (subset.root, subset.seed, subset.rank) == (expected.root, expected.seed, expected.rank)
        assert subset.selected_episodes == expected.selected_episodes == {7}
        assert len(subset) == len(expected)
        assert subset.tokenize is local_tokenize and subset.prompt_formatter is local_formatter
        assert subset.subtask_mode == subtask_mode
        for index in (0, len(subset) - 1):
            sample, expected_sample = subset.make_sample(index), expected.make_sample(index)
            for key in ("caption", "prompt", "mode", "video_frame_indices", "subtask_indices", "history_blocks"):
                assert sample[key] == expected_sample[key], key
            for key in ("text_token_ids", "timestamps"):
                torch.testing.assert_close(sample[key], expected_sample[key])
            if stage == "action":
                for key in ("action", "states", "action_mask", "state_mask"):
                    torch.testing.assert_close(sample[key], expected_sample[key])
    if stage == "action":
        assert actual.datasets[0].processor is actual.datasets[1].processor


def test_factory_split_and_validation_boundary(long_root):
    cfg = config(long_root)
    ds = build_dataset(cfg, tokenize)
    subset = dataset_subsets(ds)[0]
    assert type(subset) is VideoFrameDataset
    assert not any(hasattr(subset, name) for name in ("columns", "processor", "geometry"))
    assert len(ds) == 7
    assert subset.seed == 0 and subset.history_range == (2, 5)
    assert ds[0]["mode"] == "video" and "token_length" in ds[0]
    identities = {
        (sample["episode"], sample["window"].anchor)
        for rank in range(3)
        for sample in iter_frame_samples(ds, rank=rank, world_size=3, raw=True)
    }
    assert identities == {(7, t) for t in (0, 32, 64, 96, 128)} | {(99, 0), (99, 32)}
    cfg["validation"] = dict(split_ratio=0.34, seed=42)
    train, validation, manifest = split_dataset_config(cfg)
    assert manifest["sources"][0]["eligible_count"] == 2
    assert manifest["roots"][0]["excluded_episodes"] == [30]
    train_ids = dataset_subsets(build_dataset(train, tokenize))[0].selected_episodes
    validation_ids = dataset_subsets(build_dataset(validation, tokenize))[0].selected_episodes
    assert not train_ids & validation_ids and train_ids | validation_ids == {7, 99}
    with pytest.raises(ValueError, match="requires full_history=True"):
        list(iter_validation_batches(ds))
    cfg["sample"]["full_history"] = True
    assert len(list(iter_validation_batches(build_dataset(cfg, tokenize)))) == len(ds)
    invalid = copy.deepcopy(cfg)
    invalid["sources"][0]["candidates"] = dict(max_actions=32)
    with pytest.raises(TypeError, match="max_actions"):
        build_dataset(invalid, tokenize)


@pytest.mark.parametrize("stage", ["action", "video"])
def test_factory_source_override_controls_complete_block_count(long_root, stage):
    cfg = config(long_root)
    cfg["stage"] = stage
    if stage == "action":
        cfg["sources"][0]["statistics"] = block_statistics()
    override = copy.deepcopy(cfg["sources"][0])
    override.update(name="override", candidates=dict(max_blocks=2))
    cfg["sources"].append(override)
    subsets = dataset_subsets(build_dataset(cfg, tokenize))
    assert [len(ds) for ds in subsets] == [7, 7]
    for ds, count in zip(subsets, (1, 2), strict=True):
        sample = ds.read_sample(0)
        window = sample["window"]
        assert ds.candidates.max_blocks == window.max_blocks == count
        assert len(sample["timestamps"]) - 1 == count * window.block_span


@pytest.mark.parametrize("stage", ["action", "video"])
def test_weighted_factory_keeps_existing_wrapper_and_resume(long_root, stage):
    cfg = config(long_root)
    cfg["stage"] = stage
    if stage == "action":
        cfg["candidates"]["max_blocks"] = 4
        cfg["sources"][0]["statistics"] = block_statistics()
    cfg["sampling"] = "source_weighted"
    ds = build_dataset(cfg, tokenize)
    iterator = iter(ds)
    list(islice(iterator, 3))
    state = copy.deepcopy(ds.state_dict())
    expected = [(s["episode"], s["window"].anchor, s["history_blocks"]) for s in islice(iterator, 4)]
    restored = build_dataset(cfg, tokenize)
    restored.load_state_dict(state)
    actual = [(s["episode"], s["window"].anchor, s["history_blocks"]) for s in islice(iter(restored), 4)]
    assert expected == actual


def test_episode_json_text_definitions_without_interval_parsing(root):
    (root / "meta/episodes.jsonl").write_text(
        json.dumps(
            dict(
                episode_index=7,
                source_fps=15,
                action_config=[dict(id=0, text="json zero", start_frame="not parsed"), dict(id=1, text="json one")],
            )
        )
        + "\n"
    )
    ds = dataset(
        root,
        episodes=[7],
        subtask_mode="subtask_single",
        labels=FrameLabelConfig(
            subtask_table="meta/episodes.jsonl",
            subtask_records_key="action_config",
            subtask_id_column="id",
            subtask_text_column="text",
        ),
    )
    assert ds[0]["caption"] == "json zero" and ds[2]["caption"] == "json one"
    assert ds[0]["source_fps"] == 15


def test_two_roots_have_independent_label_namespaces(root, tmp_path):
    import shutil

    second = tmp_path / "second_root"
    # Copy only the three dataset directories, avoiding a recursive copy of tmp_path.
    second.mkdir()
    for name in ("meta", "data"):
        shutil.copytree(root / name, second / name)
    pq.write_table(
        pa.table(dict(subtask_index=[0, 1], subtask=["other zero", "other one"])), second / "meta/subtasks.parquet"
    )
    assert dataset(root)[0]["caption"] == "first"
    assert dataset(second)[0]["caption"] == "other zero"


def test_feature_masks_that_change_with_time_are_rejected(root):
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    masks = table["mask_action"].to_pylist()
    masks[1][1] = 1
    table = table.set_column(table.schema.get_field_index("mask_action"), "mask_action", pa.array(masks))
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="constant binary feature mask"):
        dataset(root).make_sample(0)


@pytest.mark.parametrize(
    "geometry,error_type,error",
    [
        (dict(latent_block_size=-2, temporal_compression=-4), ValueError, "positive integers"),
        (dict(video_stride=True), ValueError, "video_stride"),
        (dict(actions_per_block=32), TypeError, "actions_per_block"),
    ],
)
def test_frame_video_geometry_is_validated_before_reading(root, geometry, error_type, error):
    cfg = config(root)
    cfg["geometry"] = geometry
    with pytest.raises(error_type, match=error):
        build_dataset(cfg, tokenize)


@pytest.mark.parametrize("task_id", [-1, 99])
def test_unknown_task_is_reported_even_when_subtask_exists(root, task_id):
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.set_column(
        table.schema.get_field_index("task_index"), "task_index", pa.array([task_id] * len(table))
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match=f"Unknown task ID {task_id}"):
        dataset(root).make_sample(0)


def block_statistics():
    return {
        name: dict(low=[-100.0] * 55, high=[20000.0] * 55, valid=[True] * 51 + [False] * 4)
        for name in ("state", "action")
    }


@pytest.fixture
def long_root(root):
    lengths = [141, 1, 51]
    starts = np.array([0, 141, 142])
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    for key, values in {
        "dataset_from_index": starts + 100,
        "dataset_to_index": starts + 100 + lengths,
        "data/file_from_offset": starts,
        "videos/cam/from_timestamp": starts / 30,
    }.items():
        table = table.set_column(table.schema.get_field_index(key), key, pa.array(values))
    pq.write_table(table, path)
    n = sum(lengths)
    state = np.arange(n * 55, dtype=np.float32).reshape(n, 55)
    mask = np.zeros_like(state)
    mask[:, 0] = 1
    pq.write_table(
        pa.table(
            dict(
                timestamp=np.concatenate([np.arange(length) / 30 for length in lengths]),
                task_index=[0] * n,
                subtask_index=[0] * 20 + [1] * 121 + [0] + [1] * 51,
                state_unified=pa.array(state.tolist()),
                action_unified=pa.array((state + 1000).tolist()),
                mask_state=pa.array(mask.tolist()),
                mask_action=pa.array(mask.tolist()),
            )
        ),
        root / "data/chunk-000/file-000.parquet",
        row_group_size=13,
    )
    return root


def action_dataset(root, **kwargs):
    options = (
        dict(
            source="fixture",
            viewpoint="ego_view",
            tokenize=tokenize,
            processor=ActionProcessor(None),
            video=False,
        )
        | kwargs
    )
    return ActionFrameDataset(root, **options)


def test_robotwin_absolute_joint_frame_pipeline(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    from scripts.causal_cosmos3.stats_scripts.compute_robotwin_stats import compute

    monkeypatch.setattr(pipeline, "get_parallel_state", lambda: SimpleNamespace(sp_size=1, dp_rank=-1))
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    lengths = [141, 1, 51]
    table = table.append_column("episode_index", pa.array(np.repeat([7, 30, 99], lengths)))
    table = table.append_column("frame_index", pa.array(np.concatenate([np.arange(n) for n in lengths])))
    info = long_root / "meta/info.json"
    info.write_text(json.dumps(dict(json.loads(info.read_text()), total_episodes=3, total_frames=len(table))))
    slots = [*range(6), *range(7, 13), 28, 29]
    mask = torch.zeros(55, dtype=torch.bool)
    mask[slots] = True
    full = mask.clone()
    full[14:28] = True
    for key in ("mask_state", "mask_action"):
        table = table.set_column(table.schema.get_field_index(key), key, pa.array([full.tolist()] * len(table)))
    pq.write_table(table, path)
    # Leave the original recipe's file in place. Absolute targets must not reuse it.
    legacy = long_root / "meta/causal_action_stats.json"
    legacy.write_text("{}")
    # Select two unequal populations from different roots, including the one-frame episode.
    other = long_root / "second"
    other_path = other / path.relative_to(long_root)
    other_path.parent.mkdir(parents=True)
    pq.write_table(table, other_path)
    manifest = long_root / "train.json"
    manifest.write_text(
        json.dumps(
            [
                dict(lerobot_path=str(long_root), episodes=[7]),
                dict(lerobot_path=str(other), episodes=[30, 99]),
            ]
        )
    )
    stats = compute(manifest)
    assert legacy.read_text() == "{}"
    assert stats["provenance"]["action_reference"] == "absolute"
    assert stats["provenance"]["normalization"] == "min_max"
    assert "geometry" not in stats["provenance"]
    assert stats["action"]["valid"] == stats["state"]["valid"] == mask.tolist()
    for name in ("state", "action"):
        assert stats[name]["count"] == [len(table)]
        values = np.asarray(table[f"{name}_unified"].to_pylist())[:, slots]
        np.testing.assert_array_equal(
            np.asarray([stats[name]["low"], stats[name]["high"]])[:, slots],
            [values.min(axis=0), values.max(axis=0)],
        )
    cfg = config(long_root)
    cfg.update(stage="action", sample=dict(full_history=True, subtask_mode="task"))
    cfg["candidates"]["max_blocks"] = 3
    source = cfg["sources"][0]
    source.update(action_template="robotwin-absolute-joint-v1", statistics=stats)
    ds = dataset_subsets(build_dataset(cfg, tokenize))[0]
    assert type(ds) is ActionFrameDataset
    raw = ds.read_sample(1, video=False)
    sample = ds.make_sample(1, mode="policy")
    assert raw["state_mask"][14:28].all() and raw["action_mask"][14:28].all()
    assert sample["template_id"] == "robotwin-absolute-joint-v1"
    assert len(sample["anchors"]) == 3
    assert torch.equal(sample["state_mask"], mask) and torch.equal(sample["action_mask"], mask)
    for key in ("states", "anchors", "action"):
        assert not sample[key][:, ~mask].any()
    absolute = torch.tensor(table["action_unified"][:96].to_pylist(), dtype=torch.float32)
    torch.testing.assert_close(raw["action"][:, mask], absolute[:, mask])
    decoded = ds.processor.decode(sample["action"], torch.full_like(absolute, 1234), mask)
    torch.testing.assert_close(decoded[:, mask], absolute[:, mask], atol=0.002, rtol=1e-6)
    with pytest.raises(ValueError, match="template_id"):
        ActionProcessor(stats)
    template = ds.processor.template
    assert ActionProcessor(stats, template=template).template is template
    assert not template.required_anchor_mask(mask).any()
    with pytest.raises(ValueError, match="conflicts"):
        build_dataset(cfg, tokenize, template=ActionProcessor(None).template)
    with pytest.raises(ValueError, match="absolute statistics"):
        ActionProcessor(block_statistics(), template=template)
    with pytest.raises(ValueError, match="native state"):
        columns = dict(target="state_unified", target_mask="mask_state")
        build_dataset({**cfg, "sources": [{**source, "columns": columns}]}, tokenize)
    with pytest.raises(ValueError, match="fixed channel"):
        ActionProcessor(stats, template=template, action_mapping=list(range(55)))
    with pytest.raises(ValueError, match="Unknown action_template"):
        ActionProcessor(stats, template="typo")
    for key in ("state", "action", "state_mask", "action_mask"):
        with pytest.raises(ValueError, match="template width"):
            ds.processor({**raw, key: raw[key][..., :-1]}, ds.geometry)
    raw["action_mask"][12] = False
    with pytest.raises(ValueError, match="active channels"):
        ds.processor(raw, ds.geometry)


def egosuite_config(root, bad_frames):
    column = "annotation.bad_frame.pose_hand"
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"][column] = dict(dtype="bool", shape=[1])
    info_path.write_text(json.dumps(info))
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    flags = np.zeros(len(table), dtype=bool)
    flags[bad_frames] = True
    pq.write_table(table.append_column(column, pa.array(flags)), path, row_group_size=13)
    cfg = config(root)
    cfg.update(stage="action", sample=dict(full_history=True, subtask_mode="task"))
    cfg["sources"][0].update(dataset_type="egosuite", statistics=block_statistics())
    return cfg


def test_egosuite_checks_actual_window_before_video_and_replays_retries(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    monkeypatch.setattr(pipeline, "get_parallel_state", lambda: SimpleNamespace(sp_size=1, dp_rank=-1))
    cfg = egosuite_config(long_root, [32, 65])
    cfg["sources"][0].update(episodes=[7], read=dict(video=True))
    ds = dataset_subsets(build_dataset(cfg, tokenize))[0]
    assert isinstance(ds, EgoSuiteFrameDataset)
    assert ds.rank == 0
    decoded = []
    reads = []
    original = reader.read_rows

    def read(path, start, stop, columns):
        reads.append(columns)
        return original(path, start, stop, columns)

    def decode(path, queries, output, **kwargs):
        decoded.append(queries.copy())
        output[:] = 0

    monkeypatch.setattr(reader, "read_rows", read)
    monkeypatch.setattr(reader, "decode_into", decode)
    # 32 is the endpoint of the first block. 65 is not a sampled video frame.
    for index in (0, 1, 2):
        with pytest.raises(EmptyTemporalSampleError, match="pose_hand"):
            ds.make_sample(index)
    assert not decoded and len(reads) == 3
    assert all(columns.count(ds.bad_frame_column) == 1 for columns in reads)
    # Frame 65 is in the probe for anchor 96, outside its final [96, 128] window.
    assert ds.make_sample(3)["candidate_index"] == 3
    before = ds.state_dict()
    sample = ds[0]
    assert sample["candidate_index"] in (3, 4)
    assert len(decoded) == 2 and ds.state_dict() != before
    ds.load_state_dict(before)
    assert ds[0]["candidate_index"] == sample["candidate_index"]


def test_egosuite_split_and_validation_screen_without_replacement(long_root):
    cfg = egosuite_config(long_root, [32, 65])
    cfg["validation"] = dict(split_ratio=0.5)
    train, validation, _ = split_dataset_config(cfg)
    for part in (train, validation):
        subset = dataset_subsets(build_dataset(part, tokenize))[0]
        assert isinstance(subset, EgoSuiteFrameDataset)
    built = build_dataset(cfg, tokenize)
    ds = dataset_subsets(built)[0]
    indices = build_validation_indices(built)
    assert [index for _, index in indices] == [3, 4, 5, 6]
    assert len(list(iter_validation_batches(built, indices=indices))) == 4
    assert ds.state_dict() == {"rng": None}
    cfg["sources"][0].pop("dataset_type")
    ordinary = build_dataset(cfg, tokenize)
    assert len(build_validation_indices(ordinary)) == 7
    assert ordinary[0]["candidate_index"] == 0


def test_egosuite_exhausted_root_only_retries_within_source(long_root, tmp_path_factory, monkeypatch):
    import shutil

    other = tmp_path_factory.mktemp("ego-clean")
    shutil.copytree(long_root, other, dirs_exist_ok=True)
    cfg = egosuite_config(long_root, slice(None))
    egosuite_config(other, [])
    broken = build_dataset(cfg, tokenize)
    with pytest.raises(RuntimeError, match="No valid sample after trying 7 candidates"):
        broken[0]
    with pytest.raises(ValueError, match="at least one legal window"):
        build_validation_indices(broken)
    cfg["sources"][0]["roots"].append(str(other))
    dataset = build_dataset(cfg, tokenize)
    assert dataset[0]["subset"] == str(other)
    assert all(ds.root == str(other) for ds, _ in build_validation_indices(dataset))
    monkeypatch.setattr("veomni.data.dataset.get_parallel_state", lambda: SimpleNamespace(dp_size=1, dp_rank=0))
    cfg["sampling"] = "source_weighted"
    weighted = build_dataset(cfg, tokenize)
    assert all(sample["subset"] == str(other) for sample in islice(weighted, 8))


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
def test_frame_source_retries_within_source_and_replays(long_root, tmp_path_factory, monkeypatch, stage, sampling):
    import shutil

    monkeypatch.setattr("veomni.data.dataset.get_parallel_state", lambda: SimpleNamespace(dp_size=1, dp_rank=0))
    other = shutil.copytree(long_root, tmp_path_factory.mktemp("frame-source") / "other")
    cfg = config(long_root)
    cfg.update(stage=stage, sampling=sampling)
    source = cfg["sources"][0]
    if stage == "action":
        source["statistics"] = block_statistics()
    source["roots"].append(str(other))
    cfg["sources"].append(source | dict(name="outside", roots=[str(long_root)], weight=0))
    dataset = build_dataset(cfg, tokenize)
    first, second, outside = dataset_subsets(dataset)

    def reject(index):
        raise EmptyTemporalSampleError

    def sample():
        return dataset[0] if sampling == "sample_uniform" else next(iter(dataset))

    monkeypatch.setattr(first, "make_sample", reject)
    before = copy.deepcopy(dataset.state_dict())
    result = sample()
    assert result["subset"] == str(other)
    dataset.load_state_dict(before)
    assert sample()["candidate_index"] == result["candidate_index"]
    monkeypatch.setattr(second, "make_sample", reject)
    with pytest.raises(NoValidSampleError):
        sample()
    assert outside.state_dict()["rng"] is None


def test_frame_source_limits_retries_to_four_distinct_roots(long_root, tmp_path_factory, monkeypatch):
    import shutil

    tmp_path = tmp_path_factory.mktemp("frame-source")

    cfg = config(long_root)
    cfg["candidates"]["anchor_stride"] = 1
    cfg["sources"][0]["roots"].extend(str(shutil.copytree(long_root, tmp_path / str(i))) for i in range(4))
    dataset = build_dataset(cfg, tokenize)
    attempts = []

    def reject(self, index):
        attempts.append((self.root, index))
        raise EmptyTemporalSampleError

    monkeypatch.setattr(VideoFrameDataset, "make_sample", reject)
    with pytest.raises(NoValidSampleError) as exc:
        dataset[-1]
    assert attempts[0] == (str(tmp_path / "3"), len(dataset_subsets(dataset)[-1]) - 1)
    assert len(attempts) == len(set(attempts)) == 4 * 32
    assert len({root for root, _ in attempts}) == 4
    assert len(exc.value.__notes__) == 3


@pytest.mark.parametrize("stage", ["action", "video", "egosuite"])
def test_frame_dataset_bounds_retries_on_large_bad_root(long_root, monkeypatch, stage):
    if stage == "egosuite":
        cfg = egosuite_config(long_root, slice(None))
        cfg["candidates"]["anchor_stride"] = 1
        ds = dataset_subsets(build_dataset(cfg, tokenize))[0]
    else:
        ds = action_dataset(long_root) if stage == "action" else video_dataset(long_root)
    assert len(ds) > 32
    attempts = []

    def reject(index):
        attempts.append(index)
        raise EmptyTemporalSampleError

    monkeypatch.setattr(ds, "make_sample", reject)
    with pytest.raises(RuntimeError, match="No valid sample after trying 32 candidates"):
        ds[2]
    assert attempts[0] == 2 and len(attempts) == len(set(attempts)) == 32


def test_egosuite_video_ignores_hand_flags_in_training_and_validation(long_root):
    cfg = egosuite_config(long_root, slice(None))
    cfg["stage"] = "video"
    dataset = build_dataset(cfg, tokenize)
    subset = dataset_subsets(dataset)[0]
    assert type(subset) is VideoFrameDataset
    assert EgoSuiteFrameDataset.bad_frame_column not in subset.label_columns
    assert dataset[0]["candidate_index"] == 0
    assert len(build_validation_indices(dataset)) == len(dataset)


def test_egosuite_only_requires_hand_annotations_for_action(long_root):
    cfg = config(long_root)
    cfg["sources"][0].update(dataset_type="egosuite", statistics=block_statistics())
    assert build_dataset(cfg, tokenize)[0]["mode"] == "video"
    cfg["stage"] = "action"
    with pytest.raises(ValueError, match="annotation.bad_frame.pose_hand"):
        build_dataset(cfg, tokenize)


@pytest.mark.parametrize("max_blocks,stride", [(1, 1), (2, 5), (4, 1)])
@pytest.mark.parametrize("offset", [0, 1, -2, 3])
def test_per_frame_candidates_include_terminal_anchors(long_root, max_blocks, stride, offset):
    columns = ActionColumns(target="state_unified", target_mask="mask_state", target_offset=offset)
    ds = action_dataset(
        long_root, columns=columns, candidates=FrameCandidateConfig(max_blocks=max_blocks, anchor_stride=stride)
    )
    expected = [(0, t) for t in range(0, 141, stride)] + [(2, t) for t in range(0, 51, stride)]
    assert [ds.locate(i) for i in range(len(ds))] == expected
    assert ds.episode_rows.tolist() == [0, 2]
    last_index = len(ds) - 1
    if offset > 1:
        with pytest.raises(EmptyTemporalSampleError, match="Action targets outside"):
            ds.read_sample(last_index)
        last_index -= (offset - 1 + stride - 1) // stride
    last = ds.read_sample(last_index)
    assert last["window"].past > 0
    assert last["action_valid_steps"].all()
    assert len(last["action"]) % 32 == 0


@pytest.mark.parametrize("mode", ["policy", "forward_dynamics", "inverse_dynamics"])
@pytest.mark.parametrize("offset", [0, 1, -2, 3])
def test_prepared_fields_match_existing_block_training(long_root, mode, offset):
    columns = ActionColumns(target="state_unified", target_mask="mask_state", target_offset=offset)
    new = action_dataset(long_root, columns=columns, labels=FrameLabelConfig(subtask_column=None))
    for index in (64 + max(0, -offset), len(new) - 1 - max(0, offset - 1)):
        a = new.make_sample(index, mode=mode, history=3)
        w = a["window"]
        first = w.anchor - w.past
        old = ActionDataset(
            long_root,
            source="fixture",
            viewpoint="ego_view",
            tokenize=tokenize,
            processor=ActionProcessor(None),
            columns=columns,
            video=False,
            candidates=CandidateConfig(max_actions=len(a["action"]), use_subtask=False),
        )
        old_index = next(
            i
            for i in range(len(old))
            if (old.get_window_metadata(i)[0]["episode_index"], old.get_window_metadata(i)[1]) == (w.episode, first)
        )
        b = old.make_sample(old_index, mode=mode, history=3)
        for key in (
            "action",
            "states",
            "anchors",
            "action_mask",
            "state_mask",
            "action_valid_steps",
            "state_action_indexes",
            "text_token_ids",
            "timestamps",
            "state_clip_fraction",
            "action_clip_fraction",
        ):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        for key in (
            "mode",
            "history_blocks",
            "block_size",
            "conditioning_fps",
            "conditioning_fps_action",
            "num_valid_video_latents",
            "action_frame_ids",
            "state_latent_indexes",
            "condition_frame_indexes_vision",
            "condition_frame_indexes_action",
            "token_layout",
            "token_length",
            "prompt",
        ):
            assert a[key] == b[key], key
        assert "state" not in a and "action_reference" not in a and "states_mask" not in a
    assert new.state_dict() == {"rng": None}


def test_four_blocks_use_four_states_and_keep_frame_labels(long_root):
    ds = action_dataset(long_root)
    plan = ds.plan_read_window(64)
    assert plan.past == plan.future == 0 and plan.max_blocks == 4
    sample = ds.make_sample(0, mode="policy", history=9)
    assert sample["action"].shape == (128, 55)
    assert sample["anchors"][:, 0].tolist() == [0, 32 * 55, 64 * 55, 96 * 55]
    expected = (torch.arange(128) % 32).float() * 55 + 1000
    torch.testing.assert_close(sample["action"][:, 0], expected)
    assert sample["states"].shape == (4, 55)
    assert sample["caption"] == "second."  # The short first segment is filtered.
    assert sample["condition_frame_indexes_vision"] == [0]
    assert sample["condition_frame_indexes_action"] == []
    assert sample["token_length"] == sum(sample["token_layout"].values())
    shorter = action_dataset(long_root, candidates=FrameCandidateConfig(max_blocks=1))
    assert shorter.make_sample(19)["caption"] == "full task"  # Both edge segments are shorter than a block.
    assert shorter.make_sample(20)["caption"] == "second."


def test_prepared_action_uses_one_read_and_exact_bidirectional_video(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame_dataset
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    calls, reads, windows = [], [], []
    original, original_window = reader.read_rows, reader.read_frame_window

    def read(*args, **kwargs):
        reads.append(args)
        return original(*args, **kwargs)

    def decode(path, queries, output, **kwargs):
        calls.append(queries.copy())
        output[:] = np.rint(queries * 30).astype(np.uint8)[None, :, None, None]

    def read_window(*args, **kwargs):
        result = original_window(*args, **kwargs)
        windows.append(result)
        return result

    monkeypatch.setattr(reader, "read_rows", read)
    monkeypatch.setattr(reader, "decode_into", decode)
    monkeypatch.setattr(frame_dataset, "read_frame_window", read_window)
    columns = ActionColumns(target="state_unified", target_mask="mask_state", target_offset=3)
    sample = action_dataset(long_root, columns=columns, video=True).make_sample(64, mode="policy", history=3)
    assert len(reads) == len(calls) == len(windows) == 1
    raw = windows[0]
    assert (raw["window"].anchor, raw["window"].past, raw["window"].future) == (64, 64, 64)
    assert raw["state"].shape == (129, 55) and raw["action"].shape == (128, 55)
    np.testing.assert_array_equal(raw["state"][:, 0], np.arange(129) * 55)
    np.testing.assert_array_equal(raw["action"][:, 0], np.arange(3, 131) * 55)
    torch.testing.assert_close(raw["timestamps"], torch.arange(129, dtype=torch.float64) / 30)
    np.testing.assert_allclose(calls[0], np.arange(0, 129, 4) / 30)
    assert sample["video"].shape == (3, 33, 256, 256)
    assert sample["video_valid_steps"].all() and sample["action_valid_steps"].all()
    assert sample["real_action_steps"] == 128 and sample["num_valid_video_latents"] == 9
    assert sample["states"].shape == (4, 55) and sample["caption"] == "second."


def test_full_forward_window_has_33_video_frames(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    monkeypatch.setattr(reader, "decode_into", lambda path, queries, output, **kwargs: output.fill(7))
    sample = action_dataset(long_root, video=True).make_sample(0)
    assert sample["video"].shape == (3, 33, 256, 256)
    assert sample["action"].shape == (128, 55) and sample["states"].shape == (4, 55)
    assert sample["num_valid_video_latents"] == 9


@pytest.mark.parametrize("bad_value", ["nonfinite", "zero_quaternion"])
def test_terminal_targets_are_discarded_before_block_encoding(long_root, bad_value):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    state = np.asarray(table["state_unified"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action_unified"].to_pylist(), dtype=np.float32)
    mask = np.asarray(table["mask_state"].to_pylist(), dtype=np.float32)
    mask[:, 17:21] = 1
    state[:, 17:21] = action[:, 17:21] = [0, 0, 0, 1]
    if bad_value == "nonfinite":
        action[128, 0] = np.nan
    else:
        action[128, 17:21] = 0
    for name, values in [
        ("state_unified", state),
        ("action_unified", action),
        ("mask_state", mask),
        ("mask_action", mask),
    ]:
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values.tolist()))
    pq.write_table(table, path)
    ds = action_dataset(long_root)
    sample = ds[0]
    assert sample["action_valid_steps"].sum() == 128
    assert torch.isfinite(sample["action"]).all()
    action[127] = action[128]
    table = table.set_column(
        table.schema.get_field_index("action_unified"), "action_unified", pa.array(action.tolist())
    )
    pq.write_table(table, path)
    with pytest.raises(ValueError, match="Nonfinite|quaternion"):
        ds.make_sample(0)


def test_raw_and_mapped_masks_are_separate(long_root):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    for name, values in [
        ("state_unified", [[float(i), float(i + 10)] for i in range(len(table))]),
        ("mask_state", [[0.0, 1.0]] * len(table)),
    ]:
        table = table.set_column(table.schema.get_field_index(name), name, pa.array(values))
    pq.write_table(table, path)
    info_path = long_root / "meta/info.json"
    info = json.loads(info_path.read_text())
    for name in ("state_unified", "mask_state"):
        info["features"][name]["shape"] = [2]
    info_path.write_text(json.dumps(info))
    ds = action_dataset(long_root, processor=ActionProcessor(None, state_mapping=[1] + [-1] * 54))
    raw, sample = ds.read_sample(0), ds[0]
    assert raw["state"].shape == (129, 2) and raw["state_mask"].tolist() == [False, True]
    assert sample["states"].shape == (4, 55) and sample["state_mask"].nonzero().flatten().tolist() == [0]
    assert sample["anchors"][0, 0] == 10 and sample["action"][0, 0] == 990


@pytest.mark.parametrize(
    "options,error",
    [
        (dict(video_stride=2), "must match"),
        (dict(mode="unknown"), "Invalid task"),
        (dict(history_range=(0, 2)), "history_range"),
    ],
)
def test_prepared_action_contract_validation(root, options, error):
    with pytest.raises(ValueError, match=error):
        action_dataset(root, **options)


def test_block_statistics_and_geometry_validation(long_root):
    stats = block_statistics()
    action_dataset(long_root, processor=ActionProcessor(stats))[0]
    stats["provenance"] = dict(action_reference="current_frame")
    with pytest.raises(ValueError, match="Current-frame statistics"):
        ActionProcessor(stats)
    stats["provenance"] = dict(geometry=dict(actions_per_block=64))
    with pytest.raises(ValueError, match="block geometry"):
        action_dataset(long_root, processor=ActionProcessor(stats))
    raw = action_dataset(long_root, processor=None)
    assert raw.read_sample(0)["state"].shape == (129, 55)
    with pytest.raises(ValueError, match="require processor and tokenize"):
        raw.make_sample(0)


def test_action_factory_prepares_policy_and_validation_requires_full_history(long_root):
    cfg = dict(
        stage="action",
        candidates=dict(mode="frame_anchor", max_blocks=4, anchor_stride=32),
        sample=dict(mode="policy", full_history=False, history_range=(2, 5)),
        sources=[
            dict(
                name="fixture",
                roots=[str(long_root)],
                viewpoint="ego_view",
                statistics=block_statistics(),
                read=dict(video=False),
            )
        ],
    )
    ds = build_dataset(cfg, tokenize)
    subset = dataset_subsets(ds)[0]
    assert type(subset) is ActionFrameDataset and len(ds) == 7
    assert subset.seed == 0 and subset.history_range == (2, 5)
    sample = ds[0]
    assert sample["mode"] == "policy" and sample["states"].shape == (4, 55)
    assert sample["caption"] == "second." and "token_length" in sample
    cfg["validation"] = dict(split_ratio=0.5, seed=42)
    _, _, manifest = split_dataset_config(cfg)
    assert manifest["sources"][0]["eligible_count"] == 2
    assert manifest["roots"][0]["excluded_episodes"] == [30]
    with pytest.raises(ValueError, match="requires full_history=True"):
        list(iter_validation_batches(ds))
    cfg["sample"]["full_history"] = True
    assert len(list(iter_validation_batches(build_dataset(cfg, tokenize)))) == len(ds)


@pytest.mark.parametrize(
    "stage,mode",
    [("action", mode) for mode in ("policy", "joint", "forward_dynamics", "inverse_dynamics")] + [("video", "video")],
)
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
def test_frame_validation_reuses_samples_preserves_rng_and_dp_rounds(long_root, monkeypatch, stage, mode, sampling):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    cfg = config(long_root)
    cfg.update(stage=stage, sampling=sampling)
    cfg["candidates"].update(anchor_stride=17, max_blocks=2 if stage == "action" else 8)
    cfg["sample"] = dict(full_history=True)
    if stage == "action":
        cfg["sample"]["mode"] = mode
        cfg["sources"][0]["statistics"] = block_statistics()
    built = build_dataset(cfg, tokenize)
    subset = dataset_subsets(built)[0]
    window_count = len(subset)
    modes = ("forward_dynamics", "inverse_dynamics", "policy") if mode == "joint" else (mode,)
    reads = []
    original = reader.read_rows

    def read(*args, **kwargs):
        reads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(reader, "read_rows", read)
    monkeypatch.setattr(frame, "read_rows", read)
    global_before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state())
    indices = build_validation_indices(built)
    assert len(indices) == window_count and len(reads) == len(subset.episode_rows)
    reads.clear()
    expected = list(iter_validation_batches(built, seed=73, indices=indices))
    assert len(expected) == window_count * len(modes)
    assert len(reads) == len(expected)  # Anchor labels and payloads share one read.
    assert subset.state_dict() == {"rng": None}
    records = {}
    for item in expected:
        sample, record = item["batch"]["samples"][0], item["record"]
        index = record["candidate_index"]
        reference = subset.make_sample(index, **(dict(mode=record["mode"]) if stage == "action" else {}))
        assert item["weight"] == 1 and "history_seed" not in record
        assert sample["candidate_index"] == index
        assert "resolved_candidate_index" not in record["identity"]
        assert record["window"] == asdict(reference["window"])
        assert record["identity"]["anchor"] == reference["window"].anchor
        assert record["identity"]["future"] == reference["window"].future
        assert record["identity"]["max_blocks"] == subset.candidates.max_blocks
        assert record["caption"] == sample["caption"] == reference["caption"]
        for key in ("mode", "history_blocks", "prompt", "token_length", "condition_frame_indexes_vision"):
            assert sample[key] == reference[key]
        for key in ("timestamps", "text_token_ids", "video_valid_steps", "action", "states", "action_valid_steps"):
            if key in reference:
                torch.testing.assert_close(sample[key], reference[key], atol=0, rtol=0)
        temporal = subset.geometry.temporal_compression if stage == "action" else subset.temporal_compression
        assert sample["history_blocks"] == 1 + (len(sample["video_valid_steps"]) - 1) // temporal
        records[(record["mode"], index)] = record
    expected_captions = {"second.", "first. second."} if stage == "video" else {"second."}
    assert {record["caption"] for record in records.values()} == expected_captions
    assert subset.state_dict() == {"rng": None}
    subset._get_rng().integers(100, size=7)
    state = copy.deepcopy(subset.state_dict())
    for world_size in (4, 8):
        schedules = [
            list(iter_validation_batches(built, rank, world_size, seed=73, indices=indices))
            for rank in range(world_size)
        ]
        assert {len(items) for items in schedules} == {len(modes) * ((window_count + world_size - 1) // world_size)}
        counted = []
        for items in schedules:
            for item in items:
                record = item["record"]
                key = (record["mode"], record["candidate_index"])
                assert record == records[key]
                if item["weight"]:
                    counted.append(key)
        assert sorted(counted) == sorted(records)
    changed = next(iter_validation_batches(built, seed=74, indices=indices))["record"]
    first = expected[0]["record"]
    assert changed["identity"] == first["identity"] and changed["history_blocks"] == first["history_blocks"]
    assert all(changed["seeds"][stream] != seed for stream, seed in first["seeds"].items())
    assert subset.state_dict() == state
    assert random.getstate() == global_before[0] and pickle.dumps(np.random.get_state()) == global_before[1]
    assert torch.equal(torch.get_rng_state(), global_before[2])

    def failed_read(*args, **kwargs):
        raise OSError("frame validation read failed")

    monkeypatch.setattr(reader, "read_rows", failed_read)
    with pytest.raises(OSError, match="frame validation read failed"):
        next(iter_validation_batches(built))
    assert subset.state_dict() == state


@pytest.mark.parametrize(
    "stage,mixed,filter_invalid",
    [
        ("action", False, False),
        ("video", False, False),
        ("action", True, False),
        ("video", True, False),
        ("action", False, True),
        ("video", False, True),
    ],
)
def test_frame_validation_runs_existing_model_evaluator(
    long_root, tmp_path, monkeypatch, stage, mixed, filter_invalid
):
    import veomni.trainer.causal_cosmos3 as validation
    from tests.models.diffusers.test_causal_cosmos3_training import training_model
    from veomni.models.diffusers.causal_cosmos3.cosmos3_condition.modeling_cosmos3_condition import (
        CausalCosmos3ConditionModel,
    )

    cfg = config(long_root)
    cfg.update(stage=stage, validation=dict(seed=73))
    cfg["sample"] = dict(full_history=True, subtask_mode="subtask_concat")  # Use the Dataset's default task mode.
    if stage == "action":
        cfg["candidates"]["max_blocks"] = 4
        cfg["sources"][0]["statistics"] = block_statistics()
    if mixed:
        frame_source = copy.deepcopy(cfg["sources"][0])
        frame_source.update(name="a_frame", candidates=cfg["candidates"])
        old_source = copy.deepcopy(cfg["sources"][0])
        old_source.update(name="z_old", candidates=dict(mode="frame_window", max_actions=32, use_subtask=False))
        cfg["candidates"] = {}
        cfg["sources"] = [old_source, frame_source]  # Configuration and validation sort orders differ.
    if filter_invalid:
        # A 33-frame episode has exactly two valid anchors for a 32-frame block: 0 and 32.
        path = long_root / "meta/episodes/chunk-000/file-000.parquet"
        table = pq.read_table(path)
        ends = table["dataset_to_index"].to_pylist()
        row = table["episode_index"].to_pylist().index(99)
        ends[row] = table["dataset_from_index"][row].as_py() + 33
        table = table.set_column(table.schema.get_field_index("dataset_to_index"), "dataset_to_index", pa.array(ends))
        pq.write_table(table, path)
        cfg["sources"][0]["read"]["episodes"] = [99]
        cfg["candidates"].update(anchor_stride=1, max_blocks=1)
        if stage == "video":
            cfg["geometry"] = dict(video_stride=4)
    built = build_dataset(cfg, tokenize)
    condition = CausalCosmos3ConditionModel(
        device="cpu", payload_dtype="float32", attention_backend="grouped", stage=stage
    )

    def encode(samples):
        # Replace only VAE weights; exercise real packing, noise, model and loss.
        return {
            "samples": [
                {
                    **sample,
                    "video_latents": torch.zeros(
                        2, 1 + (len(sample["timestamps"]) - 1) // (sample["window"].video_stride * 4), 16, 16
                    ),
                }
                for sample in samples
            ]
        }

    monkeypatch.setattr(condition, "get_condition", encode)
    model = training_model(
        vocab_size=256,
        action_dim=55,
        state_dim=55 if stage == "action" else 0,
        action_interface="shared" if stage == "action" else "none",
    )

    class Runtime:
        parallel_state = SimpleNamespace(dp_rank=0, dp_size=1, dp_group=None)

        def __call__(self, **inputs):
            pack_sizes.append(len(inputs["targets"]["spans"]))
            return self.model(**inputs)

    pack_sizes = []
    runtime = Runtime()
    runtime.model, runtime.condition_model = model, condition
    trainer = SimpleNamespace(
        model=runtime,
        device="cpu",
        model_fwd_context=nullcontext(),
        validation_config=cfg,
        args=SimpleNamespace(
            data=SimpleNamespace(
                dataloader=DataloaderConfig(num_workers=0, prefetch_factor=None, pin_memory=False),
                max_seq_len=1,
                dyn_bsz_buffer_size=2,
            ),
            model=SimpleNamespace(tokenizer_path=None),
            train=SimpleNamespace(
                global_rank=0,
                wandb=SimpleNamespace(enable=False),
                checkpoint=SimpleNamespace(output_dir=str(tmp_path)),
            ),
        ),
    )
    monkeypatch.setattr(validation, "use_parallel_state", lambda state: nullcontext())
    monkeypatch.setattr(validation, "get_device_rng_state", torch.get_rng_state)
    monkeypatch.setattr(validation, "set_device_rng_state", torch.set_rng_state)
    scans = []
    screen = validation.build_validation_indices

    def build_indices(dataset):
        scans.append(dataset)
        return screen(dataset)

    monkeypatch.setattr(validation, "build_validation_indices", build_indices)
    validator = validation.CausalCosmos3Validator(trainer, built)
    tag = "policy" if stage == "action" else "video"
    assert validator.modes == (tag,)
    rng_before = condition.rng_state_dict()
    state = SimpleNamespace(global_step=1, epoch=0)
    first = validator.evaluate(state)
    second = validator.evaluate(state)
    assert first == second
    assert scans == [built]
    assert validator.window_count == len(validator.validation_indices)
    expected_count = 2 if filter_invalid else len(built)
    assert first[f"eval/{tag}/count"] == validator.window_count == expected_count
    assert validator.rounds_per_mode == expected_count
    assert np.isfinite(first[f"eval/{tag}/loss"])
    assert first[f"eval/{tag}/padding_count"] == first[f"eval/{tag}/skipped_count"] == 0
    assert all(torch.equal(value, condition.rng_state_dict()[key]) for key, value in rng_before.items())
    assert all(subset.state_dict() == {"rng": None} for subset in dataset_subsets(built))
    assert model.training and condition.training
    assert len((tmp_path / "validation.jsonl").read_text().splitlines()) == 2
    if not mixed:
        cfg["samples_per_pack"] = 3
        trainer.args.data.dataloader = DataloaderConfig(
            num_workers=2,
            prefetch_factor=1,
            worker_num_threads=1,
            persistent_workers=True,
            pin_memory=False,
            in_order=False,
            use_background_prefetcher=True,
        )
        packed = validation.CausalCosmos3Validator(trainer, built)
        for _ in range(2):
            pack_sizes.clear()
            result = packed.evaluate(state)
            assert pack_sizes == [min(3, expected_count - i) for i in range(0, expected_count, 3)]
            assert result == pytest.approx(first, rel=1e-5)
            assert packed._loader.num_workers == 2 and packed._loader.in_order
            assert not packed._loader.drop_last
        assert all(torch.equal(value, condition.rng_state_dict()[key]) for key, value in rng_before.items())


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("token_budget", [1, 2000])
def test_frame_dataloader_packs_samples_and_preserves_step_protocol(long_root, stage, sampling, token_budget):
    cfg = config(long_root)
    cfg.update(
        stage=stage,
        sampling=sampling,
        token_budget=token_budget,
        buffer_size=2,
        grad_accum_iter=2,
        train_steps=2,
        num_workers=0,
        seed=19,
    )
    if stage == "action":
        cfg["candidates"]["max_blocks"] = 4
        cfg["sources"][0]["statistics"] = block_statistics()
        cfg["sample"]["mode"] = "policy"
    original = list(build_action_dataloader(cfg, tokenize))
    collated = list(build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack))
    assert len(original) == len(collated) == cfg["train_steps"]
    for expected_step, step in zip(original, collated, strict=True):
        assert len(expected_step) == len(step) == cfg["grad_accum_iter"]
        for expected_pack, microbatch in zip(expected_step, step, strict=True):
            assert set(microbatch) == {"samples"}
            pack = microbatch["samples"]
            assert len(pack) == len(expected_pack) > 0
            if token_budget == 1:
                assert len(pack) == 1 and pack[0]["token_length"] > token_budget
            else:
                assert sum(sample["token_length"] for sample in pack) <= token_budget
            for expected, sample in zip(expected_pack, pack, strict=True):
                assert sample["sample_kind"] == "frame_anchor"
                for key in ("episode", "candidate_index", "history_blocks", "token_length"):
                    assert sample[key] == expected[key]
                assert sample["mode"] == ("policy" if stage == "action" else "video")
                assert ("action" in sample) == (stage == "action")
    if token_budget > 1:
        assert any(len(microbatch["samples"]) > 1 for step in collated for microbatch in step)


def test_action_rng_restores_modes_and_history(long_root):
    ds = action_dataset(long_root, mode="joint", full_history=False, history_range=(2, 5), seed=73)
    ds.make_sample(0)
    state = copy.deepcopy(ds.state_dict())
    expected = [(sample["mode"], sample["history_blocks"]) for sample in (ds.make_sample(0) for _ in range(8))]
    restored = action_dataset(long_root, mode="joint", full_history=False, history_range=(2, 5), seed=73)
    restored.load_state_dict(state)
    actual = [(sample["mode"], sample["history_blocks"]) for sample in (restored.make_sample(0) for _ in range(8))]
    assert actual == expected
    assert restored.select_history(9, explicit=50) == 50
    assert next(iter_frame_samples(restored, raw=True))["anchor_index"] == 0


@pytest.mark.parametrize("bounded", [False, True])
def test_source_validation_script_checks_block_oracle(long_root, monkeypatch, window_index, bounded):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from scripts.causal_cosmos3 import validate_frame_dataset as script

    monkeypatch.setattr(reader, "decode_into", lambda path, queries, output, **kwargs: output.fill(0))
    monkeypatch.setattr(
        script,
        "reference_video",
        lambda path, queries, height, width: np.zeros((3, len(queries), height, width), dtype=np.uint8),
    )
    args = SimpleNamespace(
        root=str(long_root),
        source="fixture",
        viewpoint="ego_view",
        columns={},
        labels={},
        max_blocks=4,
        anchor_stride=1,
        statistics=None,
        episodes=[7, 99] if bounded else None,
        episode_window_index=window_index if bounded else None,
        benchmark_samples=2,
        workers=0,
    )
    result = script.validate(args)
    assert result["status"] == "passed" and len(result["checks"]) == 6
    assert result["processing"]["maximum_absolute_error"] == 0
    assert result["checks"][0]["blocks"] == (3 if bounded else 4)
    assert result["checks"][-1]["blocks"] == 1
    assert result["checks"][0]["episode_window"] == ([11, 120] if bounded else [0, 141])
    assert result["index_bytes"] == (72 if bounded else 56)


def video_dataset(root, **kwargs):
    return VideoFrameDataset(
        root,
        **(dict(source="fixture", viewpoint="ego_view", tokenize=tokenize, video=False) | kwargs),
    )


@pytest.mark.parametrize("video_stride,expected", [(None, 2), (1, 1), (2, 2), (4, 4)])
def test_video_auto_stride_and_explicit_stride(long_root, video_stride, expected):
    ds = video_dataset(
        long_root,
        episodes=[99],  # source_fps=30 exercises automatic downsampling.
        video_stride=video_stride,
        candidates=FrameCandidateConfig(max_blocks=1),
    )
    sample = ds.make_sample(0, history=3)
    assert sample["window"].video_stride == expected
    assert sample["conditioning_fps"] == 30 / expected
    assert len(sample["video_valid_steps"]) == 9
    assert sample["window"].past + sample["window"].future == 8 * expected


@pytest.mark.parametrize("source_fps,stride", [(5, 1), (16, 1), (16.01, 2), (30, 2)])
@pytest.mark.parametrize("max_blocks", [3, 16])
def test_video_candidates_and_prepared_fields_follow_geometry(long_root, monkeypatch, source_fps, stride, max_blocks):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    (long_root / "meta/episodes.jsonl").write_text(
        "".join(json.dumps(dict(episode_index=ep, source_fps=source_fps)) + "\n" for ep in (7, 99))
    )

    def decode(path, queries, output, **kwargs):
        output[:] = np.rint(queries * 30).astype(np.uint8)[None, :, None, None]

    monkeypatch.setattr(reader, "decode_into", decode)
    ds = video_dataset(
        long_root,
        candidates=FrameCandidateConfig(max_blocks=max_blocks, anchor_stride=5),
        labels=FrameLabelConfig(subtask_column=None),
        video=True,
    )
    assert [ds.locate(i) for i in range(len(ds))] == [(0, t) for t in range(0, 141, 5)] + [
        (2, t) for t in range(0, 51, 5)
    ]
    for index in (0, len(ds) - 1):
        sample = ds.make_sample(index, history=3)
        w = sample["window"]
        assert w.video_stride == stride and sample["history_blocks"] == 3
        total = w.past + w.future
        assert total % (stride * 8) == 0 and total <= max_blocks * stride * 8
        if index == 0:
            assert total == min(max_blocks, 140 // (stride * 8)) * stride * 8
        torch.testing.assert_close(
            sample["timestamps"], torch.arange(w.anchor - w.past, w.anchor + w.future + 1, dtype=torch.float64) / 30
        )
        expected = np.rint((sample["timestamps"][::stride].numpy() + w.video_offsets[0]) * 30).astype(np.uint8)
        np.testing.assert_array_equal(sample["video"][0, :, 0, 0], expected)
        assert sample["video_valid_steps"].all() and sample["observation_valid_steps"].all()
        assert sample["num_valid_video_latents"] == 1 + total // (stride * 4)
        assert sample["caption"] == "full task" and sample["token_length"] == sum(sample["token_layout"].values())
    assert ds.state_dict() == {"rng": None}


def test_video_uses_only_complete_blocks_and_projects_no_action_columns(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    calls, projections = [], []
    original = reader.read_rows

    def read(path, start, stop, columns, **kwargs):
        projections.append(columns)
        return original(path, start, stop, columns, **kwargs)

    def decode(path, queries, output, **kwargs):
        calls.append(queries.copy())
        output[:] = np.rint(queries * 30).astype(np.uint8)[None, :, None, None]

    monkeypatch.setattr(reader, "read_rows", read)
    monkeypatch.setattr(reader, "decode_into", decode)
    sample = video_dataset(long_root, episodes=[99], video=True, video_stride=2).make_sample(0, history=3)
    assert projections == [["timestamp", "task_index", "subtask_index"]] and len(calls) == 1
    np.testing.assert_allclose(calls[0], (142 + np.arange(0, 49, 2)) / 30)
    assert sample["video"].shape == (3, 25, 256, 256)
    torch.testing.assert_close(sample["timestamps"], torch.arange(49, dtype=torch.float64) / 30)
    assert sample["video_valid_steps"].all() and sample["num_valid_video_latents"] == 7
    assert sample["conditioning_fps"] == 15 and sample["caption"] == "second."
    assert not {
        "action",
        "state",
        "states",
        "action_mask",
        "state_mask",
        "real_action_steps",
        "action_valid_steps",
        "conditioning_fps_action",
        "condition_frame_indexes_action",
    }.intersection(sample)


def test_video_history_replay_full_history_and_frame_labels(long_root):
    ds = video_dataset(long_root, seed=73, history_range=(2, 5))
    ds.make_sample(0)
    state = copy.deepcopy(ds.state_dict())
    expected = [ds.make_sample(1)["history_blocks"] for _ in range(8)]
    restored = video_dataset(long_root, seed=73, history_range=(2, 5))
    restored.load_state_dict(state)
    assert [restored.make_sample(1)["history_blocks"] for _ in range(8)] == expected
    restored.load_state_dict({"rng": None})
    assert restored.make_sample(0, history=50)["history_blocks"] == 50
    assert restored.state_dict() == {"rng": None}
    restored.full_history = True
    sample = restored.make_sample(0)
    assert sample["history_blocks"] == 9  # 4 blocks, each containing 2 video latents.
    assert restored.state_dict() == {"rng": None}
    shorter = video_dataset(long_root, candidates=FrameCandidateConfig(max_blocks=3))
    assert shorter.make_sample(19)["caption"] == "first. second."
    assert shorter.make_sample(20)["caption"] == "first. second."


def test_prepared_video_contract_validation(root):
    with pytest.raises(ValueError, match="history_range"):
        video_dataset(root, history_range=(0, 2))


def test_video_raw_reads_do_not_require_tokenize(long_root):
    ds = video_dataset(long_root, tokenize=None)
    assert ds.read_sample(0)["caption"] == "first. second."
    with pytest.raises(ValueError, match="require tokenize"):
        ds.make_sample(0)


@pytest.mark.parametrize(
    "count,replicas,expected_total", [(13, 3, 24), (24, 3, 24), (25, 3, 48), (1, 3, 24), (13, 1, 16)]
)
def test_frame_epoch_sampler_covers_candidates_and_repeats_shuffled_prefix(count, replicas, expected_total):
    dataset = range(count)
    samplers = [FrameEpochSampler(dataset, 8, num_replicas=replicas, rank=rank, seed=19) for rank in range(replicas)]
    orders = []
    for epoch in (0, 1, 0):
        shards = []
        for sampler in samplers:
            sampler.set_epoch(epoch)
            indices = list(sampler)
            assert len(indices) == len(sampler) == expected_total // replicas
            assert len(indices) % 8 == 0
            shards.append(indices)
        order = [index for row in zip(*shards, strict=True) for index in row]
        shuffled = torch.randperm(count, generator=torch.Generator().manual_seed(19 + epoch)).tolist()
        assert order[:count] == shuffled
        assert set(order) == set(dataset)
        assert len(order) == expected_total
        assert order[count:] == [shuffled[i % count] for i in range(expected_total - count)]
        orders.append(order)
    assert orders[0] == orders[2]
    if count > 1:
        assert orders[0] != orders[1]


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("workers", [0, 1])
def test_fixed_frame_loader_preserves_pack_size_and_epoch_coverage(long_root, monkeypatch, stage, workers):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    cfg = config(long_root)
    cfg.update(stage=stage, samples_per_pack=2, grad_accum_iter=2, num_workers=workers, seed=19)
    cfg["sample"]["full_history"] = True
    if stage == "action":
        cfg["candidates"]["max_blocks"] = 4
        cfg["sources"][0]["statistics"] = block_statistics()
        cfg["sample"]["mode"] = "policy"
    # These legacy budgets must have no influence on fixed-sample epochs.
    cfg.update(token_budget=1, max_seq_len=1, buffer_size=0, train_steps=99)
    identities = []
    for rank in range(2):
        monkeypatch.setattr(
            pipeline, "get_parallel_state", lambda rank=rank: SimpleNamespace(dp_rank=rank, dp_size=2, sp_size=1)
        )
        loader = build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack)
        assert len(loader) == 1
        for epoch in (0, 1):
            loader.set_epoch(epoch)
            steps = list(loader)
            assert len(steps) == 1
            assert len(steps[0]) == 2
            indices = []
            for pack in steps[0]:
                assert len(pack["samples"]) == 2
                for sample in pack["samples"]:
                    assert sample["token_length"] > 1
                    assert sample["mode"] == ("policy" if stage == "action" else "video")
                    assert ("action" in sample) == (stage == "action")
                    indices.append(sample["candidate_index"])
            assert indices == list(loader.sampler)
            if epoch == 0:
                identities.extend(indices)
        # Default collation still returns list[packs], with each pack a list.
        plain = build_action_dataloader(cfg, tokenize)
        assert [len(pack) for pack in next(iter(plain))] == [2, 2]
        del loader, plain
    assert set(identities) == set(range(len(build_dataset(cfg, tokenize))))
    assert len(identities) == 8


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_fixed_frame_packing_requires_positive_sample_count(root, count):
    cfg = {**config(root), "samples_per_pack": count}
    with pytest.raises(ValueError, match="positive integer"):
        get_samples_per_pack(cfg)


def test_fixed_frame_packing_rejects_non_frame_candidates(root):
    cfg = {**config(root), "samples_per_pack": 2, "candidates": dict(mode="frame_window")}
    with pytest.raises(ValueError, match="requires frame_anchor"):
        build_action_dataloader(cfg, tokenize)


def test_fixed_frame_packing_resolves_source_candidate_override(root):
    cfg = {**config(root), "samples_per_pack": 2}
    cfg["sources"][0]["candidates"] = dict(mode="frame_window")
    with pytest.raises(ValueError, match="requires frame_anchor"):
        get_samples_per_pack(cfg)
    cfg["sources"][0]["candidates"] = cfg.pop("candidates")
    assert get_samples_per_pack(cfg) == 2
    cfg.pop("samples_per_pack")
    cfg["sampling"] = "source_weighted"
    assert get_samples_per_pack(cfg) is None


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize(
    "span,stride,ids,expected",
    [
        (8, 1, [0] * 4 + [1] * 13, 1),
        (8, 1, [0] * 6 + [1] * 7 + [0] * 4, 1),
        (8, 1, [0] * 8 + [1] * 8 + [0], 0),
        (8, 2, [0] * 5 + [1] + [0] * 5 + [2] * 10 + [1] * 4, 2),
        (16, 8, [0] * 8 + [1] + [2] * 15 + [1] * 9, 0),
        (8, 1, [-1] * 9 + [1] * 7 + [0], None),
        (8, 1, [-1] * 17, None),
        (8, 1, [0] * 5 + [-1] * 6 + [0] * 5 + [1], None),
        (8, 1, [-1] * 8 + [1] * 8 + [0], None),
        (8, 1, [0] * 8 + [-1] * 8 + [1], 0),
        (8, 1, [-1] + [1] * 15 + [-1], 1),
    ],
)
def test_single_caption_votes_exclude_endpoint_and_keep_contiguous_segments(
    long_root, stage, span, stride, ids, expected
):
    ds = action_dataset(long_root) if stage == "action" else video_dataset(long_root)
    texts = ["first", "second", "third"]
    ds.subtask_texts = dict(enumerate(texts))
    caption, task_id, subtask_id, kind = ds._caption(0, ids, np.arange(0, len(ids), stride))
    assert (caption, task_id, subtask_id, kind) == (
        ("full task", 0, None, "task") if expected is None else (texts[expected], 0, expected, "subtask")
    )


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize(
    "span,stride,ids,expected",
    [
        pytest.param(8, 1, [0] * 9, [0], id="single-segment-exact-block"),
        pytest.param(8, 1, [0] * 8 + [1] * 8 + [2], [0, 1], id="edges-exact-block"),
        pytest.param(8, 1, [0] * 9 + [1] * 8, [0], id="endpoint-does-not-fill-tail-block"),
        pytest.param(8, 1, [0] * 4 + [1] * 13, [1], id="short-head"),
        pytest.param(8, 1, [0] * 3 + [1] * 27 + [2] * 3, [1], id="both-edges-short"),
        pytest.param(8, 1, [0] * 4 + [1] * 5, [], id="all-filtered-task-fallback"),
        pytest.param(8, 1, [0] * 7 + [1] + [2], [], id="endpoint-does-not-create-middle"),
        pytest.param(8, 1, [0] * 8 + [1] * 8 + [0] * 9, [0, 1, 0], id="repeated-id-in-order"),
        pytest.param(8, 4, [0] * 9 + [1] + [2] * 15, [0, 1, 2], id="unsampled-short-middle"),
        pytest.param(16, 8, [0] * 16 + [1] * 17, [0, 1], id="span-independent-of-video-stride"),
        pytest.param(8, 1, [-1] * 17, [], id="all-missing-task-fallback"),
        pytest.param(8, 1, [-1] * 8 + [0] * 9, [0], id="missing-head"),
        pytest.param(8, 1, [0] * 8 + [-1] * 9, [0], id="missing-tail"),
        pytest.param(8, 1, [0] * 16 + [-1], [0], id="missing-endpoint"),
        pytest.param(8, 1, [0] * 8 + [-1] * 8 + [0] * 9, [0, 0], id="missing-gap-keeps-segments"),
        pytest.param(8, 1, [-1] * 7 + [0] + [-1] * 9, [0], id="missing-edges-do-not-reclassify-middle"),
        pytest.param(8, 1, [0] * 4 + [-1] * 5, [], id="missing-tail-and-filtered-head"),
    ],
)
def test_concat_subtask_caption_filters_edges_and_preserves_middle(long_root, stage, span, stride, ids, expected):
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    path = long_root / "data/chunk-000/file-000.parquet"
    count = pq.read_metadata(path).num_rows
    rewrite_labels(long_root, [*ids, *([0] * (count - len(ids)))])
    texts = ["first", "second", "third"]
    pq.write_table(pa.table(dict(subtask_index=[0, 1, 2], subtask=texts)), long_root / "meta/subtasks.parquet")
    common = dict(episodes=[7], candidates=FrameCandidateConfig(max_blocks=(len(ids) - 1) // span))
    if stage == "action":
        ds = action_dataset(
            long_root, geometry=Geometry(actions_per_block=span, video_stride=stride, temporal_compression=1), **common
        )
    else:
        ds = video_dataset(
            long_root, video_stride=stride, temporal_compression=1, latent_block_size=span // stride, **common
        )
    assert ds.subtask_mode == "subtask_concat"
    raw, sample = ds.read_sample(0), ds.make_sample(0)
    expected_caption = " ".join(texts[subtask_id] + "." for subtask_id in expected) if expected else "full task"
    for result in (raw, sample):
        assert result["caption"] == expected_caption
        assert result["subtask_indices"] == expected
        assert result["subtask_index"] == (expected[0] if len(expected) == 1 else None)
        assert result["caption_kind"] == ("subtask" if expected else "task")
        assert result["video_frame_indices"] == list(range(0, len(ids), stride))
    assert expected_caption in sample["prompt"]
    assert sample["text_token_ids"].tolist() == tokenize(sample["prompt"])
    assert sample["token_layout"]["text"] == len(sample["text_token_ids"])


@pytest.mark.parametrize(
    "first,second,expected",
    [
        ("Move", "Step 2", "Move. Step 2."),
        ("Move.", "Stop!", "Move. Stop!"),
        ("Move?", "Stop;", "Move? Stop;"),
        (" Move \t", " Stop. ", "Move. Stop."),
    ],
)
def test_concat_subtask_caption_adds_period_only_after_alphanumeric(long_root, first, second, expected):
    ds = action_dataset(long_root)
    ds.subtask_texts = {0: first, 1: second}
    caption, _, subtask_ids, _ = ds._concat_subtask_caption(0, [0] * 8 + [1] * 9, 8)
    assert caption == expected and subtask_ids == [0, 1]


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("subtask_mode", ["task", "subtask_concat", "subtask_single"])
def test_factory_selects_subtask_mode(long_root, monkeypatch, stage, subtask_mode):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    reads = []
    original = reader.read_rows

    def read(*args, **kwargs):
        reads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(reader, "read_rows", read)
    cfg = config(long_root)
    cfg["stage"] = stage
    cfg["geometry"] = (
        dict(actions_per_block=16, video_stride=2, temporal_compression=1)
        if stage == "action"
        else dict(latent_block_size=8, video_stride=2, temporal_compression=1)
    )
    cfg["candidates"]["max_blocks"] = 4
    cfg["sample"]["subtask_mode"] = subtask_mode
    cfg["sources"][0]["labels"] = dict(subtask_text_column="instruction")
    path = long_root / "meta/subtasks.parquet"
    if subtask_mode == "task":
        path.unlink()  # task mode must not load the subtask text table.
    else:
        pq.write_table(pq.read_table(path).rename_columns(["subtask_index", "instruction"]), path)
    if stage == "action":
        cfg["sources"][0]["statistics"] = block_statistics()
    sample = build_dataset(cfg, tokenize)[0]
    expected_caption, expected_ids, end = {
        "task": ("full task", [], 64),
        "subtask_concat": ("first. second.", [0, 1], 64),
        "subtask_single": ("second", [1], 64),
    }[subtask_mode]
    assert sample["caption"] == expected_caption
    assert sample["subtask_indices"] == expected_ids
    assert sample["subtask_index"] == (expected_ids[0] if len(expected_ids) == 1 else None)
    assert sample["caption_kind"] == ("task" if subtask_mode == "task" else "subtask")
    assert sample["video_frame_indices"] == list(range(0, end + 1, 2))
    assert expected_caption in sample["prompt"]
    assert len(reads) == 1
    assert ("subtask_index" in reads[0][3]) == (subtask_mode != "task")


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("subtask_mode", ["subtask_concat", "subtask_single"])
@pytest.mark.parametrize("missing", [False, True])
def test_subtask_modes_without_subtask_column_use_task(long_root, monkeypatch, stage, subtask_mode, missing):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    if missing:
        info_path = long_root / "meta/info.json"
        info = json.loads(info_path.read_text())
        del info["features"]["subtask_index"]
        info_path.write_text(json.dumps(info))
    (long_root / "meta/subtasks.parquet").unlink()
    projections = []
    original = reader.read_rows

    def read(*args, **kwargs):
        projections.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(reader, "read_rows", read)
    factory = action_dataset if stage == "action" else video_dataset
    ds = factory(
        long_root,
        subtask_mode=subtask_mode,
        labels=FrameLabelConfig(subtask_column="auto" if missing else None),
    )
    task_ds = factory(long_root, subtask_mode="task")
    actual, expected = ds.read_sample(0), task_ds.read_sample(0)
    assert actual["caption"] == expected["caption"] == "full task"
    assert actual["caption_kind"] == "task" and actual["subtask_indices"] == []
    assert actual["subtask_index"] is None
    assert actual["video_frame_indices"] == expected["video_frame_indices"]
    assert all("subtask_index" not in columns for columns in projections)
    assert ds.subtask_column is None and ds.subtask_texts == {}


@pytest.mark.parametrize("stage", ["action", "video"])
def test_subtask_single_votes_when_block_interiors_differ(long_root, stage):
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    path = long_root / "data/chunk-000/file-000.parquet"
    count = pq.read_metadata(path).num_rows
    rewrite_labels(long_root, [0 if i % 16 == 0 else 1 for i in range(count)])
    common = dict(subtask_mode="subtask_single", candidates=FrameCandidateConfig(max_blocks=4))
    if stage == "action":
        ds = action_dataset(long_root, geometry=Geometry(actions_per_block=16, video_stride=2), **common)
    else:
        ds = video_dataset(long_root, video_stride=2, temporal_compression=1, latent_block_size=8, **common)
    sample = ds.make_sample(16)
    assert sample["caption"] == "second" and sample["subtask_indices"] == [1]
    assert sample["anchor_labels"]["subtask_index"] == 0
    assert sample["video_frame_indices"] == list(range(0, 65, 2))


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("interior_change", [False, True])
def test_raw_task_bounds_window_independently_of_dense_subtasks(long_root, stage, interior_change):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    tasks = np.zeros(len(table), dtype=np.int64)
    tasks[65:80] = 1 if interior_change else 0
    tasks[32] = 0 if interior_change else 1
    table = table.set_column(table.schema.get_field_index("task_index"), "task_index", pa.array(tasks))
    pq.write_table(table, path)
    ds = action_dataset(long_root) if stage == "action" else video_dataset(long_root, video_stride=4)
    sample = ds.make_sample(64)
    expected_start = 0 if interior_change else 64
    assert sample["video_frame_indices"] == list(range(expected_start, 129, 4))
    assert sample["window"].anchor == 64 and sample["window"].past == 64 - expected_start
    assert sample["caption"] == "second."
    if stage == "action":
        assert sample["state_action_indexes"].tolist() == list(range(0, 128 - expected_start, 32))


@pytest.mark.parametrize("stage", ["action", "video"])
def test_invalid_anchor_getitem_random_retry_is_replayable(long_root, monkeypatch, stage):
    options = dict(episodes=[99], candidates=FrameCandidateConfig(max_blocks=1), seed=73, full_history=True)
    constructor = action_dataset if stage == "action" else video_dataset
    if stage == "video":
        options["video_stride"] = 4
    ds = constructor(long_root, **options)
    with pytest.raises(EmptyTemporalSampleError):
        ds.make_sample(19)
    calls = []
    make_sample = ds.make_sample

    def read(index, **kwargs):
        calls.append(index)
        return make_sample(index, **kwargs)

    monkeypatch.setattr(ds, "make_sample", read)
    before = ds.state_dict()
    sample = ds[19]
    assert calls[0] == 19 and calls[1] != 20
    assert sample["candidate_index"] == calls[-1] and sample["video_valid_steps"].all()
    assert ds.state_dict() != before
    expected = calls.copy()
    calls.clear()
    ds.load_state_dict(before)
    assert ds[19]["candidate_index"] == sample["candidate_index"]
    assert calls == expected


@pytest.mark.parametrize("error_type", [OSError, ValueError])
def test_validation_does_not_retry_read_or_label_errors(long_root, monkeypatch, error_type):
    ds = action_dataset(long_root)
    calls = []

    def broken(index, **kwargs):
        calls.append(index)
        raise error_type("broken payload")

    monkeypatch.setattr(ds, "read_sample", broken)
    with pytest.raises(error_type, match="broken payload"):
        next(iter_validation_batches(ds))
    assert calls == [0] and ds.state_dict() == {"rng": None}


@pytest.mark.parametrize("stage", ["action", "video"])
def test_validation_filters_invalid_anchors_before_preparation(long_root, monkeypatch, stage):
    options = dict(episodes=[99], candidates=FrameCandidateConfig(max_blocks=1))
    ds = (
        action_dataset(long_root, **options)
        if stage == "action"
        else video_dataset(long_root, video_stride=4, full_history=True, **options)
    )
    ds._get_rng().integers(100, size=17)
    before = copy.deepcopy(ds.state_dict())
    calls = []
    make_sample = ds.make_sample

    def read(index, **kwargs):
        calls.append(index)
        return make_sample(index, **kwargs)

    monkeypatch.setattr(ds, "make_sample", read)
    items = list(iter_validation_batches(ds, seed=73))
    valid = [*range(19), *range(32, 51)]
    assert [item["record"]["candidate_index"] for item in items] == valid
    assert [item["batch"]["samples"][0]["candidate_index"] for item in items] == valid
    assert all(item["weight"] == 1 for item in items)
    assert calls == valid and ds.state_dict() == before


@pytest.mark.parametrize("stage", ["action", "video"])
def test_cached_validation_indices_shard_only_valid_anchors(long_root, monkeypatch, stage):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame
    import veomni.data.causal_cosmos3.datasets.validation as validation

    options = dict(episodes=[99], candidates=FrameCandidateConfig(max_blocks=1), video=True)
    ds = (
        action_dataset(long_root, **options)
        if stage == "action"
        else video_dataset(long_root, video_stride=4, full_history=True, **options)
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Screening must not decode video; cached iteration must not rescreen")

    monkeypatch.setattr(frame, "decode_window_video", forbidden)
    indices = build_validation_indices(ds)
    valid = [*range(19), *range(32, 51)]
    assert indices == [(ds, index) for index in valid]
    ds.video = False
    monkeypatch.setattr(validation, "build_validation_indices", forbidden)
    for size in (1, 2, 8):
        schedules = [list(iter_validation_batches(ds, rank, size, indices=indices)) for rank in range(size)]
        assert {len(items) for items in schedules} == {(len(valid) + size - 1) // size}
        counted = [item["record"]["candidate_index"] for items in schedules for item in items if item["weight"]]
        assert sorted(counted) == valid
        assert all(item["batch"]["samples"] for items in schedules for item in items)
        assert sum(not item["weight"] for items in schedules for item in items) == (-len(valid)) % size
    assert ds.state_dict() == {"rng": None}


@pytest.mark.parametrize("stage", ["action", "video"])
def test_validation_pool_preserves_indices_rng_and_parent_datasets(long_root, monkeypatch, stage):
    import multiprocessing as mp

    import veomni.data.causal_cosmos3.datasets.validation as validation

    options = dict(episodes=[99, 7], candidates=FrameCandidateConfig(max_blocks=1))
    first = (
        action_dataset(long_root, **options)
        if stage == "action"
        else video_dataset(long_root, video_stride=4, full_history=True, **options)
    )
    first.source = "a"
    second = copy.copy(first)
    second.source = "z"
    first._get_rng().integers(100, size=17)
    before = copy.deepcopy(first.state_dict())
    # Local callbacks are deliberately unpicklable; fork workers inherit them without IPC.
    first.tokenize = lambda text: tokenize(text)
    built = SimpleNamespace(datasets=[second, first])
    monkeypatch.setattr(validation, "get_context", mp.get_context)
    children = {child.pid for child in mp.active_children()}
    valid = []
    for index in range(len(first)):
        try:
            first.read_sample(index, video=False)
        except EmptyTemporalSampleError:
            continue
        valid.append(index)
    indices = build_validation_indices(built)
    assert indices == [(ds, index) for ds in (first, second) for index in valid]
    assert first.state_dict() == before
    assert {child.pid for child in mp.active_children()} == children


@pytest.mark.parametrize("error_type", [OSError, ValueError, EmptyTemporalSampleError])
def test_validation_pool_rejects_all_failed_candidates_and_cleans_up(long_root, monkeypatch, error_type):
    import multiprocessing as mp

    import veomni.data.causal_cosmos3.datasets.validation as validation

    ds = action_dataset(long_root, episodes=[99])

    def broken(index, episode_data):
        raise error_type("broken payload")

    monkeypatch.setattr(ds, "validate_candidate", broken)
    monkeypatch.setattr(validation, "get_context", mp.get_context)
    children = {child.pid for child in mp.active_children()}
    with pytest.raises(ValueError, match="at least one legal window"):
        build_validation_indices(ds)
    assert {child.pid for child in mp.active_children()} == children


def test_validation_pool_episode_progress(long_root, monkeypatch):
    import veomni.data.causal_cosmos3.datasets.validation as validation

    bars, tasks = [], []
    original_tqdm = validation.tqdm

    def progress(**kwargs):
        bars.append(original_tqdm(**kwargs))
        return bars[-1]

    original_screen = validation._screen_validation_episode

    def screen(task):
        tasks.append(task)
        return original_screen(task)

    monkeypatch.setattr(validation, "_screen_validation_episode", screen)
    monkeypatch.setattr(validation, "tqdm", progress)
    ds = action_dataset(long_root, episodes=[99, 7], candidates=FrameCandidateConfig(max_blocks=1))
    indices = build_validation_indices(ds)
    # Noncontiguous episode IDs; the short episode 30 is not part of validation.
    assert tasks == [(0, 0, 141), (0, 141, 192)]
    assert {ds.locate(index)[0] for _, index in indices} == {0, 2}
    assert bars[0].n == bars[0].total == 2
    assert f"valid={len(indices)}" in bars[0].postfix
    assert f"skipped={len(ds) - len(indices)}" in bars[0].postfix


def test_validation_rejects_all_invalid_anchors(long_root, monkeypatch):
    ds = action_dataset(long_root)
    calls = []

    def invalid(index, episode_data):
        calls.append(index)
        raise EmptyTemporalSampleError("No complete block")

    monkeypatch.setattr(ds, "validate_candidate", invalid)
    with pytest.raises(ValueError, match="at least one legal window"):
        build_validation_indices(ds)
    assert calls == list(range(len(ds)))


@pytest.mark.parametrize("stage", ["action", "video"])
def test_episodes_without_a_complete_block_are_excluded(root, stage):
    with pytest.raises(ValueError, match="No legal frame candidates"):
        (action_dataset if stage == "action" else video_dataset)(root)


@pytest.mark.parametrize("workers", [0, 2])
def test_fixed_epoch_skips_bad_anchors_and_preserves_dp_steps(long_root, monkeypatch, workers):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    cfg = config(long_root)
    cfg.update(stage="action", samples_per_pack=2, grad_accum_iter=2, num_workers=workers, seed=19)
    cfg["candidates"].update(anchor_stride=1)
    cfg["sample"] = dict(mode="policy", full_history=True)
    cfg["sources"][0]["statistics"] = block_statistics()
    cfg["sources"][0]["read"]["episodes"] = [99]
    requested, resolved = [], []
    for rank in range(2):
        monkeypatch.setattr(
            pipeline, "get_parallel_state", lambda rank=rank: SimpleNamespace(dp_rank=rank, dp_size=2, sp_size=1)
        )
        loader = build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack)
        assert len(loader) == 7  # ceil(51 / (2 samples * 2 DP * 2 accumulation)).
        rank_requests = list(loader.sampler)
        rank_resolved = []
        for step in loader:
            assert len(step) == 2
            for pack in step:
                assert len(pack["samples"]) == 2
                for sample in pack["samples"]:
                    rank_resolved.append(sample["candidate_index"])
                    assert sample["action_valid_steps"].all()
        for index, actual in zip(rank_requests, rank_resolved, strict=True):
            assert not 19 <= actual < 32
            if not 19 <= index < 32:
                assert actual == index
        requested.extend(rank_requests)
        resolved.extend(rank_resolved)
    assert set(requested) == set(range(51)) and len(requested) == len(resolved) == 56
    assert any(a != b for a, b in zip(requested, resolved, strict=True))


@pytest.mark.parametrize("stage", ["action", "video"])
def test_frame_egosuite_auto_slots_preserve_black_padding_with_jitter(long_root, monkeypatch, stage):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3.transforms.color_jitter import ColorJitterConfig

    # Stereo head metadata has no wrist features or wrist episode columns.
    path = long_root / "meta/info.json"
    info = json.loads(path.read_text())
    feature = info["features"].pop("cam")
    info["features"].update(head_left=feature, head_right=feature)
    path.write_text(json.dumps(info))
    path = long_root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    pq.write_table(
        table.rename_columns([name.replace("videos/cam/", "videos/head_left/") for name in table.column_names]), path
    )
    calls = []

    def decode(path, timestamps, output, **kwargs):
        calls.append(path)
        assert "head_left" in path
        output.fill(80)

    monkeypatch.setattr(reader, "decode_into", decode)
    monkeypatch.setattr(ColorJitterConfig, "sample_factors", lambda self: (0.5, 1.0, 1.0, 0.0))
    constructor = action_dataset if stage == "action" else video_dataset
    ds = constructor(
        long_root,
        viewpoint="concat_view",
        video=True,
        full_history=True,
        color_jitter=dict(enabled=True),
        candidates=FrameCandidateConfig(max_blocks=1),
    )
    raw = ds.read_sample(0, video=False)
    assert calls == []
    assert ds.roles == dict(head="head_left", left=None, right=None)
    assert raw["camera_presence"] == (True, False, False)
    assert raw["window"].video_paths[1:] == (None, None)
    sample = ds[0]
    assert len(calls) == 1
    assert sample["video"].shape[-2:] == (384, 256)
    assert sample["video"][:, :, :256].eq(40).all()
    assert sample["video"][:, :, 256:].eq(0).all()
    framing = json.loads(sample["prompt"])["cinematography"]["framing"]
    assert "black padding" in framing and "wrist camera" not in framing


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("error_type", [FileNotFoundError, OSError, ValueError])
def test_frame_real_camera_error_has_context_and_training_advances(long_root, monkeypatch, stage, error_type):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    constructor = action_dataset if stage == "action" else video_dataset
    ds = constructor(
        long_root,
        viewpoint="concat_view",
        cameras=dict(head="cam", left=None, right=None),
        video=True,
        candidates=FrameCandidateConfig(max_blocks=2),
    )
    error = error_type("broken real camera")

    def fail(path, timestamps, output, **kwargs):
        raise error

    monkeypatch.setattr(reader, "decode_into", fail)
    raw = ds.read_sample(64, video=False)
    with pytest.raises(reader.CameraReadError, match="broken real camera") as raised:
        ds.make_sample(64)
    window = raw["window"]
    assert f"episode={window.episode}" in str(raised.value)
    assert f"start={window.anchor - window.past}" in str(raised.value)
    assert "camera='cam'" in str(raised.value)
    assert window.video_paths[0] in str(raised.value)
    assert raised.value.__cause__ is error
    calls = []

    def fail_once(path, timestamps, output, **kwargs):
        calls.append(path)
        if len(calls) == 1:
            raise error
        output.fill(80)

    monkeypatch.setattr(reader, "decode_into", fail_once)
    sample = ds[64]
    assert sample["candidate_index"] != 64 and len(calls) == 2
    assert sample["video"][:, :, :256].eq(80).all()
    assert sample["video"][:, :, 256:].eq(0).all()


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("subtask_mode", ["subtask_concat", "subtask_single"])
def test_subtask_missing_labels_preserve_validation_candidates(long_root, stage, subtask_mode):
    path = long_root / "data/chunk-000/file-000.parquet"
    count = pq.read_metadata(path).num_rows
    rewrite_labels(long_root, [-1] * count)
    # A source may declare subtask IDs while having no usable subtask definitions.
    pq.write_table(
        pa.table(dict(subtask_index=pa.array([], type=pa.int64()), subtask=pa.array([], type=pa.string()))),
        long_root / "meta/subtasks.parquet",
    )
    factory = action_dataset if stage == "action" else video_dataset
    common = dict(candidates=FrameCandidateConfig(max_blocks=2, anchor_stride=17))
    ds = factory(long_root, subtask_mode=subtask_mode, **common)
    task_ds = factory(long_root, subtask_mode="task", **common)
    actual, expected = build_validation_indices(ds), build_validation_indices(task_ds)
    assert len(actual) > 0
    assert [index for _, index in actual] == [index for _, index in expected]


@pytest.mark.parametrize("subtask_mode", ["subtask_concat", "subtask_single"])
@pytest.mark.parametrize("bad_id", [-2, 99])
def test_subtask_modes_still_reject_other_unknown_ids(long_root, subtask_mode, bad_id):
    path = long_root / "data/chunk-000/file-000.parquet"
    ids = [-1] * pq.read_metadata(path).num_rows
    ids[5] = bad_id
    rewrite_labels(long_root, ids)
    ds = action_dataset(long_root, subtask_mode=subtask_mode)
    with pytest.raises(ValueError, match=f"Unknown subtask ID {bad_id}"):
        ds.read_sample(0)


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize(
    "block_labels,expected",
    [
        pytest.param([-1] + [1] * 7, 1, id="isolated-missing-anchor-valid-winner"),
        pytest.param([-1] * 7 + [1], None, id="missing-winner"),
        pytest.param([-1] * 4 + [1] * 4, None, id="missing-wins-earliest-tie"),
    ],
)
def test_single_isolated_block_votes_and_falls_back(long_root, stage, block_labels, expected):
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    path = long_root / "data/chunk-000/file-000.parquet"
    count = pq.read_metadata(path).num_rows
    rewrite_labels(long_root, [1] * 8 + block_labels + [1] * (count - 16))
    common = dict(subtask_mode="subtask_single", candidates=FrameCandidateConfig(max_blocks=1))
    if stage == "action":
        ds = action_dataset(
            long_root, geometry=Geometry(actions_per_block=8, video_stride=1, temporal_compression=1), **common
        )
    else:
        ds = video_dataset(long_root, video_stride=1, temporal_compression=1, latent_block_size=8, **common)
    sample = ds.make_sample(8)
    # Limit to one block to test its vote and endpoint exclusion.
    assert sample["video_frame_indices"] == list(range(8, 17))
    assert sample["anchor_labels"]["subtask_index"] == -1
    assert sample["subtask_index"] == expected
    assert sample["subtask_indices"] == ([] if expected is None else [expected])
    assert sample["caption_kind"] == ("task" if expected is None else "subtask")
    caption = "full task" if expected is None else "second"
    assert sample["caption"] == caption and caption in sample["prompt"]


@pytest.mark.parametrize("ids", [[], [-1], [0]])
def test_concat_subtask_caption_without_intervals_falls_back(long_root, ids):
    ds = action_dataset(long_root)
    assert ds._concat_subtask_caption(0, ids, 8) == ("full task", 0, [], "task")


@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("mode", ["task", "subtask_single", "subtask_concat"])
@pytest.mark.parametrize("offset", [-2, 0, 3])
def test_validation_screening_matches_reads_without_sample_construction(long_root, monkeypatch, stage, mode, offset):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    labels = np.array(table["subtask_index"])
    labels[:10] = -1
    labels[45:55] = -1
    labels[125:141] = -1
    rewrite_labels(long_root, labels)
    table = pq.read_table(path)
    tasks = [0] * len(table)
    tasks[65:95] = [1] * 30
    table = table.set_column(table.schema.get_field_index("task_index"), "task_index", pa.array(tasks))
    pq.write_table(table, path, row_group_size=13)
    options = dict(subtask_mode=mode, candidates=FrameCandidateConfig(max_blocks=2, anchor_stride=7))
    ds = (
        action_dataset(
            long_root,
            columns=ActionColumns(target="state_unified", target_mask="mask_state", target_offset=offset),
            **options,
        )
        if stage == "action"
        else video_dataset(long_root, **options)
    )
    ds.task_texts[1] = "another task"
    expected = []
    for index in range(len(ds)):
        try:
            ds.read_sample(index, video=False)
        except EmptyTemporalSampleError:
            continue
        expected.append((ds, index))

    def forbidden(*args, **kwargs):
        pytest.fail("Screening must not assemble samples, captions, tensors or video")

    calls = []
    original = reader.read_rows

    def counted(path, start, stop, columns):
        calls.append((start, stop, set(columns)))
        return original(path, start, stop, columns)

    monkeypatch.setattr(reader, "read_rows", counted)
    monkeypatch.setattr(frame, "read_rows", counted)
    monkeypatch.setattr(ds, "read_sample", forbidden)
    monkeypatch.setattr(ds, "_caption", forbidden)
    monkeypatch.setattr(ds, "_concat_subtask_caption", forbidden)
    monkeypatch.setattr(reader, "decode_window_video", forbidden)
    monkeypatch.setattr(torch, "from_numpy", forbidden)
    assert build_validation_indices(ds) == expected
    assert [(start, stop) for start, stop, _ in calls] == [(0, 141), (142, 193)]
    columns = {"timestamp", "task_index"}
    if mode != "task":
        columns.add("subtask_index")
    if stage == "action":
        columns.update(("state_unified", "mask_state"))
    assert all(projected == columns for _, _, projected in calls)
    assert ds.state_dict() == {"rng": None}


@pytest.mark.parametrize(
    "column,bad,match",
    [
        ("timestamp", 0.0, "Non-contiguous"),
        ("mask_state", [2.0] + [0.0] * 54, "constant binary"),
        ("mask_action", [0.0] * 55, "constant binary"),
        ("subtask_index", 999, "Unknown subtask"),
        ("state_unified", None, "Null values"),
        ("action_unified", [1.0], "Ragged"),
    ],
)
@pytest.mark.parametrize("bad_row", [5, 100])
def test_validation_screening_preserves_error_scope(long_root, column, bad, match, bad_row):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    values = table[column].to_pylist()
    values[bad_row] = bad
    table = table.set_column(table.schema.get_field_index(column), column, pa.array(values, type=table[column].type))
    pq.write_table(table, path, row_group_size=193)
    ds = action_dataset(long_root, episodes=[7], candidates=FrameCandidateConfig(max_blocks=1))
    if column in ("state_unified", "action_unified"):
        # Structural null/ragged errors are checked once when loading the episode.
        with pytest.raises(ValueError, match=match):
            ds.read_validation_episode(0)
        return
    data = ds.read_validation_episode(0)
    if bad_row == 100:
        # The episode includes the bad row, but the candidate's probe ends at 33.
        ds.read_sample(0, video=False)
        ds.validate_candidate(0, data)
    index = 0 if bad_row == 5 else 100
    with pytest.raises(ValueError, match=match):
        ds.read_sample(index, video=False)
    with pytest.raises(ValueError, match=match):
        ds.validate_candidate(index, data)


def test_validation_screening_checks_probe_timestamps_but_selected_masks(long_root):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    masks = table["mask_state"].to_pylist()
    # Anchor 20 selects [20,52], but its probe includes the earlier row 5.
    masks[5] = [2.0] * 55
    table = table.set_column(table.schema.get_field_index("mask_state"), "mask_state", pa.array(masks))
    pq.write_table(table, path)
    ds = action_dataset(long_root, episodes=[7], candidates=FrameCandidateConfig(max_blocks=1))
    ds.read_sample(20, video=False)
    ds.validate_candidate(20, ds.read_validation_episode(20))
    times = table["timestamp"].to_pylist()
    times[5] = times[4]
    table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp", pa.array(times))
    pq.write_table(table, path)
    for check in (
        lambda: ds.read_sample(20, video=False),
        lambda: ds.validate_candidate(20, ds.read_validation_episode(20)),
    ):
        with pytest.raises(ValueError, match="Non-contiguous"):
            check()


@pytest.mark.parametrize("column", ["mask_state", "mask_action"])
def test_validation_rejects_scalar_feature_masks(long_root, column):
    path = long_root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index(column), column, pa.array([1] * len(table)))
    pq.write_table(table, path)
    ds = action_dataset(long_root, episodes=[7])
    data = ds.read_validation_episode(0)
    for check in (lambda: ds.read_sample(0, video=False), lambda: ds.validate_candidate(0, data)):
        with pytest.raises(ValueError, match=r"expected a \[frames, features\] mask"):
            check()


@pytest.mark.parametrize("error_type", [ValueError, OSError])
def test_validation_logs_and_skips_one_failed_candidate(long_root, monkeypatch, caplog, error_type):
    import veomni.data.causal_cosmos3.datasets.validation as validation

    ds = action_dataset(long_root, episodes=[7])
    expected = build_validation_indices(ds)
    original = ds.validate_candidate

    def validate(index, data):
        if index == 5:
            raise error_type("bad mask_state")
        original(index, data)

    monkeypatch.setattr(ds, "validate_candidate", validate)
    monkeypatch.setattr(validation.logger, "handlers", [caplog.handler])
    assert build_validation_indices(ds) == [(subset, i) for subset, i in expected if i != 5]
    message = caplog.text
    for value in (
        str(long_root),
        ds.plan_read_window(5).data_path,
        "episode=7",
        "candidate=5",
        "anchor=5",
        "bad mask_state",
        error_type.__name__,
    ):
        assert value in message
    assert ds.state_dict() == {"rng": None}


def test_validation_episode_read_errors_propagate(long_root, monkeypatch):
    ds = action_dataset(long_root)

    def read(index):
        raise OSError("unreadable parquet")

    monkeypatch.setattr(ds, "read_validation_episode", read)
    with pytest.raises(OSError, match="unreadable parquet"):
        build_validation_indices(ds)


@pytest.mark.parametrize("failures", [1, 31])
def test_frame_getitem_silently_skips_empty_candidates(long_root, monkeypatch, caplog, failures):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame_dataset

    ds = action_dataset(long_root)
    monkeypatch.setattr(type(ds), "__len__", lambda self: failures + 1)
    monkeypatch.setattr(ds, "locate", lambda index: (0, index))
    monkeypatch.setattr(frame_dataset.logger, "handlers", [caplog.handler])
    attempts = []
    sample = {"valid": True}

    def make_sample(index):
        attempts.append(index)
        if len(attempts) <= failures:
            raise EmptyTemporalSampleError("No complete video block")
        return sample

    monkeypatch.setattr(ds, "make_sample", make_sample)
    assert ds[0] is sample
    assert attempts[0] == 0 and sorted(attempts) == list(range(failures + 1))
    assert not caplog.records


def test_frame_getitem_logs_other_errors_and_resamples(long_root, monkeypatch, caplog):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame_dataset

    ds = action_dataset(long_root)
    monkeypatch.setattr(frame_dataset.logger, "handlers", [caplog.handler])
    attempts = []
    sample = {"valid": True}
    last = len(ds) - 1
    row, anchor = ds.locate(last)

    def make_sample(index):
        attempts.append(index)
        if index == last:
            raise OSError("bad payload")
        return sample

    monkeypatch.setattr(ds, "make_sample", make_sample)
    assert ds[last] is sample
    assert len(attempts) == 2 and attempts[0] == last and 0 <= attempts[1] < last
    for value in (
        str(ds.root),
        f"episode={ds.episodes['episode_index'][row]}",
        f"t={anchor}",
        f"index={last}",
        "bad payload",
    ):
        assert value in caplog.text


@pytest.mark.parametrize("error_type", [EmptyTemporalSampleError, ValueError])
@pytest.mark.parametrize("count", [1, 7, 32, 33, 1501])
def test_frame_getitem_stops_after_all_candidates_fail(long_root, monkeypatch, caplog, error_type, count):
    import veomni.data.causal_cosmos3.datasets.frame_dataset as frame_dataset

    ds = action_dataset(long_root)
    monkeypatch.setattr(type(ds), "__len__", lambda self: count)
    monkeypatch.setattr(ds, "locate", lambda index: (0, index))
    monkeypatch.setattr(frame_dataset.logger, "handlers", [caplog.handler])
    attempts = []

    def make_sample(index):
        attempts.append(index)
        raise error_type("invalid candidate")

    monkeypatch.setattr(ds, "make_sample", make_sample)
    with pytest.raises(RuntimeError, match="No valid sample") as error:
        ds[5]
    assert attempts[0] == 5 % count
    assert len(attempts) == len(set(attempts)) == min(count, 32)
    assert all(0 <= i < count for i in attempts)
    assert str(ds.root) in str(error.value)
    if error_type is EmptyTemporalSampleError:
        assert not caplog.records


@pytest.mark.parametrize("stage", ["action", "video"])
def test_subtask_single_crosses_subtasks_in_training_and_validation(long_root, stage):
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    path = long_root / "data/chunk-000/file-000.parquet"
    count = pq.read_metadata(path).num_rows
    rewrite_labels(long_root, [0] * 20 + [1] * 105 + [-1] * 16 + [1] * (count - 141))
    options = dict(episodes=[7], candidates=FrameCandidateConfig(max_blocks=4))
    if stage == "action":
        factory = action_dataset
        options["geometry"] = Geometry(actions_per_block=16, video_stride=2, temporal_compression=1)
    else:
        factory = video_dataset
        options.update(video_stride=2, temporal_compression=1, latent_block_size=8)
    ds = factory(long_root, subtask_mode="subtask_single", **options)
    task_ds = factory(long_root, subtask_mode="task", **options)
    # The tail anchor is -1 and the preceding block starts with subtask 1.
    # Task-only expansion must still reach the earlier complete blocks.
    sample = ds.read_sample(140)
    expected = task_ds.read_sample(140)
    assert sample["video_frame_indices"] == expected["video_frame_indices"] == list(range(76, 141, 2))
    assert sample["anchor_labels"]["subtask_index"] == -1
    assert sample["caption"] == "second" and sample["subtask_index"] == 1
    assert [i for _, i in build_validation_indices(ds)] == [i for _, i in build_validation_indices(task_ds)]


class SamplingCandidates(torch.utils.data.Dataset):
    """Small identifiable candidates for checking actual worker sampling streams."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        worker = torch.utils.data.get_worker_info()
        return dict(candidate_index=index, token_length=1, worker_id=worker.id if worker else -1)

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass


@pytest.mark.parametrize("workers", [0, 2])
def test_weighted_fixed_packs_preserve_rank_and_worker_streams(monkeypatch, workers):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    from veomni.data.causal_cosmos3.datasets.dataset import StatefulConcatDataset, UniformSource
    from veomni.data.dataset import WeightedMultiSourceDataset

    rank_sequences = []
    for rank in range(2):
        state = SimpleNamespace(dp_rank=rank, dp_size=2, sp_size=1)
        monkeypatch.setattr(pipeline, "get_parallel_state", lambda state=state: state)
        monkeypatch.setattr("veomni.data.dataset.get_parallel_state", lambda state=state: state)
        dataset = WeightedMultiSourceDataset(
            [
                UniformSource(StatefulConcatDataset([SamplingCandidates(size)]), i + 5, rank)
                for i, size in enumerate((10, 100))
            ],
            weights=[1, 1],
            seed=13,
            upstream_sharded=True,
            source_names=["ego", "robot"],
            stopping_strategy="never_exhausted",
            sample_token_len_fn=pipeline.token_length,
        )
        loader = build_fixed_sample_dataloader(
            dataset,
            4,
            2,
            collate_fn=collate_action_pack,
            num_workers=workers,
            pin_memory=False,
            prefetch_factor=2 if workers else None,
            persistent_workers=workers > 0,
        )
        with pytest.raises(TypeError):
            len(loader)
        iterator = iter(loader)
        steps = list(islice(iterator, 20))
        assert all(len(step) == 2 and all(len(pack["samples"]) == 4 for pack in step) for step in steps)
        sequence = [
            (s["ds_idx"], s["candidate_index"], s["worker_id"])
            for step in steps
            for pack in step
            for s in pack["samples"]
        ]
        assert {s[2] for s in sequence} == (set(range(workers)) if workers else {-1})
        assert next(iterator)  # The weighted stream continues beyond the caller's step budget.
        rank_sequences.append(sequence)
        del iterator
        del loader
    assert rank_sequences[0] != rank_sequences[1]


@pytest.mark.parametrize("stage", ["action", "video"])
def test_weighted_fixed_pack_factory_reads_real_frame_candidates(long_root, monkeypatch, stage):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    state = SimpleNamespace(dp_rank=0, dp_size=1, sp_size=1)
    monkeypatch.setattr(pipeline, "get_parallel_state", lambda state=state: state)
    monkeypatch.setattr("veomni.data.dataset.get_parallel_state", lambda state=state: state)
    cfg = config(long_root)
    cfg.update(sampling="source_weighted", stage=stage, samples_per_pack=3, grad_accum_iter=2)
    cfg["sample"]["full_history"] = True
    if stage == "action":
        cfg["sources"][0]["statistics"] = block_statistics()
        cfg["sample"]["mode"] = "policy"
    # No token budget or train_steps is needed for this infinite, caller-bounded helper.
    loader = build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack)
    for step in islice(loader, 3):
        assert len(step) == 2
        assert all(len(pack["samples"]) == 3 for pack in step)
        assert all(("action" in s) == (stage == "action") for pack in step for s in pack["samples"])


@pytest.fixture
def window_index(long_root):
    path = "meta/unified_train_index.jsonl"
    (long_root / path).write_text(
        '{"episode_index":99,"window":[5,46]}\n'
        '{"episode_index":30,"window":[0,1]}\n'
        '{"episode_index":7,"window":[11,120]}\n'
    )
    return path


@pytest.mark.parametrize("offset", [None, 0, 1, -2, 3])
def test_windowed_anchors_and_validation_use_original_rows(long_root, window_index, offset, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    options = dict(episode_window_index=window_index, candidates=FrameCandidateConfig(max_blocks=4, anchor_stride=4))
    if offset is None:
        ds = video_dataset(long_root, **options)
    else:
        columns = ActionColumns(target="state_unified", target_mask="mask_state", target_offset=offset)
        ds = action_dataset(long_root, columns=columns, **options)
    assert [ds.locate(i) for i in range(len(ds))] == [(0, t) for t in range(11, 120, 4)] + [
        (2, t) for t in range(5, 46, 4)
    ]
    assert ds.anchor_stops.tolist() == [120, 46]
    assert "window_start" not in ds.episodes and "window_stop" not in ds.episodes
    (long_root / window_index).unlink()  # No JSONL I/O during sampling or validation.
    original = reader.read_rows
    calls = []

    def bounded_read(path, start, stop, columns):
        assert 11 <= start < stop <= 120 or 147 <= start < stop <= 188
        calls.append((start, stop))
        return original(path, start, stop, columns)

    monkeypatch.setattr(reader, "read_rows", bounded_read)
    valid = []
    for index in range(len(ds)):
        try:
            sample = ds.read_sample(index)
        except EmptyTemporalSampleError:
            continue
        valid.append((ds, index))
        w = sample["window"]
        lo, hi, base = (11, 120, 0) if w.episode == 7 else (5, 46, 142)
        first, last = w.anchor - w.past, w.anchor + w.future
        assert lo <= first <= w.anchor <= last < hi
        assert w.row_start == base
        np.testing.assert_array_equal(sample["video_frame_indices"], np.arange(first, last + 1, w.video_stride))
        np.testing.assert_allclose(sample["timestamps"], np.arange(first, last + 1) / 30)
        if offset is not None:
            assert lo <= first + offset <= last - 1 + offset < hi
            np.testing.assert_array_equal(sample["state"][:, 0], (base + np.arange(first, last + 1)) * 55)
            np.testing.assert_array_equal(sample["action"][:, 0], (base + np.arange(first, last) + offset) * 55)
    assert valid and len(calls) == len(ds)
    if offset in (None, 0, 1):
        assert valid[0][1] == 0 and valid[-1][1] == len(ds) - 1
    assert len(ds.read_validation_episode(0)["timestamp"]) == 109
    assert len(ds.read_validation_episode(len(ds) - 1)["timestamp"]) == 41
    assert build_validation_indices(ds) == valid


@pytest.mark.parametrize("stage", ["action", "video"])
def test_missing_window_index_keeps_selected_episodes_in_split_and_dataset(long_root, stage):
    cfg = config(long_root)
    cfg["stage"] = stage
    cfg["validation"] = dict(split_ratio=0.5, seed=42)
    source = cfg["sources"][0]
    source.update(episodes=[7, 99], statistics=block_statistics())
    _, _, expected = split_dataset_config(cfg)
    source["episode_window_index"] = "meta/unified_train_index.jsonl"
    train, validation, manifest = split_dataset_config(cfg)
    assert manifest == expected
    for part in (train, validation):
        ds = dataset_subsets(build_dataset(part, tokenize))[0]
        assert ds.anchor_stops is None
        window = ds.plan_read_window(0)
        assert [window.episode] == part["sources"][0]["episodes"][str(long_root)]
        assert window.anchor == window.window_start == 0
        assert window.window_stop == window.length == len(ds.read_validation_episode(0)["timestamp"])


@pytest.mark.parametrize("stage", ["action", "video"])
def test_partial_window_index_preserves_selection_and_split_ranges(long_root, stage):
    index = "meta/unified_train_index.jsonl"
    (long_root / index).write_text('{"episode_index":7,"window":[11,120]}\n')
    cfg = config(long_root)
    cfg["stage"] = stage
    cfg["validation"] = dict(split_ratio=0.5, seed=42)
    source = cfg["sources"][0]
    source.update(episodes=[7, 99], episode_window_index=index, statistics=block_statistics())
    train, validation, manifest = split_dataset_config(cfg)
    assert manifest["roots"][0]["eligible_episodes"] == [7, 99]
    for part in (train, validation):
        ds = dataset_subsets(build_dataset(part, tokenize))[0]
        sample = ds.read_sample(0)
        window = sample["window"]
        lo, hi = {7: (11, 120), 99: (0, 51)}[window.episode]
        assert (window.window_start, window.window_stop) == (lo, hi)
        assert sample["video_frame_indices"][0] == lo
        assert len(ds.read_validation_episode(0)["timestamp"]) == hi - lo
        assert len(ds) == len(range(lo, hi, 32))

    source["episodes"] = [99]
    ds = dataset_subsets(build_dataset(cfg, tokenize))[0]
    assert ds.episode_rows.tolist() == [2]
    assert ds.locate(0) == (2, 0)


@pytest.mark.parametrize("stage", ["action", "video"])
def test_clipped_windows_filter_empty_episodes_and_keep_original_frames(long_root, stage):
    index = "meta/unified_train_index.jsonl"
    (long_root / index).write_text(
        '{"episode_index":7,"window":[100,200]}\n'
        '{"episode_index":30,"window":[0,1]}\n'
        '{"episode_index":99,"window":[40,10]}\n'
    )
    cfg = config(long_root)
    cfg["stage"] = stage
    cfg["sources"][0].update(episode_window_index=index, statistics=block_statistics())
    ds = dataset_subsets(build_dataset(cfg, tokenize))[0]
    assert ds.episode_rows.tolist() == [0]
    assert [ds.locate(i) for i in range(len(ds))] == [(0, 100), (0, 132)]
    assert len(ds.read_validation_episode(0)["timestamp"]) == 41
    for i in range(len(ds)):
        frames = ds.read_sample(i)["video_frame_indices"]
        assert 100 <= frames[0] < frames[-1] < 141


@pytest.mark.parametrize("stage", ["action", "video"])
def test_windowed_split_uses_geometry_before_partition(long_root, window_index, stage):
    cfg = config(long_root)
    cfg["stage"] = stage
    cfg["validation"] = dict(split_ratio=0.5, seed=42)
    source = cfg["sources"][0]
    source.update(episode_window_index=window_index, statistics=block_statistics())
    train, validation, manifest = split_dataset_config(cfg)
    assert manifest["roots"][0]["excluded_episodes"] == [30]
    subsets = [dataset_subsets(build_dataset(part, tokenize))[0] for part in (train, validation)]
    assert sorted(ds.anchor_starts.item() for ds in subsets) == [5, 11]
    # Clipping at frame 51 leaves one frame less than the required 34 (action) or 17 (video).
    (long_root / window_index).write_text(
        json.dumps(dict(episode_index=99, window=[18 if stage == "action" else 35, 100])) + "\n"
        '{"episode_index":7,"window":[11,120]}\n'
    )
    source["episodes"] = [7, 99]
    if stage == "action":
        source["columns"] = dict(target="state_unified", target_mask="mask_state", target_offset=2)
    assert dataset_subsets(build_dataset(cfg, tokenize))[0].episode_rows.tolist() == [0]
    with pytest.raises(ValueError, match="two eligible episodes"):
        split_dataset_config(cfg)
