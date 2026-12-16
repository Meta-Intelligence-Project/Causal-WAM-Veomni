"""Local reader semantics and resource bounds, independent of accelerator kernels."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.data.causal_cosmos3 import ActionColumns, Geometry, plan_window, read_metadata, read_rows, read_window
from veomni.data.causal_cosmos3.readers.video import decode_into


def plan(root, episode, *args, **kwargs):
    info, episodes = read_metadata(root)
    i = int(np.flatnonzero(episodes["episode_index"] == episode)[0])
    ep = {k: v[i].item() for k, v in episodes.items()}
    return plan_window(root, episode, *args, info=info, ep=ep, **kwargs)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "meta/episodes/chunk-000").mkdir(parents=True)
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    info = dict(
        codebase_version="v3.0",
        fps=30,
        data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        video_path="videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        features={
            key: dict(dtype="float32", shape=[2])
            for key in ["state_unified", "action_unified", "mask_state", "mask_action"]
        },
    )
    (tmp_path / "meta/info.json").write_text(json.dumps(info))
    ep = pa.table(
        dict(
            episode_index=[42, 99],
            dataset_from_index=[100, 109],
            dataset_to_index=[109, 118],
            **{"data/chunk_index": [0, 0], "data/file_index": [0, 0]},
        )
    )
    pq.write_table(ep, tmp_path / "meta/episodes/chunk-000/file-000.parquet", row_group_size=1)
    state = np.arange(36, dtype=np.float32).reshape(18, 2)

    def vec(x):
        return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), 2)

    table = pa.table(
        dict(
            state_unified=vec(state),
            action_unified=vec(state + 1000),
            mask_state=vec(np.ones_like(state)),
            mask_action=vec(np.tile([1.0, 0.0], (18, 1)).astype(np.float32)),
            timestamp=np.tile(np.arange(9) / 30, 2),
            task_index=np.repeat([0, 1], 9),
        )
    )
    pq.write_table(table, tmp_path / "data/chunk-000/file-000.parquet", row_group_size=3)
    return tmp_path


@pytest.mark.parametrize(
    "columns,error",
    [
        (dict(target_offset=1), "requires target to be the state column"),
        (dict(target_offset=-1), "requires target to be the state column"),
        (dict(target_offset=True), "must be an integer"),
        (dict(target_offset=0.5), "must be an integer"),
        (dict(target="state_unified", target_offset=1), "must use state_mask"),
        (dict(target="state_unified", target_offset=0), "must use state_mask"),
    ],
)
def test_action_columns_reject_invalid_source_offset_and_mask(columns, error):
    with pytest.raises(ValueError, match=error):
        ActionColumns(**columns)


@pytest.mark.parametrize(
    "from_state,offset,start,real",
    [(False, 0, 2, 6), (True, 0, 2, 6), (True, 1, 2, 6), (True, -2, 2, 6), (True, 2, 2, 5)],
)
@pytest.mark.parametrize("max_actions", [3, 8])
def test_shift_padding_and_noncontiguous_episode_ids(root, from_state, offset, start, real, max_actions):
    columns = ActionColumns(
        target="state_unified" if from_state else "action_unified",
        target_mask="mask_state" if from_state else "mask_action",
        target_offset=offset,
    )
    window = plan(root, 99, start, max_actions, block_size=4, video_stride=1, columns=columns)
    result = read_window(window, video=False)
    real = min(real, max_actions)
    assert window.real_actions == real
    expected = torch.arange(36, dtype=torch.float32).reshape(18, 2)
    assert torch.equal(result["state"][: real + 1], expected[9 + start : 9 + start + real + 1])
    expected_target = expected[9 + start + offset : 9 + start + offset + real] + (0 if from_state else 1000)
    assert torch.equal(result["action"][:real], expected_target)
    assert torch.equal(result["action"][real:], result["action"][real - 1 : real].expand(window.actions - real, 2))
    assert torch.equal(result["state"][real + 1 :], result["state"][real : real + 1].expand(window.actions - real, 2))
    assert result["action_mask"].tolist() == [True, from_state]
    assert result["timestamps"].dtype == torch.float64


@pytest.mark.parametrize("frame", [False, True], ids=["window", "frame"])
@pytest.mark.parametrize(
    "case,tolerance_s,accepted",
    [
        ("float32", None, True),
        ("jitter", None, True),
        ("large_gap", None, False),
        ("duplicate", None, False),
        ("backward", None, False),
        ("nan", None, False),
        ("inf", None, False),
        ("float32", 1e-4, True),
        ("float32", 1e-5, False),
        ("jitter", 5e-4, True),
        ("jitter", 1e-4, False),
        ("missing_frame", 1e-4, False),
        ("duplicate", 1e-4, False),
        ("nan", 1e-4, False),
        ("inf", 1e-4, False),
    ],
)
def test_source_timestamps_use_configured_tolerance(root, frame, case, tolerance_s, accepted):
    from veomni.data.causal_cosmos3.readers.lerobot import plan_frame_window, read_frame_window

    # Normal 30 FPS timestamps around frame 9072 lose precision when stored as float32.
    times = np.arange(9072, 9081, dtype=np.float64) / 30
    if case == "float32":
        times = times.astype(np.float32)
    elif case == "jitter":
        times[4] += 2e-4
    elif case == "missing_frame":
        times[4:] += 1 / 30
    elif case == "large_gap":
        times[4:] += 2 / 30
    elif case == "backward":
        times[4] = times[3] - 1 / 30
    elif case == "duplicate":
        times[4] = times[3]
    else:
        times[4] = float(case)
    path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp", pa.array(np.tile(times, 2)))
    pq.write_table(table, path, row_group_size=3)
    if frame:
        info, episodes = read_metadata(root)
        ep = {name: values[0].item() for name, values in episodes.items()}
        window = plan_frame_window(root, 42, 0, info=info, ep=ep, columns=ActionColumns(), video_stride=1)
        window = replace(window, future=8)
        read = read_frame_window
    else:
        window = plan(root, 42, 0, 8, block_size=4, video_stride=1)
        read = read_window
    if accepted:
        sample = read(window, video=False, tolerance_s=tolerance_s)
        np.testing.assert_array_equal(sample["timestamps"].numpy(), times.astype(np.float64))
    else:
        with pytest.raises(ValueError, match="Non-contiguous source timestamps"):
            read(window, video=False, tolerance_s=tolerance_s)


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("tolerance_s", [None, 0.002])
def test_video_matching_uses_same_fps_tolerance(root, monkeypatch, fps, tolerance_s):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    window = replace(
        plan(root, 42, 0, 8, block_size=4, video_stride=1),
        fps=fps,
        height=2,
        width=2,
        cameras=(SimpleNamespace(key="cam", top=0, left=0, height=2, width=2),),
        video_paths=("unused.mp4",),
        video_offsets=(0.0,),
    )
    tolerances = []

    def decode(path, queries, output, *, tolerance_s, threads):
        tolerances.append(tolerance_s)

    monkeypatch.setattr(reader, "decode_into", decode)
    reader.decode_window_video(window, [0.0], tolerance_s=tolerance_s)
    assert tolerances == [1 / fps if tolerance_s is None else tolerance_s]


def test_state_target_offset_once_and_independent_outputs(root):
    window = plan(
        root,
        42,
        0,
        4,
        block_size=4,
        video_stride=1,
        columns=ActionColumns(target="state_unified", target_mask="mask_state", target_offset=1),
    )
    first = read_window(window, video=False)
    assert torch.equal(first["action"], first["state"][1:])
    first["state"].fill_(-999)
    second = read_window(window, video=False)
    assert second["state"][0, 0] == 0
    assert first["action"][0, 0] == 2


def test_video_only_window_projects_timestamps_and_task_without_action_schema(root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"] = {}
    info_path.write_text(json.dumps(info))
    data_path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data_path, columns=["timestamp", "task_index"])
    pq.write_table(table, data_path, row_group_size=3)
    read = reader.read_rows
    requested = []

    def capture(path, start, stop, columns):
        requested.append((start, stop, columns))
        return read(path, start, stop, columns)

    monkeypatch.setattr(reader, "read_rows", capture)
    window = plan(root, 99, 2, 3, columns=None, block_size=4, video_stride=2)
    sample = read_window(window, video=False)
    assert requested == [(11, 15, ["timestamp", "task_index"])]
    assert window.columns is window.action_width is window.state_width is None
    assert (window.real_intervals, window.intervals, window.video_frames) == (3, 4, 3)
    assert set(sample) == {"timestamps", "task_index", "window"}
    assert sample["task_index"] == 1
    torch.testing.assert_close(sample["timestamps"], torch.arange(2, 7, dtype=torch.float64) / 30)


def test_row_group_pruning_crossing_and_repeated_reads(root):
    path = root / "data/chunk-000/file-000.parquet"
    expected = np.arange(36, dtype=np.float32).reshape(18, 2)
    for start, stop in [(1, 3), (2, 5), (8, 17), (0, 18)]:
        out = read_rows(path, start, stop, ["state_unified"])["state_unified"]
        np.testing.assert_array_equal(out, expected[start:stop])
        assert out.flags.owndata


def test_array_list_column_slice(root):
    p = root / "variable.parquet"
    pq.write_table(pa.table(dict(x=pa.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))), p, row_group_size=2)
    result = read_rows(p, 1, 3, ["x"])["x"]
    np.testing.assert_array_equal(result, [[3.0, 4.0], [5.0, 6.0]])


def test_video_nearest_pts_padding_and_canvas(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "sample.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = 32
        stream.height = 24
        stream.pix_fmt = "yuv420p"
        for i in range(12):
            pixels = np.full((24, 32, 3), i * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    queries = np.array([0, 2 / 30, 7 / 30, 11 / 30, 11 / 30], dtype=np.float64)
    canvas = np.zeros((3, len(queries), 30, 40), dtype=np.uint8)
    region = canvas[:, :, 3:15, 4:20]
    decode_into(path, queries, region)
    from av.video.reformatter import Interpolation

    with av.open(str(path)) as container:
        frames = list(container.decode(video=0))
        pts = np.array([float(f.pts * f.time_base) for f in frames])
        expected = np.stack(
            [
                frames[int(np.argmin(abs(pts - q)))]
                .reformat(width=16, height=12, format="rgb24", interpolation=Interpolation.BICUBIC)
                .to_ndarray()
                for q in queries
            ]
        ).transpose(3, 0, 1, 2)
    np.testing.assert_array_equal(region, expected)
    assert not canvas[:, :, :3].any()
    np.testing.assert_array_equal(region[:, -1], region[:, -2])
    with pytest.raises(ValueError, match="tolerance"):
        decode_into(path, [1.0], np.empty((3, 1, 12, 16), dtype=np.uint8))


def test_token_budget_uses_padded_lengths(root):
    w = plan(root, 42, 0, 32)
    w = replace(w, height=720, width=640)
    assert w.actions == 32 and w.real_actions == 8
    assert sum(Geometry().token_layout(w.actions, w.height, w.width, 10).values()) == 10 + 2 * 3 * 23 * 20 + 32 + 1


def test_explicit_file_offsets_and_window_limit(root):
    meta_path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(meta_path).append_column("data/file_from_offset", pa.array([0, 9]))
    pq.write_table(table, meta_path, row_group_size=1)
    window = plan(root, 99, 2, 4, block_size=4, video_stride=1)
    assert window.row_start == 11
    assert read_window(window, video=False)["state"][0, 0] == 22


def test_segment_preserves_unaligned_length_when_padding_disabled(root):
    window = plan(root, 42, 1, 5, pad_to_block=False)
    sample = read_window(window, video=False)
    assert window.actions == window.real_actions == 5
    assert sample["state"].shape == (6, 2)
    assert sample["action"].shape == (5, 2)
    assert window.video_frames == 2


def test_optional_null_metadata_falls_back(root):
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.append_column("source_fps", pa.array([25.0, None]))
    table = table.append_column("data/file_from_offset", pa.array([0, None], type=pa.int64()))
    pq.write_table(table, path)
    _, episodes = read_metadata(root)
    assert episodes["source_fps"][0] == 25 and np.isnan(episodes["source_fps"][1])
    assert episodes["data/file_from_offset"].tolist() == [0, 9]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_missing_episode_window_index_warns_and_keeps_full_metadata(root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    warnings = []
    monkeypatch.setattr(reader.logger, "warning_rank0", warnings.append)
    _, expected = read_metadata(root)
    assert not warnings
    index = "meta/unified_train_index.jsonl"
    _, actual = read_metadata(root, episode_window_index=index, selected_episodes=[99])
    np.testing.assert_equal(actual, expected)
    assert len(warnings) == 1 and str(root / index) in warnings[0]
    (root / index).mkdir()
    with pytest.raises(IsADirectoryError):
        read_metadata(root, episode_window_index=index)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_episode_window_index_joins_selected_ids_without_changing_storage(root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    warnings = []
    monkeypatch.setattr(reader.logger, "warning_rank0", warnings.append)
    index = "meta/unified_train_index.jsonl"
    (root / index).write_text('{"episode_index":99,"window":[2,9],"views":[]}\n')
    _, ep = read_metadata(root, episode_window_index=index, selected_episodes=[99])
    assert not warnings
    np.testing.assert_array_equal(ep["window_start"], [0, 2])
    np.testing.assert_array_equal(ep["window_stop"], [9, 9])
    np.testing.assert_array_equal(ep["data/file_from_offset"], [0, 9])
    np.testing.assert_array_equal(ep["dataset_from_index"], [100, 109])
    assert "window_start" not in read_metadata(root)[1]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("partial", [True, False])
def test_episode_window_index_falls_back_only_for_missing_records(root, monkeypatch, partial):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    warnings = []
    monkeypatch.setattr(reader.logger, "warning_rank0", warnings.append)
    index = "meta/unified_train_index.jsonl"
    (root / index).write_text(
        '{"episode_index":42,"window":[-1,6]}\n{"episode_index":88,"window":[0,3]}\n' if partial else ""
    )
    _, ep = read_metadata(root, episode_window_index=index, selected_episodes=[42, 99])
    np.testing.assert_array_equal(ep["window_start"], [0, 0])
    np.testing.assert_array_equal(ep["window_stop"], [6 if partial else 9, 9])
    missing = 1 if partial else 2
    assert len(warnings) == 1 and f"{root / index}: {missing} selected episodes missing windows" in warnings[0]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "window,expected",
    [
        ([-1, 6], (0, 6)),
        ([1, 10], (1, 9)),
        ([-2, 10], (0, 9)),
        ([-4, -2], (0, 0)),
        ([10, 12], (9, 9)),
        ([3, 3], (3, 3)),
        ([4, 3], (4, 4)),
    ],
)
def test_episode_window_index_clips_to_episode(root, window, expected):
    index = "meta/unified_train_index.jsonl"
    (root / index).write_text(json.dumps(dict(episode_index=42, window=window)))
    _, ep = read_metadata(root, episode_window_index=index, selected_episodes=[42])
    assert (ep["window_start"][0], ep["window_stop"][0]) == expected
    assert (ep["window_start"][1], ep["window_stop"][1]) == (0, 9)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_episode_window_index_rejects_duplicate_after_clipping(root):
    index = "meta/unified_train_index.jsonl"
    (root / index).write_text('{"episode_index":42,"window":[-1,0]}\n' * 2)
    with pytest.raises(ValueError, match="unified_train_index.jsonl:2: duplicate window"):
        read_metadata(root, episode_window_index=index, selected_episodes=[42])
