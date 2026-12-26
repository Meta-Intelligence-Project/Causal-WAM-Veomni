"""Native action semantics, greedy packing and fixed-topology state restore."""

import copy
import json
from collections import Counter
from contextlib import nullcontext
from functools import partial
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tasks.train_causal_cosmos3 import configure_gradient_accumulation
from veomni.arguments.arguments_types import DataloaderConfig
from veomni.data.causal_cosmos3 import (
    ActionDataset,
    ActionProcessor,
    ActionTemplate55,
    CandidateConfig,
    LeRobotDataset,
    VideoDataset,
    build_action_dataloader,
    collate_action_pack,
    load_dataset_config,
)
from veomni.data.causal_cosmos3.datasets.dataset import segment_windows
from veomni.data.causal_cosmos3.datasets.frame_dataset import (
    ActionFrameDataset,
    FrameCandidateConfig,
    VideoFrameDataset,
)
from veomni.data.causal_cosmos3.datasets.pipeline import ActionBatchingStrategy, build_dataset, resolve_source_roots
from veomni.data.causal_cosmos3.datasets.split import split_dataset_config
from veomni.data.causal_cosmos3.datasets.validation import (
    ValidationDataset,
    build_validation_indices,
    dataset_subsets,
    fingerprint,
    iter_validation_batches,
)
from veomni.data.causal_cosmos3.readers.lerobot import Camera
from veomni.data.causal_cosmos3.transforms.color_jitter import ColorJitterConfig, jitter_video
from veomni.data.causal_cosmos3.transforms.layout import resolve_camera_roles
from veomni.data.causal_cosmos3.transforms.tokenization import (
    add_special_tokens,
    build_prompt_tokenizer,
    tokenize_prompt,
)
from veomni.trainer.base import BaseTrainer
from veomni.trainer.causal_cosmos3 import CausalCosmos3Trainer
from veomni.trainer.dit_trainer import (
    DiTDataArguments,
    DiTModelArguments,
    DiTTrainer,
    DiTTrainingArguments,
    VeOmniDiTArguments,
)


def tokenize(text):
    return [1] + list(text.encode()) + [2]


def statistics():
    mask = [True] * 51 + [False] * 4
    return {name: dict(low=[-100.0] * 55, high=[100.0] * 55, valid=mask) for name in ("state", "action")}


@pytest.fixture(autouse=True)
def inline_dataset_pool(monkeypatch):
    """Keep semantic unit cases local; process-pool round-trip cases restore the real pool."""
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    monkeypatch.setattr(
        pipeline,
        "get_context",
        lambda method: SimpleNamespace(Pool=lambda **kwargs: nullcontext(SimpleNamespace(imap=map))),
    )


@pytest.fixture
def tokenizer_root(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    root = tmp_path / "checkpoint"
    for component in ("transformer", "vae", "text_tokenizer"):
        (root / component).mkdir(parents=True)
    vocab = {token: i for i, token in enumerate(("<unk>", "<|im_end|>", "user", "assistant", "hello", "机器人"))}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",
        chat_template=(
            "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' + eos_token + ' ' }}{% endfor %}"
            "{% if add_generation_prompt %}assistant{% endif %}"
        ),
    )
    tokenizer.save_pretrained(root / "text_tokenizer")
    return root


@pytest.mark.parametrize("prompt,chat_ids", [("", [2, 1, 3]), ("hello", [2, 4, 1, 3]), ("机器人", [2, 5, 1, 3])])
def test_prompt_tokenizer_chat_and_boundaries(tokenizer_root, prompt, chat_ids):
    tokenizer = build_prompt_tokenizer(tokenizer_root / "text_tokenizer")
    assert tokenizer.padding_side == "right"
    assert tokenize_prompt(prompt, tokenizer=tokenizer) == chat_ids + [1, 6]


def test_prompt_tokenizer_truncates_chat_before_boundaries(tokenizer_root):
    tokenizer = build_prompt_tokenizer(tokenizer_root / "text_tokenizer")
    ids = tokenize_prompt("hello " * 5000, tokenizer=tokenizer)
    assert ids == [2] + [4] * 4095 + [1, 6]
    assert len(ids) == 4098


def test_prompt_tokenizer_preserves_special_tokens_and_existing_ids(tokenizer_root):
    tokenizer = build_prompt_tokenizer(tokenizer_root / "text_tokenizer")
    vocab, special = tokenizer.get_vocab(), dict(tokenizer.special_tokens_map)
    _, ids = add_special_tokens(tokenizer)
    assert ids == {"start_of_generation": 6, "end_of_generation": 7}
    assert tokenizer.get_vocab() == vocab
    assert tokenizer.special_tokens_map == special
    assert tokenizer.convert_tokens_to_ids("hello") == 4


@pytest.fixture
def roots(tmp_path, request):
    result = []
    for subset, length in enumerate(getattr(request, "param", (75, 41))):
        root = tmp_path / str(subset)
        (root / "meta/episodes/chunk-000").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        info = dict(
            codebase_version="v3.0",
            fps=30,
            data_path="data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            video_path="videos/{video_key}/{chunk_index}/{file_index}.mp4",
            features={
                key: dict(dtype="float32", shape=[55])
                for key in ("state_unified", "action_unified", "mask_state", "mask_action")
            },
        )
        info["features"]["cam"] = dict(dtype="video", shape=[32, 32, 3], names=["height", "width", "channels"])
        (root / "meta/info.json").write_text(json.dumps(info))
        ep = dict(
            episode_index=[17],
            dataset_from_index=[100],
            dataset_to_index=[100 + length],
            **{
                "data/chunk_index": [0],
                "data/file_index": [0],
                "videos/cam/chunk_index": [0],
                "videos/cam/file_index": [0],
                "videos/cam/from_timestamp": [0.0],
            },
        )
        pq.write_table(pa.table(ep), root / "meta/episodes/chunk-000/file-000.parquet")
        annotations = [
            dict(start_frame=0, end_frame=20, action_text="first"),
            dict(start_frame=20, end_frame=length, action_text="second"),
        ]
        (root / "meta/episodes.jsonl").write_text(
            json.dumps(dict(episode_index=17, source_fps=5 if subset else 25, action_config=annotations)) + "\n"
        )
        pq.write_table(pa.table(dict(task_index=[0], task=["fallback"])), root / "meta/tasks.parquet")
        values = np.zeros((length, 55), dtype=np.float32)
        values[:, 0] = np.arange(length)
        mask = np.zeros_like(values)
        mask[:, 0] = 1

        def vector(x):
            return pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), 55)

        pq.write_table(
            pa.table(
                dict(
                    state_unified=vector(values),
                    action_unified=vector(values + 1),
                    mask_state=vector(mask),
                    mask_action=vector(mask),
                    timestamp=np.arange(length) / 30,
                    task_index=np.zeros(length, dtype=np.int64),
                )
            ),
            root / "data/chunk-000/file-000.parquet",
            row_group_size=11,
        )
        result.append(root)
    return result


def dataset(root, **kwargs):
    return ActionDataset(
        root,
        source="fixture",
        processor=ActionProcessor(statistics()),
        tokenize=tokenize,
        cameras={"head": "cam"},
        viewpoint="ego_view",
        video=False,
        **kwargs,
    )


@pytest.fixture
def video_root(roots):
    root = roots[0]
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"] = {"cam": info["features"]["cam"]}
    info_path.write_text(json.dumps(info))
    data_path = root / "data/chunk-000/file-000.parquet"
    table = pq.read_table(data_path, columns=["timestamp", "task_index"])
    pq.write_table(table, data_path, row_group_size=11)
    return root


def video_dataset(root, **kwargs):
    return VideoDataset(
        root, source="fixture", tokenize=tokenize, cameras={"head": "cam"}, viewpoint="ego_view", **kwargs
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("candidate_mode", ["segmented", "frame_anchor"])
@pytest.mark.parametrize("options", [None, {}, {"brightness": 0.9}, {"enabled": False}, {"enabled": True}])
def test_color_jitter_recipe_reaches_both_datasets(training_yaml, roots, monkeypatch, stage, candidate_mode, options):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args
    from veomni.data.causal_cosmos3.datasets import pipeline

    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(pipeline, "get_parallel_state", lambda: SimpleNamespace(dp_rank=0, sp_size=1))
    recipe = yaml.safe_load(training_yaml.read_text())
    recipe["data"]["stage"] = stage
    recipe["data"]["candidates"] = (
        dict(mode="frame_anchor", max_blocks=4)
        if candidate_mode == "frame_anchor"
        else dict(mode="segmented", max_actions=32)
    )
    if options is not None:
        recipe["data"]["color_jitter"] = options
    training_yaml.write_text(yaml.safe_dump(recipe))
    source = dict(
        name="fixture",
        roots=[str(roots[0])],
        cameras={"head": "cam"},
        viewpoint="ego_view",
        statistics=statistics(),
    )
    source_path = Path(recipe["data"]["train_path"])
    source_path.write_text(yaml.safe_dump(dict(sources=[source])))
    original = source_path.read_text()
    _, assembled = parse_causal_cosmos3_args([str(training_yaml)])
    ds = dataset_subsets(build_dataset(assembled, tokenize))[0]
    assert ds.color_jitter == ColorJitterConfig(**(options or {}))
    assert ds.color_jitter.enabled == bool(options and options.get("enabled", False))
    assert source_path.read_text() == original


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "options",
    [
        {"enabled": "true"},
        {"brightness": -0.1},
        {"contrast": float("nan")},
        {"saturation": float("inf")},
        {"brightness": True},
        {"hue": 0.51},
    ],
)
def test_color_jitter_rejects_bad_config_before_reading(roots, options):
    with pytest.raises(ValueError, match="color_jitter"):
        dataset(roots[0] / "does-not-exist", color_jitter=options)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_color_jitter_fixed_order_rgb_clipping_and_hue():
    camera = Camera("head", 0, 0, 1, 2)
    # Brightness clips red first, then contrast and saturation yield these grays.
    video = torch.tensor([200, 0, 0, 100, 0, 0], dtype=torch.uint8).reshape(3, 1, 1, 2)
    actual = jitter_video(video, [camera], (2.0, 0.5, 0.0, 0.0))
    expected = torch.tensor([87, 107], dtype=torch.uint8).reshape(1, 1, 1, 2).expand_as(video)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    red = torch.tensor([255, 0, 0], dtype=torch.uint8).reshape(3, 1, 1, 1)
    green = jitter_video(red, [Camera("head", 0, 0, 1, 1)], (1.0, 1.0, 1.0, 1 / 3))
    assert green.flatten().tolist() == [0, 255, 0]
    assert jitter_video(video, [camera], (1.0, 1.0, 1.0, 0.0)) is video


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_color_jitter_shares_factors_across_time_views_and_chunks():
    cameras = [Camera("head", 0, 0, 3, 4), Camera("wrist", 4, 1, 3, 4)]
    pattern = torch.arange(36, dtype=torch.uint8).reshape(3, 1, 3, 4) * 5 + 20
    video = torch.zeros(3, 19, 8, 6, dtype=torch.uint8)
    for camera in cameras:
        video[:, :, camera.top : camera.top + 3, camera.left : camera.left + 4] = pattern
    original = video.clone()
    factors = ColorJitterConfig(enabled=True, hue=0.1).sample_factors()
    assert all(0.8 <= factor <= 1.2 for factor in factors[:3]) and -0.1 <= factors[3] <= 0.1
    expected = jitter_video(video, cameras, factors, chunk_size=19)
    for chunk_size in (1, 3, 8):
        torch.testing.assert_close(
            jitter_video(video, cameras, factors, chunk_size=chunk_size), expected, atol=0, rtol=0
        )
    head, wrist = expected[:, :, :3, :4], expected[:, :, 4:7, 1:5]
    torch.testing.assert_close(head, wrist, atol=0, rtol=0)
    torch.testing.assert_close(head, head[:, :1].expand_as(head), atol=0, rtol=0)
    assert expected.dtype == video.dtype and expected.shape == video.shape
    assert not expected[:, :, 3].any() and not expected[:, :, 7].any()
    torch.testing.assert_close(video, original, atol=0, rtol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_color_jitter_contrast_mean_is_per_camera_and_frame():
    cameras = [Camera("head", 0, 0, 2, 2), Camera("wrist", 0, 2, 2, 2)]
    video = torch.empty(3, 2, 2, 4, dtype=torch.uint8)
    video[:, 0, :, :2], video[:, 0, :, 2:] = 40, 180
    video[:, 1, :, :2], video[:, 1, :, 2:] = 80, 120
    # Each constant-gray camera/frame stays at its own mean, never the canvas/video mean.
    actual = jitter_video(video, cameras, (1.0, 0.0, 1.0, 0.0))
    torch.testing.assert_close(actual, video, atol=0, rtol=0)


@pytest.fixture(params=["segmented", "frame_anchor"])
def jitter_dataset(roots, monkeypatch, request):
    from veomni.data.causal_cosmos3.readers import lerobot

    def decode(path, queries, output, **kwargs):
        output[:] = np.array([80, 140, 200], dtype=np.uint8)[:, None, None, None]

    monkeypatch.setattr(lerobot, "decode_into", decode)

    def build(stage, options, *, full_history=False):
        if request.param == "frame_anchor":
            cls = ActionFrameDataset if stage == "action" else VideoFrameDataset
            factory = partial(
                cls,
                source="fixture",
                tokenize=tokenize,
                cameras={"head": "cam"},
                viewpoint="ego_view",
                **({"processor": ActionProcessor(statistics())} if stage == "action" else {}),
            )
            candidates = FrameCandidateConfig()
        else:
            factory = dataset if stage == "action" else video_dataset
            candidates = CandidateConfig(mode="segmented", max_actions=32)
        ds = factory(
            roots[0],
            color_jitter=options,
            seed=73,
            full_history=full_history,
            candidates=candidates,
        )
        ds.video = True
        ds.cameras = (Camera("cam", 0, 0, 32, 32),)
        return ds

    return build


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize(
    "options", [None, {}, {"enabled": False}, dict(enabled=True, brightness=0, contrast=0, saturation=0, hue=0)]
)
def test_color_jitter_disabled_preserves_pixels_and_rng(jitter_dataset, monkeypatch, stage, options):
    monkeypatch.setattr(
        ColorJitterConfig, "sample_factors", lambda self: pytest.fail("Disabled jitter must not sample")
    )
    ds, baseline = jitter_dataset(stage, options), jitter_dataset(stage, None)
    actual, expected = ds[0], baseline[0]
    torch.testing.assert_close(actual["video"], expected["video"], atol=0, rtol=0)
    assert ds.state_dict() == baseline.state_dict()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
def test_color_jitter_sample_preserves_task_history_and_targets(jitter_dataset, monkeypatch, stage):
    draws = iter((0.85, 0.9, 0.95, 1.05, 1.1, 1.15))
    monkeypatch.setattr(
        "veomni.data.causal_cosmos3.transforms.color_jitter.random.uniform", lambda low, high: next(draws)
    )
    ds, baseline = jitter_dataset(stage, {"enabled": True}), jitter_dataset(stage, None)
    actual, raw = ds[0], baseline[0]
    assert not torch.equal(actual["video"], raw["video"])
    for name in raw.keys() - {"video"}:
        if isinstance(raw[name], torch.Tensor):
            torch.testing.assert_close(actual[name], raw[name], atol=0, rtol=0)
        elif isinstance(raw[name], np.ndarray):
            np.testing.assert_array_equal(actual[name], raw[name])
        else:
            assert actual[name] == raw[name]
    assert ds.state_dict()["rng"] == baseline.state_dict()["rng"]
    torch.testing.assert_close(actual["video"], actual["video"][:, :1].expand_as(actual["video"]), atol=0, rtol=0)
    second = ds[0]
    assert not torch.equal(second["video"], actual["video"])


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("initialized", [False, True])
def test_color_jitter_validation_uses_disabled_dataset(roots, jitter_dataset, monkeypatch, stage, initialized):
    add_split_episodes(roots[0], 2)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg.update(stage=stage, color_jitter=dict(enabled=True, brightness=0.3), validation=dict(split_ratio=0.5))
    original = copy.deepcopy(cfg)
    train, evaluation, _ = split_dataset_config(cfg)
    assert cfg == original and train["color_jitter"] == cfg["color_jitter"]
    assert evaluation["color_jitter"] == dict(enabled=False, brightness=0.3)
    ds = jitter_dataset(stage, evaluation["color_jitter"], full_history=True)
    if initialized:
        ds[0]
    monkeypatch.setattr(
        ColorJitterConfig, "sample_factors", lambda self: pytest.fail("Validation must not sample jitter")
    )
    saved = ds.state_dict()
    for batch in iter_validation_batches(ds):
        sample = batch["batch"]["samples"][0]
        expected = torch.tensor([80, 140, 200], dtype=torch.uint8).reshape(3, 1, 1, 1)
        torch.testing.assert_close(sample["video"], expected.expand_as(sample["video"]), atol=0, rtol=0)
    assert ds.state_dict() == saved


PREFIX = "observation.images."


@pytest.mark.parametrize(
    "cameras, expected",
    [
        (
            [f"{PREFIX}cam_high_rgb", f"{PREFIX}cam_left_wrist_rgb", f"{PREFIX}cam_right_wrist_rgb"],
            {
                "head": f"{PREFIX}cam_high_rgb",
                "left": f"{PREFIX}cam_left_wrist_rgb",
                "right": f"{PREFIX}cam_right_wrist_rgb",
            },
        ),
        (
            [
                f"{PREFIX}cam_head_left_rgb",
                f"{PREFIX}cam_head_right_rgb",
                f"{PREFIX}cam_left_wrist_rgb",
                f"{PREFIX}cam_right_wrist_rgb",
            ],
            {
                "head": f"{PREFIX}cam_head_left_rgb",
                "left": f"{PREFIX}cam_left_wrist_rgb",
                "right": f"{PREFIX}cam_right_wrist_rgb",
            },
        ),
        (
            [
                f"{PREFIX}cam_high_rgb",
                f"{PREFIX}cam_back_left_fisheye_rgb",
                f"{PREFIX}cam_back_right_fisheye_rgb",
                f"{PREFIX}cam_high_center_fisheye_rgb",
                f"{PREFIX}cam_high_left_fisheye_rgb",
                f"{PREFIX}cam_high_right_fisheye_rgb",
                f"{PREFIX}cam_left_wrist_rgb",
                f"{PREFIX}cam_right_wrist_rgb",
            ],
            {
                "head": f"{PREFIX}cam_high_rgb",
                "left": f"{PREFIX}cam_left_wrist_rgb",
                "right": f"{PREFIX}cam_right_wrist_rgb",
            },
        ),
        (
            [f"{PREFIX}cam_high_rgb", f"{PREFIX}cam_left_wrist_rgb_rgb", f"{PREFIX}cam_right_wrist_rgb_rgb"],
            {
                "head": f"{PREFIX}cam_high_rgb",
                "left": f"{PREFIX}cam_left_wrist_rgb_rgb",
                "right": f"{PREFIX}cam_right_wrist_rgb_rgb",
            },
        ),
        (
            [f"{PREFIX}cam_high_rgb", f"{PREFIX}color_left_wrist", f"{PREFIX}color_right_wrist"],
            {
                "head": f"{PREFIX}cam_high_rgb",
                "left": f"{PREFIX}color_left_wrist",
                "right": f"{PREFIX}color_right_wrist",
            },
        ),
    ],
)
def test_resolve_camera_roles_selects_openwam_triples(cameras, expected):
    features = {key: dict(dtype="video", shape=[8, 8, 3]) for key in cameras}
    assert resolve_camera_roles(features, None, "concat_view", root="fixture") == expected


def test_resolve_camera_roles_keeps_explicit_mapping():
    features = {f"{PREFIX}{name}": dict(dtype="video", shape=[8, 8, 3]) for name in ("a", "b", "c")}
    cameras = {"head": f"{PREFIX}a", "left": f"{PREFIX}b", "right": f"{PREFIX}c"}
    assert resolve_camera_roles(features, cameras, "concat_view") == cameras


def test_resolve_camera_roles_selects_single_ego_head():
    features = {f"{PREFIX}cam_high_rgb": dict(dtype="video", shape=[8, 8, 3])}
    assert resolve_camera_roles(features, None, "ego_view") == {"head": f"{PREFIX}cam_high_rgb"}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "keys,expected",
    [
        (["cam_high_rgb"], dict(head="cam_high_rgb", left=None, right=None)),
        (["head", "hand_left"], dict(head="head", left="hand_left", right=None)),
        (["head", "hand_right"], dict(head="head", left=None, right="hand_right")),
        (["images.rgb.head", "images.rgb.hand"], dict(head="images.rgb.head", left="images.rgb.hand", right=None)),
        (["ego_view"], dict(head="ego_view", left=None, right=None)),
        (["head_left", "head_right"], dict(head="head_left", left=None, right=None)),
    ],
)
def test_resolve_camera_roles_fills_absent_slots(keys, expected):
    features = {key: dict(dtype="video") for key in keys}
    assert resolve_camera_roles(features, None, "concat_view") == expected


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("keys", [["head", "hand_left", "wrist_left"], ["cam"], ["hand_left", "hand_right"]])
def test_resolve_camera_roles_rejects_ambiguous_or_unknown_roles(keys):
    with pytest.raises(ValueError, match="cannot select head/left/right"):
        resolve_camera_roles({key: dict(dtype="video") for key in keys}, None, "concat_view")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "cameras,error",
    [
        (dict(head=None, left=None, right=None), "head camera cannot be null"),
        (dict(head="head", left=None), "missing camera role 'right'"),
        (dict(head="head", left="None", right=None), "unknown feature"),
        (dict(head="head", left="unknown", right=None), "unknown feature"),
        (dict(head="head", left="state", right=None), "not a video"),
        (dict(head="head", left="head", right=None), "distinct features"),
    ],
)
def test_resolve_camera_roles_rejects_invalid_nullable_mapping(cameras, error):
    features = dict(head=dict(dtype="video"), state=dict(dtype="float32"))
    with pytest.raises(ValueError, match=error):
        resolve_camera_roles(features, cameras, "concat_view")


@pytest.fixture
def multiview_root(roots):
    """Three declared cameras; tests may explicitly disable any wrist."""
    root = roots[0]
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    feature = info["features"].pop("cam")
    for key in ("head", "hand_left", "hand_right"):
        info["features"][key] = feature
    path.write_text(json.dumps(info))
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    table = pq.read_table(path)
    table = table.drop([key for key in table.column_names if key.startswith("videos/")])
    for key, offset in (("head", 0.25), ("hand_left", 1.25), ("hand_right", 2.25)):
        for field, value in (("chunk_index", 0), ("file_index", 0), ("from_timestamp", offset)):
            table = table.append_column(f"videos/{key}/{field}", pa.array([value]))
    pq.write_table(table, path)
    return root


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video", "frame_action", "frame_video"])
@pytest.mark.parametrize("left,right", [(False, False), (True, False), (False, True), (True, True)])
def test_nullable_camera_slots_keep_canvas_prompt_and_validation(multiview_root, monkeypatch, stage, left, right):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3.transforms.layout import VIEW_DESCRIPTION, VIEW_TEXT

    cameras = dict(head="head", left="hand_left" if left else None, right="hand_right" if right else None)
    seen = []

    def decode(path, timestamps, output, **kwargs):
        key = Path(path).parts[-3]
        seen.append(key)
        assert timestamps[0] == {"head": 0.25, "hand_left": 1.25, "hand_right": 2.25}[key]
        output.fill({"head": 13, "hand_left": 31, "hand_right": 79}[key])

    monkeypatch.setattr(reader, "decode_into", decode)
    options = dict(
        source="fixture",
        full_history=True,
        tokenize=tokenize,
        cameras=cameras,
        candidates=CandidateConfig(max_actions=32, use_subtask=False),
    )
    if stage.startswith("frame_"):
        options["candidates"] = FrameCandidateConfig(max_blocks=1)
        options["subtask_mode"] = "task"
    dataset_class = {
        "action": ActionDataset,
        "video": VideoDataset,
        "frame_action": ActionFrameDataset,
        "frame_video": VideoFrameDataset,
    }[stage]
    if stage.endswith("action"):
        options["processor"] = ActionProcessor(statistics())
    ds = dataset_class(multiview_root, **options)
    sample = ds[0]
    window = sample["window"]
    assert ds.roles == cameras  # Explicit null wins even when metadata contains a matching camera.
    assert sample["camera_presence"] == (True, left, right)
    assert sample["video"].shape[-2:] == (384, 256)
    assert len(window.cameras) == len(window.video_paths) == len(window.video_offsets) == 3
    assert [p is not None for p in window.video_paths] == [True, left, right]
    assert seen == [key for key in cameras.values() if key is not None]
    assert sample["video"][:, :, :256].eq(13).all()
    assert sample["video"][:, :, 256:, :128].eq(31 if left else 0).all()
    assert sample["video"][:, :, 256:, 128:].eq(79 if right else 0).all()
    prompt = json.loads(sample["prompt"])
    framing = prompt["cinematography"]["framing"]
    assert prompt["actions"][0]["description"] == "fallback."
    assert framing.count("black padding") >= int(not left) + int(not right)
    assert ("left wrist camera" in framing) == left and ("right wrist camera" in framing) == right
    if not left and not right:
        assert "multiple camera perspectives" not in framing
    if left and right:
        assert framing == VIEW_TEXT["concat_view"] + " " + VIEW_DESCRIPTION["concat_view"]
    assert sample["token_length"] == sum(sample["token_layout"].values())
    evaluated = next(iter_validation_batches(ds, rank=0, world_size=1, seed=73, indices=[(ds, 0)]))
    assert evaluated["weight"] == 1
    assert evaluated["batch"]["samples"][0]["prompt"] == sample["prompt"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("left,right", [(False, False), (True, False), (False, True), (True, True)])
def test_nullable_views_match_training_teacher_initial_npz_and_rollout(
    multiview_root, tmp_path, monkeypatch, left, right
):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from tests.models.diffusers.test_causal_cosmos3_inference import block_fixture
    from veomni.data.causal_cosmos3.readers.observation import (
        read_initial_observation,
        read_npz_observation,
        read_teacher_window,
    )
    from veomni.models.diffusers.causal_cosmos3.inference import offline_runner

    colors = dict(head=13, hand_left=31, hand_right=79)
    monkeypatch.setattr(
        reader, "decode_into", lambda path, timestamps, output, **kwargs: output.fill(colors[Path(path).parts[-3]])
    )
    cameras = dict(head="head", left="hand_left" if left else None, right="hand_right" if right else None)
    source = dict(
        cameras=cameras,
        # LeRobot's actual layout must win over a separately configured NPZ layout.
        npz_cameras=dict(head="head", left="hand_left", right="hand_right"),
        viewpoint="concat_view",
        columns=dict(
            state="action_unified",
            target="action_unified",
            state_mask="mask_action",
            target_mask="mask_action",
            target_offset=1,
        ),
    )
    ds = ActionDataset(
        multiview_root,
        source="fixture",
        tokenize=tokenize,
        processor=ActionProcessor(statistics()),
        columns=reader.ActionColumns(**source["columns"]),
        cameras=cameras,
        candidates=CandidateConfig(max_actions=32, use_subtask=False),
    )
    training = ds.make_sample(0, mode="policy", history=1)
    teacher = read_teacher_window(
        multiview_root,
        17,
        0,
        32,
        source=source,
        processor=ds.processor,
        geometry=ds.geometry,
        tokenize=tokenize,
        task="policy",
    )
    initial = read_initial_observation(
        multiview_root,
        17,
        0,
        32,
        source=source,
        processor=ds.processor,
        geometry=ds.geometry,
    )
    npz_path = tmp_path / "initial.npz"
    np.savez(
        npz_path,
        state=initial.state.numpy(),
        state_mask=initial.state_mask.numpy(),
        action_mask=initial.action_mask.numpy(),
        prompt=initial.caption,
        **{key: np.full((32, 32, 3), colors[key], dtype=np.uint8) for key in cameras.values() if key is not None},
    )
    npz = read_npz_observation(
        npz_path,
        source={**source, "npz_cameras": cameras},
        processor=ds.processor,
        geometry=ds.geometry,
        fps=initial.fps,
        horizon=32,
    )
    assert teacher["prompt"] == training["prompt"]
    torch.testing.assert_close(teacher["video"], training["video"], atol=0, rtol=0)
    for obs in (initial, npz):
        assert obs.camera_presence == (True, left, right)
        torch.testing.assert_close(obs.image, training["video"][:, :1], atol=0, rtol=0)
        pipe, _ = block_fixture(return_video=True)
        pipe.source, pipe.processor = source, ds.processor
        monkeypatch.setattr(offline_runner, "read_initial_observation", lambda *args, obs=obs, **kwargs: obs)
        result = offline_runner.CausalCosmos3OfflineRunner(pipe).rollout(dataset=multiview_root, horizon=32)
        assert result.blocks[0]["structured_prompt"] == training["prompt"]


def test_resolve_camera_roles_validates_explicit_mapping():
    features = {f"{PREFIX}head": dict(dtype="video", shape=[8, 8, 3])}
    with pytest.raises(ValueError, match="missing camera role 'left'"):
        resolve_camera_roles(features, {"head": f"{PREFIX}head"}, "concat_view")


def test_video_dataset_infers_ego_camera(video_root):
    dataset = VideoDataset(video_root, source="fixture", tokenize=tokenize, viewpoint="ego_view")
    assert [camera.key for camera in dataset.cameras] == ["cam"]


def test_episode_window_infers_ego_camera(roots):
    from veomni.data.causal_cosmos3.readers.observation import episode_window
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    _, _, preprocessing = episode_window(
        roots[0], 17, 0, 2, dict(name="fixture", viewpoint="ego_view", resolution="256"), Geometry()
    )
    assert [camera["key"] for camera in preprocessing["camera_rectangles"]] == ["cam"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("source_fps,stride", [(5, 1), (16, 1), (16.01, 2), (30, 2)])
@pytest.mark.parametrize("mode", ["frame_window", "segmented"])
def test_video_dataset_downsampling_padding_and_token_budget(video_root, monkeypatch, source_fps, stride, mode):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    annotation_path = video_root / "meta/episodes.jsonl"
    record = json.loads(annotation_path.read_text())
    record["source_fps"] = source_fps
    annotation_path.write_text(json.dumps(record))
    seen = []

    def decode(path, queries, output, **kwargs):
        seen.extend(queries)
        output[:] = np.rint(queries * 30).astype(np.uint8)[None, :, None, None]

    monkeypatch.setattr(reader, "decode_into", decode)
    ds = video_dataset(video_root, candidates=CandidateConfig(mode=mode, max_actions=17))
    window, _, _ = ds.plan_read_window(0)
    assert window.real_intervals == 17 and window.video_stride == stride
    assert window.columns is window.action_width is window.state_width is None
    sample = ds.make_sample(0, history=3)
    total, latents, valid = (24, 7, 6) if stride == 1 else (32, 5, 3)
    expected_frames = np.minimum(np.arange(0, total + 1, stride), 17)
    np.testing.assert_allclose(seen, expected_frames / 30, rtol=0, atol=1e-7)
    assert sample["video"].shape == (3, total // stride + 1, 256, 256)
    assert sample["video"][0, :, 0, 0].tolist() == expected_frames.tolist()
    assert sample["video"].dtype == torch.uint8 and sample["mode"] == "video"
    assert sample["block_size"] == 2 and sample["history_blocks"] == 3
    assert sample["num_valid_video_latents"] == valid
    assert sample["condition_frame_indexes_vision"] == [0]
    assert sample["token_layout"] == dict(
        text=len(sample["text_token_ids"]), clean_video=latents * 64, target_video=latents * 64
    )
    assert sample["token_length"] == len(sample["text_token_ids"]) + 2 * latents * 64
    assert sample["storage_fps"] == 30 and sample["conditioning_fps"] == source_fps / stride
    assert json.loads(sample["prompt"])["fps"] == source_fps / stride and sample["caption"] == "first"
    assert not {
        "action",
        "state",
        "states",
        "anchors",
        "action_mask",
        "state_mask",
        "real_action_steps",
        "action_valid_steps",
        "template_id",
        "action_frame_ids",
        "state_latent_indexes",
        "conditioning_fps_action",
        "condition_frame_indexes_action",
    }.intersection(sample)
    assert ds.state_dict() == {"rng": None}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_video_dataset_history_replay_and_full_subtasks(video_root, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    monkeypatch.setattr(reader, "decode_into", lambda path, queries, output, **kwargs: output.fill(0))
    ds = video_dataset(video_root, candidates=CandidateConfig(max_actions=-1), seed=73)
    assert ds.windows.tolist() == [[0, 0, 20, 1], [0, 20, 54, 2]]
    assert ds.plan_read_window(0)[0].intervals == 32 and ds.plan_read_window(1)[0].intervals == 64
    first = ds.make_sample(0, history=3)
    assert first["history_blocks"] == 3 and ds.state_dict() == {"rng": None}
    ds.make_sample(0)
    saved = ds.state_dict()
    expected = [ds.make_sample(1)["history_blocks"] for _ in range(8)]
    ds.load_state_dict(saved)
    assert [ds.make_sample(1)["history_blocks"] for _ in range(8)] == expected
    ds.full_history = True
    ds.load_state_dict({"rng": None})
    sample = ds.make_sample(1)
    assert sample["history_blocks"] == 9 and sample["caption"] == "second"
    assert ds.state_dict() == {"rng": None}
    with pytest.raises(ValueError, match="Explicit history"):
        ds.make_sample(0, history=0)
    assert ds.state_dict() == {"rng": None}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_video_and_action_share_video_payload_and_counts(roots, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3 import Geometry

    requested = []
    read = reader.read_rows

    def capture(path, start, stop, columns):
        requested.append(columns)
        return read(path, start, stop, columns)

    monkeypatch.setattr(reader, "read_rows", capture)
    monkeypatch.setattr(reader, "decode_into", lambda path, queries, output, **kwargs: output.fill(7))
    action_ds = dataset(roots[0], candidates=CandidateConfig(max_actions=32), geometry=Geometry(video_stride=2))
    action_ds.video = True
    action = action_ds.make_sample(0, mode="policy", history=3)
    video = video_dataset(roots[0], candidates=CandidateConfig(max_actions=32), latent_block_size=4).make_sample(
        0, history=3
    )
    assert "state_unified" in requested[0] and requested[1] == ["timestamp", "task_index"]
    torch.testing.assert_close(video["video"], action["video"], atol=0, rtol=0)
    assert video["prompt"] == action["prompt"] and video["block_size"] == action["block_size"] == 4
    assert video["num_valid_video_latents"] == action["num_valid_video_latents"]
    assert all(video["token_layout"][key] == action["token_layout"][key] for key in video["token_layout"])
    assert action["token_length"] - video["token_length"] == 32 + 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_video_dataset_decodes_real_video_with_task_fallback(video_root):
    av = pytest.importorskip("av")
    (video_root / "meta/episodes.jsonl").write_text(json.dumps(dict(episode_index=17, source_fps=16)))
    path = video_root / "videos/cam/0/0.mp4"
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for i in range(75):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 3, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    ds = video_dataset(video_root, candidates=CandidateConfig(max_actions=17), full_history=True)
    sample = ds.make_sample(0)
    assert sample["caption"] == "fallback" and sample["conditioning_fps"] == 16
    assert sample["video"].shape == (3, 25, 256, 256) and sample["history_blocks"] == 7
    assert 40 < sample["video"][:, 17].float().mean() < 60
    torch.testing.assert_close(sample["video"][:, 18:], sample["video"][:, 17:18].expand(-1, 7, -1, -1))
    assert ds.state_dict() == {"rng": None}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "mode,maximum,use_subtask,count,intervals,caption",
    [
        ("frame_window", 17, True, 58, 17, "first"),
        ("segmented", 17, True, 6, 17, "first"),
        ("segmented", -1, True, 2, 20, "first"),
        ("frame_window", -1, False, 1, 74, ""),
    ],
)
def test_shared_dataset_indexes_without_action_data(roots, mode, maximum, use_subtask, count, intervals, caption):
    class MetadataDataset(LeRobotDataset):
        def make_sample(self, index):
            ep, start, real, text = self.get_window_metadata(index)
            return dict(episode=ep["episode_index"], start=start, intervals=real, caption=text)

    root = roots[0]
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"] = {"cam": info["features"]["cam"]}
    info_path.write_text(json.dumps(info))
    (root / "data/chunk-000/file-000.parquet").unlink()
    ds = MetadataDataset(
        root,
        source="fixture",
        tokenize=tokenize,
        cameras={"head": "cam"},
        viewpoint="ego_view",
        candidates=CandidateConfig(mode=mode, max_actions=maximum, use_subtask=use_subtask),
    )
    assert ds.tasks == {0: "fallback"} and ds.episodes["source_fps"].tolist() == [25]
    assert ds.windows.shape == (count, 4) and ds.windows.dtype == np.int64
    assert ds[0] == dict(episode=17, start=0, intervals=intervals, caption=caption)
    assert ds[-1] == ds[len(ds) - 1] and ds[-len(ds)] == ds[0]
    assert ds[len(ds)] == []
    with pytest.raises(IndexError):
        ds.make_sample(len(ds))
    assert ds.state_dict() == {"rng": None}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_shared_history_uses_latent_frames_and_restores_rng(roots):
    ds = dataset(roots[0], seed=73, full_history=False, history_range=(1, 32))
    rng = np.random.default_rng(19)
    expected_rng = np.random.default_rng(19)
    assert [ds.select_history(9, rng=rng) for _ in range(16)] == expected_rng.integers(1, 33, size=16).tolist()
    rng_state = copy.deepcopy(rng.bit_generator.state)
    assert ds.select_history(9, explicit=50, rng=rng) == 50  # Explicit history is not clipped to the window.
    assert rng.bit_generator.state == rng_state and ds.state_dict() == {"rng": None}
    assert ds.select_history(9, explicit=3) == 3
    assert ds.state_dict() == {"rng": None}
    for invalid in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="Explicit history"):
            ds.select_history(9, explicit=invalid)
    assert ds.state_dict() == {"rng": None}
    ds.select_history(9)
    state = ds.state_dict()
    expected = [ds.select_history(9) for _ in range(16)]
    assert all(1 <= history <= 32 for history in expected)
    ds.load_state_dict(state)
    assert [ds.select_history(9) for _ in range(16)] == expected
    ds.full_history = True
    ds.load_state_dict({"rng": None})
    assert ds.select_history(9) == 9 and ds.state_dict() == {"rng": None}
    assert ds.select_history(9, rng=rng) == 9 and rng.bit_generator.state == rng_state


def test_candidate_text_boundaries_and_short_tail(roots):
    ds = dataset(roots[0], candidates=CandidateConfig(max_actions=32))
    assert len(ds) == 43
    assert ds.plan_read_window(19)[1] == "first" and ds.plan_read_window(20)[1] == "second"
    assert ds.plan_read_window(19)[0].start + 32 > 20  # frame_window crosses subtask
    short = dataset(roots[1], candidates=CandidateConfig(max_actions=160))
    sample = short[0]
    assert len(short) == 1 and sample["window"].actions == 64 and sample["real_action_steps"] == 40
    assert sample["source_fps"] == 5 and sample["storage_fps"] == 30
    assert sample["conditioning_fps"] == 1.25 and sample["conditioning_fps_action"] == 5
    assert sample["action_valid_steps"].sum() == 40
    assert sample["num_valid_video_latents"] == 4
    assert sample["state_latent_indexes"] == [0, 2]
    assert sample["action_frame_ids"] == sum(([i] * 16 for i in range(1, 5)), [])
    for key in ("state_latent_indexes", "action_frame_ids"):
        assert isinstance(sample[key], list) and all(type(index) is int for index in sample[key])
    assert sample["token_length"] == len(sample["text_token_ids"]) + 2 * 5 * 64 + 64 + 2


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "candidates,expected",
    [
        (
            CandidateConfig(max_actions=32, start_stride=10),
            [(17, 0, 32, "first"), (17, 10, 32, "first")]
            + [(17, start, 32, "second") for start in (20, 30, 40)]
            + [(29, 0, 32, "")],
        ),
        (
            CandidateConfig(mode="segmented", max_actions=32),
            [(17, 0, 20, "first"), (17, 20, 32, "second"), (17, 42, 32, "second")]
            + [(29, 0, 32, ""), (29, 8, 32, "")],
        ),
        (
            CandidateConfig(max_actions=-1),
            [(17, 0, 20, "first"), (17, 20, 54, "second"), (29, 0, 40, "")],
        ),
    ],
)
def test_candidate_order_across_episodes(roots, candidates, expected):
    root = roots[0]
    metadata_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episodes = pq.read_table(metadata_path).to_pylist()
    episodes.append(dict(episodes[0], episode_index=29, dataset_from_index=175, dataset_to_index=216))
    pq.write_table(pa.Table.from_pylist(episodes), metadata_path)

    def describe(ds, index):
        window, caption, _ = ds.plan_read_window(index)
        return window.episode, window.start, window.real_actions, caption

    ds = dataset(root, candidates=candidates)
    assert len(ds) == len(expected)
    assert [describe(ds, index) for index in range(len(ds))] == expected
    assert describe(ds, -1) == expected[-1]
    assert describe(ds, -len(ds)) == expected[0]
    for index in (len(ds), -len(ds) - 1):
        with pytest.raises(IndexError):
            ds.plan_read_window(index)

    selected = dataset(root, candidates=candidates, episodes=[29])
    assert selected.selected_episodes == {29}
    assert [describe(selected, index) for index in range(len(selected))] == [
        window for window in expected if window[0] == 29
    ]
    with pytest.raises(ValueError, match="No legal candidates"):
        dataset(root, candidates=candidates, episodes=[])


@pytest.mark.parametrize("mode", ["frame_window", "segmented"])
@pytest.mark.parametrize("use_subtask", [False, True])
@pytest.mark.parametrize("roots", [(201, 41)], indirect=True)
def test_full_episode_without_splitting(roots, mode, use_subtask):
    (roots[1] / "meta/episodes.jsonl").unlink()  # Missing subtasks fall back to the episode.
    for i, root in enumerate(roots):
        ds = dataset(
            root,
            candidates=CandidateConfig(mode=mode, max_actions=-1, overlap=32, use_subtask=use_subtask),
        )
        expected = [(0, 200, 224, "fallback")] if i == 0 else [(0, 40, 64, "fallback")]
        if use_subtask and i == 0:
            expected = [(0, 20, 32, "first"), (20, 180, 192, "second")]
        assert len(ds) == len(expected)
        for index, (start, real_actions, padded_actions, caption) in enumerate(expected):
            sample = ds.make_sample(index)
            assert sample["window"].start == start
            assert sample["window"].actions == padded_actions
            assert sample["real_action_steps"] == real_actions
            assert sample["action_valid_steps"].sum() == real_actions
            assert sample["caption"] == caption


def test_segments_keep_real_extent_and_pad_tail(roots):
    assert segment_windows(0, 76, 32, 5) == [(0, 32), (27, 32), (43, 32)]
    assert segment_windows(2, 50, 160, 0) == [(2, 47)]
    ds = dataset(roots[0], candidates=CandidateConfig(mode="segmented", max_actions=32))
    assert ds.plan_read_window(0)[0].start == 0 and ds.plan_read_window(0)[1] == "first"
    assert ds.plan_read_window(0)[0].real_actions == 20
    assert ds.plan_read_window(0)[0].actions == 32
    assert ds.plan_read_window(1)[0].start == 20 and ds.plan_read_window(1)[1] == "second"


def test_template_quaternion_absolute_fields_and_roundtrip():
    template = ActionTemplate55()
    mask = torch.ones(55, dtype=torch.bool)
    mask[51:] = False
    anchor = torch.randn(4, 55)
    target = torch.randn(4, 55)
    encoded = template.encode_action_delta(target, anchor, mask)
    assert torch.allclose(encoded[:, 28:42], target[:, 28:42])
    decoded = template.decode_action_delta(encoded, anchor, mask)
    torch.testing.assert_close(decoded, template.sanitize(target, mask), atol=1e-6, rtol=1e-5)
    assert torch.all(decoded[:, 51:] == 0)
    mask[17] = False
    with pytest.raises(ValueError, match="quaternion"):
        template.validate_valid_mask(mask)


def test_getitem_skips_errors_but_make_sample_propagates(roots, monkeypatch, caplog):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    ds = dataset(roots[0])
    original = module.read_window

    def fail(*args, **kwargs):
        raise OSError("broken video")

    monkeypatch.setattr(module.logger, "handlers", [*module.logger.handlers, caplog.handler])
    monkeypatch.setattr(module, "read_window", fail)
    for _ in range(4):
        assert ds[0] == []
    assert caplog.text.count("OSError: broken video") == 4
    with pytest.raises(OSError, match="broken video"):
        ds.make_sample(0)
    assert set(ds.state_dict()) == {"rng"}
    assert not hasattr(ds, "successes") and not hasattr(ds, "failures")
    # Old checkpoint counters are ignored on restore.
    ds.load_state_dict(dict(ds.state_dict(), successes=7, failures=42))
    monkeypatch.setattr(module, "read_window", original)
    assert ds[0]["source"] == "fixture"
    ds.processor.statistics["action"][2][0] = False
    assert ds[0] == []
    with pytest.raises(ValueError, match="cover"):
        ds.make_sample(0)


def test_getitem_skips_tokenizer_errors_but_make_sample_propagates(roots):
    ds = dataset(roots[0])
    ds.tokenize = lambda prompt: [[1, 2]]
    assert ds[0] == []
    with pytest.raises(ValueError, match="tokenize must return a 1D sequence"):
        ds.make_sample(0)


@pytest.mark.parametrize("error_type", [MemoryError, torch.OutOfMemoryError])
@pytest.mark.parametrize("stage", ["read", "prompt"])
def test_sample_resource_errors_propagate(roots, monkeypatch, error_type, stage):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    ds = dataset(roots[0])

    def fail(*args, **kwargs):
        raise error_type("resource exhaustion")

    if stage == "read":
        monkeypatch.setattr(module, "read_window", fail)
    else:
        ds.prompt_formatter = fail
    with pytest.raises(error_type, match="resource exhaustion"):
        ds[0]


def test_greedy_keeps_nonfitting_and_packs_oversize_alone():
    strategy = ActionBatchingStrategy(10, 1)
    for i, n in enumerate((6, 7, 4)):
        strategy.put_item(dict(token_length=n, index=i))
    assert [x["index"] for x in strategy.get_micro_batch(0)] == [0, 2]
    assert [x["index"] for x in strategy.get_micro_batch(1)] == [1]
    strategy.put_item(dict(token_length=11, index=3))
    strategy.put_item(dict(token_length=2, index=4))
    assert [x["index"] for x in strategy.get_micro_batch(2)] == [3]
    assert [x["index"] for x in strategy.get_micro_batch(3)] == [4]
    assert strategy.empty()


def config(roots, mode, workers):
    return dict(
        sampling=mode,
        token_budget=1600,
        grad_accum_iter=2,
        train_steps=5,
        buffer_size=2,
        num_workers=workers,
        seed=19,
        candidates=dict(max_actions=32),
        sample=dict(video=False, full_history=False),
        sources=[
            dict(
                name=f"source{i}",
                roots=[str(root)],
                statistics=statistics(),
                weight=i + 1,
                cameras={"head": "cam"},
                viewpoint="ego_view",
            )
            for i, root in enumerate(roots)
        ],
    )


def patch_rank(monkeypatch, rank):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.data.data_loader as loader
    import veomni.data.dataset as datasets

    state = SimpleNamespace(dp_rank=rank, dp_size=2, sp_size=1)
    for module in (pipeline, loader, datasets):
        monkeypatch.setattr(module, "get_parallel_state", lambda: state)


def signature(step):
    return [
        [
            (
                s["source"],
                s["candidate_index"],
                s["mode"],
                s["history_blocks"],
                s["token_length"],
                s["action"].tolist() if "action" in s else None,
            )
            for s in pack
        ]
        for pack in step
    ]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
def test_dataset_factory_defaults_to_action_and_reuses_statistics(roots, monkeypatch, sampling):
    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], sampling, 0)
    cfg["sources"][0]["roots"] = [str(root) for root in roots]
    implicit = build_dataset(cfg, tokenize)
    explicit = build_dataset({**cfg, "stage": "action"}, tokenize)
    before, after = _split_subsets(implicit), _split_subsets(explicit)
    assert len(before) == len(after) == 2
    assert before[0].processor is before[1].processor
    assert after[0].processor is after[1].processor
    for i, (left, right) in enumerate(zip(before, after, strict=True)):
        assert type(left) is type(right) is ActionDataset
        assert left.seed == right.seed == cfg["seed"] + i
        np.testing.assert_array_equal(left.windows, right.windows)
        a, b = left.make_sample(0), right.make_sample(0)
        for key in ("mode", "history_blocks", "token_length", "prompt"):
            assert a[key] == b[key]
        torch.testing.assert_close(a["action"], b["action"], atol=0, rtol=0)
    np.testing.assert_equal(implicit.state_dict(), explicit.state_dict())


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
def test_dataset_factory_video_ignores_action_dependencies(video_root, roots, monkeypatch, sampling):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    patch_rank(monkeypatch, 1)
    cfg = config(roots, sampling, 0)
    cfg.update(stage="video", geometry=dict(latent_block_size=3, temporal_compression=4))
    cfg["sample"] = dict(full_history=False, history_range=[3, 3])
    cfg["sources"][0].pop("statistics")  # This root also has no action/state columns.
    cfg["sources"][0]["candidates"] = dict(mode="segmented", max_actions=17)
    cfg["sources"][1]["statistics"] = "/not/read/by/video.json"
    cfg["sources"][1]["columns"] = {"not_an_action_column_option": True}
    for source, root in zip(cfg["sources"], roots, strict=True):
        source["episodes"] = {str(root): [17]}
        source["read"] = dict(decode_threads=1, tolerance_s=0.002)
    original = copy.deepcopy(cfg)

    def fail(*args, **kwargs):
        raise AssertionError("Video must not initialize Action dependencies")

    for name in ("Geometry", "ActionColumns", "ActionProcessor"):
        monkeypatch.setattr(pipeline, name, fail)
    monkeypatch.setattr(reader, "decode_into", lambda path, queries, output, **kwargs: output.fill(0))
    built = build_dataset(cfg, tokenize)
    subsets = _split_subsets(built)
    assert len(subsets) == 2 and cfg == original
    for i, subset in enumerate(subsets):
        assert type(subset) is VideoDataset
        assert subset.root == str(roots[i]) and subset.source == f"source{i}"
        assert subset.seed == 19 + i and subset.rank == 1 and subset.selected_episodes == {17}
        assert subset.decode_threads == 1 and subset.tolerance_s == 0.002
        assert subset.latent_block_size == 3
        assert subset.candidates.max_actions == (17 if i == 0 else 32)
        sample = subset[0]
        assert sample["mode"] == "video" and sample["history_blocks"] == 3
        assert sample["block_size"] == 3 and "action" not in sample
        assert sample["token_length"] == sum(sample["token_layout"].values())
    if sampling == "source_weighted":
        np.testing.assert_array_equal(built._weights, [1, 2])
        iterator = iter(built)
        assert all(next(iterator)["mode"] == "video" for _ in range(8))
    else:
        assert len(built) == sum(map(len, subsets))
        assert built[len(subsets[0])]["source"] == "source1"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("source_kind", ["directories", "episodes", "json", "mixed"])
def test_dataset_factory_pool_preserves_order_callbacks_and_statistics(
    roots, tmp_path, monkeypatch, stage, source_kind
):
    import multiprocessing as mp

    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    patch_rank(monkeypatch, 1)
    monkeypatch.setattr(pipeline, "get_context", mp.get_context)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["stage"] = stage
    source = cfg["sources"][0]
    episode_ids = {str(root): add_split_episodes(root, 3) for root in reversed(roots)}
    selections = {root: ids[1:] for root, ids in episode_ids.items()}
    source["roots"] = list(episode_ids)
    source.pop("cameras")  # Resolve camera roles from metadata inside the real workers.
    if source_kind == "episodes":
        source["episodes"] = selections
    elif source_kind == "json":
        source["roots"] = [write_source_manifest(tmp_path / "selected.json", selections)]
    elif source_kind == "mixed":
        source["roots"] = [
            str(roots[1]),
            write_source_manifest(tmp_path / "selected.json", {str(roots[0]): selections[str(roots[0])]}),
        ]
    original = copy.deepcopy(cfg)

    def local_tokenize(text):
        return tokenize(text)

    def local_formatter(sample):
        return sample["caption"]

    class LocalTemplate(ActionTemplate55):
        pass

    template = LocalTemplate()
    children = {child.pid for child in mp.active_children()}
    built = build_dataset(cfg, local_tokenize, template=template, prompt_formatter=local_formatter)
    assert {child.pid for child in mp.active_children()} == children
    assert cfg == original
    for i, (subset, root) in enumerate(zip(built.datasets, reversed(roots), strict=True)):
        assert subset.root == str(root) and subset.seed == cfg["seed"] + i and subset.rank == 1
        assert subset.tokenize is local_tokenize and subset.prompt_formatter is local_formatter
        selected = (
            None if source_kind == "directories" or (source_kind == "mixed" and i == 0) else selections[str(root)]
        )
        assert subset.selected_episodes == set(episode_ids[str(root)] if selected is None else selected)
        assert [camera.key for camera in subset.cameras] == ["cam"]
        candidates = CandidateConfig(max_actions=32)
        expected = (
            dataset(root, candidates=candidates, episodes=selected)
            if stage == "action"
            else video_dataset(root, candidates=candidates, episodes=selected, video=False)
        )
        np.testing.assert_array_equal(subset.windows, expected.windows)
        assert subset.texts == expected.texts
        sample = subset.make_sample(0)
        assert sample["prompt"] == sample["caption"]
        assert sample["text_token_ids"].tolist() == local_tokenize(sample["prompt"])
    if stage == "action":
        assert built.datasets[0].processor is built.datasets[1].processor
        assert built.datasets[0].processor.template is template


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_dataset_factory_pool_propagates_errors_and_closes_pool(roots, monkeypatch):
    import multiprocessing as mp

    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    patch_rank(monkeypatch, 0)
    monkeypatch.setattr(pipeline, "get_context", mp.get_context)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["stage"] = "video"
    (roots[0] / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1")))
    children = {child.pid for child in mp.active_children()}
    with pytest.raises(ValueError, match="Expected LeRobot v3.0") as error:
        build_dataset(cfg, tokenize)
    assert error.value.__cause__ is not None
    assert {child.pid for child in mp.active_children()} == children


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["Video", "unknown", None])
def test_dataset_factory_rejects_unknown_stage(stage):
    with pytest.raises(ValueError, match="stage must be action or video"):
        build_dataset({"stage": stage}, tokenize)


@pytest.mark.parametrize("mode", ["sample_uniform", "source_weighted"])
def test_dit_collation_preserves_packing_and_step_count(roots, monkeypatch, mode):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, mode, 0)
    cfg.update(train_steps=2, token_budget=3200)
    original = list(build_action_dataloader(cfg, tokenize))
    adapted = list(build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack))

    assert len(original) == len(adapted) == cfg["train_steps"]
    assert any(len(pack) > 1 for step in original for pack in step)
    for expected, actual in zip(original, adapted, strict=True):
        assert len(actual) == cfg["grad_accum_iter"]
        assert all(set(microbatch) == {"samples"} for microbatch in actual)
        assert all(isinstance(microbatch["samples"], list) for microbatch in actual)
        assert signature([microbatch["samples"] for microbatch in actual]) == signature(expected)
        for pack, microbatch in zip(expected, actual, strict=True):
            for original_sample, sample in zip(pack, microbatch["samples"], strict=True):
                for key in ("action_frame_ids", "state_latent_indexes"):
                    assert isinstance(sample[key], list) and all(type(index) is int for index in sample[key])
                    assert sample[key] == original_sample[key]


@pytest.fixture
def training_yaml(tmp_path):
    sources = tmp_path / "sources.yaml"
    sources.write_text(yaml.safe_dump({"sources": [{"name": "fixture", "roots": ["unused"]}]}))
    path = tmp_path / "training.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"config_path": "unused"},
                "data": {"train_path": str(sources), "stage": "action"},
                "train": {"grad_accum_iter": 2},
            }
        )
    )
    return path


@pytest.mark.parametrize("dp_size", [2, 4, 8])
def test_action_accumulation_reads_training_yaml(training_yaml, monkeypatch, dp_size):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", str(dp_size))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", str(dp_size))
    args, dataset_config = parse_causal_cosmos3_args([str(training_yaml)])
    assert type(args) is VeOmniDiTArguments
    assert type(args.train) is DiTTrainingArguments
    assert args.train.gradient_accumulation_steps == 2
    assert args.train.global_batch_size == dp_size * 2
    assert args.train.dataloader_batch_size == 1
    assert dataset_config["stage"] == args.model.condition_model_cfg["stage"] == "action"


@pytest.mark.parametrize("steps", [0, -1, True, 1.5, "2"])
def test_action_accumulation_rejects_invalid_counts(training_yaml, monkeypatch, steps):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    config = yaml.safe_load(training_yaml.read_text())
    config["train"]["grad_accum_iter"] = steps
    training_yaml.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="grad_accum_iter must be a positive integer"):
        parse_causal_cosmos3_args([str(training_yaml)])


@pytest.mark.parametrize(
    "global_batch_size,steps,expected_steps",
    [(None, 2, 2), (4, 2, 2), (6, None, 3), (None, None, 1)],
)
def test_action_accumulation_preserves_compatible_batch_configs(monkeypatch, global_batch_size, steps, expected_steps):
    monkeypatch.setenv("WORLD_SIZE", "2")
    args = VeOmniDiTArguments(
        model=DiTModelArguments(config_path="unused"),
        data=DiTDataArguments(train_path="unused"),
        train=DiTTrainingArguments(global_batch_size=global_batch_size),
    )
    configure_gradient_accumulation(args, steps)
    assert args.train.gradient_accumulation_steps == expected_steps
    assert args.train.global_batch_size == 2 * expected_steps


def test_action_accumulation_overrides_global_batch_size(training_yaml, monkeypatch):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    config = yaml.safe_load(training_yaml.read_text())
    config["train"]["global_batch_size"] = 3
    training_yaml.write_text(yaml.safe_dump(config))
    args, _ = parse_causal_cosmos3_args([str(training_yaml)])
    assert args.train.global_batch_size == 4
    assert args.train.gradient_accumulation_steps == 2


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_training_config_assembles_yaml_without_modifying_sources(training_yaml, monkeypatch):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    config = yaml.safe_load(training_yaml.read_text())
    config["data"].update(
        geometry={"actions_per_block": 32},
        candidates={"max_actions": 320},
        sample={
            "full_history": False,
            "history_range": [2, 16],
            "mode_weights": [1, 2, 3],
            "decode_threads": 1,
            "subtask_mode": "subtask_single",
        },
    )
    training_yaml.write_text(yaml.safe_dump(config))
    source_path = Path(config["data"]["train_path"])
    original_sources = source_path.read_text()
    args, assembled = parse_causal_cosmos3_args([str(training_yaml)])
    for section in ("stage", "geometry", "candidates", "sample"):
        assert assembled[section] == config["data"][section]
    assert source_path.read_text() == original_sources
    assert not hasattr(args.data, "candidates")


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_training_config_uses_overridden_source_path(training_yaml, monkeypatch, tmp_path):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    alternate = tmp_path / "alternate.yaml"
    sources = {"sampling": "source_weighted", "sources": [{"name": "alternate", "roots": ["elsewhere"], "weight": 3}]}
    alternate.write_text(yaml.safe_dump(sources))
    args, assembled = parse_causal_cosmos3_args([str(training_yaml), "--data.train_path", str(alternate)])
    assert args.data.train_path == str(alternate)
    assert assembled["sources"] == sources["sources"] and assembled["sampling"] == "source_weighted"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_training_config_sets_condition_stage_from_recipe(training_yaml, monkeypatch):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    config = yaml.safe_load(training_yaml.read_text())
    config["model"]["condition_model_cfg"] = {"stage": "video"}
    training_yaml.write_text(yaml.safe_dump(config))
    args, assembled = parse_causal_cosmos3_args([str(training_yaml)])
    assert args.model.condition_model_cfg["stage"] == assembled["stage"] == "action"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "update,error,message",
    [
        ({"stage": None}, ValueError, "stage must be action or video"),
        ({"geometry": {"patch_szie": 2}}, TypeError, "patch_szie"),
        ({"candidates": {"max_actions": 33}}, ValueError, "max_actions"),
        ({"sample": {"full_history": False, "typo": 1}}, TypeError, "typo"),
        ({"stage": "video", "geometry": {"video_stride": 4}}, TypeError, "video_stride"),
        ({"stage": "video", "sample": {"mode": "joint"}}, TypeError, "mode"),
    ],
)
def test_training_config_rejects_invalid_experiment_options(training_yaml, roots, monkeypatch, update, error, message):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    patch_rank(monkeypatch, 0)
    recipe = yaml.safe_load(training_yaml.read_text())
    recipe["data"].update(update)
    training_yaml.write_text(yaml.safe_dump(recipe))
    source_path = Path(recipe["data"]["train_path"])
    source_path.write_text(yaml.safe_dump({"sources": config(roots, "sample_uniform", 0)["sources"]}))
    with pytest.raises(error, match=message):
        _, assembled = parse_causal_cosmos3_args([str(training_yaml)])
        build_dataset(assembled, tokenize)


def action_args(tmp_path, roots, monkeypatch, mode, rank=0):
    import veomni.trainer.callbacks.base as callbacks
    import veomni.trainer.causal_cosmos3 as causal
    import veomni.trainer.dit_trainer as dit

    patch_rank(monkeypatch, rank)
    parallel = SimpleNamespace(dp_rank=rank, dp_size=2, sp_size=1, sp_enabled=False)
    monkeypatch.setattr(dit, "get_parallel_state", lambda: parallel)
    monkeypatch.setattr(causal, "get_parallel_state", lambda: parallel)
    monkeypatch.setattr(callbacks, "get_parallel_state", lambda: parallel)
    monkeypatch.setattr(dit, "use_parallel_state", lambda _: nullcontext())
    # Exercise the real DiT constructor and data methods; only model and
    # distributed setup are replaced for this data-only CPU integration test.
    monkeypatch.setattr(BaseTrainer, "_setup", lambda self, args: torch.device("cpu"))
    monkeypatch.setattr(DiTTrainer, "_build_model_runtime", lambda self: SimpleNamespace(parallel_state=parallel))
    monkeypatch.setattr(BaseTrainer, "_build_lr_scheduler", lambda self: None)
    monkeypatch.setattr(BaseTrainer, "_build_training_context", lambda self, runtime: None)

    def init_callbacks(base):
        # Preserve the callback slots replaced by the Cosmos3 constructor.
        base.global_state_callback = object()
        base.evaluate_callback = object()
        base._callbacks = [base.global_state_callback, base.evaluate_callback]

    monkeypatch.setattr(BaseTrainer, "_init_callbacks", init_callbacks)
    monkeypatch.setenv("WORLD_SIZE", "2")
    # The source YAML owns the mixture; pass experiment settings explicitly.
    cfg = config(roots, mode, 0)
    cfg = {key: cfg[key] for key in ("sampling", "candidates", "sample", "sources")}
    cfg["stage"] = "action"
    path = tmp_path / "action.yaml"
    path.write_text(yaml.safe_dump({key: cfg[key] for key in ("sampling", "sources")}))
    args = VeOmniDiTArguments(
        model=DiTModelArguments(
            config_path="configs/model_configs/causal_cosmos3/causal_cosmos3_edge.json",
            model_config=dict(action_interface="shared", action_dim=55, state_dim=55),
        ),
        data=DiTDataArguments(
            train_path=str(path),
            max_seq_len=3200,
            dyn_bsz_buffer_size=2,
        ),
        train=DiTTrainingArguments(micro_batch_size=1, max_steps=3, seed=19),
    )
    configure_gradient_accumulation(args, 2)
    args.data.dataloader.num_workers = 0
    args.data.dataloader.prefetch_factor = None
    args.data.dataloader.pin_memory = False
    args.train.checkpoint.output_dir = str(tmp_path / "output")
    args.train.global_rank = rank
    return args, cfg


def test_checkpoint_assets_and_real_tokenizer_reach_dataset(tmp_path, roots, monkeypatch, tokenizer_root):
    from tasks.train_causal_cosmos3 import configure_args

    args, dataset_config = action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    args.model.model_path = str(tokenizer_root)
    args.model.condition_model_path = "condition-config"
    args.model.condition_model_cfg = {"shift": 2}
    args.train.checkpoint.load_path = "full-dcp-resume"
    original_config = args.model.config_path
    configure_args(args)
    assert args.model.model_path == str(tokenizer_root / "transformer")
    assert args.model.tokenizer_path == str(tokenizer_root / "text_tokenizer")
    assert args.model.condition_model_cfg == {"shift": 2, "vae_path": str(tokenizer_root / "vae")}
    assert args.model.config_path == original_config
    assert args.model.condition_model_path == "condition-config"
    assert args.train.checkpoint.load_path == "full-dcp-resume"

    tokenizer = build_prompt_tokenizer(args.model.tokenizer_path)
    encode = partial(tokenize_prompt, tokenizer=tokenizer)
    trainer = CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=encode)
    microbatches = next(iter(trainer.base.train_dataloader))
    assert len(microbatches) == 2
    for batch in microbatches:
        for sample in batch["samples"]:
            assert sample["text_token_ids"].tolist() == encode(sample["prompt"])
            assert sample["token_layout"]["text"] == len(sample["text_token_ids"])
            assert sample["token_length"] == sum(sample["token_layout"].values())


def test_checkpoint_assets_require_a_root():
    from tasks.train_causal_cosmos3 import configure_args

    args = SimpleNamespace(model=SimpleNamespace(model_path=None))
    with pytest.raises(ValueError, match="checkpoint root"):
        configure_args(args)


@pytest.mark.parametrize("component", ["text_tokenizer", "vae"])
def test_checkpoint_assets_report_missing_components(tmp_path, tokenizer_root, component):
    from tasks.train_causal_cosmos3 import configure_args

    # 保留组件内容，模拟该组件不在约定的根目录下。
    (tokenizer_root / component).rename(tmp_path / "moved-component")
    args = VeOmniDiTArguments(
        model=DiTModelArguments(model_path=str(tokenizer_root), config_path="native-config"),
        data=DiTDataArguments(train_path="unused"),
    )
    with pytest.raises(FileNotFoundError, match=component):
        configure_args(args)


def test_checkpoint_assets_require_separate_native_config(tokenizer_root):
    from tasks.train_causal_cosmos3 import configure_args

    args = VeOmniDiTArguments(
        model=DiTModelArguments(model_path=str(tokenizer_root)),
        data=DiTDataArguments(train_path="unused"),
    )
    with pytest.raises(ValueError, match="native Cosmos3 architecture config"):
        configure_args(args)


@pytest.mark.parametrize("mode", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("stage", ["action", "video"])
def test_dit_builds_pipeline_from_config(tmp_path, roots, monkeypatch, mode, rank, stage):
    args, dataset_config = action_args(tmp_path, roots, monkeypatch, mode, rank)
    if stage == "video":
        dataset_config["stage"] = stage
        args.model.model_config.update(action_interface="none", state_dim=0)
    trainer = CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=tokenize)
    assert trainer.dataset_config == dataset_config
    snapshot = Path(args.train.checkpoint.output_dir) / "dataset_config.yaml"
    if rank == 0:
        assert yaml.safe_load(snapshot.read_text()) == dataset_config
    else:
        assert not snapshot.exists()
    assert args.model.condition_model_cfg["stage"] == stage
    loader = trainer.base.train_dataloader
    assert type(trainer) is CausalCosmos3Trainer and isinstance(trainer, DiTTrainer)
    assert args.train.dyn_bsz is True and args.train.dataloader_batch_size == 1
    assert loader._dataloader.batch_size == 1
    assert args.train.gradient_accumulation_steps == 2
    assert args.train.global_batch_size == 4
    assert trainer.base.data_transform is tokenize
    assert trainer.base.train_steps == args.train_steps == len(loader) == 3
    assert trainer.base.validation_config is None
    assert trainer.base.validation_dataset is None
    if mode == "sample_uniform":
        assert args.train_steps != len(trainer.base.train_dataset) // 2 // 2

    expected_config = config(roots, mode, 0)
    expected_config.update(stage=stage, train_steps=3, token_budget=3200)
    expected = list(build_action_dataloader(expected_config, tokenize))
    actual = list(loader)
    assert len(actual) == 3
    assert all(len(step) == 2 for step in actual)
    assert any(len(batch["samples"]) > 1 for step in actual for batch in step)
    assert [signature([batch["samples"] for batch in step]) for step in actual] == [
        signature(step) for step in expected
    ]
    original = copy.deepcopy(dataset_config)
    dataset_config["candidates"]["max_actions"] = 64
    assert trainer.dataset_config == original


@pytest.mark.parametrize(
    "stage,model_options,condition_options,message",
    [
        ("unknown", {}, {}, "stage must be action or video"),
        (None, {}, {}, "stage must be action or video"),
        ("video", {}, {}, "Video stage requires"),
        ("video", {"action_interface": "none"}, {}, "Video stage requires"),
        ("action", {"action_interface": "none", "state_dim": 0}, {}, "Action stage requires"),
        ("action", {"state_dim": 0}, {}, "Action stage requires"),
        ("action", {"action_dim": 0}, {}, "Action stage requires"),
        ("video", {}, {"stage": "action"}, "Condition stage must match"),
        ("action", {}, {"stage": "video"}, "Condition stage must match"),
    ],
)
def test_trainer_rejects_stage_mismatch_before_model_build(
    tmp_path, roots, monkeypatch, stage, model_options, condition_options, message
):
    args, dataset_config = action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    dataset_config["stage"] = stage
    args.model.model_config.update(model_options)
    args.model.condition_model_cfg.update(condition_options)
    monkeypatch.setattr(DiTTrainer, "_build_model_runtime", lambda self: pytest.fail("Model build must not start"))
    with pytest.raises(ValueError, match=message):
        CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=tokenize)


@pytest.mark.parametrize("stage,suffix", [("action", ""), ("video", ""), ("action", "_frame")])
def test_training_recipes_resolve_stage_and_preserve_validation(tmp_path, roots, monkeypatch, stage, suffix):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args
    from veomni.models import build_config
    from veomni.models.diffusers.causal_cosmos3.cosmos3_condition.configuration_cosmos3_condition import (
        CausalCosmos3ConditionConfig,
    )

    action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    recipe = f"causal_cosmos3_edge_{stage}{suffix}"
    args, dataset_config = parse_causal_cosmos3_args(
        [
            f"configs/dit/{recipe}.yaml",
            "--model.ops_implementation.rms_norm_implementation",
            "eager",
            "--model.ops_implementation.rotary_pos_emb_implementation",
            "eager",
            "--model.accelerator.dp_shard_size",
            "2",
        ]
    )
    source_config = yaml.safe_load(Path(args.data.train_path).read_text())
    assert not {"stage", "geometry", "candidates", "sample"}.intersection(source_config)
    recipe_config = yaml.safe_load(Path(f"configs/dit/{recipe}.yaml").read_text())
    original_model_options = copy.deepcopy(args.model.model_config)
    trainer = CausalCosmos3Trainer.__new__(CausalCosmos3Trainer)
    trainer.tokenize = tokenize
    trainer.dataset_config = copy.deepcopy(dataset_config)
    trainer.base = BaseTrainer.__new__(BaseTrainer)
    trainer.base.args = args
    trainer._setup()
    assert trainer.dataset_config == {
        **source_config,
        **{
            key: recipe_config["data"][key]
            for key in ("stage", "geometry", "candidates", "sample", "samples_per_pack")
            if key in recipe_config["data"]
        },
        "color_jitter": recipe_config["data"].get("color_jitter", {}),
    }
    assert trainer.dataset_config.get("validation") == source_config.get("validation")
    assert args.train.eval_steps > 0 or args.train.eval_epochs > 0
    if suffix == "_frame":
        assert args.train.eval_steps == 0
        assert args.train.eval_epochs == 1
    assert args.model.model_config == original_model_options
    condition_config = CausalCosmos3ConditionConfig.from_pretrained(
        args.model.condition_model_path, **args.model.condition_model_cfg
    )
    assert condition_config.stage == stage
    config = build_config(args.model.config_path, **args.model.model_config)
    assert config.action_interface == ("shared" if stage == "action" else "none")
    assert config.state_dim == (55 if stage == "action" else 0)


@pytest.mark.parametrize(
    "section,key,value,message",
    [
        ("train", "micro_batch_size", 2, "one microbatch is one pack"),
        ("train", "max_steps", None, "positive train.max_steps"),
        ("train", "max_steps", 0, "positive train.max_steps"),
        ("train", "training_task", "offline_training", "online_training"),
        ("train", "training_task", "offline_embedding", "online_training"),
        ("train", "dyn_bsz_runtime", "worker", "dyn_bsz_runtime='main'"),
        ("data", "max_seq_len", 0, "token budget"),
        ("data", "dyn_bsz_buffer_size", 0, "buffer size"),
    ],
)
def test_dit_rejects_unsupported_action_batch_config(tmp_path, roots, monkeypatch, section, key, value, message):
    args, dataset_config = action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    setattr(getattr(args, section), key, value)
    with pytest.raises(ValueError, match=message):
        CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=tokenize)


def test_dit_action_pipeline_requires_explicit_tokenizer(tmp_path, roots, monkeypatch):
    args, dataset_config = action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    with pytest.raises(ValueError, match="tokenize"):
        CausalCosmos3Trainer(args, dataset_config=dataset_config, tokenize=None)


@pytest.mark.parametrize("mode", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Upstream dynamic-loader yield/step ordering retained by review; exact resume is not guaranteed",
)
def test_multirank_steps_and_exact_resume(roots, monkeypatch, mode, workers):
    all_ranks = []
    for rank in (0, 1):
        patch_rank(monkeypatch, rank)
        cfg = config(roots, mode, workers)
        loader = build_action_dataloader(cfg, tokenize)
        iterator = iter(loader)
        next(iterator)
        state = copy.deepcopy(loader.state_dict())
        expected = [next(iterator) for _ in range(4)]
        with pytest.raises(StopIteration):
            next(iterator)
        assert len(expected) == 4
        restored = build_action_dataloader(cfg, tokenize)
        restored.load_state_dict(state)
        actual = list(restored)
        assert [signature(s) for s in actual] == [signature(s) for s in expected]
        assert restored.step == 5
        for step in actual:
            assert len(step) == 2
            assert all(0 < sum(x["token_length"] for x in pack) <= 1600 for pack in step)
        all_ranks.append([signature(s) for s in expected])
    assert all_ranks[0] != all_ranks[1]


@pytest.mark.parametrize("mode", ["sample_uniform", "source_weighted"])
def test_failed_candidates_do_not_change_step_protocol(roots, monkeypatch, mode):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    original = module.read_window

    def sometimes_fails(window, **kwargs):
        if window.start % 3 == 0:
            raise OSError("fixture failure")
        return original(window, **kwargs)

    monkeypatch.setattr(module, "read_window", sometimes_fails)
    patch_rank(monkeypatch, 0)
    cfg = config(roots, mode, 0)
    loader = build_action_dataloader(cfg, tokenize)
    result = list(loader)
    assert len(result) == 5 and all(len(step) == 2 for step in result)
    assert all(s["window"].start % 3 for step in result for pack in step for s in pack)


def test_sampling_probabilities_without_source_weight_conversion(monkeypatch):
    from torch.utils.data import ConcatDataset, Dataset
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    from veomni.data.causal_cosmos3.datasets.dataset import UniformSource
    from veomni.data.dataset import WeightedMultiSourceDataset

    class Candidates(Dataset):
        def __init__(self, size):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, index):
            return dict(candidate=index, token_length=1)

    groups = [ConcatDataset([Candidates(10), Candidates(20)]), ConcatDataset([Candidates(10)])]
    global_candidates = ConcatDataset(groups)
    shards = [list(StatefulDistributedSampler(global_candidates, num_replicas=2, rank=r, seed=7)) for r in (0, 1)]
    assert sorted(shards[0] + shards[1]) == list(range(40))
    assert not set(shards[0]) & set(shards[1])
    patch_rank(monkeypatch, 0)
    weighted = WeightedMultiSourceDataset(
        [UniformSource(group, i, 0) for i, group in enumerate(groups)],
        weights=[1, 1],
        level="sample",
        upstream_sharded=True,
        source_names=["a", "b"],
        seed=7,
    )
    iterator = iter(weighted)
    counts = np.zeros(2, dtype=int)
    for _ in range(12000):
        sample = next(iterator)
        counts[sample["ds_idx"]] += 1
    assert abs(counts[0] / counts.sum() - 0.5) < 0.025


def test_per_subset_statistics_and_geometry_validation(roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "sample_uniform", 0)
    cfg["sources"] = [cfg["sources"][0]]
    cfg["sources"][0]["roots"] = list(map(str, roots))
    cfg["sources"][0]["statistics"] = "{root}/meta/causal_action_stats.json"
    for root in roots:
        (root / "meta/causal_action_stats.json").write_text(json.dumps(statistics()))
    assert len(next(iter(build_action_dataloader(cfg, tokenize)))) == 2
    bad = statistics()
    bad["provenance"] = dict(geometry=dict(actions_per_block=64))
    (roots[1] / "meta/causal_action_stats.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="block geometry"):
        build_action_dataloader(cfg, tokenize)


@pytest.mark.parametrize(
    "resolution,viewpoint,head,expected",
    [
        ("256", "concat_view", (1080, 1920), (384, 320)),
        ("480", "concat_view", (1080, 1920), (528, 640)),
        ("256", "ego_view", (480, 640), (256, 320)),
        ("480", "ego_view", (480, 640), (480, 640)),
        ("256", "concat_view", (1920, 1080), (480, 256)),
        ("480", "concat_view", (1920, 1080), (960, 352)),
    ],
)
def test_resolution_layout_and_prompt(resolution, viewpoint, head, expected):
    from veomni.data.causal_cosmos3.transforms.layout import VIEW_DESCRIPTION, camera_layout, format_prompt

    info = {"features": {"h": {"names": ["channels", "height", "width"], "shape": [3, *head]}}}
    cameras = camera_layout(info, {"head": "h", "left": "l", "right": "r"}, resolution, viewpoint)
    height = max(c.top + c.height for c in cameras)
    width = max(c.left + c.width for c in cameras)
    assert (height, width) == expected
    assert cameras[0].key == "h" and cameras[0].top == cameras[0].left == 0
    if viewpoint == "concat_view":
        assert [c.key for c in cameras] == ["h", "l", "r"]
        assert cameras[1].top == cameras[2].top == cameras[0].height
        assert cameras[1].left == 0 and cameras[2].left == cameras[1].width
        assert cameras[1].width + cameras[2].width == width
    prompt = format_prompt(
        dict(
            caption="Move.",
            viewpoint=viewpoint,
            image_size=expected,
            additional_view_description=VIEW_DESCRIPTION[viewpoint],
            conditioning_fps=7.5,
        )
    )
    structured = json.loads(prompt)
    assert structured["resolution"] == {"H": height, "W": width}
    assert "duration" not in structured
    assert structured["actions"] == [{"description": "Move."}]
    assert prompt.count(VIEW_DESCRIPTION[viewpoint]) == 1


def test_default_json_prompt_reaches_tokenizer_and_packing(roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    seen = []

    def record_tokenize(prompt):
        seen.append(prompt)
        return tokenize(prompt)

    loader = build_action_dataloader(config(roots, "sample_uniform", 0), record_tokenize)
    for pack in next(iter(loader)):
        for sample in pack:
            prompt = sample["prompt"]
            structured = json.loads(prompt)
            assert prompt in seen
            assert "duration" not in structured and "time" not in structured["actions"][0]
            assert structured["actions"][0]["description"] == sample["caption"] + "."
            assert structured["fps"] == sample["source_fps"] / 4
            assert sample["text_token_ids"].tolist() == tokenize(prompt)
            assert sample["token_layout"]["text"] == len(tokenize(prompt))
            assert sample["token_length"] == sum(sample["token_layout"].values())


def test_json_prompt_padding_idle_metadata_and_no_mutation():
    from veomni.data.causal_cosmos3.transforms.layout import format_prompt

    sample = dict(
        caption="  Pick up the cup!  ",
        viewpoint="ego_view",
        image_size=(256, 320),
        conditioning_fps=7.5,
        video=torch.empty(3, 33, 0, 0),
        real_action_steps=100,
        mode="policy",
        idle_frames=0,
        idle_frames_total=100,
    )
    before = sample.copy()
    prompt = json.loads(format_prompt(sample))
    assert sample == before
    assert prompt["actions"] == [{"description": "Pick up the cup!", "idle_frame": "0 out of 100."}]
    assert "duration" not in prompt
    assert prompt["aspect_ratio"] == "5,4"
    sample.update(video=torch.empty(3, 137, 0, 0), real_action_steps=540)
    assert json.loads(format_prompt(sample)) == prompt  # 窗口长度和 padding 不改变文本条件。
    sample.pop("video")
    assert json.loads(format_prompt(sample)) == prompt  # 推理构造 prompt 无需未来视频。
    sample.update(mode="inverse_dynamics")
    assert "idle_frame" not in json.loads(format_prompt(sample))["actions"][0]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("caption", ["", " \t\n", None])
def test_json_prompt_rejects_missing_caption(caption):
    from veomni.data.causal_cosmos3.transforms.layout import format_prompt

    with pytest.raises(ValueError, match="nonempty.*caption"):
        format_prompt(dict(caption=caption))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("task_text", ["missing", "", " \t\n", None])
def test_missing_caption_skips_training_and_validation_but_keeps_next_sample(roots, task_text, monkeypatch, caplog):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    # VeOmni's stdout logger does not propagate to pytest's root log handler.
    monkeypatch.setattr(module.logger, "handlers", [*module.logger.handlers, caplog.handler])
    root = roots[0]
    annotations = root / "meta/episodes.jsonl"
    record = json.loads(annotations.read_text())
    # The first window has no subtask caption; later windows still have "second".
    record["action_config"] = record["action_config"][1:]
    annotations.write_text(json.dumps(record) + "\n")
    tasks = root / "meta/tasks.parquet"
    if task_text == "missing":
        tasks.unlink()
    else:
        pq.write_table(pa.table(dict(task_index=[0], task=[task_text])), tasks)
    ds = dataset(root, mode="policy", candidates=CandidateConfig(max_actions=32))
    seen = []

    def record_tokenize(prompt):
        seen.append(prompt)
        return tokenize(prompt)

    ds.tokenize = record_tokenize
    assert ds[0] == []
    assert not seen
    assert "nonempty" in caplog.text and "candidate_index=0" in caplog.text
    following = ds[20]
    assert following["caption"] == "second" and following["prompt"].strip()
    assert len(seen) == 1
    validation = next(iter_validation_batches(ds))
    assert validation["weight"] == 0 and validation["batch"] == {"samples": []}
    assert len(seen) == 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_missing_subtask_caption_uses_nonempty_task_text(roots):
    ds = dataset(roots[0], candidates=CandidateConfig(use_subtask=False))
    sample = ds[0]
    assert sample["caption"] == "fallback"
    assert json.loads(sample["prompt"])["actions"] == [{"description": "fallback."}]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("prompt", ["", " \t\n"])
def test_empty_custom_prompt_skips_before_tokenization(roots, prompt):
    ds = dataset(roots[0], prompt_formatter=lambda sample: prompt)

    def reject_tokenization(_):
        pytest.fail("An empty prompt must not reach tokenization")

    ds.tokenize = reject_tokenization
    assert ds[0] == []


def test_default_resolution_and_custom_prompt(roots):
    ds = dataset(roots[0], prompt_formatter=lambda sample: sample["caption"])
    sample = ds[0]
    assert sample["resolution"] == "256" and sample["image_size"] == (256, 256)
    assert sample["prompt"] == "first"  # custom formatter owns augmentation
    with pytest.raises(ValueError, match="256 or 480"):
        dataset(roots[0], resolution="720")


@pytest.mark.parametrize("length", [0, 1, 20, 31, 32, 96, 99, 100, 159, 160])
def test_segment_short_candidate_counts(length):
    assert segment_windows(7, 8 + length, 160, 17) == ([(7, length)] if length else [])


@pytest.mark.parametrize("roots", [(141, 101)], indirect=True)
def test_segment_short_subtask_reads_full_tail_then_pads(roots):
    from veomni.data.causal_cosmos3 import read_window

    (roots[0] / "meta/episodes.jsonl").write_text(
        json.dumps(
            dict(
                episode_index=17,
                action_config=[
                    dict(start_frame=0, end_frame=100, action_text="first"),
                    dict(start_frame=100, end_frame=141, action_text="second"),
                ],
            )
        )
    )
    ds = dataset(roots[0], candidates=CandidateConfig(mode="segmented", max_actions=160))
    assert len(ds) == 2
    window, caption, _ = ds.plan_read_window(0)
    assert caption == "first" and window.real_actions == 100 and window.actions == 128
    raw = read_window(window, video=False)
    assert raw["action"][96:100, 0].tolist() == [97, 98, 99, 100]
    assert raw["action"][100:, 0].tolist() == [100] * 28
    assert raw["state"][101:, 0].tolist() == [100] * 28
    sample = ds[0]
    assert sample["action_valid_steps"].tolist() == [True] * 100 + [False] * 28
    assert sample["num_valid_video_latents"] == 8  # L0 + 6 full + 1 mixed
    assert sample["token_layout"]["action"] == 128
    episode = dataset(roots[1], candidates=CandidateConfig(mode="segmented", max_actions=160, use_subtask=False))
    assert len(episode) == 1 and episode.plan_read_window(0)[0].real_actions == 100


@pytest.mark.parametrize("roots", [(35, 37), (35, 36)], indirect=True)
def test_native_sampler_shards_replays_and_new_epoch(roots, monkeypatch):
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    shards = []
    for rank in (0, 1):
        patch_rank(monkeypatch, rank)
        cfg = config(roots, "sample_uniform", 0)
        loader = build_action_dataloader(cfg, tokenize)
        sampler = loader._dataloader.sampler
        assert isinstance(sampler, StatefulDistributedSampler)
        expected = StatefulDistributedSampler(sampler.dataset, num_replicas=2, rank=rank, seed=19)
        assert list(sampler) == list(expected)
        first = list(sampler)
        assert list(sampler) == first
        loader.set_epoch(1)
        expected.set_epoch(1)
        assert list(sampler) == list(expected)
        assert list(sampler) != first
        shards.extend(first)
    n = len(sampler.dataset)
    assert set(shards) == set(range(n))
    assert len(shards) == 2 * ((n + 1) // 2)


def test_unequal_rank_exhaustion_replays_same_shard(monkeypatch):
    from torch.utils.data import Dataset
    from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler

    from veomni.data.data_collator import NoopDataCollator
    from veomni.data.data_loader import build_native_dataloader

    class Candidates(Dataset):
        def __init__(self, length):
            self.length = length
            self.reads = []

        def __len__(self):
            return 4

        def __getitem__(self, index):
            self.reads.append(index)
            return dict(index=index, token_length=self.length)

    counts = []
    for rank, length in ((0, 3), (1, 7)):
        patch_rank(monkeypatch, rank)
        ds = Candidates(length)
        loader = build_native_dataloader(
            ds,
            micro_batch_size=1,
            global_batch_size=2,
            dataloader_batch_size=1,
            max_seq_len=9,
            train_steps=4,
            dyn_bsz=True,
            dyn_bsz_runtime="main",
            bsz_warmup_ratio=0,
            batching_strategy=ActionBatchingStrategy(9, 1),
            collate_fn=NoopDataCollator(),
            num_workers=0,
            prefetch_factor=None,
            pin_memory=False,
            seed=19,
        )
        steps = list(loader)
        assert len(steps) == 4 and all(len(s) == 1 for s in steps)
        assert all(sum(x["token_length"] for x in s[0]) <= 9 for s in steps)
        shard = list(StatefulDistributedSampler(ds, num_replicas=2, rank=rank, seed=19))
        assert ds.reads == (shard * (len(ds.reads) // 2 + 1))[: len(ds.reads)]
        counts.append(len(ds.reads))
    assert counts[0] > counts[1]  # short rank consumes/replays more, without changing step count


@pytest.mark.parametrize(
    "roots,mode,max_actions,use_subtask",
    [
        ((100, 101), "frame_window", 160, False),
        ((100, 101), "segmented", 160, False),
        ((100, 101), "frame_window", -1, False),
        ((100, 101), "segmented", -1, False),
        ((141, 142), "segmented", 160, True),
        ((141, 142), "frame_window", -1, True),
        ((141, 142), "segmented", -1, True),
    ],
    indirect=["roots"],
)
def test_all_window_modes_share_tail_padding(roots, monkeypatch, mode, max_actions, use_subtask):
    import veomni.data.causal_cosmos3.readers.lerobot as reader

    for root, real in zip(roots, (99, 100)):
        start = 7 if use_subtask else 0
        if use_subtask:
            # Leave real content on BOTH sides: padding must not consume it.
            (root / "meta/episodes.jsonl").write_text(
                json.dumps(
                    dict(
                        episode_index=17,
                        action_config=[dict(start_frame=start, end_frame=start + real, action_text="middle")],
                    )
                )
            )
        seen = []

        def decode(path, queries, output, seen=seen, **kwargs):
            seen.extend(queries)
            output.fill(0)

        monkeypatch.setattr(reader, "decode_into", decode)
        ds = dataset(root, candidates=CandidateConfig(mode=mode, max_actions=max_actions, use_subtask=use_subtask))
        ds.video = True
        sample = ds[0]
        window = sample["window"]
        assert len(ds) == 1 and window.start == start and window.real_actions == real and window.actions == 128
        assert sample["caption"] == ("middle" if use_subtask else "fallback")
        expected = (start + np.minimum(np.arange(0, 129, 4), real)) / 30
        np.testing.assert_allclose(seen, expected, rtol=0, atol=1e-7)
        raw = reader.read_window(window, video=False)
        assert raw["state"][: real + 1, 0].tolist() == list(range(start, start + real + 1))
        assert raw["action"][:real, 0].tolist() == list(range(start + 1, start + real + 1))
        assert raw["state"][real + 1 :, 0].tolist() == [start + real] * (128 - real)
        assert raw["action"][real:, 0].tolist() == [start + real] * (128 - real)
        assert sample["action_valid_steps"].tolist() == [True] * real + [False] * (128 - real)
        assert sample["token_length"] == len(sample["text_token_ids"]) + 2 * 9 * 64 + 128 + 4
        # 99: sampled real frames stop at 96; the repeated 99 frame is still padding.
        # 100: frame 100 is real and keeps one additional mixed latent valid.
        assert sample["num_valid_video_latents"] == (7 if real == 99 else 8)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_source_episode_mapping_and_unknown_episode_rejection(roots, monkeypatch):
    from veomni.data.causal_cosmos3.datasets.pipeline import build_dataset

    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["sources"][0]["roots"] = [str(root) for root in roots]
    cfg["sources"][0]["episodes"] = {str(root): [17] for root in roots}
    built = build_dataset(cfg, tokenize)
    assert len(built.datasets) == 2
    assert all(subset.selected_episodes == {17} for subset in built.datasets)
    cfg["sources"][0]["episodes"].pop(str(roots[1]))
    with pytest.raises(ValueError, match="cover exactly"):
        build_dataset(cfg, tokenize)
    cfg["sources"][0]["episodes"] = [999]
    with pytest.raises(ValueError, match="Unknown episodes"):
        split_dataset_config({**cfg, "validation": {"split_ratio": 0.1}})


def add_split_episodes(root, count):
    """Build independent metadata IDs sharing the small synthetic row fixture."""
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    row = pq.read_table(path).to_pylist()[0]
    length = row["dataset_to_index"] - row["dataset_from_index"]
    records = []
    for i in range(count):
        record = {
            **row,
            "episode_index": 100 + 3 * i,
            "dataset_from_index": 100 + length * i,
            "dataset_to_index": 100 + length * (i + 1),
            "data/file_from_offset": 0,
        }
        records.append(record)
    pq.write_table(pa.Table.from_pylist(records), path)
    return [record["episode_index"] for record in records]


def write_source_manifest(path, selections):
    path.write_text(
        json.dumps(
            [
                dict(
                    lerobot_uuid=f"fixture-{i}",
                    dataset_name="manifest-name",
                    lerobot_path=str(root),
                    episodes=episodes,
                )
                for i, (root, episodes) in enumerate(selections.items())
            ]
        ),
        encoding="utf-8",
    )
    return str(path)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("roots", [(75, 41, 60)], indirect=True)
def test_json_sources_match_explicit_episode_selection(roots, tmp_path, monkeypatch, stage, sampling):
    patch_rank(monkeypatch, 0)
    selections = {str(root): add_split_episodes(root, 4)[i::2] for i, root in enumerate(roots[:2])}
    cfg = config([roots[0], roots[2]], sampling, 0)
    cfg["stage"] = stage
    cfg["sources"][0].update(roots=list(selections), episodes=selections, read=dict(decode_threads=1))
    # Keep one separate source on the existing directory-glob path.
    cfg["sources"][1]["roots"] = [str(tmp_path / "[2]")]
    expected = build_dataset(cfg, tokenize)
    manifest = tmp_path / "selected.json"
    cfg["sources"][0]["roots"] = [write_source_manifest(manifest, selections | {str(tmp_path / "unused-dataset"): []})]
    cfg["sources"][0].pop("episodes")
    before = copy.deepcopy(cfg)
    actual = build_dataset(cfg, tokenize)
    assert cfg == before
    assert _split_episode_keys(actual) == _split_episode_keys(expected)
    for left, right in zip(dataset_subsets(actual), dataset_subsets(expected), strict=True):
        assert (left.source, left.root, left.seed, left.decode_threads) == (
            right.source,
            right.root,
            right.seed,
            right.decode_threads,
        )
        np.testing.assert_array_equal(left.windows, right.windows)
    np.testing.assert_equal(actual.state_dict(), expected.state_dict())
    if sampling == "source_weighted":
        np.testing.assert_array_equal(actual._weights, expected._weights)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
def test_json_and_directory_entries_share_one_source(roots, tmp_path, monkeypatch, stage):
    patch_rank(monkeypatch, 0)
    ids = add_split_episodes(roots[1], 3)
    manifest = write_source_manifest(tmp_path / "selected.json", {roots[1]: ids[1:]})
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["stage"] = stage
    cfg["sources"][0]["roots"] = [str(roots[0]), manifest]
    built = build_dataset(cfg, tokenize)
    assert _split_episode_keys(built) == {(str(roots[0]), 17)} | {(str(roots[1]), ep) for ep in ids[1:]}
    assert [subset.source for subset in dataset_subsets(built)] == ["source0", "source0"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
def test_json_episode_split_matches_explicit_config_and_builds_without_manifest(roots, tmp_path, monkeypatch, stage):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    patch_rank(monkeypatch, 0)
    selections = {str(root): add_split_episodes(root, 6)[::2] for root in roots}
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg.update(stage=stage, validation=dict(split_ratio=0.5, seed=73, max_episodes_per_source=2))
    cfg["sources"][0].update(roots=list(selections), episodes=selections)
    expected = split_dataset_config(cfg)
    manifest = tmp_path / "selected.json"
    cfg["sources"][0]["roots"] = [write_source_manifest(manifest, selections)]
    cfg["sources"][0].pop("episodes")
    before, reads = copy.deepcopy(cfg), []
    read_manifest = pipeline._read_source_manifest

    def record_read(path):
        reads.append(path)
        return read_manifest(path)

    monkeypatch.setattr(pipeline, "_read_source_manifest", record_read)
    train, evaluation, summary = split_dataset_config(cfg)
    assert (train, evaluation, summary) == expected
    assert cfg == before
    assert summary["validation_count"] == 2
    # Both partitions own concrete roots and episode lists, independent of the original file.
    manifest.unlink()
    train_keys = _split_episode_keys(build_dataset(train, tokenize))
    validation_keys = _split_episode_keys(build_dataset(evaluation, tokenize))
    assert reads == [manifest]
    assert train_keys and validation_keys and train_keys.isdisjoint(validation_keys)
    assert train_keys | validation_keys == {(root, ep) for root, episodes in selections.items() for ep in episodes}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("split", [False, True])
def test_json_source_rejects_unknown_episodes_with_or_without_split(roots, tmp_path, monkeypatch, stage, split):
    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg.update(stage=stage, validation=dict(split_ratio=0.5))
    cfg["sources"][0]["roots"] = [write_source_manifest(tmp_path / "selected.json", {roots[0]: [17, 999]})]
    with pytest.raises(ValueError, match="Unknown episodes.*999"):
        split_dataset_config(cfg) if split else build_dataset(cfg, tokenize)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("field", ["episodes", "read"])
def test_json_source_rejects_competing_episode_selections(roots, tmp_path, field):
    manifest = write_source_manifest(tmp_path / "selected.json", {roots[0]: [17]})
    source = dict(name="fixture", roots=[manifest])
    source[field] = [17] if field == "episodes" else dict(episodes=[17])
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_source_roots(source)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("duplicate", ["record", "manifest", "directory"])
def test_json_source_rejects_duplicate_roots(roots, tmp_path, duplicate):
    first = tmp_path / "first.json"
    write_source_manifest(first, {roots[0]: [17]})
    entries = [str(first)]
    if duplicate == "record":
        records = json.loads(first.read_text())
        first.write_text(json.dumps(records + records))
    elif duplicate == "manifest":
        entries.append(write_source_manifest(tmp_path / "second.json", {roots[0]: [17]}))
    else:
        entries.append(str(roots[0]))
    with pytest.raises(ValueError, match="Duplicate roots.*fixture"):
        resolve_source_roots(dict(name="fixture", roots=entries))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("selections", [{}, {"unused": []}])
def test_json_source_requires_selected_roots(tmp_path, selections):
    manifest = write_source_manifest(tmp_path / "empty.json", selections)
    with pytest.raises(ValueError, match="No selected roots"):
        resolve_source_roots(dict(name="fixture", roots=[manifest]))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_source_directory_globs_skip_files_and_preserve_literal_paths(tmp_path):
    root = tmp_path / "dataset[0].json"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text("{}")
    (tmp_path / "ignored.txt").write_text("not a dataset")
    (tmp_path / "ignored.json").write_text("not a manifest")
    cfg = dict(name="fixture", roots=[str(tmp_path / "*")])
    resolved = resolve_source_roots(cfg)
    assert resolved == dict(cfg, roots=[str(root)])
    assert resolve_source_roots(resolved) == resolved


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("entry_kind", ["directory", "glob", "json"])
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("split", [False, True])
def test_missing_info_roots_are_skipped_before_split_and_build(roots, tmp_path, monkeypatch, entry_kind, stage, split):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline

    patch_rank(monkeypatch, 0)
    warnings = []
    monkeypatch.setattr(pipeline.logger, "warning_rank0", warnings.append)
    selections = {str(root): add_split_episodes(root, 4)[::2] for root in roots}
    (roots[1] / "meta/info.json").unlink()
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg.update(stage=stage, validation=dict(split_ratio=0.5, seed=73))
    cfg["sources"][0].update(episodes={str(roots[0]): selections[str(roots[0])]})
    expected = copy.deepcopy(cfg)
    source = cfg["sources"][0]
    if entry_kind == "json":
        source["roots"] = [write_source_manifest(tmp_path / "selected.json", selections)]
        source.pop("episodes")
    else:
        source["roots"] = list(selections) if entry_kind == "directory" else [str(tmp_path / "[01]")]
        source["episodes"] = selections
    before = copy.deepcopy(cfg)
    if split:
        actual_train, actual_validation, summary = split_dataset_config(cfg)
        expected_train, expected_validation, expected_summary = split_dataset_config(expected)
        assert summary == expected_summary
        pairs = [(actual_train, expected_train), (actual_validation, expected_validation)]
    else:
        pairs = [(cfg, expected)]
    for actual, clean in pairs:
        assert _split_episode_keys(build_dataset(actual, tokenize)) == _split_episode_keys(
            build_dataset(clean, tokenize)
        )
    assert cfg == before
    assert any(
        "source0" in warning and str(roots[1]) in warning and "meta/info.json" in warning for warning in warnings
    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_missing_info_rejects_empty_source(roots):
    (roots[0] / "meta/info.json").unlink()
    with pytest.raises(ValueError, match="No selected roots.*fixture"):
        resolve_source_roots(dict(name="fixture", roots=[str(roots[0])]))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("invalid", ["json", "version"])
@pytest.mark.parametrize("split", [False, True])
def test_existing_invalid_info_still_fails(roots, monkeypatch, invalid, split):
    patch_rank(monkeypatch, 0)
    path = roots[0] / "meta/info.json"
    path.write_text("{" if invalid == "json" else json.dumps(dict(codebase_version="v2.1")))
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.5)
    error, match = (json.JSONDecodeError, None) if invalid == "json" else (ValueError, "Expected LeRobot v3.0")
    with pytest.raises(error, match=match):
        split_dataset_config(cfg) if split else build_dataset(cfg, tokenize)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("count,ratio,expected", [(1, 0.1, 0), (2, 0.01, 1), (3, 0.99, 2), (100, 0.07, 7)])
def test_auto_episode_split_small_sources_and_rounding(roots, count, ratio, expected):
    add_split_episodes(roots[0], count)
    add_split_episodes(roots[1], 2)
    cfg = config(roots, "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=ratio, seed=73)
    train, evaluation, split = split_dataset_config(cfg)
    record = next(record for record in split["roots"] if record["root"] == str(roots[0]))
    assert len(record["validation_episodes"]) == expected
    assert len(record["train_episodes"]) == count - expected
    if count == 1:
        assert len(train["sources"]) == 2 and len(evaluation["sources"]) == 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("value", [0, 1, -0.1, float("nan"), float("inf"), True, "0.1"])
def test_auto_episode_split_rejects_invalid_ratio(roots, value):
    cfg = config(roots, "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=value)
    with pytest.raises(ValueError, match="split_ratio"):
        split_dataset_config(cfg)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_auto_episode_split_selection_metadata_refresh_and_duplicate_roots(roots):
    ids = add_split_episodes(roots[0], 10)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.25, seed=73)
    cfg["sources"][0]["read"] = {"episodes": ids[::2], "decode_threads": 1}
    train, evaluation, split = split_dataset_config(cfg)
    assert set(split["roots"][0]["eligible_episodes"]) == set(ids[::2])
    assert "episodes" not in train["sources"][0]["read"]
    assert train["sources"][0]["read"]["decode_threads"] == 1
    assert evaluation["sources"][0]["read"]["decode_threads"] == 1
    cfg["sources"].append(copy.deepcopy(cfg["sources"][0]))
    cfg["sources"][-1]["name"] = "duplicate-root"
    with pytest.raises(ValueError, match="unique roots across sources"):
        split_dataset_config(cfg)
    cfg["sources"].pop()
    info = roots[0] / "meta/info.json"
    content = json.loads(info.read_text())
    content["fps"] = 31
    info.write_text(json.dumps(content))
    assert split_dataset_config(cfg)[2] == split


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_auto_episode_split_recomputes_current_inputs_without_persistence(roots, tmp_path):
    add_split_episodes(roots[0], 20)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.25, seed=73)
    split = split_dataset_config(cfg)[2]
    assert split["validation_count"] == 5
    assert split_dataset_config(cfg)[2] == split
    cfg["validation"]["seed"] += 1
    changed = split_dataset_config(cfg)[2]
    assert changed["seed"] == 74 and changed["split_id"] != split["split_id"]
    cfg["validation"]["split_ratio"] = 0.5
    assert split_dataset_config(cfg)[2]["validation_count"] == 10
    add_split_episodes(roots[0], 25)
    refreshed = split_dataset_config(cfg)[2]
    assert refreshed["train_count"] == 12 and refreshed["validation_count"] == 13
    assert not list(tmp_path.rglob("data_split.json"))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize(
    "ratio,cap,expected",
    [(0.25, None, 5), (0.25, 2, 2), (0.25, 5, 5), (0.25, 10, 5), (0.01, 1, 1), (0.99, 100, 19)],
)
def test_source_split_episode_cap_uses_smaller_quota_and_retains_training(roots, stage, ratio, cap, expected):
    complete = {(str(root), ep) for root in roots for ep in add_split_episodes(root, 10)}
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["stage"] = stage
    cfg["sources"][0]["roots"] = [str(root) for root in roots]
    cfg["validation"] = dict(split_ratio=ratio, seed=73, max_episodes_per_source=cap)
    original = copy.deepcopy(cfg)
    train, evaluation, manifest = split_dataset_config(cfg)
    assert cfg == original
    assert split_dataset_config(cfg) == (train, evaluation, manifest)
    assert manifest["validation_count"] == expected and manifest["train_count"] == 20 - expected
    assert manifest["max_episodes_per_source"] == cap
    assert evaluation["validation"] == {"seed": 73}
    selected = {
        (root, ep) for source in evaluation["sources"] for root, ids in source["episodes"].items() for ep in ids
    }
    training = {(root, ep) for source in train["sources"] for root, ids in source["episodes"].items() for ep in ids}
    assert selected.isdisjoint(training) and selected | training == complete
    unlimited = copy.deepcopy(cfg)
    unlimited["validation"].pop("max_episodes_per_source")
    unlimited_eval = split_dataset_config(unlimited)[1]
    unlimited_selected = {
        (root, ep) for source in unlimited_eval["sources"] for root, ids in source["episodes"].items() for ep in ids
    }
    assert selected <= unlimited_selected


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("cap", [0, -1, True, False, 1.5, "10", float("nan"), float("inf"), [], {}])
def test_source_split_rejects_invalid_episode_cap(roots, cap):
    cfg = config(roots, "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.05, max_episodes_per_source=cap)
    with pytest.raises(ValueError, match="max_episodes_per_source must be a positive integer or null"):
        split_dataset_config(cfg)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_source_split_applies_cap_after_root_episode_prefilters(roots):
    selected = {str(root): add_split_episodes(root, 20)[::2] for root in roots}
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["sources"][0].update(roots=[str(root) for root in roots], episodes=selected)
    cfg["validation"] = dict(split_ratio=0.5, seed=73, max_episodes_per_source=3)
    train, evaluation, manifest = split_dataset_config(cfg)
    assert manifest["sources"][0]["eligible_count"] == 20
    assert manifest["validation_count"] == 3 and manifest["train_count"] == 17
    for record in manifest["roots"]:
        assert record["eligible_episodes"] == selected[record["root"]]
    for partition in (train, evaluation):
        for root, ids in partition["sources"][0]["episodes"].items():
            assert set(ids) <= set(selected[root])


def _split_subsets(dataset):
    if isinstance(dataset, LeRobotDataset):
        return [dataset]
    if hasattr(dataset, "dataset"):
        return _split_subsets(dataset.dataset)
    children = getattr(dataset, "datasets", getattr(dataset, "_datasets", ()))
    return [subset for child in children for subset in _split_subsets(child)]


def _split_episode_keys(dataset):
    return {(subset.root, episode) for subset in _split_subsets(dataset) for episode in subset.selected_episodes}


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("roots", [(1, 2, 3, 4, 6)], indirect=True)
@pytest.mark.parametrize(
    "offset,first,trim,eligible",
    [
        (None, 0, 0, [1, 2, 3, 4]),
        (-2, 2, 0, [3, 4]),
        (0, 0, 0, [1, 2, 3, 4]),
        (1, 0, 0, [1, 2, 3, 4]),
        (3, 0, 2, [3, 4]),
    ],
)
def test_episode_split_dataset_and_reader_share_frame_bounds(roots, monkeypatch, offset, first, trim, eligible):
    from veomni.data.causal_cosmos3 import plan_window

    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["stage"] = "video" if offset is None else "action"
    cfg["sources"][0].update(roots=[str(root) for root in roots], columns={"target_offset": offset})
    if offset not in (None, 0):
        cfg["sources"][0]["columns"].update(target="state_unified", target_mask="mask_state")
    cfg["candidates"]["use_subtask"] = False
    cfg["validation"] = dict(split_ratio=0.5, seed=73)
    train, evaluation, manifest = split_dataset_config(cfg)
    for i, record in enumerate(manifest["roots"]):
        assert record["eligible_episodes"] == ([17] if i in eligible else [])
        assert record["excluded_episodes"] == ([] if i in eligible else [17])
    datasets = [build_dataset(partition, tokenize) for partition in (train, evaluation)]
    train_keys, eval_keys = map(_split_episode_keys, datasets)
    assert train_keys.isdisjoint(eval_keys)
    assert train_keys | eval_keys == {(str(roots[i]), 17) for i in eligible}
    lengths = {str(root): length for root, length in zip(roots, (1, 2, 3, 4, 6), strict=True)}
    for built in datasets:
        for subset in _split_subsets(built):
            stop = lengths[subset.root] - trim
            assert subset.windows[:, 1:3].tolist() == [[first, stop - first - 1]]
            window, _, _ = subset.plan_read_window(0)
            assert window.start == first and window.real_intervals == stop - first - 1
            assert bool(subset[0])  # The short window is readable with shared tail padding.
            ep, _, _, _ = subset.get_window_metadata(0)
            for invalid_start in (first - 1, stop - 1):
                with pytest.raises(IndexError, match="outside legal frame interval"):
                    plan_window(
                        subset.root,
                        17,
                        invalid_start,
                        1,
                        info=subset.info,
                        ep=ep,
                        columns=window.columns,
                    )


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
def test_video_episode_split_builds_without_action_data(video_root, monkeypatch, sampling):
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.data.causal_cosmos3.datasets.split as split

    patch_rank(monkeypatch, 0)
    ids = add_split_episodes(video_root, 6)[1:]
    cfg = config([video_root], sampling, 0)
    cfg["stage"] = "video"
    cfg["validation"] = dict(split_ratio=0.5, seed=73, max_episodes_per_source=2)
    cfg["sources"][0].update(
        episodes=ids, statistics="/not/read/by/video.json", columns={"invalid_action_option": True}
    )
    original = copy.deepcopy(cfg)

    def fail(*args, **kwargs):
        raise AssertionError("Video splitting/building must not initialize Action dependencies")

    monkeypatch.setattr(split, "ActionColumns", fail)
    for name in ("Geometry", "ActionColumns", "ActionProcessor"):
        monkeypatch.setattr(pipeline, name, fail)
    train, evaluation, manifest = split_dataset_config(cfg)
    assert cfg == original
    assert split_dataset_config(cfg) == (train, evaluation, manifest)
    assert manifest["train_count"] == 3 and manifest["validation_count"] == 2
    training, heldout = [build_dataset(partition, tokenize) for partition in (train, evaluation)]
    train_keys, eval_keys = map(_split_episode_keys, (training, heldout))
    assert train_keys.isdisjoint(eval_keys)
    assert train_keys | eval_keys == {(str(video_root), ep) for ep in ids}
    for built in (training, heldout):
        for subset in _split_subsets(built):
            assert isinstance(subset, VideoDataset)
            assert subset[0]["mode"] == "video"


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["Video", "unknown", None])
def test_episode_split_rejects_unknown_stage(stage):
    with pytest.raises(ValueError, match="stage must be action or video"):
        split_dataset_config({"stage": stage})


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("extra_options", [{}, {"description": "validation run metadata"}])
def test_auto_episode_split_disjoint_complete_deterministic_and_datasets(roots, monkeypatch, sampling, extra_options):
    import pickle
    import random

    patch_rank(monkeypatch, 0)
    complete = {(str(root), ep) for root, count in zip(roots, (10, 3)) for ep in add_split_episodes(root, count)}
    cfg = config(roots, sampling, 0)
    cfg["validation"] = dict(split_ratio=0.2, seed=73, **extra_options)
    original = copy.deepcopy(cfg)
    before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state())
    train, evaluation, manifest = split_dataset_config(cfg)
    assert cfg == original
    assert random.getstate() == before[0] and pickle.dumps(np.random.get_state()) == before[1]
    assert torch.equal(torch.get_rng_state(), before[2])
    assert manifest["train_count"] == 10 and manifest["validation_count"] == 3
    for record in manifest["roots"]:
        assert set(record["train_episodes"]).isdisjoint(record["validation_episodes"])
    training, heldout = (build_dataset(partition, tokenize) for partition in (train, evaluation))
    train_keys, eval_keys = _split_episode_keys(training), _split_episode_keys(heldout)
    assert train_keys.isdisjoint(eval_keys) and train_keys | eval_keys == complete
    assert len(train_keys) == 10 and len(eval_keys) == 3
    assert sum(len(subset) for subset in _split_subsets(heldout)) == 95
    items = list(iter_validation_batches(heldout, 0, 2, seed=73))
    assert len(items) == 144
    assert all(
        (item["record"]["identity"]["root"], item["record"]["identity"]["episode"]) not in train_keys for item in items
    )
    reordered = copy.deepcopy(cfg)
    reordered["sources"].reverse()
    patch_rank(monkeypatch, 1)
    assert split_dataset_config(reordered)[2] == manifest
    cfg["validation"]["seed"] += 1
    assert split_dataset_config(cfg)[2]["split_id"] != manifest["split_id"]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("stale_files", [False, True])
@pytest.mark.parametrize("cap,expected_count", [(None, 2), (1, 1), (3, 2)])
@pytest.mark.parametrize("stage", ["action", "video"])
def test_trainer_auto_episode_split_uses_one_complete_source_config(
    roots, tmp_path, monkeypatch, resume, stale_files, cap, expected_count, stage
):
    args, dataset_config = action_args(tmp_path, roots, monkeypatch, "sample_uniform")
    add_split_episodes(roots[0], 5)
    add_split_episodes(roots[1], 3)
    cfg = dataset_config
    if stage == "video":
        cfg["stage"] = stage
        args.model.model_config.update(action_interface="none", state_dim=0)
    cfg["sources"] = [{**cfg["sources"][0], "roots": [str(root) for root in roots]}]
    cfg["color_jitter"] = dict(enabled=True, brightness=0.3, contrast=0.1, saturation=0.2, hue=0.0)
    cfg["validation"] = dict(split_ratio=0.2, seed=73, max_episodes_per_source=cap)
    Path(args.data.train_path).write_text(yaml.safe_dump(cfg))
    output, checkpoint = tmp_path / "split-output", tmp_path / "resume-checkpoint"
    args.train.checkpoint.output_dir = str(output)
    args.train.checkpoint.load_path = str(checkpoint) if resume else None
    if stale_files:
        for directory in (output, checkpoint):
            directory.mkdir()
            (directory / "data_split.json").write_text("old split must never be read or overwritten")
    parallel = SimpleNamespace(dp_rank=0, dp_size=2, dp_group=None, sp_size=1)
    trainer = CausalCosmos3Trainer.__new__(CausalCosmos3Trainer)
    trainer.tokenize = tokenize
    trainer.dataset_config = copy.deepcopy(cfg)
    trainer.base = SimpleNamespace(
        args=args,
        data_transform=tokenize,
        model=SimpleNamespace(parallel_state=parallel),
        _setup=lambda args: torch.device("cpu"),
    )
    trainer._setup()
    assert args.model.condition_model_cfg["stage"] == stage
    assert trainer.dataset_config == cfg
    # Both splits must use the configuration resolved before model creation.
    Path(args.data.train_path).unlink()
    trainer._build_dataset()
    assert trainer.dataset_config == cfg
    assert yaml.safe_load((output / "dataset_config.yaml").read_text()) == cfg
    manifest = trainer.base.episode_split_manifest
    assert manifest["stratify"] == "source" and manifest["max_episodes_per_source"] == cap
    assert manifest["train_count"] == 8 - expected_count and manifest["validation_count"] == expected_count
    assert trainer.base.validation_config["validation"] == {"seed": 73}
    fixed_dataset = trainer.base.validation_dataset
    assert hasattr(fixed_dataset, "datasets")
    assert all(isinstance(ds, ActionDataset if stage == "action" else VideoDataset) for ds in fixed_dataset.datasets)
    assert all(ds.color_jitter.active for ds in dataset_subsets(trainer.base.train_dataset))
    assert all(not ds.color_jitter.active for ds in dataset_subsets(fixed_dataset))
    assert trainer.base.validation_config["color_jitter"] == {**cfg["color_jitter"], "enabled": False}
    train_keys = _split_episode_keys(trainer.base.train_dataset)
    eval_keys = _split_episode_keys(build_dataset(trainer.base.validation_config, tokenize))
    assert train_keys.isdisjoint(eval_keys) and len(train_keys | eval_keys) == 8
    assert len(eval_keys) == expected_count
    assert {(ds.root, ep) for ds in dataset_subsets(fixed_dataset) for ep in ds.selected_episodes} == eval_keys
    if stale_files:
        for directory in (output, checkpoint):
            assert (directory / "data_split.json").read_text() == "old split must never be read or overwritten"
    else:
        assert (output / "dataset_config.yaml").is_file() and not checkpoint.exists()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("roots", [(75, 41, 66, 70, 50, 60)], indirect=True)
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("ratio,cap,expected_per_source", [(0.05, None, 1), (0.5, 3, 3)])
def test_episode_split_pools_each_source_and_caps_each_independently(
    roots, monkeypatch, sampling, ratio, cap, expected_per_source
):
    patch_rank(monkeypatch, 0)
    complete = {
        (str(root), ep)
        for root, count in zip(roots, (10, 10, 9, 11, 1, 19), strict=True)
        for ep in add_split_episodes(root, count)
    }
    cfg = config(roots, sampling, 0)
    sources = []
    for index, name in enumerate(("agibot", "robotwin", "egosuite")):
        source = cfg["sources"][index * 2]
        source.update(name=name, roots=[str(root) for root in roots[index * 2 : index * 2 + 2]])
        sources.append(source)
    cfg["sources"] = sources
    cfg["validation"] = dict(split_ratio=ratio, seed=73, max_episodes_per_source=cap)
    train, evaluation, manifest = split_dataset_config(cfg)
    expected_count = expected_per_source * 3
    assert manifest["train_count"] == 60 - expected_count and manifest["validation_count"] == expected_count
    assert all(source["eligible_count"] == 20 for source in manifest["sources"])
    assert all(source["validation_count"] == expected_per_source for source in manifest["sources"])
    assert split_dataset_config(cfg) == (train, evaluation, manifest)
    reordered = copy.deepcopy(cfg)
    reordered["sources"].reverse()
    for source in reordered["sources"]:
        source["roots"].reverse()
        source["weight"] = 0 if source["name"] == "egosuite" else 10
    reordered["seed"] = 123456
    patch_rank(monkeypatch, 1)
    assert split_dataset_config(reordered)[2] == manifest
    renamed = copy.deepcopy(cfg)
    for source in renamed["sources"]:
        source["name"] += "-renamed"
    assert {record["root"]: record["validation_episodes"] for record in split_dataset_config(renamed)[2]["roots"]} == {
        record["root"]: record["validation_episodes"] for record in manifest["roots"]
    }
    training, heldout = (build_dataset(partition, tokenize) for partition in (train, evaluation))
    train_keys, eval_keys = _split_episode_keys(training), _split_episode_keys(heldout)
    assert train_keys.isdisjoint(eval_keys) and train_keys | eval_keys == complete
    assert len(train_keys) == 60 - expected_count and len(eval_keys) == expected_count
    assert {(ds.root, ep) for ds in dataset_subsets(heldout) for ep in ds.selected_episodes} == eval_keys
    duplicate = copy.deepcopy(cfg)
    duplicate["sources"][1]["name"] = duplicate["sources"][0]["name"]
    with pytest.raises(ValueError, match="unique source names"):
        split_dataset_config(duplicate)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_source_split_pools_singleton_roots_and_preserves_root_statistics(roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], "sample_uniform", 0)
    cfg["sources"][0]["roots"] = [str(root) for root in roots]
    cfg["sources"][0]["statistics"] = "{root}/meta/stats.json"
    cfg["validation"] = dict(split_ratio=0.05, seed=73)
    for index, root in enumerate(roots):
        values = statistics()
        values["action"]["high"][0] += index + 1
        (root / "meta/stats.json").write_text(json.dumps(values))
    train, evaluation, manifest = split_dataset_config(cfg)
    assert manifest["train_count"] == manifest["validation_count"] == 1
    assert set(train["sources"][0]["roots"]).isdisjoint(evaluation["sources"][0]["roots"])
    for partition in (train, evaluation):
        assert partition["sources"][0]["statistics"] == cfg["sources"][0]["statistics"]
        for subset in _split_subsets(build_dataset(partition, tokenize)):
            expected = json.loads((Path(subset.root) / "meta/stats.json").read_text())
            np.testing.assert_array_equal(subset.processor.statistics["action"][1], expected["action"]["high"])
    cfg = config(roots, "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.05, seed=73)
    with pytest.raises(ValueError, match="at least one source with two eligible episodes"):
        split_dataset_config(cfg)
    add_split_episodes(roots[1], 2)
    train, evaluation, manifest = split_dataset_config(cfg)
    assert manifest["train_count"] == 2 and manifest["validation_count"] == 1
    assert train["sources"][0]["episodes"][str(roots[0])] == [17]
    assert len(evaluation["sources"]) == 1 and evaluation["sources"][0]["roots"] == [str(roots[1])]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("seed", [-1, 2**63, True, 1.5, "73", None])
def test_auto_episode_split_rejects_invalid_seed(roots, seed):
    cfg = config(roots, "sample_uniform", 0)
    cfg["validation"] = dict(split_ratio=0.05, seed=seed)
    with pytest.raises(ValueError, match="validation.seed"):
        split_dataset_config(cfg)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("roots", [(75, 41), (75, 41, 38)], indirect=True)
def test_validation_fixed_windows_modes_padding_and_read_order(roots, monkeypatch, sampling):
    import pickle
    import random

    from veomni.data.causal_cosmos3.datasets.pipeline import build_sample_dataloader
    from veomni.data.data_collator import UnpackDataCollator

    patch_rank(monkeypatch, 0)
    evaluation = config(roots[1:2], sampling, 0)
    evaluation["sources"][0]["roots"] = [str(root) for root in roots[1:]]
    evaluation["sample"].update(mode="joint", mode_weights=[1, 0, 0])
    evaluation["validation"] = dict(seed=73)
    fixed_dataset = build_dataset({**evaluation, "sampling": "sample_uniform"}, tokenize)
    window_count = len(fixed_dataset)
    assert window_count == (9 if len(roots) == 2 else 15)
    subsets = dataset_subsets(fixed_dataset)
    batches = iter_validation_batches(fixed_dataset, seed=73)
    from unittest.mock import patch

    with patch.object(subsets[0], "make_sample", wraps=subsets[0].make_sample) as make_sample:
        make_sample.assert_not_called()
        first = next(batches)
        make_sample.assert_called_once()
    expected_items = [first, *batches]
    assert len(expected_items) == 3 * window_count
    assert [item["record"]["identity"]["start"] for item in expected_items[:9]] == list(range(9))
    modes = ("forward_dynamics", "inverse_dynamics", "policy")
    assert [item["record"]["mode"] for item in expected_items] == [mode for mode in modes for _ in range(window_count)]
    expected = {(item["record"]["mode"], fingerprint(item["record"]["identity"])): item for item in expected_items}
    schedules = [list(iter_validation_batches(fixed_dataset, rank, 2, seed=73)) for rank in (0, 1)]
    assert len(schedules[0]) == len(schedules[1]) == 3 * ((window_count + 1) // 2)
    real = [
        (item["record"]["mode"], fingerprint(item["record"]["identity"]))
        for items in schedules
        for item in items
        if item["weight"]
    ]
    assert sorted(real) == sorted(expected)
    assert sum(item["weight"] == 0 for items in schedules for item in items) == 3
    # Pad each nine-window mode independently before splitting it across two ranks.
    if window_count == 9 and sampling == "sample_uniform":
        windows = ValidationDataset(fixed_dataset, 2, seed=73, indices=build_validation_indices(fixed_dataset))
        assert len(windows) == 3 * 10
        sampler = windows.sampler(rank=1)
        assert list(sampler) == list(range(1, 30, 2))
        loader = build_sample_dataloader(
            windows,
            sampler=sampler,
            batch_size=1,
            collate_fn=UnpackDataCollator(),
            num_workers=2,
            persistent_workers=True,
        )
        expected_rank = [expected_items[i * 9 + j] for i in range(3) for j in (1, 3, 5, 7, 0)]
        for _ in range(2):
            actual = list(loader)
            assert [item["record"] for item in actual] == [item["record"] for item in expected_rank]
            assert [item["weight"] for item in actual] == [1, 1, 1, 1, 0] * 3
    for rank in range(5):
        assert len(list(iter_validation_batches(fixed_dataset, rank, 5, seed=73))) == 3 * ((window_count + 4) // 5)
    histories = {}
    for item in expected_items:
        record = item["record"]
        histories.setdefault(fingerprint(record["identity"]), set()).add(record["history_blocks"])
    assert all(len(values) == 1 for values in histories.values())
    # Rank assignment, root order, and previous validation passes cannot change a sample.
    patch_rank(monkeypatch, 1)
    evaluation["sources"][0]["roots"].reverse()
    other_dataset = build_dataset({**evaluation, "sampling": "sample_uniform"}, tokenize)
    for rank in (1, 0):
        for item in iter_validation_batches(other_dataset, rank, 2, seed=73):
            record = item["record"]
            reference_item = expected[(record["mode"], fingerprint(record["identity"]))]
            assert record == reference_item["record"]
            actual, reference = item["batch"]["samples"][0], reference_item["batch"]["samples"][0]
            for key in (
                "mode",
                "history_blocks",
                "prompt",
                "token_length",
                "condition_frame_indexes_vision",
                "condition_frame_indexes_action",
                "image_size",
            ):
                assert actual[key] == reference[key]
            torch.testing.assert_close(actual["text_token_ids"], reference["text_token_ids"], atol=0, rtol=0)
            torch.testing.assert_close(actual["action"], reference["action"], atol=0, rtol=0)
    assert all(ds.rng is None for ds in subsets + dataset_subsets(other_dataset))
    before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state())
    repeated = list(iter_validation_batches(fixed_dataset, 0, 2, seed=73))
    assert [item["record"] for item in repeated] == [item["record"] for item in schedules[0]]
    assert random.getstate() == before[0] and pickle.dumps(np.random.get_state()) == before[1]
    assert torch.equal(before[2], torch.get_rng_state())


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("sampling", ["sample_uniform", "source_weighted"])
@pytest.mark.parametrize("full_history", [False, True])
def test_video_validation_covers_windows_and_preserves_rng(video_root, roots, monkeypatch, sampling, full_history):
    import pickle
    import random

    patch_rank(monkeypatch, 0)
    cfg = config(roots[:1], sampling, 0)
    cfg.update(stage="video", geometry=dict(latent_block_size=3))
    cfg["sources"][0]["roots"] = [str(root) for root in roots]
    cfg["sources"][0].pop("statistics")
    cfg["candidates"]["start_stride"] = 5
    cfg["sample"].update(full_history=full_history, history_range=[2, 32])
    built = build_dataset(cfg, tokenize)
    subsets = dataset_subsets(built)
    assert all(subset.rng is None for subset in subsets)
    expected = list(iter_validation_batches(built, seed=73))
    assert len(expected) == sum(map(len, subsets)) == 11
    assert all(subset.rng is None for subset in subsets)
    records = {fingerprint(item["record"]["identity"]): item for item in expected}
    assert len(records) == len(expected)
    assert {item["record"]["window"]["video_stride"] for item in expected} == {1, 2}
    for item in expected:
        record, sample = item["record"], item["batch"]["samples"][0]
        assert item["weight"] == 1 and record["mode"] == sample["mode"] == "video"
        assert set(record["seeds"]) == {"time", "video"}
        assert record["geometry"] == dict(
            latent_block_size=3, temporal_compression=4, spatial_compression=16, patch_size=2
        )
        assert record["window"]["columns"] is None and "action" not in sample
        assert "real_actions" not in record["identity"] and "actions" not in record["identity"]
        assert record["identity"]["real_intervals"] == sample["window"].real_intervals
        assert record["history_blocks"] == sample["history_blocks"]
        if full_history:
            assert sample["history_blocks"] == 1 + (sample["window"].video_frames - 1) // 4
        else:
            assert 2 <= sample["history_blocks"] <= 32
    # Validation must preserve an already-used training RNG, as well as an uninitialized one.
    for subset in subsets:
        subset._get_rng().integers(100, size=7)
    before = copy.deepcopy(built.state_dict())
    global_before = (random.getstate(), pickle.dumps(np.random.get_state()), torch.get_rng_state())
    for world_size in (2, 13):
        schedules = [list(iter_validation_batches(built, rank, world_size, seed=73)) for rank in range(world_size)]
        rounds = (len(expected) + world_size - 1) // world_size
        assert all(len(items) == rounds for items in schedules)
        real = [fingerprint(item["record"]["identity"]) for items in schedules for item in items if item["weight"]]
        assert sorted(real) == sorted(records)
        for items in schedules:
            for item in items:
                reference = records[fingerprint(item["record"]["identity"])]
                assert item["record"] == reference["record"]
                actual, sample = item["batch"]["samples"][0], reference["batch"]["samples"][0]
                for key in ("history_blocks", "token_length", "prompt", "num_valid_video_latents"):
                    assert actual[key] == sample[key]
                torch.testing.assert_close(actual["text_token_ids"], sample["text_token_ids"], atol=0, rtol=0)
    np.testing.assert_equal(built.state_dict(), before)
    assert random.getstate() == global_before[0] and pickle.dumps(np.random.get_state()) == global_before[1]
    assert torch.equal(torch.get_rng_state(), global_before[2])
    cfg["sources"][0]["roots"].reverse()
    patch_rank(monkeypatch, 1)
    other = build_dataset(cfg, tokenize)
    assert [item["record"] for item in iter_validation_batches(other, seed=73)] == [
        item["record"] for item in expected
    ]
    changed = next(iter_validation_batches(other, seed=74))["record"]
    assert changed["identity"] == expected[0]["record"]["identity"]
    assert changed["history_seed"] != expected[0]["record"]["history_seed"]
    assert all(changed["seeds"][stream] != expected[0]["record"]["seeds"][stream] for stream in ("time", "video"))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_validation_rejects_mixed_stages(roots):
    from veomni.data.causal_cosmos3.datasets.dataset import StatefulConcatDataset

    mixed = StatefulConcatDataset([dataset(roots[0]), video_dataset(roots[1])])
    with pytest.raises(ValueError, match="single dataset stage"):
        next(iter_validation_batches(mixed))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("actions_per_block", [32, 64])
@pytest.mark.parametrize("full_history,expected", [(False, 3), (True, 5)])
def test_history_budget_counts_latents_for_training_and_validation(roots, actions_per_block, full_history, expected):
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    ds = dataset(
        roots[1],
        geometry=Geometry(actions_per_block=actions_per_block),
        candidates=CandidateConfig(max_actions=64),
        mode="policy",
        full_history=full_history,
        history_range=(3, 3),
    )
    training = ds[0]
    validation = next(iter_validation_batches(ds))
    assert training["history_blocks"] == expected
    assert validation["batch"]["samples"][0]["history_blocks"] == expected
    assert validation["record"]["history_blocks"] == expected
    assert training["window"].actions == 64
    assert ds.make_sample(0, mode="policy", history=1)["history_blocks"] == 1


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("mode", ["forward_dynamics", "inverse_dynamics", "policy", "video"])
def test_validation_single_mode_short_episode_and_read_failure(roots, monkeypatch, mode):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    patch_rank(monkeypatch, 0)
    cfg = config(roots[1:], "sample_uniform", 0)
    cfg["candidates"]["max_actions"] = 160
    cfg["sample"]["full_history"] = True
    if mode == "video":
        cfg["stage"] = "video"
    else:
        cfg["sample"]["mode"] = mode
    fixed_dataset = build_dataset(cfg, tokenize)
    items = list(iter_validation_batches(fixed_dataset))
    assert len(items) == len(fixed_dataset) == 1
    item = items[0]["batch"]["samples"][0]
    assert item["mode"] == mode
    if mode == "video":
        assert item["history_blocks"] == 11 and "action" not in item
        assert item["window"].real_intervals == item["window"].intervals == 40
    else:
        assert item["history_blocks"] == 5
        assert item["real_action_steps"] == 40 and item["window"].actions == 64
        assert item["action_valid_steps"].sum() == 40
    padded = list(iter_validation_batches(fixed_dataset, 1, 2))
    assert len(padded) == 1 and padded[0]["weight"] == 0
    assert padded[0]["record"] == items[0]["record"]

    def failed_read(*args, **kwargs):
        raise OSError("validation read failure")

    monkeypatch.setattr(module, "read_window", failed_read)
    for rank in range(2):
        skipped = list(iter_validation_batches(fixed_dataset, rank, 2))
        assert len(skipped) == 1 and skipped[0]["weight"] == 0
        assert skipped[0]["batch"] == {"samples": []}
        assert skipped[0]["record"] == items[0]["record"]
    assert dataset_subsets(fixed_dataset)[0].rng is None


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("failed_start", [0, 1, 8])
def test_validation_read_failures_continue_without_changing_dp_rounds(roots, monkeypatch, stage, failed_start):
    import veomni.data.causal_cosmos3.datasets.dataset as module

    patch_rank(monkeypatch, 0)
    cfg = config(roots[1:], "sample_uniform", 0)
    cfg["stage"] = stage
    fixed_dataset = build_dataset(cfg, tokenize)
    modes = ("video",) if stage == "video" else ("forward_dynamics", "inverse_dynamics", "policy")
    original = module.read_window

    def read(window, **kwargs):
        if window.start == failed_start:
            raise OSError("validation read failure")
        return original(window, **kwargs)

    monkeypatch.setattr(module, "read_window", read)
    rounds = [list(iter_validation_batches(fixed_dataset, rank, 2)) for rank in range(2)]
    assert len(rounds[0]) == len(rounds[1]) == 5 * len(modes)
    items = rounds[0] + rounds[1]
    failed = [item for item in items if not item["batch"]["samples"]]
    assert len(failed) == (2 if failed_start == 0 else 1) * len(modes)
    assert all(item["weight"] == 0 and item["record"]["identity"]["start"] == failed_start for item in failed)
    for mode in modes:
        counted = [item for item in items if item["weight"] and item["record"]["mode"] == mode]
        assert sorted(item["batch"]["samples"][0]["candidate_index"] for item in counted) == [
            index for index in range(9) if index != failed_start
        ]
    assert dataset_subsets(fixed_dataset)[0].rng is None


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_validation_seed_changes_preserve_candidate_identity(roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    evaluation = config(roots[1:], "sample_uniform", 0)
    fixed_dataset = build_dataset(evaluation, tokenize)
    original = next(iter_validation_batches(fixed_dataset))["record"]
    assert original == next(iter_validation_batches(fixed_dataset, seed=42))["record"]
    changed = next(iter_validation_batches(fixed_dataset, seed=74))["record"]
    assert original["identity"] == changed["identity"]
    assert original["history_seed"] != changed["history_seed"]
    assert all(original["seeds"][stream] != changed["seeds"][stream] for stream in ("time", "video", "action"))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize(
    "candidates",
    [
        dict(mode="frame_window", start_stride=1),
        dict(mode="frame_window", start_stride=5),
        dict(mode="segmented", use_subtask=True),
        dict(mode="segmented", use_subtask=False, overlap=5),
    ],
)
def test_validation_enumerates_all_training_candidates_and_preserves_samples(roots, monkeypatch, candidates):
    from dataclasses import asdict

    patch_rank(monkeypatch, 0)
    evaluation = config(roots[:1], "sample_uniform", 0)
    evaluation["sources"][0]["candidates"] = candidates
    evaluation["sample"]["mode"] = "forward_dynamics"
    fixed_dataset = build_dataset(evaluation, tokenize)
    expected = dataset_subsets(build_dataset(evaluation, tokenize))[0]
    items = list(iter_validation_batches(fixed_dataset))
    assert len(items) == len(expected)
    assert [item["record"]["candidate_index"] for item in items] == list(range(len(expected)))
    if candidates == dict(mode="frame_window", start_stride=1):
        assert len(expected) == 43
    for i, item in enumerate(items):
        entry = item["record"]
        window, caption, fps = expected.plan_read_window(i)
        assert entry["window"] == asdict(window) and entry["caption"] == caption and entry["source_fps"] == fps
        reference = expected.make_sample(i, mode="forward_dynamics", history=entry["history_blocks"])
        actual = item["batch"]["samples"][0]
        for key in ("prompt", "token_length", "real_action_steps", "history_blocks", "condition_frame_indexes_vision"):
            assert actual[key] == reference[key]
        for key in ("action", "state", "text_token_ids", "action_valid_steps"):
            if key in reference:
                torch.testing.assert_close(actual[key], reference[key], atol=0, rtol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("roots", [(75, 33)], indirect=True)
def test_validation_preserves_subtask_extents_with_equal_padded_lengths(roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    evaluation = config(roots[1:], "sample_uniform", 0)
    evaluation["candidates"].update(mode="segmented", use_subtask=True)
    fixed_dataset = build_dataset(evaluation, tokenize)
    items = list(iter_validation_batches(fixed_dataset))
    assert len(fixed_dataset) == 2 and len(items) == 6
    first, second = (item["record"] for item in items[:2])
    assert (first["window"]["start"], second["window"]["start"]) == (0, 20)
    assert (first["window"]["real_actions"], second["window"]["real_actions"]) == (20, 12)
    assert first["window"]["actions"] == second["window"]["actions"] == 32
    assert (first["caption"], second["caption"]) == ("first", "second")
    assert first["identity"] != second["identity"]
    assert items[0]["batch"]["samples"][0]["prompt"] != items[1]["batch"]["samples"][0]["prompt"]
    for item, real, valid_latents in zip(items[:2], (20, 12), (3, 2)):
        sample = item["batch"]["samples"][0]
        assert sample["action_valid_steps"].tolist() == [True] * real + [False] * (32 - real)
        assert sample["num_valid_video_latents"] == valid_latents


def _validation_gloo_worker(rank, evaluation, output_dir, endpoint):
    from contextlib import nullcontext
    from datetime import timedelta

    import torch.distributed as dist

    import veomni.data.causal_cosmos3.datasets.dataset as action_data
    import veomni.data.causal_cosmos3.datasets.pipeline as pipeline
    import veomni.trainer.causal_cosmos3 as validation

    dist.init_process_group("gloo", rank=rank, world_size=2, store=endpoint.connect(), timeout=timedelta(seconds=60))
    parallel = SimpleNamespace(dp_rank=rank, dp_size=2, dp_group=dist.group.WORLD, sp_size=1)
    pipeline.get_parallel_state = lambda: parallel
    validation.use_parallel_state = lambda state: nullcontext()
    validation.get_device_rng_state = torch.get_rng_state
    validation.set_device_rng_state = torch.set_rng_state

    stage = evaluation.get("stage", "action")
    expected_modes = (("video", 10),) if stage == "video" else (("fd", 10), ("id", 20), ("policy", 30))

    class Condition(torch.nn.Module):
        config = SimpleNamespace(stage=stage, to_dict=lambda: {"stage": stage})
        fail = False

        def __init__(self):
            super().__init__()
            self.generator = torch.Generator().manual_seed(7)

        def rng_state_dict(self):
            return {"noise": self.generator.get_state()}

        def load_rng_state_dict(self, state):
            self.generator.set_state(state["noise"])

        def get_condition(self, samples):
            if self.fail and rank == 1:
                raise OSError("rank-local VAE failure")
            return {"samples": samples}

    class Runtime:
        calls = 0
        parallel_state = parallel

        def __init__(self):
            self.model = torch.nn.Linear(1, 1)
            self.model.config = SimpleNamespace(to_dict=lambda: {})
            self.condition_model = Condition()

        def __call__(self, samples, targets):
            # Exercise a collective in every forward to detect divergent skips.
            entered = torch.ones(1)
            dist.all_reduce(entered, group=parallel.dp_group)
            assert entered.item() == 2
            self.calls += 1
            values = [
                sample["window"].start
                + {"forward_dynamics": 10, "inverse_dynamics": 20, "policy": 30, "video": 10}[sample["mode"]]
                for sample in samples
            ]
            mask = targets["loss_masks"]["video_loss_mask"]
            losses = {"video_loss": (torch.tensor(values, dtype=torch.float32) * mask).mean()}
            if stage == "action":
                losses["action_loss"] = torch.tensor(0.0)
            return SimpleNamespace(loss=losses)

    def prepare(condition, samples, seeds):
        spans = [SimpleNamespace(current_video_rows=slice(i, i + 1), action_rows=None) for i in range(len(samples))]
        return dict(
            samples=samples,
            targets={"spans": spans, "loss_masks": {"video_loss_mask": torch.ones(len(samples), dtype=torch.bool)}},
        )

    validation.fixed_validation_inputs = prepare
    original_read = action_data.read_window
    try:
        for windows, budget in ((1, 1), (3, 1), (3, 1000000)):
            config = copy.deepcopy(evaluation)
            config["candidates"]["start_stride"] = 16 if windows == 1 else 4
            config["validation"] = {"seed": 73}
            dataset = build_dataset(config, tokenize)
            runtime = Runtime()
            trainer = SimpleNamespace(
                model=runtime,
                device="cpu",
                model_fwd_context=nullcontext(),
                validation_config=config,
                args=SimpleNamespace(
                    data=SimpleNamespace(
                        dataloader=DataloaderConfig(num_workers=0, prefetch_factor=None, pin_memory=False),
                        max_seq_len=budget,
                        dyn_bsz_buffer_size=2,
                    ),
                    model=SimpleNamespace(tokenizer_path=None),
                    train=SimpleNamespace(
                        global_rank=rank,
                        wandb=SimpleNamespace(enable=False),
                        checkpoint=SimpleNamespace(output_dir=output_dir),
                    ),
                ),
            )
            validator = validation.CausalCosmos3Validator(trainer, dataset)
            result = validator.evaluate(SimpleNamespace(global_step=windows, epoch=0))
            for tag, base in expected_modes:
                assert result[f"eval/{tag}/loss"] == base + (4 if windows == 3 else 0)
                assert result[f"eval/{tag}/count"] == windows
                assert result[f"eval/{tag}/padding_count"] == 1
                assert result[f"eval/{tag}/skipped_count"] == 0
            assert runtime.calls == len(expected_modes) * (2 if windows == 3 and budget == 1 else 1)
            before = runtime.calls
            runtime.condition_model.fail = True
            with pytest.raises((OSError, RuntimeError), match="VAE failure|another rank"):
                validator.evaluate(SimpleNamespace(global_step=9, epoch=0))
            assert runtime.calls == before
            assert runtime.model.training and runtime.condition_model.training
            runtime.condition_model.fail = False

            def failed_read(window, windows=windows, **kwargs):
                if rank == 1 and (windows == 1 or window.start == 4):
                    raise OSError("rank-local read failure")
                return original_read(window, **kwargs)

            action_data.read_window = failed_read
            if windows == 1:
                with pytest.raises(ValueError, match="no supervised windows"):
                    validator.evaluate(SimpleNamespace(global_step=10, epoch=0))
                assert runtime.calls == before
            else:
                skipped = validator.evaluate(SimpleNamespace(global_step=10, epoch=0))
                for tag, base in expected_modes:
                    assert skipped[f"eval/{tag}/loss"] == base + 8
                    assert skipped[f"eval/{tag}/count"] == 1
                    assert skipped[f"eval/{tag}/skipped_count"] == 2
                    assert skipped[f"eval/{tag}/padding_count"] == 1
                assert runtime.calls == before + len(expected_modes)
            assert runtime.model.training and runtime.condition_model.training
            action_data.read_window = original_read

        # Each rank could fit its own two windows, but the per-slot DP maxima
        # require two forwards. Both ranks must make the same packing decision.
        trainer.args.data.max_seq_len = 10
        lengths = (8, 2) if rank == 0 else (2, 8)
        items = [{"batch": {"samples": [{"token_length": length}]}, "record": {"mode": "video"}} for length in lengths]
        packs = list(validator._packs(iter(items), "video", torch.zeros(4, dtype=torch.int64)))
        assert [pack[0]["token_length"] for pack in packs] == [8, 8]
    finally:
        action_data.read_window = original_read
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=LaunchSpec(nproc=2, device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
def test_validation_distributed_means_skips_and_prepare_failure(roots, tmp_path, monkeypatch, stage):
    from tests.tools.launch_utils import spawn_with_rendezvous

    monkeypatch.setenv("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    evaluation = config(roots[1:], "sample_uniform", 0)
    evaluation["stage"] = stage
    if stage == "video":
        evaluation["sample"] = {"video": False, "full_history": False}
    spawn_with_rendezvous(_validation_gloo_worker, args=(evaluation, str(tmp_path / "gloo")), nprocs=2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("column_mode", ["next_state", "same_step", "separate"])
def test_inference_initial_reader_requests_only_one_observation(roots, monkeypatch, column_mode):
    import veomni.data.causal_cosmos3.readers.observation as observation
    from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry

    source = dict(
        cameras=dict(head="cam"),
        viewpoint="ego_view",
        position_unit="mm",
        gripper_unit="m",
        columns=dict(
            state="action_unified",
            target="action_unified",
            state_mask="mask_action",
            target_mask="mask_action",
            target_offset=1,
        ),
    )
    if column_mode == "same_step":
        source["columns"]["target_offset"] = 0
    elif column_mode == "separate":
        source["columns"].update(state="state_unified", state_mask="mask_state", target_offset=0)
    calls = []
    real_read = observation.read_rows

    def checked(path, start, stop, columns):
        assert stop == start + 1
        assert set(columns) == {
            source["columns"]["state"],
            source["columns"]["state_mask"],
            "mask_action",
            "timestamp",
            "task_index",
        }
        calls.append((start, stop))
        return real_read(path, start, stop, columns)

    monkeypatch.setattr(observation, "read_rows", checked)
    monkeypatch.setattr(observation, "read_window", lambda *a, **kw: pytest.fail("Future window must not be read"))

    def decode(path, timestamps, output, **kwargs):
        assert len(timestamps) == 1
        assert kwargs == dict(tolerance_s=1e-4, threads=1)
        output[:] = 37

    monkeypatch.setattr("veomni.data.causal_cosmos3.readers.lerobot.decode_into", decode)
    initial = observation.read_initial_observation(
        roots[0], 17, 5, 37, source=source, processor=ActionProcessor(statistics()), geometry=Geometry()
    )
    assert calls == [(5, 6)]
    assert initial.state[0] == (5 if column_mode == "separate" else 6)
    assert initial.horizon == 37
    assert initial.caption == "fallback"
    assert initial.fps == 25
    assert initial.image.shape == (3, 1, 256, 256)
    assert initial.image.eq(37).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stride", [2, 4])
def test_inference_reader_samples_endpoints_relative_to_start(roots, monkeypatch, stride):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3.readers.observation import read_teacher_window
    from veomni.data.causal_cosmos3.transforms.processing import Geometry

    def decode(path, timestamps, output, **kwargs):
        output[:] = np.rint(timestamps * 30).astype(np.uint8)[None, :, None, None]

    monkeypatch.setattr(reader, "decode_into", decode)
    sample = read_teacher_window(
        roots[0],
        17,
        3,
        64,
        source=dict(cameras=dict(head="cam"), viewpoint="ego_view"),
        processor=ActionProcessor(statistics()),
        geometry=Geometry(video_stride=stride),
        tokenize=tokenize,
        task="policy",
    )
    assert sample["video"][0, :, 0, 0].tolist() == list(range(3, 68, stride))
    assert sample["conditioning_fps"] == 25 / stride


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_inference_fps_prompt_and_payload_match_training_dataset(roots, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3.readers.observation import read_teacher_window

    monkeypatch.setattr(reader, "decode_into", lambda path, timestamps, output, **kwargs: output.fill(13))
    training = dataset(roots[0], candidates=CandidateConfig(max_actions=64, use_subtask=False))
    training.video = True
    expected = training.make_sample(0, mode="policy", history=3)
    actual = read_teacher_window(
        roots[0],
        17,
        0,
        64,
        source=dict(cameras=dict(head="cam"), viewpoint="ego_view"),
        processor=training.processor,
        geometry=training.geometry,
        tokenize=tokenize,
        task="policy",
    )
    assert actual["conditioning_fps_action"] == expected["conditioning_fps_action"] == 25
    assert actual["conditioning_fps"] == expected["conditioning_fps"] == 6.25
    assert actual["prompt"] == expected["prompt"]
    for key in ("video", "action", "states", "anchors", "action_mask", "state_mask", "text_token_ids"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_inference_npz_uses_native_layout_and_preserves_physical_units(tmp_path):
    from veomni.data.causal_cosmos3.readers.observation import read_npz_observation
    from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry

    mask = np.zeros(55, dtype=bool)
    mask[0] = True
    state = np.zeros(55, dtype=np.float32)
    state[0] = 13.5
    path = tmp_path / "initial.npz"
    np.savez(
        path,
        cam_high=np.full((48, 64, 3), 12, dtype=np.uint8),
        cam_left_wrist=np.full((48, 64, 3), 31, dtype=np.uint8),
        cam_right_wrist=np.full((48, 64, 3), 79, dtype=np.uint8),
        state=state,
        state_mask=mask,
        action_mask=mask,
        prompt="move",
    )
    source = dict(
        cameras=dict(head="cam_high", left="cam_left_wrist", right="cam_right_wrist"),
        viewpoint="concat_view",
        position_unit="mm",
        gripper_unit="m",
    )
    initial = read_npz_observation(
        path, source=source, processor=ActionProcessor(statistics()), geometry=Geometry(), fps=30, horizon=35
    )
    assert initial.state[0] == 13.5
    assert initial.image.shape == (3, 1, 384, 320)
    assert initial.image[:, :, 0:256].eq(12).all()
    assert initial.image[:, :, 256:, :160].eq(31).all()
    assert initial.image[:, :, 256:, 160:].eq(79).all()


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_inference_exports_measured_gt_before_normalization_clipping(roots, monkeypatch):
    import veomni.data.causal_cosmos3.readers.lerobot as reader
    from veomni.data.causal_cosmos3.readers.observation import read_teacher_window
    from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry

    stats = statistics()
    stats["action"]["low"][0], stats["action"]["high"][0] = -0.1, 0.1
    source = dict(cameras=dict(head="cam"), viewpoint="ego_view")
    monkeypatch.setattr(reader, "decode_into", lambda path, timestamps, output, **kwargs: output.fill(0))
    sample = read_teacher_window(
        roots[0],
        17,
        0,
        32,
        source=source,
        processor=ActionProcessor(stats),
        geometry=Geometry(),
        tokenize=tokenize,
        task="policy",
    )
    assert sample["action"][:, 0].eq(1.5).all()
    torch.testing.assert_close(sample["ground_truth_actions"][:, 0], torch.arange(1, 33, dtype=torch.float32))


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_frame_pack_count_is_owned_by_recipe_and_preserves_pack_batch_units(training_yaml, monkeypatch):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    monkeypatch.setenv("WORLD_SIZE", "2")
    recipe = yaml.safe_load(training_yaml.read_text())
    recipe["data"].update(samples_per_pack=8, max_seq_len=1)
    recipe["train"].update(max_steps=None, num_train_epochs=3)
    training_yaml.write_text(yaml.safe_dump(recipe))
    source_path = Path(recipe["data"]["train_path"])
    original_sources = source_path.read_text()
    args, cfg = parse_causal_cosmos3_args([str(training_yaml)])
    assert cfg["samples_per_pack"] == 8
    assert args.data.max_seq_len == 1
    assert args.train.micro_batch_size == 1
    assert args.train.gradient_accumulation_steps == 2
    assert args.train.global_batch_size == 4  # Packs, independent of samples per pack.
    assert args.train.max_steps is None and args.train.num_train_epochs == 3
    assert source_path.read_text() == original_sources


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("max_steps", [None, 1])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_frame_trainer_uses_finite_epochs_after_episode_split(
    tmp_path, roots, monkeypatch, stage, rank, max_steps, grouped
):
    build_schedule = BaseTrainer._build_lr_scheduler
    args, cfg = action_args(tmp_path, roots, monkeypatch, "sample_uniform", rank=rank)
    add_split_episodes(roots[0], 3)
    cfg["candidates"] = dict(mode="frame_anchor", max_blocks=1, anchor_stride=3)
    cfg["sample"] = dict(video=False, mode="policy", full_history=True)
    cfg["samples_per_pack"] = 3
    cfg["validation"] = dict(split_ratio=0.25, seed=73)
    cfg["stage"] = stage
    if stage == "video":
        cfg["sample"].pop("mode")
        args.model.model_config.update(action_interface="none", state_dim=0)
    if grouped:
        path = write_grouped_config(tmp_path, cfg)
        mixture = yaml.safe_load(path.read_text())
        for group in mixture["sampling_groups"]:
            group["weight"] = 0
        path.write_text(yaml.safe_dump(mixture))
        cfg = load_dataset_config(path)
    args.data.max_seq_len = 0
    args.data.dyn_bsz_buffer_size = 0
    args.train.max_steps = max_steps
    args.train.num_train_epochs = 3
    schedule_steps = []
    monkeypatch.setattr(BaseTrainer, "_build_lr_scheduler", build_schedule)
    monkeypatch.setattr(
        DiTTrainer,
        "_build_model_runtime",
        lambda self: SimpleNamespace(
            parallel_state=SimpleNamespace(dp_rank=rank, dp_size=2, dp_group=None, sp_size=1, sp_enabled=False),
            condition_model=SimpleNamespace(config=SimpleNamespace(stage=stage, to_dict=lambda: dict(stage=stage))),
            model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: dict(stage=stage))),
            _build_lr_scheduler=schedule_steps.append,
        ),
    )
    trainer = CausalCosmos3Trainer(args, dataset_config=cfg, tokenize=tokenize)
    base, loader = trainer.base, trainer.base.train_dataloader
    assert args.train.dyn_bsz is False
    assert args.train.micro_batch_size == 1 and args.train.gradient_accumulation_steps == 2
    assert args.train.global_batch_size == 4 and args.train.dataloader_batch_size == 6
    count = len(base.train_dataset)
    if grouped:
        assert {ds.source.split("/")[0] for ds in dataset_subsets(base.train_dataset)} == {"robot", "ego"}
    expected_steps = (count + 11) // 12
    assert args._train_steps == expected_steps == len(loader)
    assert base.train_steps == args.train_steps == (max_steps or expected_steps)
    assert schedule_steps == [args.train_steps * 3]
    assert len(base.validation_dataset) > 0
    assert len(build_dataset(cfg, tokenize)) > count
    assert _split_episode_keys(base.train_dataset).isdisjoint(_split_episode_keys(base.validation_dataset))
    for epoch in (0, 1):
        loader.set_epoch(epoch)
        steps = list(loader)
        assert len(steps) == expected_steps
        assert all(len(step) == 2 and all(len(pack["samples"]) == 3 for pack in step) for step in steps)
        assert all(
            sample["sample_kind"] == "frame_anchor" for step in steps for pack in step for sample in pack["samples"]
        )
    assert loader.state_dict() is None  # Existing restart-only checkpoint contract.
    if rank == 0:
        saved = yaml.safe_load((Path(args.train.checkpoint.output_dir) / "dataset_config.yaml").read_text())
        assert saved == cfg


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("stage", ["action", "video"])
@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
@pytest.mark.parametrize("grouped", [False, True])
def test_weighted_frame_trainer_uses_step_budget(tmp_path, roots, monkeypatch, stage, grouped):
    build_schedule = BaseTrainer._build_lr_scheduler
    args, cfg = action_args(tmp_path, roots, monkeypatch, "source_weighted")
    for root, count in zip(roots, (4, 3, 5), strict=True):
        add_split_episodes(root, count)
    cfg.update(stage=stage, samples_per_pack=3, candidates=dict(mode="frame_anchor", max_blocks=1, anchor_stride=3))
    cfg["sample"] = dict(video=False, full_history=True)
    cfg["validation"] = dict(split_ratio=0.25, seed=73)
    if stage == "video":
        args.model.model_config.update(action_interface="none", state_dim=0)
    else:
        cfg["sample"]["mode"] = "policy"
    if grouped:
        cfg = load_dataset_config(write_grouped_config(tmp_path, cfg))
    args.data.max_seq_len = args.data.dyn_bsz_buffer_size = 0
    args.train.max_steps = 3
    args.train.num_train_epochs = 1
    schedule_steps = []
    monkeypatch.setattr(BaseTrainer, "_build_lr_scheduler", build_schedule)
    monkeypatch.setattr(
        DiTTrainer,
        "_build_model_runtime",
        lambda self: SimpleNamespace(
            parallel_state=SimpleNamespace(dp_rank=0, dp_size=2, dp_group=None, sp_size=1, sp_enabled=False),
            condition_model=SimpleNamespace(config=SimpleNamespace(stage=stage, to_dict=lambda: dict(stage=stage))),
            model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: dict(stage=stage))),
            _build_lr_scheduler=schedule_steps.append,
        ),
    )
    original = copy.deepcopy(cfg)
    trainer = CausalCosmos3Trainer(args, dataset_config=cfg, tokenize=tokenize)
    dataset, loader = trainer.base.train_dataset, trainer.base.train_dataloader
    assert trainer.base.train_steps == args.train_steps == 3
    assert schedule_steps == [3]
    assert args.train.dyn_bsz is False and args.train.dataloader_batch_size == 6
    assert args.train.global_batch_size == 4
    assert _split_episode_keys(dataset).isdisjoint(_split_episode_keys(trainer.base.validation_dataset))
    expected_weights = np.array(
        [group["weight"] for group in cfg["sampling_groups"]]
        if grouped
        else [source.get("weight", 1.0) for source in cfg["sources"]]
    )
    np.testing.assert_allclose(dataset._weights / dataset._weights.sum(), expected_weights / expected_weights.sum())
    assert not hasattr(trainer.base.validation_dataset, "_weights")
    iterator = iter(loader)
    for step in islice(iterator, args.train_steps):
        assert len(step) == 2 and all(len(pack["samples"]) == 3 for pack in step)
    assert next(iterator)  # Caller budget, not exhaustion, ends training.
    assert loader.state_dict() is None
    assert cfg == original
    saved = yaml.safe_load((Path(args.train.checkpoint.output_dir) / "dataset_config.yaml").read_text())
    assert saved == cfg
    if grouped:
        for child in (tmp_path / "children").glob("*.yaml"):
            child.unlink()
        assert load_dataset_config(Path(args.train.checkpoint.output_dir) / "dataset_config.yaml") == cfg


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("steps", [None, 0, -1, True, 1.5])
def test_weighted_fixed_frame_trainer_requires_positive_integer_step_budget(tmp_path, roots, monkeypatch, steps):
    args, cfg = action_args(tmp_path, roots, monkeypatch, "source_weighted")
    cfg.update(samples_per_pack=3, candidates=dict(mode="frame_anchor"))
    args.train.max_steps = steps
    with pytest.raises(ValueError, match="positive train.max_steps"):
        CausalCosmos3Trainer(args, dataset_config=cfg, tokenize=tokenize)


def write_grouped_config(tmp_path, cfg):
    """Reference two existing source files, with deliberately conflicting child policies."""
    directory = tmp_path / "children"
    directory.mkdir(exist_ok=True)
    groups = []
    for name, sources in (("robot", cfg["sources"][:2]), ("ego", cfg["sources"][2:])):
        (directory / f"{name}.yaml").write_text(
            yaml.safe_dump(dict(sampling="sample_uniform", validation=dict(split_ratio=0.9), sources=sources))
        )
        groups.append(dict(name=name, weight=1, datasets=[dict(name="collection", config=f"children/{name}.yaml")]))
    path = tmp_path / "grouped.yaml"
    path.write_text(yaml.safe_dump({**{k: v for k, v in cfg.items() if k != "sources"}, "sampling_groups": groups}))
    return path


@pytest.mark.parametrize("mode", ["sample_uniform", "source_weighted"])
def test_dataset_config_legacy_preserves_sources_and_sampling(tmp_path, roots, monkeypatch, mode):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, mode, 0)
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(cfg))
    loaded = load_dataset_config(path)
    assert loaded == cfg
    expected, actual = (build_dataset(c, tokenize) for c in (cfg, loaded))
    expected = list(islice(expected, 6))
    actual = list(islice(actual, 6))
    assert signature([expected]) == signature([actual])


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_expand_before_training_entry_and_snapshot_reload(training_yaml, tmp_path, roots):
    from tasks.train_causal_cosmos3 import parse_causal_cosmos3_args

    cfg = config(roots, "source_weighted", 0)
    cfg["validation"] = dict(split_ratio=0.2, seed=73)
    # Repeated local names across different child files are valid.
    cfg["sources"][2]["name"] = cfg["sources"][0]["name"]
    cfg["sources"][0]["episodes"] = [17]
    path = write_grouped_config(tmp_path, cfg)
    _, loaded = parse_causal_cosmos3_args([str(training_yaml), "--data.train_path", str(path)])
    assert loaded["sampling"] == "source_weighted" and loaded["validation"] == cfg["validation"]
    assert loaded["sampling_groups"] == [dict(name="robot", weight=1), dict(name="ego", weight=1)]
    for i, source in enumerate(loaded["sources"]):
        group = "robot" if i < 2 else "ego"
        original = cfg["sources"][i]
        assert source == {
            **original,
            "name": f"{group}/collection/{original['name']}",
            "sampling_group": group,
            "dataset_name": "collection",
            "original_name": original["name"],
        }
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(yaml.safe_dump(loaded))
    path.unlink()
    for child in (tmp_path / "children").glob("*.yaml"):
        child.unlink()
    assert load_dataset_config(snapshot) == loaded
    snapshot.write_text(yaml.safe_dump(load_dataset_config(snapshot)))
    assert load_dataset_config(snapshot) == loaded


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_preserve_independent_statistics_and_episode_split(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "source_weighted", 0)
    for i, source in enumerate(cfg["sources"]):
        stats = statistics()
        for field in ("state", "action"):
            stats[field]["low"] = [-10.0 * (i + 1)] * 55
            stats[field]["high"] = [10.0 * (i + 1)] * 55
        path = tmp_path / f"stats-{i}.json"
        path.write_text(json.dumps(stats))
        source["statistics"] = str(path)
    # The ego source stays training-only, while both robot sources have held-out episodes.
    for root in roots[:2]:
        add_split_episodes(root, 4)
    cfg["validation"] = dict(split_ratio=0.5, seed=73, max_episodes_per_source=1)
    loaded = load_dataset_config(write_grouped_config(tmp_path, cfg))
    old_train, old_eval, _ = split_dataset_config(cfg)
    train, evaluation, manifest = split_dataset_config(loaded)
    assert [s["episodes"] for s in train["sources"]] == [s["episodes"] for s in old_train["sources"]]
    assert [s["episodes"] for s in evaluation["sources"]] == [s["episodes"] for s in old_eval["sources"]]
    assert manifest["validation_count"] == 2
    assert {s["sampling_group"] for s in evaluation["sources"]} == {"robot"}
    training = build_dataset(train, tokenize)
    heldout = build_dataset({**evaluation, "sampling": "sample_uniform"}, tokenize)
    assert _split_episode_keys(training).isdisjoint(_split_episode_keys(heldout))
    assert not hasattr(heldout, "_weights")
    subsets = dataset_subsets(training)
    assert len({id(ds.processor) for ds in subsets}) == 3
    values, mask = torch.ones(1, 55), torch.tensor([True] + [False] * 54)
    for i, ds in enumerate(subsets):
        normalized, _ = ds.processor.normalize(values, mask, "action")
        assert normalized[0, 0].item() == pytest.approx(1 / (10 * (i + 1)))
        assert ds[0]["source"] == train["sources"][i]["name"]


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_candidate_probabilities_ignore_leaf_weights_and_partition(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "source_weighted", 0)
    cfg.update(stage="video", candidates=dict(mode="frame_anchor", anchor_stride=1, max_blocks=1))
    cfg["sources"][0]["weight"] = 1000
    cfg["sources"][1]["weight"] = 0
    loaded = load_dataset_config(write_grouped_config(tmp_path, cfg))
    loaded["sampling_groups"][1]["weight"] = 3
    # Inspect selected candidate identities without paying video decode cost.
    monkeypatch.setattr(
        VideoFrameDataset,
        "__getitem__",
        lambda self, index: dict(source=self.source, root=self.root, candidate_index=index, token_length=1),
    )
    built = build_dataset(loaded, tokenize)
    pools = [stream.dataset for stream in built._datasets]
    identities = [[(pool[i]["root"], pool[i]["candidate_index"]) for i in range(len(pool))] for pool in pools]
    assert all(len(keys) == len(set(keys)) for keys in identities)
    drawn = list(islice(built, 24000))
    counts = Counter((s["root"], s["candidate_index"]) for s in drawn)
    group_counts = Counter(s["source_name"] for s in drawn)
    assert group_counts["robot"] / len(drawn) == pytest.approx(0.25, abs=0.015)
    for probability, keys in zip((0.25, 0.75), identities, strict=True):
        expected = len(drawn) * probability / len(keys)
        for key in keys:
            assert abs(counts[key] - expected) < 6 * np.sqrt(expected)
    assert len(counts) < len(drawn)  # With replacement, including repeats inside one stream.
    assert all(s["source"].startswith(s["source_name"] + "/") for s in drawn)
    # Merge the two robot sources without changing their candidate pool.
    merged = copy.deepcopy(loaded)
    merged["sources"][0]["roots"] += merged["sources"].pop(1)["roots"]
    pool = build_dataset(merged, tokenize)._datasets[0].dataset
    assert [(pool[i]["root"], pool[i]["candidate_index"]) for i in range(len(pool))] == identities[0]


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), True, "1", 0])
def test_sampling_groups_reject_invalid_weights(tmp_path, weight):
    path = tmp_path / "bad.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(sampling="source_weighted", sampling_groups=[dict(name="robot", weight=weight)], sources=[])
        )
    )
    with pytest.raises(ValueError, match="weights"):
        load_dataset_config(path)


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_reject_mixed_config_and_invalid_membership(tmp_path, roots):
    path = write_grouped_config(tmp_path, config(roots, "source_weighted", 0))
    original = yaml.safe_load(path.read_text())
    path.write_text(yaml.safe_dump({**original, "sources": []}))
    with pytest.raises(ValueError, match="Do not mix"):
        load_dataset_config(path)
    path.write_text(yaml.safe_dump(original))
    loaded = load_dataset_config(path)
    loaded["sources"][0]["sampling_group"] = "missing"
    invalid_snapshot = tmp_path / "invalid_snapshot.yaml"
    invalid_snapshot.write_text(yaml.safe_dump(loaded))
    with pytest.raises(ValueError, match="Unknown sampling_group"):
        load_dataset_config(invalid_snapshot)


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_empty_positive_group_and_zero_weight_group(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    loaded = load_dataset_config(write_grouped_config(tmp_path, config(roots, "source_weighted", 0)))
    loaded["sources"] = loaded["sources"][:2]
    with pytest.raises(ValueError, match="ego.*no training candidates"):
        build_dataset(loaded, tokenize)
    loaded["sampling_groups"][1]["weight"] = 0
    built = build_dataset(loaded, tokenize)
    assert built._source_names == ["robot"]
    assert {s["source_name"] for s in islice(built, 4)} == {"robot"}


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("fixed", [False, True])
def test_sampling_groups_pack_real_candidates_across_ranks_and_workers(tmp_path, roots, monkeypatch, workers, fixed):
    cfg = config(roots, "source_weighted", workers)
    cfg.update(candidates=dict(mode="frame_anchor", max_blocks=1), train_steps=4)
    cfg["sample"].update(mode="policy", full_history=True)
    if fixed:
        cfg["samples_per_pack"] = 3
    loaded = load_dataset_config(write_grouped_config(tmp_path, cfg))
    sequences = []
    for rank in (0, 1):
        patch_rank(monkeypatch, rank)
        loader = build_action_dataloader(loaded, tokenize, collate_fn=collate_action_pack)
        iterator = iter(loader)
        steps = list(islice(iterator, cfg["train_steps"]))
        assert len(steps) == cfg["train_steps"]
        assert all(len(step) == cfg["grad_accum_iter"] for step in steps)
        for step in steps:
            for pack in step:
                if fixed:
                    assert len(pack["samples"]) == 3
                else:
                    assert (
                        len(pack["samples"]) == 1
                        or sum(s["token_length"] for s in pack["samples"]) <= cfg["token_budget"]
                    )
        samples = [s for step in steps for pack in step for s in pack["samples"]]
        assert {s["source_name"] for s in samples} == {"robot", "ego"}
        assert all(s["source"].startswith(s["source_name"] + "/") and "action" in s for s in samples)
        sequences.append([(s["source"], s["candidate_index"]) for s in samples])
        if fixed:
            assert next(iterator)
        del iterator, loader
    assert sequences[0] != sequences[1]


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_nested_state_round_trip(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    loaded = load_dataset_config(write_grouped_config(tmp_path, config(roots, "source_weighted", 0)))
    built = build_dataset(loaded, tokenize)
    iterator = iter(built)
    list(islice(iterator, 7))
    state = copy.deepcopy(built.state_dict())
    expected = signature([list(islice(iterator, 8))])
    restored = build_dataset(loaded, tokenize)
    restored.load_state_dict(state)
    assert signature([list(islice(restored, 8))]) == expected


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
def test_sampling_groups_multiple_child_files_share_one_candidate_pool(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "source_weighted", 0)
    cfg["sources"][2]["name"] = cfg["sources"][0]["name"]
    path = write_grouped_config(tmp_path, cfg)
    raw = yaml.safe_load(path.read_text())
    other = raw["sampling_groups"].pop()["datasets"][0]
    other["name"] = "other_collection"
    raw["sampling_groups"][0]["datasets"].append(other)
    path.write_text(yaml.safe_dump(raw))
    loaded = load_dataset_config(path)
    assert [s["name"] for s in loaded["sources"]] == [
        "robot/collection/source0",
        "robot/collection/source1",
        "robot/other_collection/source0",
    ]
    built = build_dataset(loaded, tokenize)
    assert built._source_names == ["robot"]
    assert [ds.root for ds in dataset_subsets(built)] == [str(root) for root in roots]
    assert len(built._datasets[0].dataset) == sum(len(ds) for ds in dataset_subsets(built))


@pytest.mark.parametrize("invalid", ["group_name", "dataset_name", "source_name", "nested"])
def test_sampling_groups_reject_ambiguous_names_and_nested_inputs(tmp_path, roots, invalid):
    path = write_grouped_config(tmp_path, config(roots, "source_weighted", 0))
    raw = yaml.safe_load(path.read_text())
    child_path = tmp_path / "children/robot.yaml"
    child = yaml.safe_load(child_path.read_text())
    if invalid == "group_name":
        raw["sampling_groups"][1]["name"] = "robot"
    elif invalid == "dataset_name":
        raw["sampling_groups"][0]["datasets"].append(dict(name="collection", config="children/ego.yaml"))
    elif invalid == "source_name":
        child["sources"][1]["name"] = child["sources"][0]["name"]
    elif invalid == "nested":
        child["sampling_groups"] = raw["sampling_groups"]
    child_path.write_text(yaml.safe_dump(child))
    path.write_text(yaml.safe_dump(raw))
    message = "unique" if invalid.endswith("name") else "existing sources format"
    with pytest.raises(ValueError, match=message):
        load_dataset_config(path)


@pytest.mark.parametrize("roots", [(75, 41, 109)], indirect=True)
@pytest.mark.parametrize("weight", [None, 0, -1, "ignored"])
@pytest.mark.parametrize("explicit_mode", [False, True])
def test_sampling_groups_uniform_ignores_weights_and_preserves_candidate_pool(
    tmp_path, roots, monkeypatch, weight, explicit_mode
):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "sample_uniform", 0)
    cfg["candidates"] = dict(mode="frame_anchor", max_blocks=1)
    path = write_grouped_config(tmp_path, cfg)
    mixture = yaml.safe_load(path.read_text())
    if not explicit_mode:
        mixture.pop("sampling")
    for group in mixture["sampling_groups"]:
        if weight is None:
            group.pop("weight")
        else:
            group["weight"] = weight
    path.write_text(yaml.safe_dump(mixture))
    loaded = load_dataset_config(path)
    for source in loaded["sources"]:
        source["weight"] = 0
    actual = build_dataset(loaded, tokenize)
    expected = build_dataset(cfg, tokenize)
    assert not isinstance(actual, torch.utils.data.IterableDataset)
    assert len(actual) == len(expected)
    assert [(ds.root, len(ds)) for ds in dataset_subsets(actual)] == [
        (ds.root, len(ds)) for ds in dataset_subsets(expected)
    ]
    for rank in (0, 1):
        from veomni.data.causal_cosmos3.datasets.pipeline import FrameEpochSampler

        options = dict(samples_per_rank_step=6, num_replicas=2, rank=rank, seed=19)
        assert list(FrameEpochSampler(actual, **options)) == list(FrameEpochSampler(expected, **options))
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(yaml.safe_dump(loaded))
    for child in (tmp_path / "children").glob("*.yaml"):
        child.unlink()
    assert load_dataset_config(snapshot) == loaded


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
@pytest.mark.parametrize("roots", [(75, 71, 109)], indirect=True)
def test_weighted_frame_sources_mix_manifest_windows_and_full_episodes(tmp_path, roots, monkeypatch):
    patch_rank(monkeypatch, 0)
    cfg = config(roots, "source_weighted", 0)
    cfg["candidates"] = dict(mode="frame_anchor", max_blocks=2)
    for i, root in enumerate(roots[:2]):
        path = tmp_path / f"selection-{i}.json"
        path.write_text(json.dumps([dict(lerobot_path=str(root), episodes=[17])]))
        index = "meta/unified_train_index.jsonl"
        (root / index).write_text('{"episode_index":17,"window":[4,69]}\n')
        cfg["sources"][i].update(roots=[str(path)], episode_window_index=index)
    built = build_dataset(load_dataset_config(write_grouped_config(tmp_path, cfg)), tokenize)
    subsets = dataset_subsets(built)
    assert [len(ds) for ds in subsets] == [65, 65, 109]
    assert subsets[-1].anchor_stops is None
    samples = list(islice(built, 24))
    assert {s["source_name"] for s in samples} == {"robot", "ego"}
    for sample in samples:
        w = sample["window"]
        lo, hi = (4, 69) if sample["source_name"] == "robot" else (0, 109)
        assert (w.window_start, w.window_stop) == (lo, hi)
        assert lo <= w.anchor - w.past <= w.anchor <= w.anchor + w.future < hi


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_standalone_block_stats(tmp_path):
    import subprocess
    import sys

    root = tmp_path / "root"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(dict(total_frames=40, total_episodes=1)))
    (root / "meta/index.jsonl").write_text(json.dumps(dict(episode_index=0, window=[2, 38])))
    rng = np.random.default_rng(1)
    x, y = (rng.normal(size=(40, 55)).astype("float32") for _ in range(2))
    mask = np.tile(np.arange(55) < 51, (40, 1))
    action_mask = mask.copy()
    action_mask[:, 50] = False
    x[2, 17:21] = 0
    x[:, 52] = np.nan
    pq.write_table(
        pa.table(
            dict(
                episode_index=[0] * 40,
                frame_index=list(range(40)),
                state_unified=x.tolist(),
                action_unified=y.tolist(),
                mask_state=mask.tolist(),
                mask_action=action_mask.tolist(),
            )
        ),
        root / "data/chunk-000/file-000.parquet",
        row_group_size=7,
    )
    output = root / "meta/causal_action_stats.json"
    command = [
        sys.executable,
        str(Path(__file__).parents[2] / "scripts/causal_cosmos3/stats_scripts/compute_action_stats.py"),
        str(root),
        "--episode-window-index",
        "meta/index.jsonl",
    ]
    subprocess.run(command, check=True)
    stats = json.loads(output.read_text())
    assert stats["provenance"]["method"] == "exact"
    assert stats["provenance"]["start_stride"] == 1
    assert stats["provenance"]["available_blocks"] == 4
    assert stats["provenance"]["skipped_invalid_blocks"] == 1
    assert stats["provenance"]["blocks"] == 3
    assert stats["provenance"]["sources"] == [
        dict(source=str(root), blocks=3, state_mask=mask[0].tolist(), action_mask=action_mask[0].tolist())
    ]
    ids = np.arange(3, 6)[:, None] + np.arange(32)
    raw = dict(
        state=torch.from_numpy(np.vstack([x[ids].reshape(-1, 55), x[37]])),
        action=torch.from_numpy(y[ids].reshape(-1, 55)),
        state_mask=torch.from_numpy(mask[0]),
        action_mask=torch.from_numpy(action_mask[0]),
        real_action_steps=96,
    )
    encoded = ActionProcessor(None)(
        raw, SimpleNamespace(actions_per_block=32, actions_per_latent=16, video_stride=4, temporal_compression=4)
    )
    ActionProcessor(output)
    for name, values in (("state", encoded["states"]), ("action", encoded["action"])):
        result = stats[name]
        assert result["valid"] == raw[f"{name}_mask"].tolist()
        assert result["valid_counts"][0] == len(values)
        assert result["low"][17:21] == [-1] * 4
        assert result["high"][24:28] == [1] * 4
        np.testing.assert_allclose(
            [result["q01"], result["q99"]], np.quantile(values.numpy(), [0.01, 0.99], axis=0), atol=1e-6
        )
    rejected = subprocess.run([*command, "--mode", "fast"], capture_output=True, text=True)
    assert rejected.returncode == 2
    assert "--mode" in rejected.stderr


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_discover_action_stats_roots(tmp_path):
    from scripts.causal_cosmos3.stats_scripts.compute_action_stats import discover_dataset_roots

    first = tmp_path / "train--a" / "clean"
    second = tmp_path / "train--b" / "nested" / "clean"
    for root in (first, second, first / "data" / "nested", first / "videos" / "nested"):
        (root / "meta").mkdir(parents=True)
        (root / "meta/info.json").write_text("{}")
        (root / "data").mkdir()
    (tmp_path / "unrelated").mkdir()
    assert discover_dataset_roots(tmp_path) == [first, second]
    assert discover_dataset_roots(str(tmp_path / "train--*")) == [first, second]
    assert discover_dataset_roots(first) == [first]
    with pytest.raises(ValueError, match="No LeRobot datasets"):
        discover_dataset_roots(tmp_path / "unrelated")
    (second / "data").rmdir()
    with pytest.raises(ValueError, match="Missing data directory"):
        discover_dataset_roots(tmp_path)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_parallel_action_stats_launchers(tmp_path):
    import os
    import subprocess
    import sys

    scripts = Path(__file__).parents[2] / "scripts/causal_cosmos3/stats_scripts"
    root = tmp_path / "data set"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(dict(total_frames=101, total_episodes=1)))
    # Three constant-mask spans. Windows crossing either boundary must be rejected.
    mask = np.zeros((101, 55), dtype=bool)
    mask[:, 0] = True
    mask[33:68, 1] = True
    state = np.arange(101, dtype=np.float32)[:, None] * mask
    pq.write_table(
        pa.table(
            dict(
                episode_index=[0] * 101,
                frame_index=list(range(101)),
                state_unified=state.tolist(),
                action_unified=(state + 1).tolist(),
                mask_state=mask.tolist(),
                mask_action=mask.tolist(),
            )
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    results = []
    for threads in (1, 4):
        output = root / "meta/merged_action_stats.json"
        env = dict(
            PATH=os.environ["PATH"],
            PYTHON_BIN=sys.executable,
            INPUT=str(root),
            RESUME="0",
            QUANTILE_WORKERS=str(threads),
        )
        subprocess.run(["bash", scripts / "compute_action_stats.sh"], cwd=tmp_path, env=env, check=True)
        subprocess.run(["bash", scripts / "merge_action_stats.sh"], cwd=tmp_path, env=env, check=True)
        results.append((output.read_bytes(), (root / "meta/causal_action_stats.json").read_bytes()))
    assert results[0] == results[1]
    assert list(tmp_path.iterdir()) == [root]
    assert {p.name for p in (root / "meta").iterdir()} == {
        "info.json",
        "causal_action_stats.json",
        "merged_action_stats.json",
    }
    stats = json.loads(results[0][0])
    assert stats["provenance"]["skipped_invalid_blocks"] == 64
    expected_sources = [
        dict(source=str(root), blocks=count, state_mask=mask[i].tolist(), action_mask=mask[i].tolist())
        for i, count in [(0, 2), (33, 3)]
    ]
    for payload in results[0]:
        assert json.loads(payload)["provenance"]["sources"] == expected_sources
    assert stats["state"]["valid_counts"][:2] == [5, 3]
    assert stats["action"]["valid_counts"][:2] == [160, 96]
    assert stats["state"]["mean"][0] == np.mean([0, 33, 34, 35, 68])
    assert stats["action"]["mean"][:2] == [16.5, 16.5]


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_merge_root_action_stats(tmp_path):
    import subprocess
    import sys

    from scripts.causal_cosmos3.stats_scripts.merge_action_stats import merge

    scripts = Path(__file__).parents[2] / "scripts/causal_cosmos3/stats_scripts"
    manifest = tmp_path / "manifest.json"
    records = []
    for task, length, value in [("a", 33, 2), ("b", 35, 10), ("empty", 32, 100)]:
        root = tmp_path / task / "clean"
        (root / "meta").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        (root / "meta/info.json").write_text(json.dumps(dict(total_frames=length, total_episodes=1)))
        state = np.zeros((length, 55), dtype=np.float32)
        mask = np.zeros_like(state, dtype=bool)
        mask[:, [0, 17, 18, 19, 20]] = True
        mask[:, 1] = task == "b"
        state[:, 20] = 1
        state[:, 0] = value
        action = state.copy()
        action[:, :2] += value
        action[0, 0] += 1
        pq.write_table(
            pa.table(
                dict(
                    episode_index=[0] * length,
                    frame_index=list(range(length)),
                    state_unified=state.tolist(),
                    action_unified=action.tolist(),
                    mask_state=mask.tolist(),
                    mask_action=mask.tolist(),
                )
            ),
            root / "data/chunk-000/file-000.parquet",
        )
        records.append(dict(lerobot_path=str(root), episodes=[0]))
    manifest.write_text(json.dumps(records))
    compute = [sys.executable, str(scripts / "compute_action_stats.py"), str(tmp_path)]
    options = ["--workers", "2"]
    paths = [Path(record["lerobot_path"]) / "meta/causal_action_stats.json" for record in records]
    conflict = subprocess.run([*compute, str(manifest), *options], capture_output=True, text=True)
    assert conflict.returncode == 2
    assert "both directory and episode manifest" in conflict.stderr
    assert not any(p.exists() for p in paths)
    before = set(tmp_path.rglob("*"))
    subprocess.run([*compute, str(tmp_path / "a" / "clean"), *options], check=True)
    assert set(tmp_path.rglob("*")) - before == set(paths)
    assert [json.loads(p.read_text())["provenance"]["blocks"] for p in paths] == [1, 3, 0]
    originals = [p.read_bytes() for p in paths]
    paths[0].unlink()
    with pytest.raises(ValueError, match="Missing root statistics"):
        merge([tmp_path])
    paths[1].write_text('{"provenance":')
    resumed = subprocess.run([*compute, *options, "--resume"], check=True, text=True, capture_output=True)
    assert resumed.stdout.count("reused ") == 1
    assert [p.read_bytes() for p in paths] == originals

    merged = tmp_path / "merged_action_stats.json"
    subprocess.run([sys.executable, str(scripts / "merge_action_stats.py"), str(tmp_path)], check=True)
    ActionProcessor(merged)
    result = json.loads(merged.read_text())
    assert result["provenance"]["method"] == "root_quantile_envelope"
    assert result["provenance"]["blocks"] == 4
    assert result["provenance"]["discovered_roots"] == 3
    sources = result["provenance"]["sources"]
    assert [(s["source"], s["blocks"]) for s in sources] == [
        (records[i]["lerobot_path"], n) for i, n in enumerate([1, 3])
    ]
    assert [s["state_mask"][1] for s in sources] == [False, True]
    assert json.loads(originals[2])["provenance"]["sources"] == []
    assert merge([str(tmp_path / "*" / "clean")]) == result
    for field, steps in [("state", 1), ("action", 32)]:
        stats = result[field]
        assert stats["count"] == [4 * steps]
        assert stats["valid_counts"][:3] == [4 * steps, 3 * steps, 0]
        assert stats["valid"][:3] == [True, True, False]
        assert stats["low"][17:21] == [-1.0] * 4
        assert stats["high"][17:21] == [1.0] * 4
        a = np.full(steps, 2.0)
        b = np.full(3 * steps, 10.0)
        if field == "action":
            a[0] += 1
            b[0] += 1
            assert stats["low"][1] == stats["high"][1] == 10
        all_values = np.concatenate([a, b])
        for key in ("min", "max", "mean", "std"):
            assert stats[key][0] == pytest.approx(getattr(all_values, key)())
        assert stats["low"][0] == stats["q01"][0] == pytest.approx(np.quantile(a, 0.01))
        assert stats["high"][0] == stats["q99"][0] == pytest.approx(np.quantile(b, 0.99))

    with pytest.raises(ValueError, match="Duplicate root"):
        merge([paths[0], paths[0]])
    with pytest.raises(ValueError, match="exact unified55"):
        merge([merged])
    with pytest.raises(ValueError, match="No valid blocks"):
        merge([paths[2]])
    legacy = json.loads(originals[0])
    del legacy["provenance"]["sources"]
    paths[0].write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="sources"):
        merge(paths)
    corrupt = json.loads(originals[1])
    corrupt["provenance"]["sources"][0]["action_mask"][1] = False
    paths[1].write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match="sources"):
        merge([paths[1]])
    resumed = subprocess.run([*compute, *options, "--resume"], check=True, text=True, capture_output=True)
    assert resumed.stdout.count("reused ") == 1
    assert [p.read_bytes() for p in paths] == originals
    incompatible = json.loads(paths[1].read_text())
    incompatible["provenance"]["geometry"]["actions_per_block"] = 16
    paths[1].write_text(json.dumps(incompatible))
    with pytest.raises(ValueError, match="Incompatible geometry"):
        merge(paths)


@pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
def test_abc_manifest_matches_standalone_stats(tmp_path):
    import subprocess
    import sys

    scripts = Path(__file__).parents[2] / "scripts/causal_cosmos3/stats_scripts"
    root = tmp_path / "train--good"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps(dict(total_frames=98, total_episodes=3)))
    rows = [dict(episode_index=i, window=[0, n]) for i, n in enumerate([33, 33, 32])]
    (root / "meta/unified_train_index.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (root / "data/chunk-000").mkdir(parents=True)
    state = np.zeros((98, 55))
    state[33:, 0] = 99
    mask = np.zeros_like(state, dtype=bool)
    mask[:, 0] = True
    pq.write_table(
        pa.table(
            dict(
                episode_index=np.repeat([0, 1, 2], [33, 33, 32]),
                frame_index=[*range(33), *range(33), *range(32)],
                state_unified=state.tolist(),
                action_unified=state.tolist(),
                mask_state=mask.tolist(),
                mask_action=mask.tolist(),
            )
        ),
        root / "data/chunk-000/file-000.parquet",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps([dict(lerobot_path=str(root.resolve()), episodes=[0])]))
    command = [
        sys.executable,
        str(scripts / "compute_action_stats.py"),
        str(manifest),
        "--episode-window-index",
        "meta/unified_train_index.jsonl",
        "--resume",
    ]
    subprocess.run(command, check=True)
    meta_path = root / "meta/causal_action_stats.json"
    stats = json.loads(meta_path.read_text())
    assert stats["state"]["max"][0] == 0
    assert stats["provenance"]["blocks"] == 1
    assert stats["provenance"]["frames"] == 33

    merged = tmp_path / "merged.json"
    merge_command = [sys.executable, str(scripts / "merge_action_stats.py"), str(manifest), "--output", str(merged)]
    subprocess.run(merge_command, check=True)
    assert json.loads(merged.read_text())["state"]["max"][0] == 0
    manifest.write_text(json.dumps([dict(lerobot_path=str(root.resolve()), episodes=[1])]))
    rejected = subprocess.run(merge_command, text=True, capture_output=True)
    assert rejected.returncode == 2
    assert "selected episodes" in rejected.stderr
    subprocess.run(command, check=True)
    subprocess.run(merge_command, check=True)
    assert json.loads(merged.read_text())["state"]["max"][0] == 99
