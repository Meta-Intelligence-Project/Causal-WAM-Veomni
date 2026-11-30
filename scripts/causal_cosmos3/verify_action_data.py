"""Check real action batches against independent episode, camera and Parquet evidence."""

import argparse
import hashlib
import json
import tempfile
from functools import partial
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import yaml
from av.video.reformatter import Interpolation

from veomni.data.causal_cosmos3.datasets.dataset import CandidateConfig
from veomni.data.causal_cosmos3.datasets.pipeline import (
    build_action_dataloader,
    collate_action_pack,
    resolve_source_roots,
    source_read_options,
)
from veomni.data.causal_cosmos3.datasets.split import split_dataset_config
from veomni.data.causal_cosmos3.readers.lerobot import ActionColumns
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor
from veomni.data.causal_cosmos3.transforms.tokenization import build_prompt_tokenizer, tokenize_prompt


def read_acceptance_sources(path, expected_sha256=None):
    """Verify a supplied digest on the same native YAML bytes used for acceptance."""
    content = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: source manifest SHA-256 mismatch")
    return yaml.safe_load(content)


def check_statistics_windows(config):
    """Check recorded sampling parameters for every source during offline acceptance."""
    for source in config["sources"]:
        candidates = CandidateConfig(**(config.get("candidates", {}) | source.get("candidates", {})))
        window_fields = ["mode", "max_actions", "start_stride"]
        if candidates.mode == "segmented" or candidates.max_actions == -1:
            window_fields.append("use_subtask")
            if candidates.max_actions != -1:
                window_fields.append("overlap")
        stats = source["statistics"]
        if isinstance(stats, str):
            paths = [stats]
            if "{root}" in stats:
                paths = [stats.replace("{root}", root) for root in resolve_source_roots(source)["roots"]]
            profiles = (json.loads(Path(path).read_bytes()) for path in paths)
        else:
            profiles = (stats,)
        for profile in profiles:
            measured = profile.get("provenance", {}).get("candidates") or {}
            for key in window_fields:
                expected = measured.get(key)
                actual = getattr(candidates, key)
                if expected is not None and expected != actual:
                    raise ValueError(f"{source['name']}: statistics {key}={expected!r}, configured {actual!r}")


def check_window(sample, subset, bounds, columns):
    w = sample["window"]
    lo, hi = bounds
    # Both observations and shifted target rows must stay inside the approved observations.
    first = max(lo, lo - columns.target_offset)
    stop = min(hi, hi + 1 - columns.target_offset)
    n = w.real_actions
    assert w.columns == columns and first <= w.start < w.start + n < stop, (bounds, w.start, n)
    c = subset.candidates
    if c.mode == "frame_window" and c.max_actions != -1:
        length = stop - first - 1
        expected = min(c.max_actions, length)
        count = (length - expected) // c.start_stride + 1
        assert n == expected and len(subset) == count
        for i in (0, count - 1):
            _, start, real, _ = subset.get_window_metadata(i)
            assert (start, real) == (first + i * c.start_stride, expected)
    np.testing.assert_array_equal(sample["action_valid_steps"], np.arange(w.actions) < n)
    print(f"  WINDOW  approved=[{lo},{hi}) observations=[{w.start},{w.start + n}] real={n} padding={w.actions - n}")


def reference_frame(path, index, fps, height, width):
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        stream.codec_context.thread_count = 1
        origin = stream.start_time or 0
        f.seek(origin + int(index / fps / stream.time_base), stream=stream, backward=True)
        for frame in f.decode(stream):
            if frame.pts is None:
                continue
            frame_id = round(float((frame.pts - origin) * stream.time_base) * fps)
            if frame_id == index:
                return frame.reformat(
                    width=width, height=height, format="rgb24", interpolation=Interpolation.BICUBIC
                ).to_ndarray()
            if frame_id > index:
                break
    raise ValueError(f"{path}: missing frame {index}")


def check_views(sample, views, preview_dir):
    w = sample["window"]
    video = sample["video"].numpy()
    _, frames, height, width = video.shape
    roles = ("head",) if len(views) == 1 else ("head", "left", "right")
    assert set(views) == set(roles) and len(w.cameras) == len(roles)
    assert sample["viewpoint"] == ("ego_view" if len(roles) == 1 else "concat_view")
    head_height = height if len(roles) == 1 else height * 2 // 3
    rects = [
        (0, head_height, 0, width),
        (head_height, height, 0, width // 2),
        (head_height, height, width // 2, width),
    ]
    for i, role in enumerate(roles):
        view = views[role]
        path = Path(w.root) / view["file"]
        assert w.cameras[i].key == view["key"] and Path(w.video_paths[i]) == path
        top, bottom, left, right = rects[i]
        for t in sorted({0, frames // 2, frames - 1}):
            index = view["frame_offset"] + w.start + min(t * w.video_stride, w.real_actions)
            ref = reference_frame(path, index, w.fps, bottom - top, right - left)
            np.testing.assert_array_equal(
                video[:, t, top:bottom, left:right].transpose(1, 2, 0), ref, err_msg=f"{role}: {path} frame {index}"
            )
        print(f"  CAMERA  {role} <- {view['key']} ({view['file']}, episode offset {view['frame_offset']})")
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        path = preview_dir / f"{Path(w.root).name}-ep{w.episode}-frame{w.start}.png"
        av.VideoFrame.from_ndarray(
            np.ascontiguousarray(video[:, 0].transpose(1, 2, 0)), format="rgb24"
        ).to_image().save(path)


def check_actions(sample, case, source, geometry, columns):
    w = sample["window"]
    path = Path(w.root) / case["data_file"]
    assert Path(w.data_path) == path
    features = [columns.state, columns.target, columns.state_mask, columns.target_mask]
    table = pq.read_table(
        path,
        columns=list(dict.fromkeys(["frame_index", *features])),
        filters=[("episode_index", "=", w.episode)],
        use_threads=False,
    )
    np.testing.assert_array_equal(table["frame_index"].to_numpy(), np.arange(len(table)))
    assert 0 <= case["observations"][0] < case["observations"][1] <= len(table)
    # Look up episode-local rows independently of the loader's v3 row offsets and row groups.
    raw = {"real_action_steps": w.real_actions}
    for role, key, mask_key, start, length, total in (
        ("state", columns.state, columns.state_mask, w.start, w.real_actions + 1, w.actions + 1),
        ("action", columns.target, columns.target_mask, w.start + columns.target_offset, w.real_actions, w.actions),
    ):
        values = np.asarray(table[key].slice(start, length).to_pylist(), dtype=np.float32)
        masks = np.asarray(table[mask_key].slice(start, length).to_pylist(), dtype=bool)
        assert len(values) == length and len(masks) == length
        np.testing.assert_array_equal(
            masks, np.broadcast_to(masks[0], masks.shape), err_msg=f"{mask_key}: frame-varying mask"
        )
        raw[role] = torch.from_numpy(np.pad(values, ((0, total - length), (0, 0)), mode="edge"))
        raw[role + "_mask"] = torch.from_numpy(masks[0].copy())
    if case.get("target_equals_next_state"):
        active = raw["action_mask"]
        torch.testing.assert_close(
            raw["action"][: w.real_actions, active], raw["state"][1 : w.real_actions + 1, active]
        )
    stats = source["statistics"]
    if isinstance(stats, str):
        stats = stats.replace("{root}", w.root)
    if "stats_sha256" in case:
        assert hashlib.sha256(Path(stats).read_bytes()).hexdigest() == case["stats_sha256"], (
            "statistics SHA-256 mismatch"
        )
    processor = ActionProcessor(
        stats, state_mapping=source.get("state_mapping"), action_mapping=source.get("action_mapping")
    )
    expected = processor(raw, geometry)
    for key in (
        "action",
        "states",
        "anchors",
        "state_mask",
        "action_mask",
        "state_action_indexes",
        "action_valid_steps",
    ):
        torch.testing.assert_close(sample[key], expected[key], msg=lambda msg, k=key: f"{k}: {msg}")
    if probe := case.get("probe"):
        assert w.start == probe["start"] and probe["step"] < w.real_actions and sample["action_mask"][probe["dim"]]
        np.testing.assert_allclose(
            float(sample["action"][probe["step"], probe["dim"]]), probe["normalized"], atol=1e-5
        )
    print(
        f"  ACTION  target={columns.target} offset={columns.target_offset} shape={tuple(sample['action'].shape)} "
        f"valid_dims={int(sample['action_mask'].sum())}"
    )


def verify_cases(config, cases, tokenize, preview_dir=None):
    if config.get("stage") != "action" or not cases:
        raise ValueError("Expected an action recipe and a nonempty list of evidence cases")
    check_statistics_windows(config)
    if config.get("validation", {}).get("split_ratio") is not None:
        config, _, _ = split_dataset_config(config)
    sources = {s["name"]: s for s in config["sources"]}
    if len(sources) != len(config["sources"]):
        raise ValueError("Source names must be unique")
    for case in cases:
        name, episode = case["source"], case["episode"]
        print(f"{name} episode={episode}", flush=True)
        source = resolve_source_roots(sources[name])
        roots = source["roots"]
        if len(roots) > 1 and "root" not in case:
            raise ValueError(f"{name}: specify the fixture root from this multi-root source")
        root = str(Path(case.get("root", roots[0])).resolve())
        if root not in roots:
            raise ValueError(f"{root} not present in the training sources")
        read = source_read_options(source, root)
        selection = read.pop("episodes", None)
        if selection is not None and episode not in selection:
            raise ValueError(f"{root} episode {episode} is outside the training selection")
        single = dict(source, roots=[root], episodes=[episode], read=read)
        cfg = dict(
            config,
            sources=[single],
            sampling="sample_uniform",
            seed=73,
            train_steps=1,
            grad_accum_iter=1,
            token_budget=1,
            buffer_size=1,
            num_workers=0,
        )
        loader = build_action_dataloader(cfg, tokenize, collate_fn=collate_action_pack)
        subset = loader._dataloader.dataset.datasets[0]
        sample = next(iter(loader))[0]["samples"][0]
        assert (sample["source"], sample["subset"], sample["window"].episode) == (name, root, episode)
        columns = ActionColumns(**case.get("columns", {}))
        check_window(sample, subset, case["observations"], columns)
        check_views(sample, case["views"], preview_dir)
        check_actions(sample, case, source, subset.geometry, columns)
    print(f"PASS {len(cases)} real action batches")


def main():
    if not __debug__:
        raise RuntimeError("Run without Python -O to enable the batch checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path("configs/dit/causal_cosmos3_edge_action.yaml"))
    parser.add_argument("--data.train_path", dest="train_path", type=Path)
    parser.add_argument("--source-sha256", help="Expected SHA-256 of the native source YAML during acceptance")
    parser.add_argument("--cases", type=Path, required=True, help="YAML list of independently reviewed examples")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    recipe = yaml.safe_load(args.recipe.read_text())["data"]
    config = {key: recipe[key] for key in ("stage", "geometry", "candidates", "sample") if key in recipe}
    config.update(read_acceptance_sources(args.train_path or recipe["train_path"], args.source_sha256))
    tokenize = partial(tokenize_prompt, tokenizer=build_prompt_tokenizer(str(args.tokenizer)))
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("gloo", init_method=f"file://{tmp}/single", rank=0, world_size=1)
        try:
            verify_cases(config, yaml.safe_load(args.cases.read_text()), tokenize, args.preview_dir)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
