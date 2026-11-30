"""Export a reviewed RoboCOIN release as a native WAM source YAML."""

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import yaml

from scripts.causal_cosmos3.datasets.train_coverage import required_train_episodes_for_masks
from veomni.data.causal_cosmos3.readers.lerobot import ActionColumns, read_info


INDEX = "meta/unified_train_index.jsonl"
VALIDATION = dict(split_ratio=0.05, max_episodes_per_source=100, seed=73)


def camera_roles(root, rows, info):
    """Reconcile the audited slots with the v3 paths and integer frame offsets."""
    slots = [Path(view["path"]).parts[1] if view else None for view in next(iter(rows.values()))["views"]]
    if len(slots) != 3 or not slots[0] or bool(slots[1]) != bool(slots[2]):
        raise ValueError(f"{root}: expected head alone or head and both wrists")
    cameras = {role: key for role, key in zip(("head", "left", "right"), slots, strict=True) if key}
    prefixes = [f"videos/{key}/" for key in cameras.values()]
    columns = ["episode_index", "length"] + [
        prefix + field
        for prefix in prefixes
        for field in ("chunk_index", "file_index", "frame_offset", "from_timestamp")
    ]
    matched = set()
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        for ep in pq.read_table(path, columns=columns, use_threads=False).to_pylist():
            episode = ep["episode_index"]
            if episode not in rows:
                continue
            lo, hi = rows[episode]["window"]
            if episode in matched or not (0 <= lo < hi <= ep["length"] and hi - lo >= 2):
                raise ValueError(f"{root} episode {episode}: invalid observation interval or duplicate metadata")
            expected = []
            for key in slots:
                if key is None:
                    expected.append(None)
                    continue
                prefix = f"videos/{key}/"
                frame = ep[prefix + "frame_offset"]
                if abs(frame / info["fps"] - ep[prefix + "from_timestamp"]) > 1e-7:
                    raise ValueError(f"{root} episode {episode}: video offset differs for {key}")
                video = info["video_path"].format(
                    video_key=key, chunk_index=ep[prefix + "chunk_index"], file_index=ep[prefix + "file_index"]
                )
                expected.append(dict(path=video, frame_offset=frame))
            if rows[episode]["views"] != expected:
                raise ValueError(f"{root} episode {episode}: reviewed cameras differ from the v3 metadata")
            matched.add(episode)
    if matched != rows.keys():
        raise ValueError(f"{root}: missing episode metadata for {sorted(rows.keys() - matched)}")
    return cameras


def training_guards(root, rows):
    """Keep rare mask combinations covered by the frozen per-source training split."""
    files = defaultdict(list)
    for row in rows.values():
        files[row["data_path"]].append(row)
    episode_masks = {}
    for path, items in files.items():
        with pq.ParquetFile(root / path) as parquet:
            for row in items:
                episode = row["episode_index"]
                mask_keys = ("mask_state", "mask_action")
                table = parquet.read_row_group(
                    row["row_group"], columns=["episode_index", "frame_index", *mask_keys], use_threads=False
                )
                lo, hi = row["window"]
                if (
                    table["episode_index"].unique().to_pylist() != [episode]
                    or hi > len(table)
                    or table["frame_index"][0].as_py() != 0
                    or table["frame_index"][-1].as_py() != len(table) - 1
                ):
                    raise ValueError(f"{root} episode {episode}: incorrect audited Parquet row group")
                episode_masks[str(root), episode] = [table[key][lo].as_py() for key in mask_keys]
    protected = required_train_episodes_for_masks(episode_masks, **VALIDATION)
    return sorted(episode for _, episode in protected)


def make_source(unit, standard_root, stats_dir):
    root = standard_root / unit["unit"]
    with (root / INDEX).open() as stream:
        rows = {}
        for line in stream:
            row = json.loads(line)
            episode = row["episode_index"]
            if episode in rows:
                raise ValueError(f"{root}: duplicate reviewed episode {episode}")
            rows[episode] = row
    if not rows or len(rows) != unit["windows"]:
        raise ValueError(f"{root}: audited episode count differs from the release inventory")
    cameras = camera_roles(root, rows, read_info(root))
    result = dict(
        name=unit["unit"],
        roots=[str(root)],
        statistics=str(stats_dir / (root.name + ".json")),
        columns=asdict(ActionColumns()),
        viewpoint="concat_view" if "left" in cameras else "ego_view",
        cameras=cameras,
        read=dict(episode_window_index=INDEX, decode_threads=1),
    )
    if "frozen_required_train_episodes" in unit:
        protected = unit["frozen_required_train_episodes"]
        if (
            not isinstance(protected, list)
            or any(type(ep) is not int for ep in protected)
            or len(set(protected)) != len(protected)
            or not set(protected) <= rows.keys()
        ):
            raise ValueError(f"{root}: invalid frozen training episode selection")
    else:
        protected = training_guards(root, rows)
    if protected:
        result["required_train_episodes"] = {str(root): protected}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--stats-dir", type=Path, required=True, help="Location of the 32-step per-unit statistics")
    parser.add_argument("--output", type=Path, required=True, help="New native source YAML")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    if (
        inventory["release"] not in ("publisher-first-v1", "episode-targets-v2")
        or inventory["training_index"] != INDEX
    ):
        raise ValueError("Unsupported RoboCOIN release or episode-index schema")
    units = inventory["units"]
    if not units or len({u["unit"] for u in units}) != len(units):
        raise ValueError("Empty inventory or duplicate unit names")
    if inventory["release"] == "episode-targets-v2" and any("frozen_required_train_episodes" not in u for u in units):
        raise ValueError("The v2 inventory must preserve the parent episode partition")
    build = partial(
        make_source, standard_root=Path(inventory["standard_root"]).resolve(), stats_dir=args.stats_dir.resolve()
    )
    with ThreadPoolExecutor(args.workers) as pool:
        config = dict(sampling="sample_uniform", validation=VALIDATION, sources=list(pool.map(build, units)))
    contents = yaml.safe_dump(config, sort_keys=False)
    # Link the complete file into place without exposing a partial file or replacing an existing release.
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "action_datasets.yaml"
        staged.write_text(contents, encoding="utf-8")
        os.link(staged, args.output)
    print(f"{len(units)} sources written to {args.output}")


if __name__ == "__main__":
    main()
