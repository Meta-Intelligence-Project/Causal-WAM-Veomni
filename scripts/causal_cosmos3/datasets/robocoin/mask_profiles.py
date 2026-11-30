"""Index effective RoboCOIN masks once and export native WAM YAMLs for selected profiles."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import yaml


def bit_field(mask, first, width):
    return (mask >> first) & ((1 << width) - 1)


def classify(mask, dofs):
    """Require every declared joint on each supervised arm; classify only symmetric capabilities."""
    sides = []
    for i, dof in enumerate(dofs):
        joint = bit_field(mask, 7 * i, 7)
        xyz = bit_field(mask, 14 + 7 * i, 3)
        quat = bit_field(mask, 17 + 7 * i, 4)
        grip = bit_field(mask, 28 + i, 1)
        hand = bit_field(mask, 30 + 6 * i, 6)
        if not any((joint, xyz, quat, grip, hand)):
            continue
        if dof not in (6, 7) or joint != (1 << dof) - 1:
            return "mixed"
        geometry = {(7, 15): "pose", (7, 0): "position", (0, 0): "joints"}.get((xyz, quat))
        tool = {(1, 0): "gripper", (0, 63): "hand", (0, 0): "no_tool"}.get((grip, hand))
        if geometry is None or tool is None:
            return "mixed"
        sides.append((geometry, tool))
    if not sides or len(set(sides)) != 1:
        return "mixed"
    geometry, tool = sides[0]
    return f"{'dual' if len(sides) == 2 else 'single'}_{geometry}_{tool}"


def episode_bits(column, lo, stop):
    values = column.combine_chunks().slice(lo, stop - lo)
    flat = values.flatten()
    if values.null_count or flat.null_count or len(flat) != len(values) * 55:
        raise ValueError("Expected complete 55D masks")
    mask = flat.to_numpy(zero_copy_only=False).reshape(-1, 55)
    if not np.isin(mask[0], [0, 1]).all() or not (mask == mask[0]).all():
        raise ValueError("WAM expects constant binary masks over the real window")
    return int.from_bytes(np.packbits(mask[0].astype(bool), bitorder="little").tobytes(), "little")


def scan_root(record):
    root = Path(record["root"])
    layout = json.loads((root / "meta/unified55.json").read_text())
    fields = {f["slot"]: len(f["indices"]) for f in layout["state_fields"]}
    dofs = [fields.get(f"{side}_arm_joint") for side in ("left", "right")]
    eligible = set(record["eligible_episodes"])
    groups = defaultdict(list)
    files = defaultdict(list)
    with (root / "meta/unified_train_index.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["episode_index"] in eligible:
                files[row["data_path"]].append(row)
    for path, rows in files.items():
        with pq.ParquetFile(root / path) as parquet:
            for row in rows:
                ep = row["episode_index"]
                lo, hi = row["window"]
                table = parquet.read_row_group(
                    row["row_group"],
                    columns=["episode_index", "frame_index", "mask_state", "mask_action"],
                    use_threads=False,
                )
                if (
                    table["episode_index"].unique().to_pylist() != [ep]
                    or not 0 <= lo < hi - 1 < len(table)
                    or not np.array_equal(table["frame_index"].to_numpy(), np.arange(len(table)))
                ):
                    raise ValueError(f"{root} episode {ep}: invalid window or Parquet row group")
                state = episode_bits(table["mask_state"], lo, hi)
                action = episode_bits(table["mask_action"], lo, hi - 1)
                groups[classify(state & action, dofs)].append(ep)
    actual = [ep for ids in groups.values() for ep in ids]
    if sorted(actual) != sorted(eligible):
        raise ValueError(f"{root}: profile coverage differs from the frozen split")
    return str(root), {name: sorted(ids) for name, ids in groups.items()}


def write_new(path, contents):
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "output"
        staged.write_text(contents, encoding="utf-8")
        os.link(staged, path)


def build_index(release, output, workers):
    source = (release / "action_datasets.yaml").read_bytes()
    split_bytes = (release / "split.json").read_bytes()
    split = json.loads(split_bytes)
    with ThreadPoolExecutor(workers) as pool:
        roots = dict(pool.map(scan_root, split["roots"]))
    index = dict(
        sources_sha256=hashlib.sha256(source).hexdigest(),
        split_sha256=hashlib.sha256(split_bytes).hexdigest(),
        roots=roots,
    )
    write_new(output, json.dumps(index, separators=(",", ":")))


def export(release, index_path, profiles, output):
    source = (release / "action_datasets.yaml").read_bytes()
    split_bytes = (release / "split.json").read_bytes()
    index = json.loads(index_path.read_text())
    if (
        index["sources_sha256"] != hashlib.sha256(source).hexdigest()
        or index["split_sha256"] != hashlib.sha256(split_bytes).hexdigest()
    ):
        raise ValueError("Profile index differs from this source release or split")
    groups = index["roots"]
    known = {group for entries in groups.values() for group in entries}
    if unknown := set(profiles) - known:
        raise ValueError(f"Unknown profiles {sorted(unknown)}. Available: {sorted(known)}")
    config = yaml.safe_load(source)
    split = {r["root"]: r for r in json.loads(split_bytes)["roots"]}
    sources = []
    train_count = val_count = 0
    for src in config["sources"]:
        (root,) = src["roots"]
        selected = {ep for group in profiles for ep in groups[root].get(group, [])}
        if not selected:
            continue
        train = selected.intersection(split[root]["train_episodes"])
        val = selected.intersection(split[root]["validation_episodes"])
        if train & val or train | val != selected:
            raise ValueError(f"{root}: invalid parent partition")
        src["episodes"] = {root: {"train": sorted(train), "validation": sorted(val)}}
        if "required_train_episodes" in src:
            src["required_train_episodes"] = {root: sorted(train.intersection(src["required_train_episodes"][root]))}
        sources.append(src)
        train_count += len(train)
        val_count += len(val)
    if not train_count or not val_count:
        raise ValueError("This selection needs at least one train and one validation episode for the WAM recipe")
    config["sources"] = sources
    write_new(output, yaml.safe_dump(config, sort_keys=False))
    print(f"{output.name}: {train_count} train, {val_count} validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", required=True, type=Path, help="Parent directory of action_datasets.yaml and split.json"
    )
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument(
        "--build-index", action="store_true", help="Audit the standard Parquet masks and write a new index"
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--profiles", nargs="+", help="Union of named episode profiles")
    parser.add_argument("--output", type=Path, help="New native WAM sources YAML")
    args = parser.parse_args()
    if args.build_index:
        if args.profiles or args.output:
            parser.error("Index building and YAML export are separate operations")
        build_index(args.release, args.index, args.workers)
    elif args.profiles and args.output:
        export(args.release, args.index, args.profiles, args.output)
    else:
        parser.error("Use --build-index or supply both --profiles and --output")


if __name__ == "__main__":
    main()
