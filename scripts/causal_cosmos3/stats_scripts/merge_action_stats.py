# SPDX-License-Identifier: OpenMDW-1.1
"""Merge exact per-root unified55 JSONs for one source, without reading any Parquet.

The merged q01/q99 are the lower/upper envelope of root quantiles, not pooled quantiles.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np


if __package__:
    from . import compute_action_stats as compute
else:
    import compute_action_stats as compute


COUNTERS = ("episodes", "frames", "available_blocks", "skipped_invalid_blocks", "blocks")
ROTATIONS = (slice(17, 21), slice(24, 28))
CONTRACT = {
    "kind": "fitted",
    "template_id": "unified55-xyzw-absolute-gripper-hand-v4",
    "population": "complete_single_block_starts",
    "action_reference": "block_start",
    "target_offset": 0,
    "start_stride": 1,
}


class ChannelStats:
    """Merge per-channel population moments and extrema across differently masked roots."""

    def __init__(self):
        self.count = 0
        self.counts = np.zeros(55, dtype=np.int64)
        self.mean = np.zeros(55)
        self.m2 = np.zeros(55)
        self.extrema = {key: np.zeros(55) for key in ("min", "max", "q01", "q99")}

    def update(self, stats, count):
        counts = np.asarray(stats["valid_counts"])
        valid = np.asarray(stats["valid"])
        if (
            stats["count"] != [count]
            or counts.shape != (55,)
            or counts.dtype.kind not in "iu"
            or (counts < 0).any()
            or (counts > count).any()
            or not np.array_equal(valid, counts > 0)
            or valid[51:].any()
            or (count and not valid.any())
        ):
            raise ValueError("Invalid channel mask or sample counts")
        valid = counts > 0
        for group in ROTATIONS:
            if np.ptp(counts[group]):
                raise ValueError("Inconsistent quaternion counts")
        values = {key: np.asarray(stats[key], dtype=np.float64) for key in ("mean", "std", *self.extrema)}
        if any(x.shape != (55,) or not np.isfinite(x).all() for x in values.values()):
            raise ValueError("Expected finite 55D statistics")
        if (values["std"] < 0).any() or (values["min"] > values["max"]).any() or (values["q01"] > values["q99"]).any():
            raise ValueError("Invalid standard deviation, extrema or quantile interval")

        # Merge centered sums of squares, including the between-root mean shift.
        self.count += count
        n = counts[valid]
        old = self.counts[valid]
        total = old + n
        delta = values["mean"][valid] - self.mean[valid]
        self.mean[valid] += delta * (n / total)
        self.m2[valid] += n * values["std"][valid] ** 2 + delta**2 * old * (n / total)
        for key, dest in self.extrema.items():
            reduce = np.minimum if key in ("min", "q01") else np.maximum
            current = values[key][valid]
            dest[valid] = np.where(old == 0, current, reduce(dest[valid], current))
        self.counts[valid] = total

    def finish(self):
        valid = self.counts > 0
        low, high = self.extrema["q01"].copy(), self.extrema["q99"].copy()
        for group in ROTATIONS:
            if valid[group].all():
                low[group], high[group] = -1.0, 1.0
        return dict(
            count=[self.count],
            valid_counts=self.counts.tolist(),
            valid=valid.tolist(),
            mean=self.mean.tolist(),
            std=np.sqrt(self.m2 / np.maximum(1, self.counts)).tolist(),
            **{key: x.tolist() for key, x in self.extrema.items()},
            low=low.tolist(),
            high=high.tolist(),
        )


def read_inputs(inputs):
    """Resolve the same roots as computation, or read explicitly named statistics."""
    roots = {}
    for item in inputs:
        path = Path(item)
        if path.suffix == ".json" and path.is_file():
            records = json.loads(path.read_text())
            if isinstance(records, dict):
                yield path, records
                continue
            for root, selection in compute.manifest_selections(records):
                if root in roots:
                    raise ValueError(f"Duplicate root: {root}")
                roots[root] = selection
        else:
            for root in compute.discover_dataset_roots(item):
                if roots.get(root) is not None:
                    raise ValueError(f"Duplicate root: {root}")
                roots[root] = None

    for root, selection in sorted(roots.items()):
        path = root / compute.ROOT_STATS
        if not path.is_file():
            raise ValueError(f"Missing root statistics: {path}")
        data = json.loads(path.read_text())
        meta = data["provenance"]
        if meta["roots"][0]["root"] != str(root):
            raise ValueError(f"Statistics belong to another root: {path}")
        if selection is not None:
            # A new manifest can replace the only statistics file for this root.
            paths = sorted((root / "data").glob("*/*.parquet"))
            block = meta["geometry"]["actions_per_block"]
            signature = compute.input_signature(root, paths, selection, block, meta["episode_window_index"])
            if meta.get("input_signature") != signature:
                raise ValueError(f"Statistics do not match the selected episodes or source files: {path}")
        yield path, data


def merge(inputs):
    state, action = ChannelStats(), ChannelStats()
    roots = {}
    sources = []
    manifests = set()
    for path, data in read_inputs(inputs):
        try:
            meta = data["provenance"]
            if meta["method"] != "exact" or len(meta["roots"]) != 1 or any(meta[k] != v for k, v in CONTRACT.items()):
                raise ValueError("Expected exact unified55 statistics for one root")
            row = meta["roots"][0]
            root = row["root"]
            if root in roots:
                raise ValueError(f"Duplicate root {root}")
            if not roots:
                geometry = meta["geometry"]
                index = meta["episode_window_index"]
            if geometry != meta["geometry"] or index != meta["episode_window_index"]:
                raise ValueError("Incompatible geometry or episode window index")
            block = geometry["actions_per_block"]
            if (
                type(block) is not int
                or block <= 0
                or any(type(row[k]) is not int or row[k] != meta[k] or row[k] < 0 for k in COUNTERS)
                or row["available_blocks"] != row["blocks"] + row["skipped_invalid_blocks"]
            ):
                raise ValueError("Invalid block size or root counters")
            state.update(data["state"], row["blocks"])
            action.update(data["action"], row["blocks"] * block)
            compute.validate_sources(data)
            sources.extend(meta["sources"])
            roots[root] = row
            manifests.update(meta.get("manifests", []))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not state.count:
        raise ValueError("No valid blocks to merge")
    return dict(
        state=state.finish(),
        action=action.finish(),
        provenance=dict(
            **CONTRACT,
            geometry=geometry,
            method="root_quantile_envelope",
            quantile_aggregation="min_q01_max_q99",
            episode_window_index=index,
            discovered_roots=len(roots),
            manifests=sorted(manifests),
            roots=list(roots.values()),
            sources=sources,
            **{k: sum(r[k] for r in roots.values()) for k in COUNTERS},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Roots, parent directories, globs, episode manifests or root stats")
    parser.add_argument(
        "--output", type=Path, help="Merged JSON (default: merged_action_stats.json under the data tree)"
    )
    args = parser.parse_args()
    try:
        result = merge(args.inputs)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    meta = result["provenance"]
    roots = [Path(row["root"]) for row in meta["roots"]]
    output = args.output
    if output is None:
        parent = roots[0] / "meta" if len(roots) == 1 else Path(os.path.commonpath(roots))
        if parent == parent.parent:
            parser.error("No shared data directory. Specify --output.")
        output = parent / "merged_action_stats.json"
    protected = {Path(item).resolve() for item in args.inputs}
    protected.update((root / compute.ROOT_STATS).resolve() for root in roots)
    if output.resolve() in protected:
        parser.error("Output must be separate from the input manifests and root statistics")
    output.parent.mkdir(parents=True, exist_ok=True)
    compute.save_json(output, result)
    print(f"{output}: {meta['discovered_roots']} roots, {meta['blocks']} valid blocks")


if __name__ == "__main__":
    main()
