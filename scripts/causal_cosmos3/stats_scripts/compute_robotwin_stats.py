# SPDX-License-Identifier: OpenMDW-1.1
"""Fit global min/max bounds for absolute RoboTwin joints over one Clean manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


if __package__:
    from . import compute_action_stats as stats
else:
    import compute_action_stats as stats


MASK = np.isin(np.arange(55), [*range(6), *range(7, 13), 28, 29])


def compute(manifest):
    """Pool each recorded (episode, frame) once, including its stored terminal action."""
    samples = {key: [bytearray() for _ in range(55)] for key in ("state", "action")}
    roots = {}
    for root, ids in stats.manifest_selections(json.loads(manifest.read_text())):
        if root in roots:
            raise ValueError(f"Duplicate root: {root}")
        seen = set()
        frames = 0
        for path in sorted((root / "data").glob("*/*.parquet")):
            table = pq.read_table(path, columns=stats.COLUMNS, filters=[("episode_index", "in", sorted(ids))])
            if not len(table):
                continue
            episodes = table["episode_index"].to_numpy()
            indices = table["frame_index"].to_numpy()
            for ep in np.unique(episodes):
                rows = indices[episodes == ep]
                if ep in seen or not np.array_equal(rows, np.arange(len(rows))):
                    raise ValueError(f"Split or out-of-order episode {ep} in {path}")
                seen.add(ep)
            for key, buffers in samples.items():
                values = stats.matrix(table[f"{key}_unified"]).astype(np.float32, copy=False)
                mask = stats.matrix(table[f"mask_{key}"])
                if not (mask[:, MASK] == 1).all() or not np.isfinite(values[:, MASK]).all():
                    raise ValueError(f"Missing or invalid {key} channels in {path}")
                stats.append_rows(buffers, values, MASK)
            frames += len(table)
        if seen != ids:
            raise ValueError(f"Missing episodes in {root}: {sorted(ids - seen)}")
        roots[root] = dict(root=str(root), episodes=len(ids), frames=frames)

    if not roots:
        raise ValueError("No selected RoboTwin episodes")
    count = sum(r["frames"] for r in roots.values())
    result = dict(
        provenance=dict(
            kind="fitted",
            template_id="robotwin-absolute-joint-v1",
            action_reference="absolute",
            target_offset=0,
            population="selected_frames",
            method="exact",
            normalization="min_max",
            quantile_aggregation="global",
            manifests=[str(manifest)],
            discovered_roots=len(roots),
            roots=list(roots.values()),
            episodes=sum(r["episodes"] for r in roots.values()),
            frames=count,
            sources=[dict(source=str(root), state_mask=MASK.tolist(), action_mask=MASK.tolist()) for root in roots],
        )
    )
    keys = ["valid_counts", "valid", "min", "max", "mean", "std", "q01", "q99", "low", "high"]
    for name, buffers in samples.items():
        rows = [stats.summarize(column, i) for i, column in enumerate(buffers)]
        summary = dict(zip(keys, map(list, zip(*rows, strict=True)), strict=True), count=[count])
        # Keep quantiles for diagnostics. Both training and inference read low/high.
        summary.update(low=summary["min"], high=summary["max"])
        result[name] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    output = args.manifest.with_name("robotwin_absolute_joint_global_minmax.json")
    result = compute(args.manifest)
    stats.save_json(output, result)
    print(f"{output}: {result['provenance']['frames']} frames")
