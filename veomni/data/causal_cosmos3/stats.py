# SPDX-License-Identifier: OpenMDW-1.1
"""Fit and aggregate causal action/state statistics for LeRobot v3 datasets.

Reuses ``veomni.data.causal_cosmos3`` readers, ``ActionTemplate55``, and
``Geometry`` so statistics encoding matches training without video decoding.
"""

import json
import logging
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch

from .readers.lerobot import ActionColumns, episode_frame_bounds, read_metadata, read_rows
from .transforms.action_template import ActionTemplate55
from .transforms.processing import Geometry


STATS_RELATIVE_PATH = Path("meta/causal_action_stats.json")
logger = logging.getLogger(__name__)


def discover_dataset_roots(paths):
    """Recursively discover LeRobot v3 roots; stop descending once a root is found."""
    roots = set()
    for path in paths:
        path = Path(path).resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {path}")
        found = False
        for directory, children, _ in os.walk(path):
            children.sort()
            root = Path(directory)
            info_path = root / "meta/info.json"
            if not info_path.is_file():
                continue
            if not (root / "data").is_dir():
                raise ValueError(f"Missing data directory: {root}")
            roots.add(root.resolve())
            found = True
            children[:] = []
        if not found:
            raise ValueError(f"No LeRobot v3 datasets found under {path}")
    return sorted(roots)


@dataclass
class Quantiles:
    low: torch.Tensor
    high: torch.Tensor
    valid: torch.Tensor
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            self.low.ndim != 1
            or not self.low.numel()
            or any(x.shape != self.low.shape for x in (self.high, self.valid))
        ):
            raise ValueError("Quantiles and validity must have the same nonempty [D] shape")
        if not torch.isfinite(self.low).all() or not torch.isfinite(self.high).all() or (self.high < self.low).any():
            raise ValueError("Quantile bounds must be finite and ordered")
        if self.valid.dtype != torch.bool:
            raise ValueError("Statistics validity must be boolean")

    def as_dict(self):
        return dict(self.metrics, **{k: getattr(self, k).tolist() for k in ("low", "high", "valid")})


@dataclass
class BlockStatistics:
    state: Quantiles
    action: Quantiles
    provenance: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)

        def read(name):
            q = data[name]
            return Quantiles(
                torch.tensor(q["low"]),
                torch.tensor(q["high"]),
                torch.tensor(q["valid"]).bool(),
                metrics={k: v for k, v in q.items() if k not in ("low", "high", "valid")},
            )

        return cls(read("state"), read("action"), data.get("provenance", {}))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                dict(state=self.state.as_dict(), action=self.action.as_dict(), provenance=self.provenance),
                f,
                indent=2,
            )


class QuantileAccumulator:
    """Merge valid values across sources; compute exact moments and exact/reservoir quantiles."""

    def __init__(self, *, method="reservoir", capacity=50_000, seed=42):
        if method not in ("exact", "reservoir") or capacity < 1 or seed < 0:
            raise ValueError("Expected exact/reservoir method, positive capacity and nonnegative seed")
        self.method, self.capacity, self.seed = method, capacity, seed
        self.count = 0
        self.counts = None

    def update(self, values, masks):
        values = values.detach().cpu().float().numpy()
        masks = masks.detach().cpu().bool().numpy()
        if values.ndim != 2 or not len(values) or masks.shape != values.shape:
            raise ValueError("Expected nonempty [N, D] values and masks")
        if not np.isfinite(values[masks]).all():
            raise ValueError("Nonfinite value in a valid statistics channel")
        width = values.shape[1]
        if self.counts is None:
            self.counts = np.zeros(width, dtype=np.int64)
            self.mean = np.zeros(width, dtype=np.float64)
            self.m2 = np.zeros(width, dtype=np.float64)
            self.minimum = np.full(width, np.inf)
            self.maximum = np.full(width, -np.inf)
            self.rows = np.empty((self.capacity, width), dtype=np.float32) if self.method == "reservoir" else None
            self.chunks = [[] for _ in range(width)]
            self.rng = [np.random.default_rng(np.random.SeedSequence([self.seed, d])) for d in range(width)]
        elif width != len(self.counts):
            raise ValueError("Cannot merge different template widths")
        self.count += len(values)
        for d in range(width):
            x = values[masks[:, d], d].astype(np.float64)
            if not len(x):
                continue
            old, n = int(self.counts[d]), len(x)
            total = old + n
            batch_mean = x.mean()
            delta = batch_mean - self.mean[d]
            self.m2[d] += np.square(x - batch_mean).sum() + delta * delta * old * n / total
            self.mean[d] += delta * n / total
            self.minimum[d] = min(self.minimum[d], x.min())
            self.maximum[d] = max(self.maximum[d], x.max())
            if self.method == "exact":
                self.chunks[d].append(x.astype(np.float32))
            else:
                fill = min(n, max(0, self.capacity - old))
                self.rows[old : old + fill, d] = x[:fill]
                remaining = x[fill:]
                if len(remaining):
                    slots = self.rng[d].integers(0, np.arange(old + fill + 1, total + 1))
                    selected = np.flatnonzero(slots < self.capacity)
                    _, last = np.unique(slots[selected[::-1]], return_index=True)
                    selected = selected[::-1][last]
                    self.rows[slots[selected], d] = remaining[selected]
            self.counts[d] = total

    def finalize(self, rotation_groups=(), *, bounds="q01_q99"):
        if bounds not in ("q01_q99", "min_max"):
            raise ValueError("bounds must be q01_q99 or min_max")
        if not self.count:
            raise ValueError("Statistics population is empty")
        valid = self.counts > 0
        qs = np.zeros((5, len(valid)), dtype=np.float64)
        for d in np.flatnonzero(valid):
            values = (
                np.concatenate(self.chunks[d])
                if self.method == "exact"
                else self.rows[: min(self.counts[d], self.capacity), d]
            )
            qs[:, d] = np.quantile(values, [0.01, 0.10, 0.50, 0.90, 0.99], method="linear")
        if bounds == "min_max":
            low = np.where(valid, self.minimum, 0).astype(np.float32)
            high = np.where(valid, self.maximum, 0).astype(np.float32)
        else:
            low, high = qs[0].astype(np.float32), qs[4].astype(np.float32)
        for group in rotation_groups:
            if len(group) != 4:
                raise ValueError("Fixed quaternion bounds require four-component rotation groups")
            indexes = np.asarray(group)
            if valid[indexes].any() and not valid[indexes].all():
                raise ValueError("Incomplete quaternion statistics coverage")
            if valid[indexes].all():
                low[indexes], high[indexes] = -1, 1
        metrics = {
            "min": np.where(valid, self.minimum, 0).tolist(),
            "max": np.where(valid, self.maximum, 0).tolist(),
            "mean": self.mean.tolist(),
            "std": np.sqrt(np.maximum(0, self.m2 / np.maximum(self.counts, 1))).tolist(),
            "count": [self.count],
            "valid_counts": self.counts.tolist(),
            **{k: v.tolist() for k, v in zip(("q01", "q10", "q50", "q90", "q99"), qs)},
        }
        return Quantiles(torch.from_numpy(low), torch.from_numpy(high), torch.from_numpy(valid), metrics=metrics)

    def summary(self):
        sampled = self.counts if self.method == "exact" else np.minimum(self.counts, self.capacity)
        return {
            "rows": self.count,
            "valid_counts": self.counts.tolist(),
            "sampled_counts": sampled.tolist(),
            "approximate": bool((sampled < self.counts).any()),
        }


def _select_train_episode_indices(num_episodes, *, split_val_ratio=0.0, split_seed=42):
    """Select training episode positions deterministically."""
    if not 0 <= split_val_ratio < 1:
        raise ValueError("split_val_ratio must be in [0, 1)")
    if split_val_ratio == 0.0 or num_episodes < 2:
        return list(range(num_episodes))
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(num_episodes)
    val_count = max(1, int(round(num_episodes * split_val_ratio)))
    val_count = min(val_count, num_episodes - 1)
    return sorted(perm[val_count:].tolist())


def _geometry_provenance(geometry: Geometry) -> dict:
    return {
        "temporal_compression_factor": geometry.temporal_compression,
        "actions_per_block": geometry.actions_per_block,
        "video_stride": geometry.video_stride,
    }


def _read_options_provenance(columns: ActionColumns) -> dict:
    return {
        "state_key": columns.state,
        "action_key": columns.target,
        "state_mask_key": columns.state_mask,
        "action_mask_key": columns.target_mask,
        "action_from_state": columns.target == columns.state,
        "action_time_offset_steps": columns.target_offset,
    }


def _plan_root_episodes(root, *, columns: ActionColumns, geometry: Geometry, split_val_ratio: float, split_seed: int):
    root = Path(root).resolve()
    info, episodes = read_metadata(root)
    fps = float(info["fps"])
    block = geometry.actions_per_block
    selected = _select_train_episode_indices(
        len(episodes["episode_index"]),
        split_val_ratio=split_val_ratio,
        split_seed=split_seed,
    )
    episode_plans = []
    skipped_ranges = 0
    for row_idx in selected:
        ep_id = int(episodes["episode_index"][row_idx])
        length = int(episodes["dataset_to_index"][row_idx] - episodes["dataset_from_index"][row_idx])
        first, stop = episode_frame_bounds(length, columns=columns)
        available_steps = stop - first - 1
        if available_steps < block:
            skipped_ranges += 1
            continue
        num_blocks = available_steps - block + 1
        data_path = str(
            root
            / info["data_path"].format(
                chunk_index=int(episodes["data/chunk_index"][row_idx]),
                file_index=int(episodes["data/file_index"][row_idx]),
            )
        )
        file_offset = int(episodes["data/file_from_offset"][row_idx])
        episode_plans.append((ep_id, data_path, file_offset, first, num_blocks))
    return fps, episode_plans, skipped_ranges


def _iter_root_batches(
    episode_plans,
    *,
    fps: float,
    columns: ActionColumns,
    template: ActionTemplate55,
    geometry: Geometry,
    state_mask: torch.Tensor,
    action_mask: torch.Tensor,
    stop_blocks: int,
    batch_size: int,
    num_workers: int,
):
    """Read contiguous parquet windows per episode and yield encoded (count, states, sm, actions, am)."""
    block = geometry.actions_per_block
    offset = columns.target_offset
    req_columns = list(dict.fromkeys([columns.state, columns.target, "timestamp"]))
    step_offsets = torch.arange(block)[None, :]

    def tasks():
        remaining = stop_blocks
        for ep_id, data_path, file_offset, first, num_blocks in episode_plans:
            if remaining <= 0:
                break
            ep_take = min(num_blocks, remaining)
            for local_start in range(0, ep_take, batch_size):
                count = min(batch_size, ep_take - local_start)
                yield ep_id, data_path, file_offset, first + local_start, count
            remaining -= ep_take

    def encode(task):
        ep_id, data_path, file_offset, start, count = task
        span = count - 1 + block
        state_begin = start
        state_end = start + span + 1
        target_begin = start + offset
        target_end = start + offset + span
        read_begin = min(state_begin, target_begin)
        read_end = max(state_end, target_end)

        rows = read_rows(data_path, file_offset + read_begin, file_offset + read_end, req_columns)
        s_off = state_begin - read_begin
        t_off = target_begin - read_begin
        times = torch.as_tensor(rows["timestamp"][s_off : s_off + span + 1], dtype=torch.float64)
        if not torch.allclose(times[1:] - times[:-1], torch.full_like(times[1:], 1.0 / fps), atol=1e-5, rtol=1e-4):
            raise ValueError(f"Episode {ep_id}: timestamp intervals must match meta.fps={fps}")

        state_seq = torch.as_tensor(rows[columns.state][s_off : s_off + span + 1], dtype=torch.float32)
        target_seq = torch.as_tensor(rows[columns.target][t_off : t_off + span], dtype=torch.float32)

        state_seq = template.sanitize(state_seq, state_mask)
        target_seq = template.sanitize(target_seq, action_mask)

        win_starts = torch.arange(count)
        anchors = state_seq[win_starts]
        target_windows = target_seq[win_starts[:, None] + step_offsets].flatten(0, 1)
        anchor_per_action = anchors.repeat_interleave(block, dim=0)
        encoded = template.encode_action_delta(target_windows, anchor_per_action, action_mask)
        return (
            count,
            anchors,
            state_mask.expand(count, -1),
            encoded,
            action_mask.expand(count * block, -1),
        )

    items = iter(tasks())
    if num_workers == 1:
        for item in items:
            yield encode(item)
        return
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending = deque()
        try:
            for _ in range(num_workers):
                item = next(items, None)
                if item is not None:
                    pending.append(pool.submit(encode, item))
            while pending:
                yield pending.popleft().result()
                item = next(items, None)
                if item is not None:
                    pending.append(pool.submit(encode, item))
        finally:
            for future in pending:
                future.cancel()


def compute_dataset_statistics(
    roots,
    *,
    columns: ActionColumns | None = None,
    template: ActionTemplate55 | None = None,
    geometry: Geometry | None = None,
    split_val_ratio: float = 0.0,
    split_seed: int = 42,
    method: str = "reservoir",
    reservoir_size: int = 50_000,
    seed: int = 42,
    limit: int | None = None,
    log_every: int = 1000,
    bounds: str = "q01_q99",
    batch_size: int = 512,
    num_workers: int = 4,
) -> BlockStatistics:
    """Fit merged state/action statistics across one or more LeRobot v3 roots."""
    if bounds not in ("q01_q99", "min_max"):
        raise ValueError("bounds must be q01_q99 or min_max")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if batch_size < 1 or num_workers < 1:
        raise ValueError("batch_size and num_workers must be positive")

    roots = [Path(r).resolve() for r in roots]
    if not roots:
        raise ValueError("No dataset roots supplied")

    columns = columns or ActionColumns()
    template = template or ActionTemplate55()
    geometry = geometry or Geometry()
    state_acc = QuantileAccumulator(method=method, capacity=reservoir_size, seed=seed)
    action_acc = QuantileAccumulator(method=method, capacity=reservoir_size, seed=seed + 1)

    sources = []
    logger.info("Merging %d LeRobot v3 datasets", len(roots))
    for source_index, root in enumerate(roots, 1):
        logger.info("Preparing source %d/%d: %s", source_index, len(roots), root)
        fps, episode_plans, skipped_ranges = _plan_root_episodes(
            root,
            columns=columns,
            geometry=geometry,
            split_val_ratio=split_val_ratio,
            split_seed=split_seed,
        )
        available_blocks = sum(plan[4] for plan in episode_plans)
        stop = available_blocks if limit is None else min(limit, available_blocks)
        source = {
            "blocks": stop,
            "available_blocks": available_blocks,
            "skipped_ranges": skipped_ranges,
            "discarded_action_steps": 0,
            "source": str(root),
            "split": "train",
            "read_options": _read_options_provenance(columns),
        }
        logger.info("Scanning source %d: %d/%d blocks", source_index, stop, available_blocks)
        if stop:
            _, data_path, file_offset, first, _ = episode_plans[0]
            mask_cols = list(dict.fromkeys([columns.state_mask, columns.target_mask]))
            mask_row = read_rows(data_path, file_offset + first, file_offset + first + 1, mask_cols)
            sm = template.validate_valid_mask(torch.as_tensor(mask_row[columns.state_mask][0]))
            am = template.validate_valid_mask(torch.as_tensor(mask_row[columns.target_mask][0]))
            if not sm.any() or not am.any():
                raise ValueError(f"{root}: block statistics require valid state and action channels")
            if (template.required_anchor_mask(am) & ~sm).any():
                raise ValueError(f"{root}: relative action channels require valid anchor state channels")
            source["state_mask"] = sm.tolist()
            source["action_mask"] = am.tolist()

            source_started = time.monotonic()
            processed = 0
            for count, states, state_mask, actions, action_mask in _iter_root_batches(
                episode_plans,
                fps=fps,
                columns=columns,
                template=template,
                geometry=geometry,
                state_mask=sm,
                action_mask=am,
                stop_blocks=stop,
                batch_size=batch_size,
                num_workers=num_workers,
            ):
                state_acc.update(states, state_mask)
                action_acc.update(actions, action_mask)
                previous, processed = processed, processed + count
                if log_every and (processed // log_every > previous // log_every or processed == stop):
                    elapsed = time.monotonic() - source_started
                    rate = processed / max(elapsed, 1e-9)
                    logger.info(
                        "Source %d: %d/%d blocks (%.1f%%); %.1f blocks/s; elapsed %s; scan ETA %s; "
                        "merged state rows %d; action rows %d",
                        source_index,
                        processed,
                        stop,
                        100 * processed / stop,
                        rate,
                        timedelta(seconds=int(elapsed)),
                        timedelta(seconds=int((stop - processed) / rate)),
                        state_acc.count,
                        action_acc.count,
                    )
        sources.append(source)

    logger.info("Scan complete; finalizing quantiles and normalization bounds")
    rotations = getattr(template, "rotation_groups", ())
    statistics = BlockStatistics(
        state_acc.finalize(rotations, bounds=bounds),
        action_acc.finalize(rotations, bounds=bounds),
    )
    blocks = sum(s["blocks"] for s in sources)
    available = sum(s["available_blocks"] for s in sources)
    statistics.provenance = {
        "kind": "fitted",
        "population": "all_valid_single_block_starts",
        "start_stride": 1,
        "split": "train",
        "template_id": template.template_id,
        "geometry": _geometry_provenance(geometry),
        "max_action_steps": geometry.actions_per_block,
        "overlap_action_steps": geometry.actions_per_block - 1,
        "blocks": blocks,
        "available_blocks": available,
        "partial": blocks < available,
        "skipped_ranges": sum(s["skipped_ranges"] for s in sources),
        "discarded_action_steps": sum(s["discarded_action_steps"] for s in sources),
        "sources": sources,
        "method": method,
        "quantiles": [0.01, 0.10, 0.50, 0.90, 0.99],
        "interpolation": "linear",
        "std_ddof": 0,
        "seed": seed,
        "reservoir_size": reservoir_size if method == "reservoir" else None,
        "sampling": "per_channel_uniform_valid_values",
        "bounds": bounds,
        "quaternion_bounds": [-1, 1],
        "rotation_groups": [list(g) for g in rotations],
        "batch_size": batch_size,
        "num_workers": num_workers,
        "state": state_acc.summary(),
        "action": action_acc.summary(),
        "dataset_roots": [str(p) for p in roots],
        "read_options": _read_options_provenance(columns),
        "split_seed": split_seed,
        "split_val_ratio": split_val_ratio,
    }
    return statistics


def aggregate_statistics(paths, *, bounds="q01_q99") -> BlockStatistics:
    """Merge exact moments across per-dataset stats; quantiles use the source envelope."""
    if bounds not in ("q01_q99", "min_max"):
        raise ValueError("Unknown bounds")
    paths = [Path(p).resolve() for p in paths]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Expected nonempty, distinct statistics paths")
    records = [json.loads(p.read_text()) for p in paths]
    reference = records[0]["provenance"]
    contract_keys = (
        "template_id",
        "geometry",
        "population",
        "start_stride",
        "split",
        "std_ddof",
        "rotation_groups",
        "read_options",
        "split_seed",
        "split_val_ratio",
    )
    roots = []
    for record in records:
        provenance = record["provenance"]
        if provenance.get("method") not in ("exact", "reservoir") or provenance.get("std_ddof") != 0:
            raise ValueError("Expected directly fitted population statistics")
        for key in contract_keys:
            if key not in provenance or provenance[key] != reference[key]:
                raise ValueError(f"Incompatible statistics: {key}")
        roots.extend(provenance["dataset_roots"])
    if len(set(roots)) != len(roots):
        raise ValueError("Overlapping source datasets")

    def merge(kind):
        width = len(records[0][kind]["valid_counts"])
        counts = np.zeros(width, dtype=np.int64)
        mean, m2 = np.zeros(width), np.zeros(width)
        minimum, maximum = np.full(width, np.inf), np.full(width, -np.inf)
        qs = ("q01", "q99")
        qmin = {q: np.full(width, np.inf) for q in qs}
        qmax = {q: np.full(width, -np.inf) for q in qs}
        rows = 0
        for record in records:
            data = record[kind]
            n = np.asarray(data["valid_counts"])
            row_counts = data["count"]
            if (
                not isinstance(row_counts, list)
                or len(row_counts) != 1
                or type(row_counts[0]) is not int
                or row_counts[0] < 0
            ):
                raise ValueError("Invalid total row count")
            rows_i = row_counts[0]
            if n.shape != (width,) or not np.issubdtype(n.dtype, np.integer) or (n < 0).any() or (n > rows_i).any():
                raise ValueError("Invalid per-channel counts")
            values = {key: np.asarray(data[key], dtype=np.float64) for key in ("mean", "std", "min", "max", *qs)}
            if any(v.shape != (width,) or not np.isfinite(v).all() for v in values.values()):
                raise ValueError("Invalid statistics shape or values")
            active = n > 0
            if not np.array_equal(active, data["valid"]) or (values["std"] < 0).any():
                raise ValueError("Invalid validity mask or standard deviation")
            if any(
                (values[left][active] > values[right][active]).any()
                for left, right in (("min", "q01"), ("q01", "q99"), ("q99", "max"))
            ):
                raise ValueError("Invalid quantile or extrema ordering")
            for group in reference["rotation_groups"]:
                if (
                    len(group) != 4
                    or len(set(group)) != 4
                    or any(type(i) is not int or not 0 <= i < width for i in group)
                    or (active[group].any() and not active[group].all())
                ):
                    raise ValueError("Invalid quaternion coverage")
            total = counts + n
            delta = values["mean"] - mean
            m2 += values["std"] ** 2 * n + delta**2 * counts * n / np.maximum(total, 1)
            mean += delta * n / np.maximum(total, 1)
            counts = total
            rows += rows_i
            minimum = np.minimum(minimum, np.where(active, values["min"], np.inf))
            maximum = np.maximum(maximum, np.where(active, values["max"], -np.inf))
            for q in qs:
                qmin[q] = np.minimum(qmin[q], np.where(active, values[q], np.inf))
                qmax[q] = np.maximum(qmax[q], np.where(active, values[q], -np.inf))
        valid = counts > 0

        def clean(x):
            return np.where(valid, x, 0)

        metrics = {
            "min": clean(minimum).tolist(),
            "max": clean(maximum).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(m2, 0) / np.maximum(counts, 1)).tolist(),
            "count": [rows],
            "valid_counts": counts.tolist(),
            "q01": clean(qmin["q01"]).tolist(),
            "q99": clean(qmax["q99"]).tolist(),
        }
        low, high = (minimum, maximum) if bounds == "min_max" else (qmin["q01"], qmax["q99"])
        low, high = clean(low).astype(np.float32), clean(high).astype(np.float32)
        for group in reference["rotation_groups"]:
            indexes = np.asarray(group)
            if len(group) != 4 or (valid[indexes].any() and not valid[indexes].all()):
                raise ValueError("Invalid quaternion coverage")
            if valid[indexes].all():
                low[indexes], high[indexes] = -1, 1
        return Quantiles(torch.from_numpy(low), torch.from_numpy(high), torch.from_numpy(valid), metrics)

    provenance = {key: reference[key] for key in contract_keys}
    provenance.update(
        kind="fitted",
        method="source_quantile_envelope",
        bounds=bounds,
        quantiles=[0.01, 0.99],
        quantile_semantics="q01=min(source_q01); q99=max(source_q99); not global quantiles",
        quaternion_bounds=[-1, 1],
        dataset_roots=roots,
        input_statistics=[str(p) for p in paths],
        partial=any(r["provenance"]["partial"] for r in records),
        sources=[s for r in records for s in r["provenance"]["sources"]],
    )
    for key in ("blocks", "available_blocks", "skipped_ranges", "discarded_action_steps"):
        provenance[key] = sum(r["provenance"][key] for r in records)
    return BlockStatistics(merge("state"), merge("action"), provenance)
