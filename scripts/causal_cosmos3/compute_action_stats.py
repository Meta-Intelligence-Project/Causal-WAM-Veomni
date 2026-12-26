#!/usr/bin/env python3
# SPDX-License-Identifier: OpenMDW-1.1
"""Compute and aggregate causal action/state statistics for LeRobot v3 datasets.

Unified CLI supporting three modes:
1. Default (parallel per-dataset + aggregate):
   Spawns up to ``--dataset-processes`` child processes (one per dataset root),
   atomically writes each dataset's ``meta/causal_action_stats.json`` (q01/q99),
   and aggregates them into ``--output``.
       python scripts/causal_cosmos3/compute_action_stats.py \\
           --dataset-root /data/parent \\
           --method exact --dataset-processes 4 --num-workers 4 \\
           --output /data/parent/stats.json

2. Direct single-process merge (``--merge-directly``):
   Scans all discovered datasets into shared accumulators in-process and writes
   one directly fitted JSON to ``--output`` without touching per-dataset meta files.

3. Aggregate only (``--aggregate-only``):
   Aggregates existing ``meta/causal_action_stats.json`` files into ``--output``
   without re-scanning parquet trajectories.
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta
from pathlib import Path

import torch
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from veomni.data.causal_cosmos3.readers.lerobot import ActionColumns
from veomni.data.causal_cosmos3.stats import (
    STATS_RELATIVE_PATH,
    aggregate_statistics,
    compute_dataset_statistics,
    discover_dataset_roots,
)
from veomni.data.causal_cosmos3.transforms.action_template import ActionTemplate55
from veomni.data.causal_cosmos3.transforms.processing import Geometry


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        nargs="+",
        required=True,
        help="LeRobot v3 dataset roots or parent directories; all children are discovered recursively",
    )
    parser.add_argument("--state-key", default="state_unified")
    parser.add_argument("--action-key", default="action_unified")
    parser.add_argument("--state-mask-key", default="mask_state")
    parser.add_argument("--action-mask-key", default="mask_action")
    parser.add_argument(
        "--action-from-state",
        action="store_true",
        help="Use state column as action target (offset remains explicit via --action-time-offset-steps)",
    )
    parser.add_argument("--action-time-offset-steps", type=int, default=0)
    parser.add_argument("--actions-per-block", type=int, default=32)
    parser.add_argument("--video-stride", type=int, default=4)
    parser.add_argument("--temporal-compression", type=int, default=4)
    parser.add_argument("--split-val-ratio", type=float, default=0.0, help="Match training split; 0 uses all episodes")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--method", choices=("exact", "reservoir"), default="reservoir")
    parser.add_argument(
        "--bounds",
        choices=("q01_q99", "min_max"),
        default="q01_q99",
        help="Statistics used for state/action low/high; quaternion bounds remain -1/+1",
    )
    parser.add_argument("--reservoir-size", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Debug only: first N blocks PER dataset; output marked partial")
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512, help="Adjacent windows per read, within one episode")
    parser.add_argument("--num-workers", type=int, default=4, help="Read/encode threads; accumulation stays ordered")
    parser.add_argument("--dataset-processes", type=int, default=4, help="Concurrent per-dataset worker processes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--merge-directly",
        action="store_true",
        help="Compute merged statistics in-process without writing per-dataset meta/causal_action_stats.json",
    )
    mode.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Aggregate existing per-dataset meta/causal_action_stats.json files without scanning data",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.dataset_processes < 1:
        parser.error("--dataset-processes must be positive")
    if not 0 <= args.split_val_ratio < 1:
        parser.error("--split-val-ratio must be in [0, 1)")
    if args.reservoir_size < 1 or args.seed < 0 or args.log_every < 0:
        parser.error("reservoir size must be positive; seed and log interval must be nonnegative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.batch_size < 1 or args.num_workers < 1:
        parser.error("--batch-size and --num-workers must be positive")
    return args


def _build_columns(args) -> ActionColumns:
    if args.action_from_state:
        return ActionColumns(
            state=args.state_key,
            target=args.state_key,
            state_mask=args.state_mask_key,
            target_mask=args.state_mask_key,
            target_offset=args.action_time_offset_steps,
        )
    return ActionColumns(
        state=args.state_key,
        target=args.action_key,
        state_mask=args.state_mask_key,
        target_mask=args.action_mask_key,
        target_offset=args.action_time_offset_steps,
    )


def _compute_child(root: Path, args) -> Path:
    """Run one isolated child process for a single dataset root and atomically write its meta stats."""
    output = root / STATS_RELATIVE_PATH
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".causal_stats_", suffix=".json", dir=output.parent)
    os.close(fd)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--dataset-root",
        str(root),
        "--output",
        temporary,
        "--merge-directly",
    ]
    excluded = {"dataset_root", "output", "dataset_processes", "merge_directly", "aggregate_only"}
    for key, value in vars(args).items():
        if key in excluded or value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    try:
        logging.info("Starting %s", root)
        subprocess.run(command, check=True, cwd=_REPO_ROOT)
        data = json.loads(Path(temporary).read_text())
        for kind in ("state", "action"):
            for key in ("q10", "q50", "q90"):
                data[kind].pop(key, None)
        data["provenance"]["quantiles"] = [0.01, 0.99]
        Path(temporary).write_text(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, output)
        return output
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    started = time.monotonic()
    args = parse_args(argv)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    roots = discover_dataset_roots(args.dataset_root)

    if args.merge_directly:
        columns = _build_columns(args)
        geometry = Geometry(
            actions_per_block=args.actions_per_block,
            video_stride=args.video_stride,
            temporal_compression=args.temporal_compression,
        )
        statistics = compute_dataset_statistics(
            roots,
            columns=columns,
            template=ActionTemplate55(),
            geometry=geometry,
            split_val_ratio=args.split_val_ratio,
            split_seed=args.split_seed,
            method=args.method,
            reservoir_size=args.reservoir_size,
            seed=args.seed,
            limit=args.limit,
            log_every=args.log_every,
            bounds=args.bounds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        statistics.save(args.output)
        logging.info(
            "Wrote %s; blocks=%d; partial=%s; total elapsed %s",
            args.output,
            statistics.provenance["blocks"],
            statistics.provenance["partial"],
            timedelta(seconds=int(time.monotonic() - started)),
        )
        return

    paths = [root / STATS_RELATIVE_PATH for root in roots]
    if args.output.resolve() in [p.resolve() for p in paths]:
        raise ValueError("Output must not overwrite per-dataset statistics")

    if not args.aggregate_only:
        with (
            logging_redirect_tqdm(),
            tqdm(total=len(roots), desc="Dataset statistics", unit="dataset", dynamic_ncols=True) as progress,
            ThreadPoolExecutor(max_workers=args.dataset_processes) as pool,
        ):
            futures = {pool.submit(_compute_child, root, args): root for root in roots}
            try:
                for future in as_completed(futures):
                    future.result()
                    root = futures[future]
                    progress.set_postfix_str(f"done={root.parent.name}/{root.name}", refresh=False)
                    progress.update(1)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    result = aggregate_statistics(paths, bounds=args.bounds)
    result.save(args.output)
    logging.info("Wrote aggregate %s; partial=%s", args.output, result.provenance["partial"])


if __name__ == "__main__":
    main()
