#!/usr/bin/env python3
# SPDX-License-Identifier: OpenMDW-1.1
"""Summarize per-task and per-config success rates (SR) under an evaluation directory."""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


CONFIG_ORDER = {"demo_clean": 0, "demo_randomized": 1, "demo_random": 2}


def _infer_labels(run_dir: Path, root: Path, data: dict):
    rel_parts = run_dir.relative_to(root).parts
    task = data.get("task") or (rel_parts[0] if len(rel_parts) >= 1 else run_dir.name)
    task_config = data.get("task_config") or (rel_parts[1] if len(rel_parts) >= 2 else "default")
    control_mode = data.get("control_mode") or (rel_parts[2] if len(rel_parts) >= 3 else "unknown")
    return str(task), str(task_config), str(control_mode)


def _is_error_episode(ep: dict) -> bool:
    return ep.get("status") == "error" or bool(ep.get("error"))


def _parse_metrics(metrics_path: Path, root: Path) -> dict:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    run_dir = metrics_path.parent
    task, task_config, control_mode = _infer_labels(run_dir, root, data)
    episodes = data.get("episodes")
    if isinstance(episodes, list):
        error_count = sum(1 for ep in episodes if _is_error_episode(ep))
        completed_from_eps = sum(
            1 for ep in episodes if ep.get("status") == "finished" or (not _is_error_episode(ep) and "success" in ep)
        )
        success_from_eps = sum(
            1 for ep in episodes if not _is_error_episode(ep) and bool(ep.get("success"))
        )
    else:
        error_count = 0
        completed_from_eps = 0
        success_from_eps = 0

    completed = data.get("completed_episodes")
    successful = data.get("successful_episodes")
    completed = int(completed) if completed is not None else completed_from_eps
    successful = int(successful) if successful is not None else success_from_eps
    sr = (successful / completed) if completed > 0 else None
    return {
        "task": task,
        "task_config": task_config,
        "control_mode": control_mode,
        "success": successful,
        "completed": completed,
        "errors": error_count,
        "sr": sr,
        "partial": False,
        "path": str(run_dir),
    }


def _collect_partial_runs(root: Path, existing_run_dirs: set[Path]) -> list[dict]:
    grouped: dict[Path, list[dict]] = defaultdict(list)
    for info_path in sorted(root.rglob("info.json")):
        run_dir = info_path.parent.parent
        if run_dir in existing_run_dirs:
            continue
        try:
            data = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        grouped[run_dir].append(data)

    records = []
    for run_dir, episodes in sorted(grouped.items()):
        sample = episodes[0]
        task, task_config, control_mode = _infer_labels(run_dir, root, sample)
        error_count = sum(1 for ep in episodes if _is_error_episode(ep))
        completed = sum(
            1 for ep in episodes if ep.get("status") == "finished" or (not _is_error_episode(ep) and "success" in ep)
        )
        successful = sum(1 for ep in episodes if not _is_error_episode(ep) and bool(ep.get("success")))
        sr = (successful / completed) if completed > 0 else None
        records.append(
            {
                "task": task,
                "task_config": task_config,
                "control_mode": control_mode,
                "success": successful,
                "completed": completed,
                "errors": error_count,
                "sr": sr,
                "partial": True,
                "path": str(run_dir),
            }
        )
    return records


def collect_records(root: Path, *, include_partial: bool = True) -> list[dict]:
    """Discover all finished (and optionally in-progress) task runs under root."""
    metrics_paths = sorted(root.rglob("metrics.json"))
    records = [_parse_metrics(path, root) for path in metrics_paths]
    if include_partial:
        existing = {path.parent.resolve() for path in metrics_paths}
        records.extend(_collect_partial_runs(root, {p.parent for p in metrics_paths} | existing))
    return records


def _format_sr(sr: float | None) -> str:
    return "N/A" if sr is None else f"{sr * 100:6.2f}%"


def _group_stats(items: list[dict]) -> tuple[int, int, int, float | None, float | None]:
    total_succ = sum(item["success"] for item in items)
    total_comp = sum(item["completed"] for item in items)
    total_err = sum(item["errors"] for item in items)
    valid_srs = [item["sr"] for item in items if item["sr"] is not None]
    macro_sr = (sum(valid_srs) / len(valid_srs)) if valid_srs else None
    micro_sr = (total_succ / total_comp) if total_comp > 0 else None
    return total_succ, total_comp, total_err, macro_sr, micro_sr


def _sort_items(items: list[dict], sort_by: str) -> list[dict]:
    if sort_by == "sr_desc":
        return sorted(items, key=lambda x: (-(x["sr"] if x["sr"] is not None else -1.0), x["task"]))
    if sort_by == "sr_asc":
        return sorted(items, key=lambda x: ((x["sr"] if x["sr"] is not None else 2.0), x["task"]))
    return sorted(items, key=lambda x: x["task"])


def render_report(root: Path, records: list[dict], *, sort_by: str = "task") -> str:
    """Render a plain-text summary report with per-config and per-task breakdowns."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        grouped[(rec["task_config"], rec["control_mode"])].append(rec)

    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: (CONFIG_ORDER.get(k[0], 99), k[0], k[1]),
    )

    lines = [
        "=" * 78,
        "Evaluation Success Rate Summary",
        f"Directory : {root}",
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Runs Found: {len(records)}",
        "=" * 78,
        "",
        "[Summary by Config]",
        f"{'Config':<18} {'Mode':<8} {'Tasks':>5} {'Success/Total':>14} {'Errors':>6} {'Macro SR':>10} {'Micro SR':>10}",
        "-" * 78,
    ]

    for config_name, mode in ordered_keys:
        items = grouped[(config_name, mode)]
        succ, comp, err, macro_sr, micro_sr = _group_stats(items)
        ratio = f"{succ}/{comp}"
        lines.append(
            f"{config_name:<18} {mode:<8} {len(items):>5} {ratio:>14} {err:>6} "
            f"{_format_sr(macro_sr):>10} {_format_sr(micro_sr):>10}"
        )

    for config_name, mode in ordered_keys:
        items = _sort_items(grouped[(config_name, mode)], sort_by)
        succ, comp, err, macro_sr, micro_sr = _group_stats(items)
        task_width = max(24, *(len(item["task"]) for item in items))
        lines.extend(
            [
                "",
                f"[{config_name} / {mode}] ({len(items)} tasks)",
                f"{'Task':<{task_width}} {'Success':>7} {'Completed':>9} {'Errors':>6} {'SR':>8}  Note",
                "-" * (task_width + 42),
            ]
        )
        for item in items:
            note_parts = []
            if item["partial"]:
                note_parts.append("[partial]")
            if item["errors"] > 0:
                note_parts.append(f"errors={item['errors']}")
            note = " ".join(note_parts)
            lines.append(
                f"{item['task']:<{task_width}} {item['success']:>7} {item['completed']:>9} "
                f"{item['errors']:>6} {_format_sr(item['sr']):>8}  {note}".rstrip()
            )
        lines.extend(
            [
                "-" * (task_width + 42),
                f"Total ({config_name} / {mode}): {succ}/{comp}, errors={err}, "
                f"Macro SR={_format_sr(macro_sr).strip()}, Micro SR={_format_sr(micro_sr).strip()}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", required=True, type=Path, help="Evaluation root directory (e.g., .../eval_rh16)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .txt report path (default: <dir>/sr_summary.txt)",
    )
    parser.add_argument(
        "--sort-by",
        choices=("task", "sr_desc", "sr_asc"),
        default="task",
        help="Task sort order within each config group",
    )
    parser.add_argument(
        "--no-include-partial",
        action="store_true",
        help="Ignore in-progress directories that only have info.json without metrics.json",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = args.dir.expanduser().resolve()
    if not root.is_dir():
        print(f"Error: directory does not exist: {root}", file=sys.stderr)
        return 1

    records = collect_records(root, include_partial=not args.no_include_partial)
    if not records:
        print(f"Error: no metrics.json or info.json evaluation files found under: {root}", file=sys.stderr)
        return 1

    report = render_report(root, records, sort_by=args.sort_by)
    output_path = args.output.expanduser().resolve() if args.output is not None else (root / "sr_summary.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(report)
    print(f"Saved report to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
