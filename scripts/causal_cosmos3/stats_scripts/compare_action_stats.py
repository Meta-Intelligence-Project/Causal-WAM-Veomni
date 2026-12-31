# SPDX-License-Identifier: OpenMDW-1.1
"""Compare per-channel state and action extrema in two statistics JSON files."""

import argparse
import json
import math
from pathlib import Path


def read_stats(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected statistics JSON, not an episode manifest")
    result = {}
    for name in ("state", "action"):
        key = name if name in data else f"{name}_unified"
        stats = data.get(key)
        if not isinstance(stats, dict) or not all(isinstance(stats.get(k), list) for k in ("min", "max")):
            raise ValueError(f"{path}: expected {name} or {name}_unified with min and max arrays")
        mins, maxs = stats["min"], stats["max"]
        valid = stats.get("valid")
        if valid is None:
            counts = stats.get("valid_counts", stats.get("count", [1]))
            if not isinstance(counts, list):
                counts = [counts]
            if len(counts) == 1:
                counts = counts * len(mins)
            valid = [n > 0 for n in counts]
        if not mins or len(mins) != len(maxs) or len(mins) != len(valid):
            raise ValueError(f"{path}: inconsistent or empty {key} arrays")
        rows = []
        for i, (lo, hi, active) in enumerate(zip(mins, maxs, valid, strict=True)):
            if active and not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError(f"{path}: invalid {key} range at channel {i}")
            rows.append((lo, hi) if active else None)
        result[name] = rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--joint-only", action="store_true", help="Show only unified55 arm joints (0-13)")
    args = parser.parse_args()
    try:
        a, b = read_stats(args.a), read_stats(args.b)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    for name in a:
        if len(a[name]) != len(b[name]):
            parser.error(f"{name} widths differ: {len(a[name])} vs {len(b[name])}")
        if args.joint_only and len(a[name]) != 55:
            parser.error("--joint-only requires unified55 statistics")

    print(f"A = {args.a}\nB = {args.b}\nDelta = B - A,  -- = unavailable")
    for name in a:
        print(f"\n[{name}]")
        headers = ("A.min", "A.max", "B.min", "B.max", "Delta.min", "Delta.max")
        print(" idx" + "".join(f"{h:>14}" for h in headers))
        shown = 0
        for i, (left, right) in enumerate(zip(a[name], b[name], strict=True)):
            if (args.joint_only and i >= 14) or (left is None and right is None):
                continue
            missing = (None, None)
            delta = (right[0] - left[0], right[1] - left[1]) if left and right else missing
            values = (left or missing) + (right or missing) + delta
            print(f"{i:4}" + "".join(f"{v:14.7g}" if v is not None else f"{'--':>14}" for v in values))
            shown += 1
        if not shown:
            print("No valid channels in either file.")


if __name__ == "__main__":
    main()
