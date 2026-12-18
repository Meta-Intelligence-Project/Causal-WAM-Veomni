# SPDX-License-Identifier: OpenMDW-1.1
"""按 merge_pretrain_stats.py 的机型分组拆分 G6 清单，保留每条记录的所有字段。

python split_pretrain_manifest.py /data/g6 --output-dir /data/by_robot
python split_pretrain_manifest.py /data/g6/interndata-a1_standard_v3/merge.json
"""

import argparse
import json
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path


INPUT = Path(".")  # 可填包含多个数据集的目录，或单个 merge.json
OUTPUT_DIR = Path("by_robot")

# 相对输出路径去掉 .json，再加 _statistics.json 即为对应的统计文件名。
ROBOCOIN = """
Agilex_Cobot_Magic Agilex_Split_Aloha AI2_Alphabot_2 AIRBOT_MMK2 Airbot_MMK2
AgiBot-g1 alpha_bot_2 Galaxea_R1_Lite R1_Lite Galbot_G1 Galbot_g1 Leju_Kuavo_4
leju_robot RMC-AIDA-L Realman_RMC_AIDA_L Tianqin_A2 G1edu-u3 Unitree_G1edu_u3
""".split()

RULES = {
    "abc-130k": {"abc_130k_xdof_abc_dual_arm": ("train--*", "val--*")},
    "agibot": {"agibot": ("task_*",)},
    "yam": {"yam_bi_yam_follower": ("yam",)},
    "interndata-a1": {
        "interndata_a1_franka": ("*--franka--*",),
        "interndata_a1_arx_lift_2": ("*--lift2--*",),
        "interndata_a1_genie_1": ("*--genie1--*",),
        "interndata_a1_agilex_split_aloha": ("*--split_aloha--*",),
    },
    "lingbot-gm-100": {
        "lingbot_gm100_agibot_g1": ("AgiBotG1__*",),
        "lingbot_gm100_agilex_cobot_magic": ("AgileX__*",),
        "lingbot_gm100_galaxea_r1pro": ("GalaxeaR1Pro__*",),
    },
    "robocoin": {f"robocoin_{robot}": (f"{robot}_*",) for robot in ROBOCOIN},
    "egosuite": {"egosuite": ("EgoStandard__*", "EgoStandard-body__*")},
}


def find_manifests(path):
    if path.is_file():
        return [path]
    if (path / "merge.json").is_file():
        return [path / "merge.json"]
    files = sorted(path.glob("*/merge.json")) or sorted(path.glob("by_dataset/*/merge.json"))
    if not files:
        raise ValueError(f"未找到 merge.json，请检查输入路径 {path}")
    return files


def split(path, output_dir):
    groups = defaultdict(list)
    seen = set()
    manifests = find_manifests(path)
    for manifest in manifests:
        rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{manifest} 应为非空 JSON 数组")
        for i, row in enumerate(rows, 1):
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("lerobot_path"), str)
                or not isinstance(row.get("episodes"), list)
            ):
                raise ValueError(f"{manifest} 第 {i} 条需要 lerobot_path 和 episodes 列表")
            dataset = (row.get("dataset_name") or manifest.parent.name).lower().removesuffix("_standard_v3")
            if dataset == "lingbot-gm100":
                dataset = "lingbot-gm-100"
            if dataset not in RULES:
                raise ValueError(f"{manifest} 第 {i} 条数据集未识别 {dataset}")
            task = Path(row["lerobot_path"]).name
            if not row["episodes"] or (dataset == "robocoin" and task == "Galbot_G1_pull_curtain"):
                print(f"跳过未参与统计的任务 {dataset}/{task}")
                continue
            if (dataset, task) in seen:
                raise ValueError(f"{manifest} 第 {i} 条任务重复 {dataset}/{task}")
            seen.add((dataset, task))
            matches = [
                name for name, patterns in RULES[dataset].items() if any(fnmatchcase(task, p) for p in patterns)
            ]
            if len(matches) != 1:
                raise ValueError(f"{manifest} 第 {i} 条任务无法唯一匹配机型 {dataset}/{task}，匹配结果 {matches}")
            groups[output_dir / dataset / f"{matches[0]}.json"].append(row)

    if not groups:
        raise ValueError("没有可拆分的任务")
    inputs = {p.resolve() for p in manifests}
    for output in groups:
        if output.resolve() in inputs:
            raise ValueError(f"输出会覆盖原清单，请更换输出目录 {output}")
    # 全部匹配成功后再写文件，不改动原清单。
    total = 0
    for output, rows in sorted(groups.items()):
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")
        count = sum(len(row["episodes"]) for row in rows)
        total += count
        print(f"{len(rows)} 个任务，{count} 个 episode -> {output}")
    print(f"合计 {len(groups)} 份清单，{len(seen)} 个任务，{total} 个 episode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按机型拆分 G6 训练清单")
    parser.add_argument("input", type=Path, nargs="?", default=INPUT, help="单个 merge.json 或各数据集的父目录")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="输出根目录")
    args = parser.parse_args()
    try:
        split(args.input.expanduser(), args.output_dir.expanduser())
    except (OSError, ValueError) as error:
        parser.error(str(error))
