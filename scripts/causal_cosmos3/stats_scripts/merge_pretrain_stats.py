# SPDX-License-Identifier: OpenMDW-1.1
"""只用 Python 标准库。修改文件末尾的数据路径，注释掉不需要处理的数据集后直接运行。

按 G6 清单检查所有启用的机器人任务，缺少统计文件时打印路径并退出。EgoSuite 按任务目录检查。
用 --output-dir 指定输出根目录，每组写入 <输出根目录>/<数据集>/*_statistics.json。
fixed_gripper=False 可改用夹爪分位数边界。
"""

import argparse
import json
import math
from pathlib import Path


OUTPUT_DIR = Path("merged_statistics")  # 可直接修改，命令行 --output-dir 优先
STATS = "meta/causal_action_stats.json"


def merge_abc(tasks):
    merge(tasks, "abc-130k/abc_130k_xdof_abc_dual_arm", "train--*", "val--*", fixed_gripper=True)


def merge_agibot(tasks):
    merge(tasks, "agibot/agibot", "task_*", fixed_gripper=True)


def merge_yam(tasks):
    merge(tasks, "yam/yam_bi_yam_follower", "yam", fixed_gripper=True)


def merge_interndata(tasks):
    merge(tasks, "interndata-a1/interndata_a1_franka", "*--franka--*", fixed_gripper=True)
    merge(tasks, "interndata-a1/interndata_a1_arx_lift_2", "*--lift2--*", fixed_gripper=True)
    merge(tasks, "interndata-a1/interndata_a1_genie_1", "*--genie1--*", fixed_gripper=True)
    merge(tasks, "interndata-a1/interndata_a1_agilex_split_aloha", "*--split_aloha--*", fixed_gripper=True)


def merge_lingbot(tasks):
    merge(tasks, "lingbot-gm-100/lingbot_gm100_agibot_g1", "AgiBotG1__*", fixed_gripper=True)
    merge(tasks, "lingbot-gm-100/lingbot_gm100_agilex_cobot_magic", "AgileX__*", fixed_gripper=True)
    merge(tasks, "lingbot-gm-100/lingbot_gm100_galaxea_r1pro", "GalaxeaR1Pro__*", fixed_gripper=True)


def merge_robocoin(tasks):
    # 前缀区分大小写，每个型号独立输出。
    robots = [
        "Agilex_Cobot_Magic",
        "Agilex_Split_Aloha",
        "AI2_Alphabot_2",
        "AIRBOT_MMK2",
        "Airbot_MMK2",
        "AgiBot-g1",
        "alpha_bot_2",
        "Galaxea_R1_Lite",
        "R1_Lite",
        "Galbot_G1",
        "Galbot_g1",
        "Leju_Kuavo_4",
        "leju_robot",
        "RMC-AIDA-L",
        "Realman_RMC_AIDA_L",
        "Tianqin_A2",
        "G1edu-u3",
        "Unitree_G1edu_u3",
    ]
    for robot in robots:
        merge(tasks, f"robocoin/robocoin_{robot}", f"{robot}_*", fixed_gripper=True, exclude="Galbot_G1_pull_curtain")


def merge_egosuite(tasks):
    merge(tasks, "egosuite/egosuite", "EgoStandard__*", "EgoStandard-body__*", fixed_gripper=True)


def merge_channels(parts, fixed_gripper):
    """按每维有效样本数合并均值和总体方差，分位数取各任务的外包范围。"""
    keys = ("valid_counts", "valid", "min", "max", "mean", "std", "q01", "q99", "low", "high")
    out = {key: [0] * 55 for key in keys}
    out["count"] = [sum(p["count"][0] for p in parts)]
    for i in range(55):
        active = [p for p in parts if p["valid_counts"][i] > 0]
        out["valid"][i] = bool(active)
        if not active:
            continue

        n = sum(p["valid_counts"][i] for p in active)
        mean = sum(p["valid_counts"][i] * p["mean"][i] for p in active) / n
        variance = sum(p["valid_counts"][i] * (p["std"][i] ** 2 + (p["mean"][i] - mean) ** 2) for p in active) / n
        out["valid_counts"][i] = n
        out["mean"][i] = mean
        out["std"][i] = math.sqrt(variance)
        out["min"][i] = min(p["min"][i] for p in active)
        out["max"][i] = max(p["max"][i] for p in active)
        out["q01"][i] = min(p["q01"][i] for p in active)
        out["q99"][i] = max(p["q99"][i] for p in active)

        low, high = out["q01"][i], out["q99"][i]
        if 17 <= i <= 20 or 24 <= i <= 27:
            low, high = -1.0, 1.0
        if fixed_gripper and i in (28, 29):
            low, high = 0.0, 1.0
        out["low"][i], out["high"][i] = low, high
    return out


def check_files(files):
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise SystemExit(f"缺少 {len(missing)} 个统计文件，停止合并\n" + "\n".join(map(str, missing)))


def merge(tasks, name, *patterns, fixed_gripper, exclude=None):
    # 单独调用 merge_abc(folder) 等函数时，按匹配的任务目录检查。
    from_folder = isinstance(tasks, (str, Path))
    if from_folder:
        tasks = [p for p in Path(tasks).absolute().iterdir() if p.is_dir()]
    files = [task / STATS for task in tasks if task.name != exclude and any(task.match(p) for p in patterns)]
    if from_folder:
        check_files(files)
    if not files:
        print(f"跳过 {name}，没有入选任务")
        return

    contract = {
        "kind": "fitted",
        "template_id": "unified55-xyzw-absolute-gripper-hand-v4",
        "action_reference": "block_start",
        "population": "complete_single_block_starts",
        "target_offset": 0,
        "start_stride": 1,
        "geometry": {"actions_per_block": 32},
    }
    parts = []
    for path in sorted(files):
        data = json.loads(path.read_text())
        meta = data["provenance"]
        if meta["method"] != "exact" or len(meta["roots"]) != 1 or any(meta[k] != v for k, v in contract.items()):
            raise ValueError(f"需要单个任务的 32 步精确统计量 {path}")
        if Path(meta["roots"][0]["root"]).name != path.parent.parent.name:
            raise ValueError(f"统计量与任务目录不匹配 {path}")
        if parts and meta["episode_window_index"] != parts[0]["provenance"]["episode_window_index"]:
            raise ValueError(f"窗口索引不一致 {path}")
        parts.append(data)

    result = {key: merge_channels([p[key] for p in parts], fixed_gripper) for key in ("state", "action")}
    if not result["state"]["count"][0]:
        raise ValueError(f"{name} 没有有效窗口")
    roots = [p["provenance"]["roots"][0] for p in parts]
    counters = ("episodes", "frames", "available_blocks", "skipped_invalid_blocks", "blocks")
    result["provenance"] = {
        **contract,
        "method": "root_quantile_envelope",
        "quantile_aggregation": "min_q01_max_q99",
        "gripper_bounds_policy": "fixed" if fixed_gripper else "quantile",
        "episode_window_index": parts[0]["provenance"]["episode_window_index"],
        "discovered_roots": len(roots),
        "roots": roots,
        **{key: sum(row[key] for row in roots) for key in counters},
    }
    output = OUTPUT_DIR / f"{name}_statistics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{len(parts)} 个任务 -> {output}", flush=True)


def main(g6, datasets):
    # 先检查全部路径，再写合并结果。只用清单里的任务名，允许不同机器的挂载路径不同。
    rows = json.loads(Path(g6).read_text()) if set(datasets) - {"EgoSuite"} else []
    jobs = []
    for dataset, (process, folder) in datasets.items():
        folder = Path(folder).absolute()
        if dataset == "EgoSuite":
            tasks = [
                p
                for p in folder.iterdir()
                if p.name.startswith(("EgoStandard__", "EgoStandard-body__")) and p.is_dir()
            ]
        else:
            tasks = [
                folder / Path(r["lerobot_path"]).name for r in rows if r["dataset_name"] == dataset and r["episodes"]
            ]
        if not tasks:
            raise SystemExit(f"{dataset} 没有找到任务，请检查清单或路径 {folder}")
        if len(tasks) != len(set(tasks)):
            raise SystemExit(f"{dataset} 清单中有重复任务")
        jobs.append((process, tasks))

    check_files(task / STATS for _, tasks in jobs for task in tasks)
    for process, tasks in jobs:
        process(tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="按数据集和型号合并统计量")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="合并统计量的输出根目录")
    OUTPUT_DIR = parser.parse_args().output_dir.expanduser()

    # 只跑部分数据集时，注释掉其余行。
    g6 = "/mnt/sfs_turbo/zhangqinchuan/exports/blue_trainable_qc_v0_20261215_g6/train.json"
    datasets = {
        "ABC-130k_standard_v3": (merge_abc, "/mnt/sfs/public/datasets/abc-130k/standard_v3"),
        "AgiBot_standard_v3": (merge_agibot, "/mnt/sfs/public/datasets/agibot/standard_v3"),
        "YAM_standard_v3": (merge_yam, "/mnt/sfs/public/datasets/yam/standard_v3"),
        "InternData-A1_standard_v3": (merge_interndata, "/mnt/sfs/public/datasets/interndata-a1/standard_v3"),
        "Lingbot-GM-100": (merge_lingbot, "/mnt/sfs_turbo/public/datasets/lingbot-gm-100/standard_v3"),
        "RoboCOIN_standard_v3": (merge_robocoin, "/mnt/sfs_turbo/public/datasets/robocoin/standard_v3"),
        # "EgoSuite": (merge_egosuite, "/mnt/obs/egodata/egosuite_processed/v0/standard"),
    }
    main(g6, datasets)
