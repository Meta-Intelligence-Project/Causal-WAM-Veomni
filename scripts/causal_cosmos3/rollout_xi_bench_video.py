#!/usr/bin/env python3
"""Multi-NPU batch video rollout for Xi Bench (custom40 & dual-arm100) with addsteer overrides."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_XI_BENCH = Path("/mnt/sfs_turbo/zhangqinchuan/code/xi_bench")
DEFAULT_CKPT = Path("/mnt/sfs_turbo/public/ckpts/Veomni/1128_30000")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint_tree(path: Path) -> dict:
    root = path.resolve()
    if not root.exists():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
    h = hashlib.sha256()
    for p in files:
        if root.is_dir():
            h.update(str(p.relative_to(root)).encode() + b"\0")
            h.update(str(p.stat().st_size).encode() + b"\0")
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                h.update(block)
    return dict(path=str(root), sha256=h.hexdigest())


def signature_of(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def is_completed(target: Path, expected_sig: str) -> bool:
    if not target.exists():
        return False
    run_file = target / "run.json"
    video_file = target / "video.mp4"
    if run_file.is_file() and video_file.is_file() and video_file.stat().st_size > 0:
        meta = json.loads(run_file.read_text())
        if meta.get("rollout_signature") == expected_sig and meta.get("video_sha256") == sha256_file(video_file):
            return True
    raise ValueError(
        f"{target}: existing rollout is incomplete or was generated with different settings; use a new --output-root"
    )


def prepare_suite_inputs(xi_root: Path, suite: str, output_root: Path) -> tuple[list[dict], Path]:
    if suite == "custom40":
        cases = json.loads((xi_root / "cases/agibot_40.json").read_text(encoding="utf-8"))
        frames_dir = xi_root / "assets/init_frames"
        for case in cases:
            frame = frames_dir / f"{case['name']}_head.png"
            if not frame.is_file():
                raise FileNotFoundError(f"Missing custom40 head frame: {frame}")
        return cases, frames_dir

    if suite == "dual-arm100":
        from PIL import Image

        cases = json.loads((xi_root / "cases/dual_arm_100.json").read_text(encoding="utf-8"))
        baseline_root = Path(
            os.environ.get(
                "XI_BASELINE_ROOT",
                str(xi_root / "runs/rbench_three_dualarm/rbench/revidgen_b03df27"),
            )
        ).resolve()
        images_root = baseline_root / "data/imgs"
        frames_dir = output_root / "_official_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for case in cases:
            dst = frames_dir / f"{case['name']}_head.png"
            src = images_root / case["source_image"]
            if not src.is_file():
                raise FileNotFoundError(f"Missing official dual-arm image: {src}")
            if sha256_file(src) != case["sha256"]:
                raise ValueError(f"Official image SHA-256 mismatch: {src}")
            if not dst.is_file():
                tmp = dst.with_suffix(".tmp.png")
                with Image.open(src) as img:
                    img.convert("RGB").save(tmp)
                tmp.replace(dst)
        return cases, frames_dir

    raise ValueError(f"Unsupported suite: {suite}")


def build_config(args, weights: Path) -> dict:
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    config["stage"] = "video"
    config["device"] = "npu:0"
    config["tokenizer"] = str(weights / "text_tokenizer")
    config["vae"] = str(weights / "vae")
    if args.feedback_mode is not None:
        config["feedback_mode"] = args.feedback_mode
    sampling = config.setdefault("sampling", {})
    for name in (
        "steps",
        "shift",
        "history",
        "truncate_history",
        "seed",
        "enable_cfg",
        "guidance",
        "video_guidance",
        "guidance_interval",
        "normalize_cfg",
        "enable_txt_steering",
        "txt_steering_method",
        "txt_steering_scale",
        "txt_steering_min_timestep",
        "txt_steering_max_timestep",
        "txt_steering_layer_range",
    ):
        value = getattr(args, name)
        if value is not None:
            sampling[name] = value
    return config


def run_worker(args, cases: list[dict], frames_dir: Path, weights: Path, config: dict):
    import av
    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from PIL import Image

    sys.path.insert(0, str(REPO_ROOT))
    from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline, save_result

    subset = cases[args.shard_index :: args.num_shards]
    if not subset:
        return
    revision = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    source_fps = 30
    model_identity = dict(
        checkpoint=dict(
            path=str(weights),
            transformer_config_sha256=sha256_file(weights / "transformer/config.json"),
            index_sha256=sha256_file(weights / "transformer/model.safetensors.index.json"),
        ),
        config=config,
        revision=revision,
        runner_sha256=sha256_file(Path(__file__)),
    )
    output_root = Path(args.output_root).resolve()
    inputs_dir = output_root / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    torch.npu.set_device(config["device"])
    pipe = None
    for idx, case in enumerate(subset, start=1):
        name = case["name"]
        target = output_root / name
        image_file = frames_dir / f"{name}_head.png"
        case_sig = signature_of([model_identity, case, sha256_file(image_file), source_fps])
        if is_completed(target, case_sig):
            print(f"[shard {args.shard_index} | {idx}/{len(subset)}] [skip] {name}", flush=True)
            continue
        if pipe is None:
            print(
                f"[shard {args.shard_index}] Loading {weights / 'transformer'} "
                f"(feedback={config.get('feedback_mode', 'latent')}, "
                f"truncate_history={config['sampling'].get('truncate_history')}, "
                f"shift={config['sampling'].get('shift')}, "
                f"txt_steering={config['sampling'].get('enable_txt_steering')}, "
                f"method={config['sampling'].get('txt_steering_method')}, "
                f"scale={config['sampling'].get('txt_steering_scale')})",
                flush=True,
            )
            pipe = CausalCosmos3Pipeline.from_pretrained(weights / "transformer", config)
        stride = pipe.geometry.video_stride(source_fps)
        num_frames = 1 + case["horizon"] // stride
        input_file = inputs_dir / f"{name}.npz"
        if not input_file.is_file():
            tmp_npz = inputs_dir / f".{name}.{os.getpid()}.npz"
            with Image.open(image_file) as image:
                np.savez(tmp_npz, image=np.asarray(image.convert("RGB")), prompt=case["prompt"])
            tmp_npz.replace(input_file)
        print(
            f"[shard {args.shard_index} | {idx}/{len(subset)}] [start] {name} ({num_frames} frames)",
            flush=True,
        )
        result = pipe.rollout(input_npz=input_file, fps=source_fps, horizon=num_frames, prompt=case["prompt"])
        identity = dict(case=case, git_commit=revision, source_fps=source_fps, image=str(image_file))
        with tempfile.TemporaryDirectory(dir=output_root, prefix=f".{name}-") as tmp:
            staging = Path(tmp) / name
            save_result(
                result,
                staging,
                config=dict(pipe.config, mode="rollout", task="video"),
                checkpoint=weights / "transformer",
                identity=identity,
                loading_report=pipe.loading_report,
            )
            video = staging / "generated.mp4"
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                if (
                    stream.average_rate != source_fps / stride
                    or sum(1 for _ in container.decode(stream)) != num_frames
                ):
                    raise ValueError(f"Unexpected video rate or decoded length: {name}")
            final_video = staging / "video.mp4"
            video.rename(final_video)
            run_file = staging / "run.json"
            run_meta = json.loads(run_file.read_text(encoding="utf-8"))
            run_meta.update(
                rollout_signature=case_sig,
                rollout_inputs=model_identity,
                video_sha256=sha256_file(final_video),
            )
            run_file.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            staging.rename(target)
        print(
            f"[shard {args.shard_index} | {idx}/{len(subset)}] [done] {name} -> {target / 'video.mp4'}",
            flush=True,
        )
        del result


def _parse_normalize_cfg(raw: str):
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    val = float(raw)
    if not 0.0 <= val <= 1.0:
        raise argparse.ArgumentTypeError("normalize_cfg rho must be in [0, 1]")
    return val


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("custom40", "dual-arm100"), required=True)
    parser.add_argument("--output-root", type=Path, required=True, help="Output directory storing NNNN/video.mp4")
    parser.add_argument("--model-id", help="Suggested Xi Bench --model-id printed after completion")
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CKPT, help="Root ckpt dir with transformer/vae/text_tokenizer"
    )
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/infer/causal_cosmos3_video.yaml")
    parser.add_argument("--xi-bench-root", type=Path, default=DEFAULT_XI_BENCH)
    parser.add_argument(
        "--npus",
        default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0"),
        help="Comma-separated physical NPU IDs, e.g. 0,1,2,3,4,5,6,7",
    )
    parser.add_argument("--limit", type=int, help="Optional subset size for quick smoke testing")
    parser.add_argument("--cases-filter", help="Comma-separated 4-digit case names, e.g. 0004,0021,0029,0030")
    parser.add_argument("--feedback-mode", choices=("latent", "pixel"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--history", type=int)
    parser.add_argument(
        "--truncate-history",
        dest="truncate_history",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Slice latent history buffer at sampling.history limit (default: False for video)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--cfg", "--enable-cfg", dest="enable_cfg", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--video-guidance", type=float)
    parser.add_argument("--guidance-interval", nargs=2, type=float, metavar=("LO", "HI"))
    parser.add_argument(
        "--normalize-cfg", dest="normalize_cfg", nargs="?", const=True, default=None, type=_parse_normalize_cfg
    )
    parser.add_argument("--no-normalize-cfg", dest="normalize_cfg", action="store_false", default=argparse.SUPPRESS)
    parser.add_argument(
        "--txt-steering",
        "--enable-txt-steering",
        dest="enable_txt_steering",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--txt-steering-method", choices=("multiplication", "addition"))
    parser.add_argument("--txt-steering-scale", type=float)
    parser.add_argument("--txt-steering-min-timestep", type=float)
    parser.add_argument("--txt-steering-max-timestep", type=float)
    parser.add_argument("--txt-steering-layer-range", nargs=2, type=int, metavar=("START", "END"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--shard-index", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    weights = args.checkpoint.resolve(strict=True)
    for comp in ("transformer", "text_tokenizer", "vae"):
        if not (weights / comp).is_dir():
            raise FileNotFoundError(f"Missing checkpoint component: {weights / comp}")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cases, frames_dir = prepare_suite_inputs(args.xi_bench_root.resolve(strict=True), args.suite, output_root)
    if args.cases_filter:
        wanted = {c.strip() for c in args.cases_filter.split(",") if c.strip()}
        cases = [c for c in cases if c["name"] in wanted]
        if len(cases) != len(wanted):
            raise ValueError(f"Some requested cases not found: {wanted - {c['name'] for c in cases}}")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cases = cases[: args.limit]
    config = build_config(args, weights)

    if args.worker:
        run_worker(args, cases, frames_dir, weights, config)
        return

    npu_ids = [item.strip() for item in args.npus.split(",") if item.strip()]
    if not npu_ids:
        raise ValueError("Specify at least one NPU ID via --npus")
    num_shards = min(len(npu_ids), len(cases))
    npu_ids = npu_ids[:num_shards]
    if num_shards == 1:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = npu_ids[0]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        args.shard_index = 0
        args.num_shards = 1
        run_worker(args, cases, frames_dir, weights, config)
    else:
        print(
            f"Launching {num_shards} NPU workers ({','.join(npu_ids)}) for {len(cases)} {args.suite} cases -> {output_root}",
            flush=True,
        )
        procs = []
        base_cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--worker",
            "--num-shards",
            str(num_shards),
        ]
        for shard_idx, npu_id in enumerate(npu_ids):
            env = os.environ.copy()
            env["ASCEND_RT_VISIBLE_DEVICES"] = npu_id
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
            cmd = [*base_cmd, "--shard-index", str(shard_idx)]
            procs.append((shard_idx, npu_id, subprocess.Popen(cmd, cwd=REPO_ROOT, env=env)))
        failed = []
        for shard_idx, npu_id, proc in procs:
            code = proc.wait()
            if code != 0:
                failed.append((shard_idx, npu_id, code))
        if failed:
            raise RuntimeError(f"Worker shards failed: {failed}")

    if args.limit is None:
        s = config["sampling"]
        default_id = args.model_id or (
            f"vid-1128_30k-{config.get('feedback_mode', 'latent')}-shift{s.get('shift', 1.0):g}"
            + (
                f"-addsteer{s.get('txt_steering_scale', 1.0):g}".replace(".", "p")
                if s.get("enable_txt_steering")
                else "-nosteer"
            )
        ).replace(".", "p")
        xi = args.xi_bench_root.resolve()
        print("\nRollout complete! Evaluate on Xi Bench with:", flush=True)
        print(
            f"  cd {xi} && bash scripts/benchmark.sh check --suite {args.suite} "
            f"--model-id {default_id} --rollout-dir {output_root} --layout single",
            flush=True,
        )
        print(
            f"  cd {xi} && ASCEND_RT_VISIBLE_DEVICES={npu_ids[0]} bash scripts/benchmark.sh run --suite {args.suite} "
            f"--model-id {default_id} --rollout-dir {output_root} --layout single",
            flush=True,
        )


if __name__ == "__main__":
    main()
