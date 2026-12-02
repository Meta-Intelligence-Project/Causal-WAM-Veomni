"""Teacher forcing or Policy/IDM pixel-feedback rollout."""

import argparse
import copy
import math
from pathlib import Path

import yaml


def _parse_normalize_cfg(raw: str):
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected boolean or float rho in [0, 1], got {raw!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"normalize_cfg rho must be in [0, 1], got {raw!r}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/infer/causal_cosmos3.yaml")
    parser.add_argument(
        "--checkpoint", required=True, help="Complete VeOmni model/ckpt DCP or native/HF weights directory"
    )
    parser.add_argument("--mode", choices=("teacher_forcing", "rollout"), required=True)
    parser.add_argument("--task", choices=("policy", "forward_dynamics", "inverse_dynamics", "all"), default="policy")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset")
    inputs.add_argument("--input-npz")
    parser.add_argument("--episode", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-actions", type=int, default=32)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--prompt")
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--attention-backend", choices=("dense", "grouped", "npu_tnd"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--shift", type=float)
    parser.add_argument("--observation-mode", choices=("streaming", "window"))
    parser.add_argument("--history", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--cfg",
        "--enable-cfg",
        dest="enable_cfg",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable CFG; disabled forces effective guidance=1.0",
    )
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--video-guidance", type=float)
    parser.add_argument("--action-guidance", type=float)
    parser.add_argument("--guidance-interval", nargs=2, type=float, metavar=("LO", "HI"))
    parser.add_argument(
        "--normalize-cfg",
        dest="normalize_cfg",
        nargs="?",
        const=True,
        default=None,
        type=_parse_normalize_cfg,
        metavar="RHO",
        help="Enable hard CFG norm clamp when bare (True / rho=1.0), or set soft interpolation rho in [0, 1]",
    )
    parser.add_argument(
        "--no-normalize-cfg",
        dest="normalize_cfg",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable CFG norm rescaling (False / rho=0.0)",
    )
    parser.add_argument(
        "--cfg-diagnostics",
        dest="cfg_diagnostics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable device-batched CFG residual diagnostics (default: disabled)",
    )
    parser.add_argument("--negative-prompt")
    parser.add_argument(
        "--txt-steering",
        "--enable-txt-steering",
        dest="enable_txt_steering",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override checkpoint enable_txt_steering flag during inference",
    )
    parser.add_argument("--txt-steering-method", choices=("multiplication", "addition"))
    parser.add_argument("--txt-steering-scale", type=float)
    parser.add_argument("--txt-steering-min-timestep", type=float)
    parser.add_argument("--txt-steering-max-timestep", type=float)
    parser.add_argument(
        "--kv-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse Policy/IDM observation KV (default: enabled; --no-kv-cache disables it)",
    )
    parser.add_argument("--fixed-step-sigmas", nargs="+", type=float, metavar="SIGMA")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config.setdefault("sampling", {}).setdefault("kv_cache", True)
    for name in ("device", "dtype", "fps", "attention_backend"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    for name in (
        "steps",
        "shift",
        "history",
        "seed",
        "enable_cfg",
        "guidance",
        "video_guidance",
        "action_guidance",
        "guidance_interval",
        "normalize_cfg",
        "cfg_diagnostics",
        "negative_prompt",
        "enable_txt_steering",
        "txt_steering_method",
        "txt_steering_scale",
        "txt_steering_min_timestep",
        "txt_steering_max_timestep",
        "kv_cache",
        "observation_mode",
    ):
        value = getattr(args, name)
        if value is not None:
            config.setdefault("sampling", {})[name] = value
    if args.fixed_step_sigmas is not None:
        config.setdefault("sampling", {})["fixed_step_sampler_config"] = dict(
            t_list=args.fixed_step_sigmas, sample_type="sde"
        )
    if args.max_actions < 1:
        parser.error("--max-actions must be positive")
    if args.mode == "rollout" and args.task not in ("policy", "inverse_dynamics"):
        parser.error("Initial-observation-only rollout supports policy or inverse_dynamics")
    if args.mode == "teacher_forcing" and args.input_npz:
        parser.error("Teacher forcing requires a dataset with measured future states/actions")
    if config.get("sampling", {}).get("kv_cache", True) and args.task in ("forward_dynamics", "all"):
        parser.error("Forward dynamics requires --no-kv-cache (including --task all)")
    tasks = ("forward_dynamics", "inverse_dynamics", "policy") if args.task == "all" else (args.task,)
    outputs = [Path(args.output) / task if len(tasks) > 1 else Path(args.output) for task in tasks]
    for output in outputs:
        if (output / "run.json").exists():
            parser.error(f"Inference output already exists: {output}")
    import torch

    device_type = config["device"].split(":")[0]
    if device_type == "npu":
        import torch_npu  # noqa: F401
    if device_type != "cpu":
        torch.get_device_module(config["device"]).set_device(config["device"])
    from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline, save_result

    pipe = CausalCosmos3Pipeline.from_pretrained(args.checkpoint, config)
    for task, output in zip(tasks, outputs, strict=True):
        identity = dict(
            dataset=args.dataset, input_npz=args.input_npz, episode=args.episode, start=args.start, task=task
        )
        if args.mode == "teacher_forcing":
            result = pipe.teacher_forcing(
                args.dataset, args.episode, args.start, args.max_actions, task=task, prompt=args.prompt
            )
        else:
            result = pipe.rollout(
                dataset=args.dataset,
                input_npz=args.input_npz,
                episode=args.episode,
                start=args.start,
                horizon=args.max_actions,
                fps=config.get("fps"),
                prompt=args.prompt,
                task=task,
            )
            identity.update(pipe.last_input_identity)
        effective = copy.deepcopy(pipe.config)
        effective.update(mode=args.mode, task=task, requested_horizon=args.max_actions, prompt=args.prompt)
        save_result(
            result,
            output,
            config=effective,
            checkpoint=args.checkpoint,
            identity=identity,
            loading_report=pipe.loading_report,
        )
        print(
            f"Saved {result.semantics}: {len(result.actions)} actions, {result.video.shape[1]} frames -> {output}",
            flush=True,
        )


if __name__ == "__main__":
    main()
