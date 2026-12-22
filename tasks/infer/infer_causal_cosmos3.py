"""Teacher forcing or Policy/IDM pixel-feedback rollout."""

import argparse
import copy
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/infer/causal_cosmos3.yaml")
    parser.add_argument(
        "--checkpoint", required=True, help="Directory with config.json and complete safetensors or .bin weights"
    )
    parser.add_argument("--mode", choices=("teacher_forcing", "rollout"), required=True)
    parser.add_argument("--task", choices=("policy", "inverse_dynamics"), default="policy")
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
    parser.add_argument("--observation-mode", choices=("streaming",))
    parser.add_argument("--history", type=int)
    parser.add_argument("--max-blocks", type=int, help="Restart video context after this many predictions")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--guidance-interval", nargs=2, type=float, metavar=("LO", "HI"))
    parser.add_argument("--normalize-cfg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--kv-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compatibility option. Streaming inference requires KV caching.",
    )
    parser.add_argument("--return-video", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fixed-step-sigmas", nargs="+", type=float, metavar="SIGMA")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config.setdefault("sampling", {}).setdefault("kv_cache", True)
    if args.max_blocks is not None:
        config.pop("max_blocks", None)
    for name in ("device", "dtype", "fps", "attention_backend", "return_video"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    for name in (
        "steps",
        "history",
        "max_blocks",
        "seed",
        "guidance",
        "guidance_interval",
        "normalize_cfg",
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
    output = Path(args.output)
    if (output / "run.json").exists():
        parser.error(f"Inference output already exists: {output}")
    if (
        config["sampling"].get("kv_cache") is not True
        or config["sampling"].get("observation_mode", "streaming") != "streaming"
    ):
        parser.error("Only streaming inference with KV caching is supported")
    if args.mode == "rollout" and config.get("return_video") is not True:
        parser.error("Rollout requires return_video=true")
    import torch

    device_type = config["device"].split(":")[0]
    if device_type == "npu":
        import torch_npu  # noqa: F401
    if device_type != "cpu":
        torch.get_device_module(config["device"]).set_device(config["device"])
    from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline, save_result
    from veomni.models.diffusers.causal_cosmos3.inference.offline_runner import CausalCosmos3OfflineRunner

    pipe = CausalCosmos3Pipeline.from_pretrained(args.checkpoint, config)
    runner = CausalCosmos3OfflineRunner(pipe)
    task = args.task
    identity = dict(dataset=args.dataset, input_npz=args.input_npz, episode=args.episode, start=args.start, task=task)
    if args.mode == "teacher_forcing":
        result = runner.teacher_forcing(
            args.dataset, args.episode, args.start, args.max_actions, task=task, prompt=args.prompt
        )
    else:
        result = runner.rollout(
            dataset=args.dataset,
            input_npz=args.input_npz,
            episode=args.episode,
            start=args.start,
            horizon=args.max_actions,
            fps=config.get("fps"),
            prompt=args.prompt,
            task=task,
        )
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
