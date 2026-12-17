"""Entry point for Causal Cosmos3 online 4-step ODE trajectory distillation."""

import argparse
from functools import partial
from pathlib import Path

from tasks.train_causal_cosmos3 import configure_args, parse_causal_cosmos3_args
from veomni.data.causal_cosmos3.transforms.tokenization import build_prompt_tokenizer, tokenize_prompt
from veomni.trainer.causal_cosmos3_distill import (
    CausalCosmos3DistillTrainer,
    VeOmniCausalCosmos3DistillArguments,
)


def _add_distill_cli_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model.condition_model_cfg.vae_path",
        dest="model.condition_model_cfg.vae_path",
        default=argparse.SUPPRESS,
        help="Override VAE directory inside model.condition_model_cfg for standalone transformer checkpoints.",
    )


def parse_causal_cosmos3_distill_args(argv=None):
    """Assemble dataset/distill settings from YAML and parse standard CLI overrides."""
    return parse_causal_cosmos3_args(
        argv,
        args_cls=VeOmniCausalCosmos3DistillArguments,
        extra_parser_fn=_add_distill_cli_args,
    )


def configure_distill_args(args):
    """Resolve student, teacher, VAE, and tokenizer paths.

    Accepts either a full Cosmos3 root (with transformer/, text_tokenizer/, vae/)
    or a standalone post-training HF transformer checkpoint directory paired with
    explicit model.tokenizer_path and model.condition_model_cfg.vae_path.
    """
    if args.model.model_path is None:
        raise ValueError("model.model_path must point to the post-trained Cosmos3 checkpoint")
    root = Path(args.model.model_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Cosmos3 checkpoint path does not exist: {root}")
    if (root / "transformer").is_dir():
        args = configure_args(args)
    else:
        if args.model.config_path is None or Path(args.model.config_path).resolve() == root:
            raise ValueError(
                "Set model.config_path to a native Cosmos3 architecture config separately from model.model_path"
            )
        tokenizer_path = args.model.tokenizer_path
        vae_path = args.model.condition_model_cfg.get("vae_path")
        if not tokenizer_path or not Path(tokenizer_path).is_dir():
            raise FileNotFoundError(
                "Standalone transformer checkpoint requires an existing model.tokenizer_path directory"
            )
        if not vae_path or not Path(vae_path).is_dir():
            raise FileNotFoundError(
                "Standalone transformer checkpoint requires an existing model.condition_model_cfg.vae_path directory"
            )
        args.model.model_path = str(root)
        args.model.tokenizer_path = str(Path(tokenizer_path).resolve())
        args.model.condition_model_cfg["vae_path"] = str(Path(vae_path).resolve())

    teacher_path = args.distill.teacher_model_path
    if teacher_path is not None:
        resolved = Path(teacher_path).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Cosmos3 teacher checkpoint path does not exist: {resolved}")
        transformer_dir = resolved / "transformer"
        args.distill.teacher_model_path = str(transformer_dir if transformer_dir.is_dir() else resolved)
    return args


def main():
    args, dataset_config = parse_causal_cosmos3_distill_args()
    args = configure_distill_args(args)
    tokenizer = build_prompt_tokenizer(args.model.tokenizer_path)
    tokenize = partial(tokenize_prompt, tokenizer=tokenizer)
    trainer = CausalCosmos3DistillTrainer(args, dataset_config=dataset_config, tokenize=tokenize)
    trainer.train()


if __name__ == "__main__":
    main()
