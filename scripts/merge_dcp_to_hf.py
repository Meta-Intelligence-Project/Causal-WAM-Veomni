import argparse
import gc
import os
import shutil
from typing import Optional, Sequence, Union

import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoProcessor

from veomni.checkpoint.dcp_checkpointer import _get_sharding_plan, _process_shard
from veomni.checkpoint.hf_export import export_dcp_to_hf as save_model_weights
from veomni.checkpoint.layout import ASSETS_DIRNAME, EMA_EXPORT_DIRNAME, HF_EXPORT_DIRNAME, weights_dir
from veomni.utils import helper


logger = helper.create_logger(__name__)


# PEFT LoRA adapter key markers. The training DCP keeps PEFT's wrapped FQNs intact
# (e.g. ``base_model.model.<...>.lora_A.default.weight``), so a substring check on
# the HF-normalized keys is enough to spot a LoRA checkpoint.
_LORA_KEY_MARKERS = (".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B.")


def _is_lora_key(hf_key: str) -> bool:
    return any(marker in hf_key for marker in _LORA_KEY_MARKERS)


def _detect_lora(all_hf_keys: Sequence[str]) -> bool:
    """Return True if any of the HF-normalized keys looks like a PEFT LoRA adapter."""
    return any(_is_lora_key(k) for k in all_hf_keys)


@torch.no_grad()
def save_lora_adapter_weights(
    output_dir: Union[str, os.PathLike],
    checkpoint_path: Union[str, os.PathLike],
    save_dtype: Optional[Union[str, torch.dtype]] = "bfloat16",
    adapter_config_path: Optional[Union[str, os.PathLike]] = None,
) -> None:
    """Convert a DCP checkpoint that contains a PEFT LoRA adapter to ``adapter_model.safetensors``.

    Only ``*.lora_A.*`` / ``*.lora_B.*`` keys are exported, mirroring what
    ``veomni.utils.save_safetensor_utils.save_lora_adapter_with_dcp`` writes during
    training. The base model weights present in the DCP (frozen during LoRA fine-tuning)
    are intentionally dropped: at inference time they must come from the original
    base model path the LoRA was trained against.
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Saving LoRA adapter to {output_dir}")

    # ``shard_size=None`` forces a single shard so we get ``adapter_model.safetensors`` directly.
    all_keys, _total_size, _all_dcp_keys = _get_sharding_plan(checkpoint_path, shard_size=None, save_dtype=save_dtype)
    lora_keys = {hf_k: dcp_k for hf_k, dcp_k in all_keys.items() if _is_lora_key(hf_k)}
    if not lora_keys:
        raise RuntimeError(
            f"LoRA conversion requested but no LoRA keys (.lora_A./.lora_B./...) found under {checkpoint_path}"
        )

    logger.info(f"Found {len(lora_keys)} LoRA tensors; loading and re-saving as adapter_model.safetensors")
    processed_dict = _process_shard(lora_keys, checkpoint_path, save_dtype)

    save_path = os.path.join(output_dir, "adapter_model.safetensors")
    save_file(processed_dict, save_path, metadata={"format": "pt"})
    del processed_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if adapter_config_path is not None:
        adapter_config_path = str(adapter_config_path)
        if not os.path.isfile(adapter_config_path):
            raise FileNotFoundError(f"--adapter-config-path does not exist: {adapter_config_path}")
        shutil.copyfile(adapter_config_path, os.path.join(output_dir, "adapter_config.json"))
        logger.info(f"Copied adapter_config.json from {adapter_config_path}")
    else:
        logger.warning(
            "No --adapter-config-path provided. ``adapter_model.safetensors`` was written, but you must drop "
            "``adapter_config.json`` (from the matching training run's "
            "``output_dir/checkpoints/global_step_*/lora_ckpt/``) next to it "
            "before the adapter can be loaded by peft / diffusers."
        )

    logger.info("LoRA adapter conversion complete.")


def merge_to_hf_pt(
    load_dir: str,
    save_path: str,
    model_assets_dir: Optional[str] = None,
    shard_size: int = 2_000_000_000,
    use_ema: bool = False,
) -> None:
    """Main conversion function: load DCP from load_dir and save HF format to save_path."""
    model_assets = None
    if model_assets_dir is not None and not use_ema:
        logger.info(f"Loading model assets from {model_assets_dir}")
        model_assets = []
        try:
            config = AutoConfig.from_pretrained(model_assets_dir)
            model_assets.append(config)
        except Exception as e:
            logger.warning(f"Failed to load AutoConfig: {e}")

        try:
            processor = AutoProcessor.from_pretrained(model_assets_dir, trust_remote_code=True)
            model_assets.append(processor)
        except Exception as e:
            logger.warning(f"Failed to load AutoProcessor: {e}")

        if not model_assets:
            model_assets = None

    save_model_weights(save_path, load_dir, shard_size=shard_size, model_assets=model_assets, use_ema=use_ema)
    if use_ema and model_assets_dir:
        shutil.copyfile(os.path.join(model_assets_dir, "config.json"), os.path.join(save_path, "config.json"))


def main():
    parser = argparse.ArgumentParser(
        description="Merge DCP checkpoint to HuggingFace format (streaming optimized)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--load-dir",
        type=str,
        required=True,
        help=(
            "A checkpoint step directory (checkpoints/global_step_N) or a DCP directory. "
            "Given a step directory, the weights are read from its model/ckpt subdirectory; "
            "the optimizer state sitting beside them is never read."
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Output directory for HuggingFace format checkpoint (default: <load-dir>/hf_ckpt)",
    )
    parser.add_argument(
        "--model-assets-dir",
        type=str,
        default=None,
        help="Directory containing model config and processor (optional)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=2_000_000_000,
        help="Maximum shard size in bytes (default: 2GB)",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "full", "lora"),
        default="auto",
        help=(
            "Conversion mode. 'auto' (default) inspects DCP keys: writes adapter_model.safetensors when the "
            "checkpoint contains PEFT LoRA keys, otherwise writes a full sharded HF safetensors dump. "
            "'full' / 'lora' force the corresponding mode."
        ),
    )
    parser.add_argument(
        "--adapter-config-path",
        type=str,
        default=None,
        help=(
            "Path to the matching adapter_config.json produced during LoRA training "
            "(usually under <output_dir>/checkpoints/global_step_*/lora_ckpt/adapter_config.json). "
            "Only used in 'lora' mode; "
            "copied next to adapter_model.safetensors so the adapter is loadable as-is."
        ),
    )
    parser.add_argument("--ema", action="store_true", help="Export EMA with frozen model weights to hf_ema_ckpt.")
    args = parser.parse_args()

    # A step directory is not itself a DCP directory: it holds model/ckpt and
    # model/optimizer. Resolve to the weights, but keep the export next to the
    # rest of the step rather than burying it under model/.
    save_root = args.load_dir
    load_dir = weights_dir(args.load_dir)
    if not os.path.exists(os.path.join(load_dir, ".metadata")):
        load_dir = args.load_dir
    save_dir = args.save_dir or os.path.join(save_root, EMA_EXPORT_DIRNAME if args.ema else HF_EXPORT_DIRNAME)
    model_assets_dir = args.model_assets_dir
    if args.ema and model_assets_dir is None:
        # Standard VeOmni layout: <run>/checkpoints/global_step_N/model/ckpt.
        weights_path = os.path.abspath(load_dir)
        step = os.path.dirname(os.path.dirname(weights_path))
        assets = os.path.abspath(os.path.join(step, "..", "..", ASSETS_DIRNAME))
        if (
            weights_path == weights_dir(step)
            and os.path.basename(os.path.dirname(step)) == "checkpoints"
            and os.path.isfile(os.path.join(assets, "config.json"))
        ):
            model_assets_dir = assets
        else:
            logger.warning("Provide --model-assets-dir or copy the matching training config.json before inference.")
    shard_size = args.shard_size

    mode = args.mode
    if mode == "auto":
        _shards_for_detection, _size, _dcp_keys = _get_sharding_plan(load_dir, shard_size=None, save_dtype="bfloat16")
        # _shards_for_detection is a single {hf_key: dcp_key} dict when shard_size is None
        detected_lora = _detect_lora(_shards_for_detection.keys())
        mode = "lora" if detected_lora else "full"
        logger.info(
            f"Auto-detected mode: {mode} "
            f"({'LoRA keys present' if detected_lora else 'no LoRA keys; treating as full checkpoint'})"
        )

    if mode == "lora" and args.ema:
        parser.error("--ema requires a full-model checkpoint")
    if mode == "lora":
        save_lora_adapter_weights(
            output_dir=save_dir,
            checkpoint_path=load_dir,
            adapter_config_path=args.adapter_config_path,
        )
    else:
        if args.adapter_config_path is not None:
            logger.warning("--adapter-config-path is only used in 'lora' mode; ignoring.")
        merge_to_hf_pt(load_dir, save_dir, model_assets_dir, shard_size=shard_size, use_ema=args.ema)


if __name__ == "__main__":
    main()
