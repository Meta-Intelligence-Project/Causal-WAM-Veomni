"""Cosmos3 video/action training and deterministic loss-only validation."""

import json
import math
import random
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.distributed.fsdp import FSDPModule

from ..checkpoint import layout
from ..data.causal_cosmos3.datasets.pipeline import (
    ActionBatchingStrategy,
    build_dataset,
    build_fixed_sample_dataloader,
    build_sample_dataloader,
    collate_action_pack,
    get_samples_per_pack,
)
from ..data.causal_cosmos3.datasets.split import split_dataset_config
from ..data.causal_cosmos3.datasets.validation import (
    VALIDATION_VERSION,
    ValidationDataset,
    build_validation_indices,
    canonical_json,
    fingerprint,
)
from ..data.data_collator import UnpackDataCollator
from ..data.data_loader import build_native_dataloader
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..models import build_config
from ..utils import helper
from ..utils.device import get_device_rng_state, set_device_rng_state
from ..utils.dist_utils import all_reduce, raise_if_any_rank_failed
from .base import VeOmniIter
from .callbacks.evaluate_callback import EvaluateCallback
from .callbacks.global_state_callback import GlobalStateCallback
from .dit_trainer import DiTTrainer, VeOmniDiTArguments


logger = helper.create_logger(__name__)
MODE_TAGS = {"forward_dynamics": "fd", "inverse_dynamics": "id", "policy": "policy", "video": "video"}


class CausalCosmos3RestartDataLoader:
    """Forward loading and epoch changes without copying or restoring pack state."""

    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return len(self.dataloader)

    def __getattr__(self, name):
        return getattr(self.dataloader, name)

    def state_dict(self):
        # The shared prefetcher calls this after each pack. Do not snapshot the
        # underlying packer's residual CPU videos, even at checkpoint time.
        return None

    def load_state_dict(self, state):
        # Older checkpoints can contain a data cursor; restart ignores it.
        pass


class CausalCosmos3GlobalStateCallback(GlobalStateCallback):
    """Keep training progress/RNG recovery, but restart the Cosmos3 data stream."""

    def state_dict(self, state):
        payload = super().state_dict(state)
        payload["data_resume_mode"] = "restart"
        return payload

    def _read_current(self, load_path):
        # The shared reader also reads loader/rank_*.pt. Old video-buffer
        # snapshots can be large and are unnecessary for restart recovery.
        extra_path = Path(layout.extra_state_path(load_path, self.rank))
        if not extra_path.exists():
            return None
        return torch.load(extra_path, map_location="cpu", weights_only=False)

    def _restore_position(self, global_state):
        # This hook runs for current and legacy layouts before data restoration.
        global_state["train_dataloader"] = None
        global_state["data_resume_mode"] = "restart"
        super()._restore_position(global_state)


class CausalCosmos3Trainer(DiTTrainer):
    """通过父类的数据构建钩子接入 video/action pack。

    一个 microbatch 对应一个 pack；samples_per_pack 固定样本数，否则按 token 预算组包。
    每次 optimizer 更新，每个 DP rank 消费 global_batch_size / dp_size 个 pack。
    沿用父类的模型构建顺序、前向反向和训练循环。
    """

    def __init__(self, args: VeOmniDiTArguments, *, dataset_config, tokenize):
        # 父类构造函数会调用子类的构建方法，因此需要先保存 tokenize 回调。
        self.tokenize = tokenize
        self.dataset_config = deepcopy(dataset_config)
        super().__init__(args)
        previous = self.base.global_state_callback
        callback = CausalCosmos3GlobalStateCallback(self.base)
        self.base.global_state_callback = callback
        self.base._callbacks[self.base._callbacks.index(previous)] = callback
        if self.base.validation_dataset is not None:
            self.validator = CausalCosmos3Validator(self.base, self.base.validation_dataset)
            previous = self.base.evaluate_callback
            callback = CausalCosmos3EvaluateCallback(self.base, self.validator)
            self.base.evaluate_callback = callback
            self.base._callbacks[self.base._callbacks.index(previous)] = callback

    def _setup(self):
        """在模型构建前确定阶段，校验 packing 配置并复用父类初始化。"""
        args = self.base.args
        self.samples_per_pack = get_samples_per_pack(self.dataset_config)
        self.infer_train_steps_from_epoch = (
            self.samples_per_pack is not None
            and self.dataset_config.get("sampling", "sample_uniform") == "sample_uniform"
        )
        # Cosmos3 sources use their own YAML schema and sampling metadata. The
        # generic text multisource tracker expects a different `names` schema.
        args.data.enable_multisource = False
        if not callable(self.tokenize):
            raise ValueError("Pass an explicit tokenize(prompt) callback")
        if args.train.training_task != "online_training":
            raise ValueError("The Cosmos3 pipeline currently requires online_training")
        if args.train.micro_batch_size != 1:
            raise ValueError("Cosmos3 packing requires micro_batch_size=1: one microbatch is one pack")
        if (not self.infer_train_steps_from_epoch and args.train.max_steps is None) or (
            args.train.max_steps is not None and (type(args.train.max_steps) is not int or args.train.max_steps < 1)
        ):
            raise ValueError("Cosmos3 packing requires positive train.max_steps (optimizer steps per epoch)")
        if args.data.dataloader.type != "native" or args.train.dyn_bsz_runtime != "main":
            raise ValueError("Cosmos3 packing requires the native dataloader with dyn_bsz_runtime='main'")
        if self.samples_per_pack is None and min(args.data.max_seq_len, args.data.dyn_bsz_buffer_size) < 1:
            raise ValueError("Cosmos3 token budget and packing buffer size must be positive")
        # The entry point has assembled both YAMLs; never read them again here.
        stage = self.dataset_config.get("stage")
        if stage not in ("action", "video"):
            raise ValueError("Cosmos3 data stage must be action or video")
        condition_options = args.model.condition_model_cfg
        if "stage" in condition_options and condition_options["stage"] != stage:
            raise ValueError("Condition stage must match the data stage")
        # Check the effective architecture, including JSON defaults and YAML
        # overrides, without loading weights or changing the selected heads.
        model_config = build_config(args.model.config_path, **args.model.model_config)
        if stage == "video":
            if model_config.action_interface != "none" or model_config.state_dim != 0:
                raise ValueError("Video stage requires action_interface='none' and state_dim=0")
        elif model_config.action_interface != "shared" or min(model_config.action_dim, model_config.state_dim) <= 0:
            raise ValueError("Action stage requires action_interface='shared' and positive action_dim/state_dim")
        condition_options["stage"] = stage
        super()._setup()
        parallel = get_parallel_state()
        if parallel.sp_size != 1:
            raise ValueError("The Cosmos3 pipeline currently supports DP with SP/CP=1")
        if args.train.global_batch_size < parallel.dp_size or args.train.global_batch_size % parallel.dp_size:
            raise ValueError("global_batch_size must be a positive multiple of dp_size")
        args.train.dyn_bsz = self.samples_per_pack is None
        if self.samples_per_pack is not None:
            # 一次读取该 rank 一次更新所需的全部样本，collator 再切成固定大小的 pack。
            args.train.dataloader_batch_size = self.samples_per_pack * args.train.gradient_accumulation_steps
        else:
            # 每次读取一个候选，再交给主进程的 token packing 缓冲区。
            args.train.dataloader_batch_size = 1

    def _build_data_transform(self):
        """提供最终 prompt 的 tokenize 回调，供 Dataset 准确统计文本 token 数量。"""
        self.base.data_transform = self.tokenize

    def _build_dataset(self):
        """按已确定的阶段构建训练/验证数据，并设置每轮的 optimizer 步数。"""
        args = self.base.args
        error, split_manifest = None, None
        self.base.validation_config = None
        self.base.validation_dataset = None
        try:
            dataset_config = self.dataset_config
            train_config = dataset_config
            validation_config = None
            if "split_ratio" in dataset_config.get("validation", {}):
                train_config, validation_config, split_manifest = split_dataset_config(dataset_config)
            self.base.validation_config = validation_config
            self.base.train_dataset = build_dataset(
                {**train_config, "seed": args.train.seed}, tokenize=self.base.data_transform
            )
            if validation_config is not None:
                # Enumerate all held-out sources regardless of training weights.
                self.base.validation_dataset = build_dataset(
                    {**validation_config, "sampling": "sample_uniform"}, tokenize=self.base.data_transform
                )
            if args.train.global_rank == 0:
                # asdict(args) omits the experiment options extracted by the entry point.
                output_dir = args.train.checkpoint.output_dir
                helper.hdfs_io.makedirs(output_dir, exist_ok=True)
                with TemporaryDirectory(prefix="cosmos3-config-") as directory:
                    path = Path(directory) / "dataset_config.yaml"
                    path.write_text(yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8")
                    helper.copy(
                        str(path), helper.convert_hdfs_fuse_path(f"{output_dir.rstrip('/')}/dataset_config.yaml")
                    )
        except Exception as caught:
            error = caught
        raise_if_any_rank_failed(
            error, "Cosmos3 dataset construction", group=getattr(get_parallel_state(), "dp_group", None)
        )
        if split_manifest is not None:
            self.base.episode_split_manifest = split_manifest
        if self.infer_train_steps_from_epoch:
            # 计算一个epoch对应的iter数量
            # sampler 重复当前 epoch 的候选前缀，补齐最后一次完整更新。
            args._train_steps = math.ceil(
                len(self.base.train_dataset) / (self.samples_per_pack * args.train.global_batch_size)
            )
        else:
            # 如果不按epoch，则直接读取max_steps; token packing 或加权固定组包的步数由显式预算决定。
            args._train_steps = args.train.max_steps
        self.base.train_steps = args.train_steps

    def _build_dataloader(self):
        """每个 optimizer step 返回一组 microbatch，单项格式为 {"samples": [...]}。"""
        args = self.base.args
        loader_kwargs = asdict(args.data.dataloader)
        # loader 类型和后台预取由外层控制，不作为原生 loader 的构建参数传入。
        loader_kwargs.pop("type")
        loader_kwargs.pop("use_background_prefetcher")
        if self.samples_per_pack is not None:
            self.base.train_dataloader = build_fixed_sample_dataloader(
                self.base.train_dataset,
                self.samples_per_pack,
                args.train.gradient_accumulation_steps,
                collate_fn=collate_action_pack,
                seed=args.train.seed,
                save_steps=args.train.checkpoint.save_steps,
                **loader_kwargs,
            )
        else:
            self.base.train_dataloader = build_native_dataloader(
                dataset=self.base.train_dataset,
                micro_batch_size=args.train.micro_batch_size,
                global_batch_size=args.train.global_batch_size,
                dataloader_batch_size=args.train.dataloader_batch_size,
                max_seq_len=args.data.max_seq_len,
                train_steps=args.train_steps,
                dyn_bsz=True,
                dyn_bsz_runtime="main",
                bsz_warmup_ratio=0,
                batching_strategy=ActionBatchingStrategy(args.data.max_seq_len, args.data.dyn_bsz_buffer_size),
                collate_fn=collate_action_pack,
                seed=args.train.seed,
                save_steps=args.train.checkpoint.save_steps,
                **loader_kwargs,
            )
        self.base.train_dataloader = CausalCosmos3RestartDataLoader(self.base.train_dataloader)


@contextmanager
def validation_state(runtime):
    """Restore all training RNG streams and individual module flags, even on error."""
    condition = runtime.condition_model
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng, device_rng = torch.get_rng_state(), get_device_rng_state()
    condition_rng = condition.rng_state_dict()
    flags = {module: module.training for root in (runtime.model, condition) for module in root.modules()}
    try:
        runtime.model.eval()
        condition.eval()
        yield
    finally:
        try:
            # FSDP2 keeps root parameters unsharded after forward, expecting a
            # backward to reshard them. Evaluation has no backward: explicitly
            # return every group to its FP32 shards, including on prepare/log errors.
            for module in runtime.model.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
        finally:
            # Assign flags individually: train(flag) recurses and would overwrite
            # frozen child modules' original eval settings. A newly loaded VAE stays eval.
            for module, training in flags.items():
                module.training = training
            condition.load_rng_state_dict(condition_rng)
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            torch.set_rng_state(cpu_rng)
            set_device_rng_state(device_rng)


def fixed_validation_inputs(condition, samples, seeds):
    """Draw each window's noise independently of pack boundaries or worker order."""
    if isinstance(seeds, dict):
        seeds = [seeds]

    def noise(tensor, seed):
        generator = torch.Generator(device=condition.device).manual_seed(seed)
        return torch.randn(tensor.shape, dtype=torch.float32, device=condition.device, generator=generator)

    sigmas, videos = [], []
    actions = [] if condition.config.stage == "action" else None
    for sample, seed in zip(samples, seeds, strict=True):
        generator = torch.Generator(device="cpu").manual_seed(seed["time"])
        sigmas.extend(condition.sample_sigmas([sample], generator=generator))
        videos.append(noise(sample["video_latents"], seed["video"]))
        if actions is not None:
            actions.append(noise(sample["action"], seed["action"]))
    inputs, targets = condition.prepare(samples, sigmas=sigmas, epsilon_video=videos, epsilon_action=actions)
    return {**inputs, "targets": targets, "attention_backend": condition.config.attention_backend}


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    return value


class CausalCosmos3Validator:
    """Evaluate the prepared validation dataset through the current model runtime."""

    def __init__(self, trainer, dataset):
        self.trainer, self.dataset = trainer, dataset
        self.runtime = trainer.model
        self.parallel = self.runtime.parallel_state
        self.output_dir = Path(trainer.args.train.checkpoint.output_dir)
        config = trainer.validation_config
        stage = config.get("stage", "action")
        if stage not in ("action", "video"):
            raise ValueError("Validation stage must be action or video")
        if self.runtime.condition_model.config.stage != stage:
            raise ValueError("Validation and Condition stages must match")
        self.loss_names = ("video_loss", "action_loss") if stage == "action" else ("video_loss",)
        self.seed = config.get("validation", {}).get("seed", 42)
        with self._sync_errors("Validation candidate screening"):
            self.validation_indices = build_validation_indices(dataset)
            self.validation_dataset = ValidationDataset(
                dataset, self.parallel.dp_size, seed=self.seed, indices=self.validation_indices
            )
            mode = config.get("sample", {}).get("mode") if stage == "action" else "video"
            if mode is not None and mode != self.validation_dataset.mode:
                raise ValueError("Validation dataset mode does not match the evaluator mode")
            sync_started = time.monotonic()
            if trainer.args.train.global_rank == 0:
                logger.info("Validation candidate screening: checking for errors across DP ranks.")
        if trainer.args.train.global_rank == 0:
            logger.info(
                f"Validation candidate screening: DP synchronization took {time.monotonic() - sync_started:.2f}s."
            )
        self.window_count = len(self.validation_indices)
        self.modes = self.validation_dataset.modes
        self.rounds_per_mode = self.validation_dataset.rounds_per_mode
        condition_config = self.runtime.condition_model.config.to_dict()
        for name in ("_name_or_path", "transformers_version", "seed"):
            condition_config.pop(name, None)
        self.config = json.loads(
            canonical_json(
                dict(
                    data=config,
                    condition=condition_config,
                    model=self.runtime.model.config.to_dict(),
                    tokenizer_path=trainer.args.model.tokenizer_path,
                )
            )
        )
        self.validation_id = fingerprint(
            dict(
                version=VALIDATION_VERSION,
                episode_split_id=getattr(trainer, "episode_split_manifest", {}).get("split_id"),
                config=self.config,
            )
        )
        self.last_metrics = None
        self._wandb_metrics_defined = False
        self.samples_per_pack = config.get("samples_per_pack")
        self._loader = None

    @contextmanager
    def _sync_errors(self, stage):
        """All DP ranks report local failures before entering the next collective."""
        error = None
        try:
            yield
        except Exception as caught:
            error = caught
        raise_if_any_rank_failed(error, stage, group=self.parallel.dp_group)

    def _publish(self, state, metrics, duration):
        with self._sync_errors("Validation logging"):
            if self.trainer.args.train.global_rank == 0:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                result = dict(
                    global_step=state.global_step,
                    epoch=state.epoch,
                    validation_id=self.validation_id,
                    duration_seconds=duration,
                    config=self.config,
                    metrics=metrics,
                )
                with (self.output_dir / "validation.jsonl").open("a") as stream:
                    stream.write(canonical_json(result) + "\n")
                logger.info(f"Validation step={state.global_step} id={self.validation_id}: {metrics}")
                if self.trainer.args.train.wandb.enable:
                    import wandb

                    if wandb.run is not None:
                        if not self._wandb_metrics_defined:
                            wandb.define_metric("eval/global_step")
                            wandb.define_metric("eval/*", step_metric="eval/global_step")
                            self._wandb_metrics_defined = True
                        wandb.log(
                            {**metrics, "eval/global_step": state.global_step},
                            step=max(state.global_step, wandb.run.step),
                            commit=False,
                        )

    def _build_dataloader(self):
        kwargs = asdict(self.trainer.args.data.dataloader)
        kwargs.pop("type")
        kwargs.pop("use_background_prefetcher")
        kwargs.update(shuffle=False, drop_last=False, in_order=True)
        # Dispatch individual windows so workers can decode the same pack concurrently.
        loader = build_sample_dataloader(
            self.validation_dataset,
            sampler=self.validation_dataset.sampler(self.parallel.dp_rank),
            batch_size=1,
            collate_fn=UnpackDataCollator(),
            generator=torch.Generator().manual_seed(self.seed),
            **kwargs,
        )
        return CausalCosmos3RestartDataLoader(loader)

    def _packs(self, iterator, mode, counts):
        """Read one mode without restarting the stream or padding to an optimizer step."""
        data = self.trainer.args.data
        width = self.samples_per_pack or data.dyn_bsz_buffer_size
        strategy = None if self.samples_per_pack else ActionBatchingStrategy(data.max_seq_len, width)
        start = 0
        while start < self.rounds_per_mode:
            # Refill only the free slots. A full buffer may still need more tokens.
            pending = len(strategy.buffer) if strategy is not None else 0
            n = min(max(1, width - pending), self.rounds_per_mode - start)
            with self._sync_errors("Validation data iteration"):
                items = [next(iterator) for _ in range(n)]
                if any(item["record"]["mode"] != mode for item in items):
                    raise ValueError("Validation iterator mode does not match the evaluator mode")
                if strategy is not None:
                    samples = (item["batch"]["samples"] for item in items)
                    metadata = torch.tensor(
                        [[not s, s[0]["token_length"] if s else 0] for s in samples],
                        dtype=torch.int32,
                        device=self.trainer.device,
                    )
            if strategy is None:
                # Fixed packs only contain screened frame windows. Read failures raise above.
                yield items
            else:
                yield from self._pack_by_tokens(strategy, items, metadata, start, counts)
            start += n
            del items
        if strategy is not None:
            while not strategy.empty():
                yield strategy.get_micro_batch(0)

    def _pack_by_tokens(self, strategy, items, metadata, start, counts):
        # Agree on skipped legacy reads and token lengths before choosing FSDP forwards.
        if dist.is_initialized():
            dist.all_reduce(metadata, op=dist.ReduceOp.MAX, group=self.parallel.dp_group)
        for turn, (item, (skip, size)) in enumerate(zip(items, metadata.tolist(), strict=True), start):
            if skip:
                padded = turn * self.parallel.dp_size + self.parallel.dp_rank >= self.window_count
                counts[2 if padded else 3] += 1
                continue
            strategy.put_item(dict(item, token_length=size))
            if strategy.is_ready_for_micro_batch():
                yield strategy.get_micro_batch(0)

    def _prepare_pack(self, pack):
        batch = collate_action_pack([item["batch"]["samples"][0] for item in pack])
        encoded = self.runtime.condition_model.get_condition(**_to_device(batch, self.trainer.device))
        inputs = fixed_validation_inputs(
            self.runtime.condition_model, encoded["samples"], [item["record"]["seeds"] for item in pack]
        )
        # Cosmos3 averages all windows, including zero-loss ones. Mask DP padding
        # before reduction so we can recover the supervised sum from the pack mean.
        targets = inputs["targets"]
        masks = targets["loss_masks"]
        supervised = []
        for item, span in zip(pack, targets["spans"], strict=True):
            rows = [masks["video_loss_mask"][span.current_video_rows]]
            if span.action_rows is not None:
                rows.append(masks["action_loss_mask"][span.action_rows])
            if not item["weight"]:
                for mask in rows:
                    mask.zero_()
            supervised.append(torch.stack([mask.any() for mask in rows]).any())
        return inputs, torch.stack(supervised).sum()

    @torch.no_grad()
    def evaluate(self, state):
        with use_parallel_state(self.parallel), validation_state(self.runtime):
            start = time.monotonic()
            loss_sums = torch.zeros(len(self.modes), dtype=torch.float32, device=self.trainer.device)
            # One row per mode: supervised, unsupervised, padding, skipped.
            counts = torch.zeros((len(self.modes), 4), dtype=torch.int64, device=self.trainer.device)

            # Only reuse a loader after a complete pass.
            loader = self._loader
            self._loader = None
            iterator = None
            try:
                with self._sync_errors("Validation loader initialization"):
                    if loader is None:
                        loader = self._build_dataloader()
                    iterator = VeOmniIter(loader, self.trainer.args.data.dataloader.use_background_prefetcher)

                for mode_id, mode in enumerate(self.modes):
                    mode_counts = counts[mode_id]
                    for pack in self._packs(iterator, mode, mode_counts):
                        with self._sync_errors("Validation input preparation"):
                            inputs, supervised = self._prepare_pack(pack)

                        with self.trainer.model_fwd_context:
                            outputs = self.runtime(**inputs)

                        with self._sync_errors("Validation loss collection"):
                            pack_mean = sum(outputs.loss[name].float() for name in self.loss_names)
                            if not torch.isfinite(pack_mean).item():
                                raise ValueError("Validation requires finite losses for the selected stage")
                            # The model averages over the whole pack, including masked windows.
                            loss_sums[mode_id] += pack_mean.detach().reshape(()) * len(pack)
                            real = sum(item["weight"] for item in pack)
                            mode_counts[0] += supervised
                            mode_counts[1] += real - supervised
                            mode_counts[2] += len(pack) - real
                        del inputs, outputs, pack
            finally:
                if iterator is not None:
                    iterator.stop()

            if loader.persistent_workers:
                self._loader = loader

            if dist.is_initialized():
                all_reduce(loss_sums, op="sum", group=self.parallel.dp_group)
                all_reduce(counts, op="sum", group=self.parallel.dp_group)

            metrics = {}
            for mode, total, mode_counts in zip(
                self.modes, loss_sums.cpu().tolist(), counts.cpu().tolist(), strict=True
            ):
                supervised, unsupervised, padded, skipped = mode_counts
                if supervised == 0:
                    raise ValueError(
                        f"Validation mode {mode} has no supervised windows ({unsupervised} unsupervised, {skipped} skipped)"
                    )
                tag = f"eval/{MODE_TAGS[mode]}"
                metrics[f"{tag}/loss"] = total / supervised
                metrics[f"{tag}/count"] = supervised
                metrics[f"{tag}/unsupervised_count"] = unsupervised
                metrics[f"{tag}/padding_count"] = padded
                metrics[f"{tag}/skipped_count"] = skipped

            self._publish(state, metrics, time.monotonic() - start)
            self.last_metrics = metrics
            return metrics


class CausalCosmos3EvaluateCallback(EvaluateCallback):
    """Reuse evaluation cadence and avoid evaluating twice at the same step."""

    def __init__(self, trainer, validator):
        super().__init__(trainer)
        self.validator = validator
        self._last_step = None

    def _evaluate(self, state):
        if self._last_step != state.global_step:
            self.validator.evaluate(state)
            self._last_step = state.global_step
