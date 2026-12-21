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
from ..data.causal_cosmos3.datasets.dataset import MODES
from ..data.causal_cosmos3.datasets.pipeline import (
    ActionBatchingStrategy,
    build_dataset,
    build_frame_epoch_dataloader,
    collate_action_pack,
    get_samples_per_pack,
)
from ..data.causal_cosmos3.datasets.replay import ReplayDataset
from ..data.causal_cosmos3.datasets.split import split_dataset_config
from ..data.causal_cosmos3.datasets.validation import (
    VALIDATION_VERSION,
    build_validation_indices,
    canonical_json,
    dataset_subsets,
    fingerprint,
    iter_validation_batches,
)
from ..data.data_loader import build_native_dataloader
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..models import build_config
from ..utils import helper
from ..utils.device import get_device_rng_state, set_device_rng_state
from ..utils.dist_utils import all_reduce, any_rank_failed, raise_if_any_rank_failed
from .callbacks.evaluate_callback import EvaluateCallback
from .callbacks.global_state_callback import GlobalStateCallback
from .causal_cosmos3_replay import expert_norms, replay_metrics
from .dit_trainer import DiTTrainer, VeOmniDiTArguments


logger = helper.create_logger(__name__)
MODE_TAGS = {"forward_dynamics": "fd", "inverse_dynamics": "id", "policy": "policy", "video": "video"}


def format_dataset_summary(dataset, *, split="train", data_path=None):
    """Format resolved sources, resolutions, viewpoints, and canvas sizes for startup logging."""
    groups = {}
    for subset in dataset_subsets(dataset):
        cameras = getattr(subset, "cameras", ()) or ()
        if cameras:
            height = max(cam.top + cam.height for cam in cameras)
            width = max(cam.left + cam.width for cam in cameras)
            canvas = f"{height}x{width}"
        else:
            canvas = "none"
        key = (subset.source, str(subset.resolution), subset.viewpoint, canvas)
        roots, samples = groups.get(key, (0, 0))
        groups[key] = (roots + 1, samples + len(subset))
    header = f"Cosmos3 {split} dataset" + (f" ({data_path})" if data_path else "")
    if not groups:
        return f"{header}: empty"
    details = ", ".join(
        f"source={source} resolution={resolution} viewpoint={viewpoint} canvas={canvas} roots={roots} samples={samples}"
        for (source, resolution, viewpoint, canvas), (roots, samples) in groups.items()
    )
    if isinstance(dataset, ReplayDataset):
        header += f" epoch_reference_sources={list(dataset.epoch_reference_sources)}"
        for i, name in enumerate(dataset.names):
            pool = dataset.datasets[i]
            stride = dataset_subsets(pool)[0].candidates.anchor_stride
            objective = "policy" if dataset.policy[i] else "video"
            details += (
                f"\n  source={name} objective={objective} weight={dataset.raw_weights[i]:g}"
                f" target_fraction={dataset.weights[i]:.2%} candidates={len(pool)} anchor_stride={stride}"
            )
    return f"{header}: {details}"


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

    replay = False

    def __init__(self, args: VeOmniDiTArguments, *, dataset_config, tokenize):
        # 父类构造函数会调用子类的构建方法，因此需要先保存 tokenize 回调。
        self.tokenize = tokenize
        self.dataset_config = deepcopy(dataset_config)
        super().__init__(args)
        if not self.replay:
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
        self.replay = "epoch_reference_sources" in self.dataset_config
        self.samples_per_pack = get_samples_per_pack(self.dataset_config)
        # Cosmos3 sources use their own YAML schema and sampling metadata. The
        # generic text multisource tracker expects a different `names` schema.
        args.data.enable_multisource = False
        if not callable(self.tokenize):
            raise ValueError("Pass an explicit tokenize(prompt) callback")
        if args.train.training_task != "online_training":
            raise ValueError("The Cosmos3 pipeline currently requires online_training")
        if args.train.micro_batch_size != 1:
            raise ValueError("Cosmos3 packing requires micro_batch_size=1: one microbatch is one pack")
        if (self.samples_per_pack is None and args.train.max_steps is None) or (
            args.train.max_steps is not None and args.train.max_steps < 1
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
        logger.info_rank0(
            format_dataset_summary(self.base.train_dataset, split="train", data_path=args.data.train_path)
        )
        if self.base.validation_dataset is not None:
            logger.info_rank0(
                format_dataset_summary(
                    self.base.validation_dataset, split="validation", data_path=args.data.train_path
                )
            )
        if split_manifest is not None:
            self.base.episode_split_manifest = split_manifest
        if self.samples_per_pack is not None:
            # sampler 重复当前 epoch 的候选前缀，补齐最后一次完整更新。
            args._train_steps = math.ceil(
                len(self.base.train_dataset) / (self.samples_per_pack * args.train.global_batch_size)
            )
        else:
            # token packing 的样本数可变，步数由显式预算决定。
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
            self.base.train_dataloader = build_frame_epoch_dataloader(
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
        if not self.replay:
            self.base.train_dataloader = CausalCosmos3RestartDataLoader(self.base.train_dataloader)

    def on_step_begin(self, micro_batches=None):
        if self.replay:
            self._records = []
            self._norms = {}
            self._actions = sum(s["replay_objective"] == "policy" for batch in micro_batches for s in batch["samples"])
        super().on_step_begin(micro_batches)

    def postforward(self, outputs, micro_batch):
        if self.replay:
            targets = micro_batch["targets"]
            self._records.append((targets["sources"], outputs["video_per_sample"], outputs.get("action_per_sample")))
            # Pack counts are identical across DP ranks, but may differ within accumulation.
            if "action_loss" in outputs.loss:
                outputs.loss["action_loss"] = outputs.loss["action_loss"] * (
                    len(targets["action"]) * self.base.num_micro_batches / self._actions
                )
        return super().postforward(outputs, micro_batch)

    def forward_backward_step(self, micro_batch):
        result = super().forward_backward_step(micro_batch)
        if self.replay and len(self._records) == self.base.num_micro_batches:
            self._norms = expert_norms(self.base.model.model, self.base.model.parallel_state)
        return result

    def on_step_end(self, loss=None, loss_dict=None, grad_norm=None, aux_metrics=None):
        if not self.replay:
            return super().on_step_end(loss, loss_dict, grad_norm, aux_metrics)
        self.base.step_global_metrics = {
            **self._norms,
            **replay_metrics(self._records, self.base.train_dataset, self.base.model.parallel_state),
        }
        try:
            super().on_step_end(loss, loss_dict, grad_norm, aux_metrics)
        finally:
            self.base.step_global_metrics = {}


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
    """Use independent time/video streams and an optional action stream."""
    time_generator = torch.Generator(device="cpu").manual_seed(seeds["time"])
    video_generator = torch.Generator(device=condition.device).manual_seed(seeds["video"])
    sigmas = condition.sample_sigmas(samples, generator=time_generator)
    videos = [
        torch.randn(s["video_latents"].shape, dtype=torch.float32, device=condition.device, generator=video_generator)
        for s in samples
    ]
    actions = None
    if condition.config.stage == "action":
        action_generator = torch.Generator(device=condition.device).manual_seed(seeds["action"])
        actions = [
            torch.randn(s["action"].shape, dtype=torch.float32, device=condition.device, generator=action_generator)
            for s in samples
        ]
    inputs, targets = condition.prepare(samples, sigmas=sigmas, epsilon_video=videos, epsilon_action=actions)
    return {**inputs, "targets": targets, "attention_backend": condition.config.attention_backend}


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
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
        if stage == "action":
            mode = config.get("sample", {}).get("mode")
            if mode is None:
                mode = min(dataset_subsets(dataset), key=lambda ds: (ds.source, ds.root)).mode
            self.modes = MODES if mode == "joint" else (mode,)
            self.loss_names = ("video_loss", "action_loss")
        else:
            self.modes = ("video",)
            self.loss_names = ("video_loss",)
        self.seed = config.get("validation", {}).get("seed", 42)
        error = None
        try:
            self.validation_indices = build_validation_indices(dataset)
        except Exception as caught:
            error = caught
        sync_started = time.monotonic()
        if trainer.args.train.global_rank == 0:
            logger.info("Validation candidate screening: synchronizing results/errors across DP ranks.")
        self._synchronize(error, "Validation candidate screening")
        if trainer.args.train.global_rank == 0:
            logger.info(
                f"Validation candidate screening: DP synchronization took {time.monotonic() - sync_started:.2f}s."
            )
        self.window_count = len(self.validation_indices)
        self.rounds_per_mode = math.ceil(self.window_count / self.parallel.dp_size)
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

    def _synchronize(self, error, what):
        raise_if_any_rank_failed(error, what, group=self.parallel.dp_group)

    def _publish(self, state, metrics, duration):
        error = None
        try:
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
        except Exception as caught:
            error = caught
        self._synchronize(error, "Validation logging")

    @torch.no_grad()
    def evaluate(self, state):
        with use_parallel_state(self.parallel), validation_state(self.runtime):
            start = time.monotonic()
            iterator = iter_validation_batches(
                self.dataset,
                self.parallel.dp_rank,
                self.parallel.dp_size,
                seed=self.seed,
                indices=self.validation_indices,
            )
            sums = torch.zeros(len(self.modes), dtype=torch.float32, device=self.trainer.device)
            # Supervised, unsupervised, padding, and globally skipped real windows.
            counts = torch.zeros((len(self.modes), 4), dtype=torch.int64, device=self.trainer.device)
            for turn in range(len(self.modes) * self.rounds_per_mode):
                mode_id, mode_turn = divmod(turn, self.rounds_per_mode)
                error, item = None, None
                try:
                    item = next(iterator)
                    if item["record"]["mode"] != self.modes[mode_id]:
                        raise ValueError("Validation iterator mode does not match the evaluator mode")
                except Exception as caught:
                    error = caught
                self._synchronize(error, "Validation data iteration")
                padded = mode_turn * self.parallel.dp_size + self.parallel.dp_rank >= self.window_count
                # Every rank makes this decision before condition/model forwards.
                if any_rank_failed(not item["batch"]["samples"], group=self.parallel.dp_group):
                    counts[mode_id, 2] += int(padded)
                    counts[mode_id, 3] += int(not padded)
                    continue
                error, inputs = None, None
                try:
                    batch = _to_device(item["batch"], self.trainer.device)
                    encoded = self.runtime.condition_model.get_condition(**batch)
                    inputs = fixed_validation_inputs(
                        self.runtime.condition_model, encoded["samples"], item["record"]["seeds"]
                    )
                    supervised = any(mask.any().item() for mask in inputs["targets"]["loss_masks"].values())
                except Exception as caught:
                    error = caught
                self._synchronize(error, "Validation input preparation")
                with self.trainer.model_fwd_context:
                    outputs = self.runtime(**inputs)
                error = None
                try:
                    loss = sum(outputs.loss[name].float() for name in self.loss_names)
                    if not torch.isfinite(loss).item():
                        raise ValueError("Validation requires finite losses for the selected stage")
                    if not item["weight"]:
                        counts[mode_id, 2] += 1
                    else:
                        if supervised:
                            sums[mode_id] += loss.detach().reshape(())
                            counts[mode_id, 0] += 1
                        else:
                            counts[mode_id, 1] += 1
                except Exception as caught:
                    error = caught
                self._synchronize(error, "Validation loss collection")
                del inputs, outputs, batch, encoded, item
            if dist.is_initialized():
                all_reduce(sums, op="sum", group=self.parallel.dp_group)
                all_reduce(counts, op="sum", group=self.parallel.dp_group)
            metrics = {}
            for mode, total, (count, unsupervised, padded, skipped) in zip(
                self.modes, sums.cpu().tolist(), counts.cpu().tolist(), strict=True
            ):
                if count == 0:
                    raise ValueError(
                        f"Validation mode {mode} has no supervised windows ({unsupervised} unsupervised, {skipped} skipped)"
                    )
                tag = f"eval/{MODE_TAGS[mode]}"
                metrics.update(
                    {
                        f"{tag}/loss": total / count,
                        f"{tag}/count": count,
                        f"{tag}/unsupervised_count": unsupervised,
                        f"{tag}/padding_count": padded,
                        f"{tag}/skipped_count": skipped,
                    }
                )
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
