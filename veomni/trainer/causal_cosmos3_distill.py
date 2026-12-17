"""Causal Cosmos3 online 4-step ODE trajectory distillation trainer."""

import copy
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional

import torch
from torch.distributed.fsdp import FSDPModule

from ..arguments import ModelArguments
from ..distributed.parallel_state import use_parallel_state
from ..models.auto import build_foundation_model
from ..models.diffusers.causal_cosmos3.cosmos3_core.distillation import (
    build_distill_schedule,
    prepare_trajectory_distill_batches,
)
from ..models.model_runtime import VeOmniModelRuntime
from ..utils import helper
from .causal_cosmos3 import (
    CausalCosmos3Trainer,
    CausalCosmos3Validator,
    sample_validation_noises,
)
from .dit_trainer import VeOmniDiTArguments


logger = helper.create_logger(__name__)


@dataclass
class DistillConfig:
    """distill.* — online full-trajectory FlowUniPC distillation hyperparameters."""

    teacher_steps: int = field(
        default=20,
        metadata={"help": "Teacher FlowUniPC denoising step count (must be divisible by student_steps)."},
    )
    student_steps: int = field(
        default=4,
        metadata={"help": "Target distilled student denoising step count."},
    )
    shift: float = field(
        default=5.0,
        metadata={"help": "Flow timestep shift matching the teacher FlowUniPC inference schedule."},
    )
    sample_type: Literal["ode", "sde"] = field(
        default="ode",
        metadata={"help": "FixedStepSampler mode written into the student config.json."},
    )
    teacher_model_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional override for teacher transformer weights; defaults to model.model_path."},
    )
    teacher_precision: Literal["bfloat16", "float32"] = field(
        default="bfloat16",
        metadata={"help": "Parameter/compute precision of the frozen teacher model."},
    )

    def __post_init__(self):
        build_distill_schedule(
            teacher_steps=self.teacher_steps,
            student_steps=self.student_steps,
            shift=self.shift,
        )
        if self.sample_type not in ("ode", "sde"):
            raise ValueError("distill.sample_type must be 'ode' or 'sde'")
        if self.teacher_precision not in ("bfloat16", "float32"):
            raise ValueError("distill.teacher_precision must be 'bfloat16' or 'float32'")


@dataclass
class VeOmniCausalCosmos3DistillArguments(VeOmniDiTArguments):
    """Root config for Causal Cosmos3 trajectory distillation."""

    distill: DistillConfig = field(default_factory=DistillConfig)


class CausalCosmos3TeacherModelRuntime(VeOmniModelRuntime):
    """Frozen FSDP2-sharded Cosmos3 teacher for full-trajectory FlowUniPC unrolling.

    Follows DPOReferenceModelRuntime: disables AMP/recompute/compile/LoRA,
    loads HF weights even on student DCP resume, and owns no optimizer or
    checkpoint callbacks.
    """

    def __init__(
        self,
        args: ModelArguments,
        model_name: str = "teacher",
        *,
        train,
        teacher_model_path: Optional[str] = None,
        torch_dtype: str = "bfloat16",
    ):
        args = copy.deepcopy(args)
        if teacher_model_path is not None:
            args.model_path = teacher_model_path
        args.model_config = copy.deepcopy(args.model_config or {})
        args.model_config.pop("fixed_step_sampler_config", None)
        args.lora_config = {}
        args.accelerator.fsdp_config.mixed_precision.enable = False
        args.accelerator.gradient_checkpointing.enable = False
        args.accelerator.torch_compile.enable = False
        args.accelerator.offload_config.enable_activation = False
        args.accelerator.offload_config.enable_async_activation = False
        self.args = args
        self.model_name = model_name
        self.train_args = train
        self.model_assets = []
        self._torch_dtype = torch_dtype
        self.setup()
        with use_parallel_state(self.model_name):
            self._build_model()
            self.model.requires_grad_(False)
            self._build_parallelized_model()
            self.model.eval()

    @property
    def skip_hf_weight_load(self) -> bool:
        """A student DCP resume does not carry teacher weights; always materialize HF."""
        return False

    def _build_model(self) -> None:
        args = self.args
        logger.info_rank0(f"Build frozen Cosmos3 teacher model from {args.model_path}")
        self.model = build_foundation_model(
            config_path=args.config_path,
            weights_path=args.model_path,
            torch_dtype=self._torch_dtype,
            init_device=args.accelerator.init_device,
            ops_implementation=args.ops_implementation,
            config_kwargs=args.model_config,
        )
        self.model_config = self.model.config

    def reshard(self) -> None:
        """Return FSDP2 shards after no-grad teacher unroll to minimize peak HBM."""
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()


class CausalCosmos3DistillValidator(CausalCosmos3Validator):
    """Deterministic validation averaged across all K FlowUniPC trajectory segments."""

    def __init__(self, trainer, dataset, *, teacher_runtime, schedule):
        self.teacher_runtime = teacher_runtime
        self.schedule = schedule
        super().__init__(trainer, dataset)

    def _validation_config_extras(self):
        return {
            "distill": {
                "teacher_steps": self.schedule.teacher_steps,
                "student_steps": self.schedule.student_steps,
                "shift": self.schedule.shift,
                "teacher_model_path": self.teacher_runtime.args.model_path,
                "teacher_precision": self.teacher_runtime._torch_dtype,
            }
        }

    def _prepare_inputs(self, samples, seeds):
        videos, actions = sample_validation_noises(self.runtime.condition_model, samples, seeds)
        return {"samples": samples, "epsilon_video": videos, "epsilon_action": actions}

    def _evaluate_inputs(self, inputs):
        with use_parallel_state(self.teacher_runtime.parallel_state):
            try:
                batches = prepare_trajectory_distill_batches(
                    self.runtime.condition_model,
                    self.teacher_runtime.model,
                    inputs["samples"],
                    schedule=self.schedule,
                    epsilon_video=inputs["epsilon_video"],
                    epsilon_action=inputs["epsilon_action"],
                )
            finally:
                self.teacher_runtime.reshard()
        supervised = any(mask.any().item() for batch in batches for mask in batch["targets"]["loss_masks"].values())
        total = None
        for batch in batches:
            with self.trainer.model_fwd_context:
                outputs = self.runtime(**batch)
            seg_loss = sum(outputs.loss[name].float() for name in self.loss_names)
            total = seg_loss if total is None else total + seg_loss
        return total / len(batches), supervised


class CausalCosmos3DistillTrainer(CausalCosmos3Trainer):
    """Online K-step ODE trajectory distillation trainer using full FlowUniPC teacher unroll.

    Unrolls the frozen FSDP2 teacher across all ``teacher_steps`` via FlowUniPC,
    recording K+1 trajectory knots, and accumulates student gradients across all
    K segments per micro-batch.
    """

    def __init__(self, args: VeOmniCausalCosmos3DistillArguments, *, dataset_config, tokenize):
        self.distill_config = args.distill
        self.schedule = build_distill_schedule(
            teacher_steps=self.distill_config.teacher_steps,
            student_steps=self.distill_config.student_steps,
            shift=self.distill_config.shift,
        )
        args.model.model_config = dict(args.model.model_config or {})
        args.model.model_config["fixed_step_sampler_config"] = self.schedule.fixed_step_sampler_config(
            sample_type=self.distill_config.sample_type
        )
        self._micro_step = 0
        super().__init__(args, dataset_config=dataset_config, tokenize=tokenize)

    def _init_additional_models(self):
        args = self.base.args
        self.teacher_model = CausalCosmos3TeacherModelRuntime(
            args.model,
            model_name="teacher",
            train=args.train,
            teacher_model_path=self.distill_config.teacher_model_path,
            torch_dtype=self.distill_config.teacher_precision,
        )
        logger.info_rank0(
            f"Initialized Cosmos3 full-UniPC trajectory distillation: teacher_steps={self.schedule.teacher_steps}, "
            f"student_steps={self.schedule.student_steps}, substeps={self.schedule.substeps}, "
            f"shift={self.schedule.shift}, student_sigmas={[round(s, 4) for s in self.schedule.student_sigmas]}"
        )

    def _build_validator(self):
        return CausalCosmos3DistillValidator(
            self.base,
            self.base.validation_dataset,
            teacher_runtime=self.teacher_model,
            schedule=self.schedule,
        )

    def on_step_begin(self, micro_batches=None, **kwargs):
        self._micro_step = 0
        super().on_step_begin(micro_batches=micro_batches, **kwargs)

    def forward_backward_step(self, micro_batch: Dict[str, Any]) -> tuple:
        micro_batch = self.preforward(micro_batch)
        with torch.no_grad(), self._timed_phase("vae"):
            micro_batch = self.condition_model.get_condition(**micro_batch)

        if self._record_step_timing:
            self.base.step_timing_metrics.setdefault("timing/teacher_s", 0.0)
        with (
            torch.no_grad(),
            use_parallel_state(self.teacher_model.parallel_state),
            self._timed_phase("teacher"),
        ):
            try:
                segment_batches = prepare_trajectory_distill_batches(
                    self.condition_model,
                    self.teacher_model.model,
                    micro_batch["samples"],
                    schedule=self.schedule,
                )
            finally:
                self.teacher_model.reshard()
        del micro_batch

        num_segments = len(segment_batches)
        total_substeps = self.base.num_micro_batches * num_segments
        total_loss = torch.zeros((), device=self.base.device, dtype=torch.float32)
        total_loss_dict: Dict[str, torch.Tensor] = defaultdict(
            lambda: torch.zeros((), device=self.base.device, dtype=torch.float32)
        )

        for seg_idx, seg_batch in enumerate(segment_batches):
            global_substep = self._micro_step * num_segments + seg_idx
            sync_step = total_substeps - 1 if global_substep == total_substeps - 1 else 0
            self.base.model_reshard(sync_step, total_substeps)
            self.base._configure_hsdp_allreduce(sync_step, total_substeps)

            with (
                use_parallel_state(self.base.model.parallel_state),
                self.base.model_fwd_context,
                self._timed_phase("forward"),
            ):
                outputs = self.base.model(**seg_batch)

            loss, loss_dict = self.postforward(outputs, seg_batch)
            loss = loss / num_segments
            loss_dict = {k: v / num_segments for k, v in loss_dict.items()}

            with (
                use_parallel_state(self.base.model.parallel_state),
                self.base.model_bwd_context,
                self._timed_phase("backward"),
            ):
                loss.backward()

            total_loss = total_loss + loss.detach().float()
            for k, v in loss_dict.items():
                total_loss_dict[k] = total_loss_dict[k] + v.detach().float()
            del seg_batch, outputs, loss, loss_dict

        self._micro_step += 1
        return total_loss, dict(total_loss_dict)
