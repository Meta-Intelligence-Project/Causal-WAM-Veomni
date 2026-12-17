"""Unit tests for Causal Cosmos3 4-step ODE full-UniPC trajectory distillation."""

import pytest
import torch

from tasks.distill_causal_cosmos3 import configure_distill_args, parse_causal_cosmos3_distill_args
from tests.models.compare import eager_ops_config, ops_config_scope
from tests.models.diffusers.test_causal_cosmos3 import tiny_config
from tests.models.diffusers.test_causal_cosmos3_packing import payload_sample
from veomni.models.diffusers.causal_cosmos3.cosmos3_condition.modeling_cosmos3_condition import (
    CausalCosmos3ConditionModel,
)
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.distillation import (
    build_distill_schedule,
    prepare_trajectory_distill_batches,
)
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.fixed_step import FixedStepSampler
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.patching import patchify_video
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.unipc import FlowUniPCMultistepScheduler
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import (
    Cosmos3Model,
    Cosmos3Output,
)


def test_fixed_step_sampler_ode_recovers_linear_flow():
    schedule = build_distill_schedule(teacher_steps=20, student_steps=4, shift=5.0)
    sampler = FixedStepSampler(**schedule.fixed_step_sampler_config("ode"))
    sampler.set_timesteps(4, device="cpu")
    assert len(sampler.timesteps) == 4

    x0 = torch.tensor([1.5, -0.75, 0.25, 2.0], dtype=torch.float32)
    eps = torch.tensor([-0.5, 1.25, -1.0, 0.5], dtype=torch.float32)
    sigma0 = schedule.student_sigmas[0]
    x = (1.0 - sigma0) * x0 + sigma0 * eps
    v = eps - x0

    for t in sampler.timesteps:
        x = sampler.step(v, t, x, return_dict=False)[0]
    torch.testing.assert_close(x, x0, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="sample_type"):
        FixedStepSampler([0.9, 0.5], sample_type="invalid")


def test_distill_schedule_matches_unipc():
    schedule = build_distill_schedule(teacher_steps=20, student_steps=4, shift=5.0)
    unipc = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    unipc.set_timesteps(20, device="cpu", shift=5.0)

    assert len(schedule.teacher_sigmas) == 21
    assert schedule.substeps == 5
    assert len(schedule.student_sigmas) == 4
    torch.testing.assert_close(
        torch.tensor(schedule.teacher_sigmas, dtype=torch.float32),
        unipc.sigmas.float(),
        atol=1e-6,
        rtol=1e-6,
    )
    assert schedule.student_sigmas == tuple(schedule.teacher_sigmas[i * 5] for i in range(4))

    with pytest.raises(ValueError, match="divisible"):
        build_distill_schedule(teacher_steps=10, student_steps=4, shift=5.0)


def test_full_unipc_distill_batches_exact_chords_and_masks():
    schedule = build_distill_schedule(teacher_steps=20, student_steps=4, shift=5.0)
    condition = CausalCosmos3ConditionModel(
        device="cpu",
        payload_dtype="float32",
        seed=11,
        patch_size=2,
        attention_backend="dense",
        stage="action",
    )

    sample = payload_sample("policy")
    sample["condition_frame_indexes_action"] = [0, 1]

    eps_v = torch.randn_like(sample["video_latents"], dtype=torch.float32)
    eps_a = torch.randn_like(sample["action"], dtype=torch.float32)
    true_v = eps_v - sample["video_latents"].float()
    true_a = (eps_a - sample["action"].float()).masked_fill(~sample["action_mask"], 0)

    class ConstantVelocityTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.calls = 0

        def forward(self, **inputs):
            self.calls += 1
            v_patch = patchify_video(true_v, patch_size=2)
            video_out = torch.cat([torch.zeros_like(v_patch), v_patch], dim=0)
            return Cosmos3Output(video=video_out, action=true_a.clone())

    teacher = ConstantVelocityTeacher().eval()
    batches = prepare_trajectory_distill_batches(
        condition,
        teacher,
        [sample],
        schedule=schedule,
        epsilon_video=[eps_v],
        epsilon_action=[eps_a],
    )
    assert teacher.calls == 20
    assert len(batches) == 4

    active_cols = sample["action_mask"]
    for batch in batches:
        target_v = batch["targets"]["video"][0]
        torch.testing.assert_close(target_v[:, 1:], true_v[:, 1:], atol=1e-4, rtol=1e-4)
        assert torch.all(target_v[:, 0] == 0)

        target_a = batch["targets"]["action"][0]
        assert torch.all(target_a[:2] == 0)
        assert torch.all(target_a[:, 1] == 0)
        torch.testing.assert_close(target_a[2:, active_cols], true_a[2:, active_cols], atol=1e-4, rtol=1e-4)

    # Gold-standard invariant: stepping FixedStepSampler(ode) with the 4 chord targets
    # from pure noise reproduces the exact 20-step UniPC endpoint.
    sampler_v = FixedStepSampler(**schedule.fixed_step_sampler_config("ode"))
    sampler_a = FixedStepSampler(**schedule.fixed_step_sampler_config("ode"))
    sampler_v.set_timesteps(4, device="cpu")
    sampler_a.set_timesteps(4, device="cpu")
    z_v = eps_v.clone()
    z_a = eps_a.clone()
    for seg_idx, t in enumerate(sampler_v.timesteps):
        z_v = sampler_v.step(batches[seg_idx]["targets"]["video"][0], t, z_v, return_dict=False)[0]
        z_a = sampler_a.step(batches[seg_idx]["targets"]["action"][0], t, z_a, return_dict=False)[0]
    expected_end_v = eps_v - schedule.student_sigmas[0] * true_v
    expected_end_a = eps_a - schedule.student_sigmas[0] * true_a
    torch.testing.assert_close(z_v[:, 1:], expected_end_v[:, 1:], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(z_a[2:, active_cols], expected_end_a[2:, active_cols], atol=1e-4, rtol=1e-4)


def test_full_unipc_distill_end_to_end_tiny_models():
    schedule = build_distill_schedule(teacher_steps=8, student_steps=4, shift=5.0)
    cfg = tiny_config(
        action_interface="shared",
        action_dim=4,
        state_dim=4,
        latent_channels=2,
        train_generation_only=True,
        video_loss_weight=10.0,
        action_loss_weight=10.0,
    )
    with ops_config_scope(eager_ops_config()):
        teacher = Cosmos3Model(cfg).eval().requires_grad_(False)
        student = Cosmos3Model(cfg)
        student.load_state_dict(teacher.state_dict())
        student.freeze_model()
        student.train()

    condition = CausalCosmos3ConditionModel(
        device="cpu",
        payload_dtype="float32",
        seed=17,
        patch_size=cfg.patch_size,
        attention_backend="dense",
        stage="action",
    )
    samples = [
        payload_sample("policy"),
        payload_sample("forward_dynamics"),
    ]
    samples[0]["condition_frame_indexes_action"] = [0]

    batches = prepare_trajectory_distill_batches(condition, teacher, samples, schedule=schedule)
    assert len(batches) == 4

    for batch in batches:
        outputs = student(**batch)
        assert set(outputs.loss.keys()) == {"video_loss", "action_loss"}
        seg_loss = (outputs.loss["video_loss"] + outputs.loss["action_loss"]) / len(batches)
        assert torch.isfinite(seg_loss).item()
        seg_loss.backward()

    gen_grads = [p.grad for n, p in student.named_parameters() if p.requires_grad]
    und_grads = [p.grad for n, p in student.named_parameters() if not p.requires_grad]
    assert any(g is not None and g.abs().sum().item() > 0 for g in gen_grads)
    assert all(g is None for g in und_grads)


def test_distill_arg_parsing_and_standalone_ckpt_resolution(tmp_path):
    ckpt_dir = tmp_path / "hf_ckpt"
    ckpt_dir.mkdir()
    tok_dir = tmp_path / "text_tokenizer"
    tok_dir.mkdir()
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    teacher_dir = tmp_path / "teacher_hf"
    teacher_dir.mkdir()

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("sources: []\n", encoding="utf-8")

    args, dataset_config = parse_causal_cosmos3_distill_args(
        [
            "configs/dit/posttraining/causal_cosmos3_edge_action_frame_distill_4step.yaml",
            "--model.model_path",
            str(ckpt_dir),
            "--model.tokenizer_path",
            str(tok_dir),
            "--model.condition_model_cfg.vae_path",
            str(vae_dir),
            "--model.accelerator.dp_shard_size",
            "1",
            "--data.train_path",
            str(data_yaml),
            "--distill.teacher_model_path",
            str(teacher_dir),
        ]
    )
    args = configure_distill_args(args)

    assert args.distill.teacher_steps == 20
    assert args.distill.student_steps == 4
    assert args.distill.shift == 5.0
    assert args.distill.sample_type == "ode"
    assert args.model.model_path == str(ckpt_dir.resolve())
    assert args.model.tokenizer_path == str(tok_dir.resolve())
    assert args.model.condition_model_cfg["vae_path"] == str(vae_dir.resolve())
    assert args.model.condition_model_cfg["attention_backend"] == "npu_tnd"
    assert args.distill.teacher_model_path == str(teacher_dir.resolve())
    assert dataset_config["stage"] == "action"
    assert dataset_config["sample"]["mode"] == "joint"
    assert dataset_config["sample"]["action_prefix"]["enabled"] is True


def test_all_conditioned_pack_still_runs_teacher_forwards():
    schedule = build_distill_schedule(teacher_steps=8, student_steps=4, shift=5.0)
    condition = CausalCosmos3ConditionModel(
        device="cpu",
        payload_dtype="float32",
        seed=5,
        patch_size=2,
        attention_backend="dense",
        stage="action",
    )
    sample = payload_sample("policy")
    sample["condition_frame_indexes_vision"] = list(range(sample["video_latents"].shape[1]))
    sample["condition_frame_indexes_action"] = list(range(len(sample["action"])))

    class CountingTeacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.calls = 0

        def forward(self, **inputs):
            self.calls += 1
            return Cosmos3Output(
                video=torch.zeros_like(inputs["video_tokens"]),
                action=torch.zeros_like(inputs["action_tokens"]),
            )

    teacher = CountingTeacher().eval()
    batches = prepare_trajectory_distill_batches(condition, teacher, [sample], schedule=schedule)
    assert teacher.calls == 8
    assert len(batches) == 4
    for batch in batches:
        assert torch.all(batch["targets"]["video"][0] == 0)
        assert torch.all(batch["targets"]["action"][0] == 0)
