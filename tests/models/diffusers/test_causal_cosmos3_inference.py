"""Inference contracts: causality, frozen conditions, CFG and physical feedback."""

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from safetensors.torch import save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config, ops_config_scope
from tests.models.diffusers.test_causal_cosmos3 import fixed_inputs, tiny_config
from tests.models.diffusers.test_causal_cosmos3_packing import payload_sample
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.causal_cosmos3.readers.observation import InitialObservation, make_sample, validate_feedback
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.fixed_step import FixedStepSampler
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.patching import patchify_video
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.unipc import FlowUniPCMultistepScheduler
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import Cosmos3Model
from veomni.models.diffusers.causal_cosmos3.inference import (
    CausalCosmos3Pipeline,
    load_trained_model,
    rollout,
    sample_block,
    teacher_forcing,
)
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class ConstantVelocity(torch.nn.Module):
    def __init__(self, cfg=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(patch_size=2)
        self.cfg = cfg
        self.times = []

    def forward(self, **inputs):
        self.times.append((inputs["video_timesteps"].clone(), inputs["action_timesteps"].clone()))
        value = float(inputs["input_ids"][0]) if self.cfg else 1.0
        return SimpleNamespace(
            video=torch.full_like(inputs["video_tokens"], value),
            action=torch.full_like(inputs["action_tokens"], value),
        )


@pytest.mark.parametrize("task", ["policy", "fd", "id"])
@pytest.mark.parametrize("steps", [1, 2, 5])
@pytest.mark.parametrize("fixed_step", [None, dict(t_list=[0.999, 0.5])])
def test_sampling_freezes_other_blocks_conditions_and_invalid_channels(task, steps, fixed_step):
    sample = payload_sample(task, actions=64)
    model = ConstantVelocity()
    noise = {"video": torch.ones_like(sample["video_latents"]) * 3, "action": torch.ones_like(sample["action"]) * 4}
    before = copy.deepcopy(sample)
    rng = torch.get_rng_state()
    generated = sample_block(model, sample, 0, steps=steps, initial_noise=noise, fixed_step_sampler_config=fixed_step)
    torch.testing.assert_close(generated["video_latents"][:, 0], sample["video_latents"][:, 0], atol=0, rtol=0)
    torch.testing.assert_close(generated["video_latents"][:, 3:], sample["video_latents"][:, 3:], atol=0, rtol=0)
    assert not generated["action"][:, 1].any()
    torch.testing.assert_close(
        generated["action"][32:], sample["action"][32:].masked_fill(~sample["action_mask"], 0), atol=0, rtol=0
    )
    if task == "id":
        torch.testing.assert_close(generated["video_latents"], sample["video_latents"], atol=0, rtol=0)
    elif fixed_step is None:
        # Reference UniPC schedule starts at sigma=0.999; constant flow integrates exactly.
        torch.testing.assert_close(
            generated["video_latents"][:, 1:3], noise["video"][:, 1:3] - 0.999, atol=2e-5, rtol=0
        )
    if task == "fd":
        torch.testing.assert_close(
            generated["action"], sample["action"].masked_fill(~sample["action_mask"], 0), atol=0, rtol=0
        )
    elif fixed_step is None:
        torch.testing.assert_close(generated["action"][:32, 0], noise["action"][:32, 0] - 0.999, atol=2e-5, rtol=0)
    assert torch.equal(torch.get_rng_state(), rng)
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, before[key], atol=0, rtol=0)
    for video_times, action_times in model.times:
        assert video_times.dtype == action_times.dtype == torch.float32
        # Both modalities use the same active block time, with zero for fixed positions.
        if task == "id":
            assert not video_times.any() and action_times.any()
        elif task == "fd":
            assert not action_times.any() and video_times.any()
        else:
            assert set(action_times.unique().tolist()) == set(video_times.unique().tolist())


@pytest.mark.parametrize("interval,expected", [(None, [800, 500, 200]), ([200, 800], [500]), ([900, 1001], [])])
def test_cfg_interval_uses_strict_model_time_bounds_and_skips_unconditional(interval, expected):
    sample = payload_sample("policy", actions=32)
    calls = []

    class RecordedVelocity(ConstantVelocity):
        def forward(self, **inputs):
            calls.append((int(inputs["input_ids"][0]), float(inputs["video_timesteps"].max())))
            return super().forward(**inputs)

    sample["text_token_ids"] = torch.tensor([2, 3])
    model = RecordedVelocity(cfg=True)
    sample_block(
        model,
        sample,
        0,
        guidance=3,
        guidance_interval=interval,
        negative_text_ids=torch.tensor([1]),
        fixed_step_sampler_config=dict(t_list=[0.8, 0.5, 0.2]),
    )
    assert [time for branch, time in calls if branch == 2] == [800, 500, 200]
    assert [time for branch, time in calls if branch == 1] == expected


@pytest.mark.parametrize("guidance", [0.5, 1.0, 3.0])
def test_cfg_norm_caps_per_modality_active_norm_without_amplification_or_discontinuity(guidance):
    sample = payload_sample("policy", actions=32)
    sample["text_token_ids"] = torch.tensor([2, 3])

    class ModalityVelocity(ConstantVelocity):
        def forward(self, **inputs):
            conditional = int(inputs["input_ids"][0]) == 2
            return SimpleNamespace(
                video=torch.full_like(inputs["video_tokens"], 2.0 if conditional else 1.0),
                action=torch.full_like(inputs["action_tokens"], 5.0 if conditional else 1.0),
            )

    noise = {"video": torch.zeros_like(sample["video_latents"]), "action": torch.zeros_like(sample["action"])}
    generated = sample_block(
        ModalityVelocity(),
        sample,
        0,
        guidance=guidance,
        normalize_cfg=True,
        negative_text_ids=torch.tensor([1]),
        initial_noise=noise,
        fixed_step_sampler_config=dict(t_list=[0.5]),
    )
    v, a = 1 + guidance, 1 + guidance * 4
    scale_v = min(1.0, 2.0 / abs(v))
    scale_a = min(1.0, 5.0 / abs(a))
    torch.testing.assert_close(
        generated["video_latents"][:, 1:], torch.full_like(noise["video"][:, 1:], -0.5 * v * scale_v)
    )
    torch.testing.assert_close(generated["action"][:, 0], torch.full_like(noise["action"][:, 0], -0.5 * a * scale_a))
    assert not generated["action"][:, 1].any()

    # Continuity across video_guidance == action_guidance vs perturbed action_guidance.
    if guidance == 3.0:
        perturbed = sample_block(
            ModalityVelocity(),
            sample,
            0,
            video_guidance=3.0,
            action_guidance=3.0 + 1e-6,
            normalize_cfg=True,
            negative_text_ids=torch.tensor([1]),
            initial_noise=noise,
            fixed_step_sampler_config=dict(t_list=[0.5]),
        )
        torch.testing.assert_close(perturbed["video_latents"], generated["video_latents"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(perturbed["action"], generated["action"], atol=1e-5, rtol=1e-5)


def test_fixed_step_sde_matches_two_step_solution_without_consuming_global_rng():
    sigmas = [1.0, 0.5]
    sampler = FixedStepSampler(sigmas)
    sampler.set_timesteps(97, device="cpu", shift=7)
    assert sigmas == [1.0, 0.5]
    assert sampler.timesteps.tolist() == [1000, 500]
    initial = torch.tensor([10, 20], dtype=torch.bfloat16)
    generator = torch.Generator().manual_seed(123)
    fresh_noise = torch.randn(2, generator=torch.Generator().manual_seed(123))
    rng = torch.get_rng_state()
    state = sampler.step(torch.full_like(initial, 2), sampler.timesteps[0], initial, generator=generator)[0]
    generator_after_noise = generator.get_state().clone()
    state = sampler.step(
        torch.full_like(state, 2), sampler.timesteps[1], state, generator=generator, return_dict=True
    ).prev_sample
    torch.testing.assert_close(state, 0.5 * initial.float() - 2 + 0.5 * fresh_noise, atol=1e-6, rtol=0)
    assert state.dtype == torch.float32
    assert torch.equal(generator.get_state(), generator_after_noise)
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("sigmas", [[], [0], [float("nan")], [1.1], [0.5, 0.8], [1, 0.5, 0.5]])
def test_fixed_step_rejects_invalid_sigma_schedule(sigmas):
    with pytest.raises(ValueError, match="t_list"):
        FixedStepSampler(sigmas)


@pytest.mark.parametrize("override", [False, True])
def test_pipeline_inherits_distilled_schedule_and_records_effective_guidance(override):
    _, processor, source = feedback_fixture()
    model = ConstantVelocity()
    model.config.fixed_step_sampler_config = dict(t_list=[0.999, 0.5], sample_type="sde")
    options = dict(guidance=3, guidance_interval=[200, 800], normalize_cfg=True, fixed_step_sampler_config=None)
    if override:
        options["fixed_step_sampler_config"] = dict(t_list=[0.75], sample_type="sde")
    config = dict(source=source, sampling=options)
    pipe = CausalCosmos3Pipeline(model, None, processor, lambda text: [1, 2], config)
    expected = options["fixed_step_sampler_config"] if override else model.config.fixed_step_sampler_config
    assert pipe.sampling_options["fixed_step_sampler_config"] == expected
    assert pipe.config["sampling"]["fixed_step_sampler_config"] == expected
    assert pipe.sampling_options["guidance"] == pipe.config["sampling"]["guidance"] == 1
    assert pipe.sampling_options["guidance_interval"] == [200, 800]
    assert pipe.sampling_options["normalize_cfg"]
    assert config["sampling"]["guidance"] == 3


@pytest.mark.parametrize("normalize", [False, True])
def test_cli_forwards_sampling_extensions_and_exports_resolved_config(tmp_path, monkeypatch, normalize):
    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    _, processor, source = feedback_fixture()
    path = tmp_path / "inference.yaml"
    path.write_text(
        yaml.safe_dump(dict(device="mock_device", source=source, sampling=dict(normalize_cfg=not normalize)))
    )
    saved = {}
    devices = []

    def build(checkpoint, config):
        pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, lambda text: [1, 2], config)
        pipe.last_input_identity = {}
        pipe.loading_report = {}
        pipe.rollout = lambda **kwargs: SimpleNamespace(
            semantics="test", actions=torch.zeros(3, 55), video=torch.zeros(3, 1, 32, 32)
        )
        return pipe

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=devices.append), raising=False)
    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(build))
    monkeypatch.setattr(inference, "save_result", lambda result, output, **kwargs: saved.update(kwargs["config"]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "inference",
            "--config",
            str(path),
            "--checkpoint",
            "unused",
            "--mode",
            "rollout",
            "--dataset",
            "unused",
            "--max-actions",
            "3",
            "--guidance",
            "3",
            "--guidance-interval",
            "200",
            "800",
            "--normalize-cfg" if normalize else "--no-normalize-cfg",
            "--fixed-step-sigmas",
            "0.999",
            "0.5",
            "--output",
            str(tmp_path / "result"),
        ],
    )
    cli.main()
    assert devices == ["mock_device"]
    assert saved["sampling"]["guidance"] == 1
    assert saved["sampling"]["guidance_interval"] == [200, 800]
    assert saved["sampling"]["normalize_cfg"] is normalize
    assert saved["sampling"]["fixed_step_sampler_config"] == dict(t_list=[0.999, 0.5], sample_type="sde")


def test_cfg_changes_only_active_prediction_and_repeats_with_fixed_noise():
    sample = payload_sample("policy", actions=32)
    sample["text_token_ids"] = torch.tensor([2, 3])
    sample["token_length"] = sum(
        (
            len(sample["text_token_ids"]),
            2 * len(patchify_video(sample["video_latents"], 2)),
            len(sample["action"]),
            len(sample["states"]),
        )
    )
    model = ConstantVelocity(cfg=True)
    noise = {"video": torch.zeros_like(sample["video_latents"]), "action": torch.zeros_like(sample["action"])}
    actual = sample_block(
        model, sample, 0, steps=4, guidance=3, negative_text_ids=torch.tensor([1]), initial_noise=noise
    )
    torch.testing.assert_close(
        actual["action"][:, 0], torch.full_like(actual["action"][:, 0], -4 * 0.999), atol=3e-5, rtol=0
    )
    first = sample_block(model, sample, 0, steps=3, seed=17)
    torch.randn(97)
    second = sample_block(model, sample, 0, steps=3, seed=17)
    torch.testing.assert_close(first["video_latents"], second["video_latents"], atol=0, rtol=0)
    torch.testing.assert_close(first["action"], second["action"], atol=0, rtol=0)


def test_real_model_cannot_read_current_clean_targets_or_future_ground_truth():
    sample = payload_sample("policy", actions=64)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config()).eval()
    noise = {"video": torch.randn_like(sample["video_latents"]), "action": torch.randn_like(sample["action"])}
    first = sample_block(model, sample, 0, steps=2, initial_noise=noise)
    changed = copy.deepcopy(sample)
    changed["video_latents"][:, 1:] += 500
    changed["action"] += 500
    changed["states"][1:] += 500
    second = sample_block(model, changed, 0, steps=2, initial_noise=noise)
    torch.testing.assert_close(first["video_latents"][:, 1:3], second["video_latents"][:, 1:3], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(first["action"][:32], second["action"][:32], atol=1e-6, rtol=1e-6)


def test_complete_checkpoint_loads_and_missing_action_or_state_fails(tmp_path):
    config = tiny_config(
        action_dim=55, state_dim=55, fixed_step_sampler_config=dict(t_list=[0.999, 0.5], sample_type="sde")
    )
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    config.save_pretrained(tmp_path)
    state = model.state_dict()
    save_file(state, tmp_path / "model.safetensors")
    restored = load_trained_model(tmp_path, dtype=torch.float32)
    assert restored.weight_loading_report["mode"] == "complete"
    assert restored.config.fixed_step_sampler_config == config.fixed_step_sampler_config
    for key, value in state.items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    for key in ("state_proj_in.weight", "action_proj_out.weight"):
        broken = {name: value for name, value in state.items() if name != key}
        save_file(broken, tmp_path / "model.safetensors")
        with pytest.raises(ValueError, match="Missing Cosmos3 weights"):
            load_trained_model(tmp_path, dtype=torch.float32)


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires NPU")
def test_inference_preserves_training_ops_on_npu(tmp_path):
    root = Path(__file__).parents[3]
    training_ops = yaml.safe_load((root / "configs/dit/causal_cosmos3_edge_action.yaml").read_text())["model"][
        "ops_implementation"
    ]
    inference_ops = yaml.safe_load((root / "configs/infer/causal_cosmos3.yaml").read_text())["ops_implementation"]
    config = tiny_config(
        action_dim=55,
        state_dim=55,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        mrope_section=[16, 8, 8],
    )
    with ops_config_scope(OpsImplementationConfig(**training_ops)):
        trained = Cosmos3Model(config).to(device="npu", dtype=torch.bfloat16).train()
    config.save_pretrained(tmp_path)
    save_file(
        {key: value.cpu().contiguous() for key, value in trained.state_dict().items()}, tmp_path / "model.safetensors"
    )
    restored = load_trained_model(tmp_path, device="npu", dtype=torch.bfloat16, ops_implementation=inference_ops)
    inputs = fixed_inputs(device="npu", dtype=torch.bfloat16)
    for key in ("action_tokens", "state_tokens", "action_mask", "state_mask"):
        inputs[key] = torch.nn.functional.pad(inputs[key], (0, 51))
    with torch.no_grad(), torch.autocast("npu", dtype=torch.bfloat16):
        expected = trained(**inputs, attention_backend="npu_tnd")
        actual = restored(**inputs, attention_backend="npu_tnd")
    torch.testing.assert_close(actual.video, expected.video, atol=0, rtol=0)
    torch.testing.assert_close(actual.action, expected.action, atol=0, rtol=0)


def feedback_fixture(horizon=67):
    mask = torch.zeros(55, dtype=torch.bool)
    mask[0] = True
    stats = {name: dict(low=[-100.0] * 55, high=[100.0] * 55, valid=mask.tolist()) for name in ("state", "action")}
    processor = ActionProcessor(stats)
    source = dict(
        name="test",
        viewpoint="ego_view",
        position_unit="mm",
        gripper_unit="m",
        columns=dict(
            state="action_unified",
            target="action_unified",
            state_mask="mask_action",
            target_mask="mask_action",
            target_offset=1,
        ),
    )
    state = torch.zeros(55)
    state[0] = 2
    initial = InitialObservation(
        torch.ones(3, 1, 32, 32, dtype=torch.uint8) * 10, state, mask, mask.clone(), "move", 30.0, horizon, 0.0, {}
    )
    return initial, processor, source


@pytest.mark.parametrize("mapped_source", [False, True])
@pytest.mark.parametrize("history,horizon", [(1, 67), (3, 131), (4, 131)])
def test_rollout_uses_generated_latents_and_final_valid_absolute_action(monkeypatch, mapped_source, history, horizon):
    import veomni.models.diffusers.causal_cosmos3.inference as inference_module

    initial, processor, source = feedback_fixture()
    initial.horizon = horizon
    if mapped_source:
        processor.state_mapping = processor.action_mapping = [1, 0] + list(range(2, 55))
    encode_calls, decode_calls, block_samples = [], [], []

    class VAE:
        def encode_pack(self, samples):
            sample = samples[0]
            encode_calls.append(sample["video"].clone())
            return [{**sample, "video_latents": torch.full((2, 1 + (sample["video"].shape[1] - 1) // 4, 2, 2), 10.0)}]

        def decode(self, latents):
            decode_calls.append(latents.clone())
            total_frames = 1 + (latents.shape[1] - 1) * 4
            out = torch.zeros(3, total_frames, 32, 32, dtype=torch.uint8)
            out[:, 0] = 99  # rollout preserves the exact initial observation frame rather than VAE frame 0
            for idx in range((latents.shape[1] - 1) // 2):
                out[:, 1 + 8 * idx : 1 + 8 * (idx + 1)] = 50 + 30 * idx
            return out

    def controlled(model, sample, block, **kwargs):
        block_samples.append(copy.deepcopy(sample))
        action = torch.zeros_like(sample["action"])
        action[-32:, 0] = torch.arange(1, 33) / 100
        latents = sample["video_latents"].clone()
        latents[:, -2:] = float(len(block_samples))
        return dict(video_latents=latents, action=action, seeds={"video": 1, "action": 2})

    monkeypatch.setattr(inference_module, "sample_block", controlled)
    dummy = ConstantVelocity()
    pipe = CausalCosmos3Pipeline(
        dummy, VAE(), processor, lambda prompt: [1, 2], dict(source=source, sampling=dict(history=history))
    )
    result = rollout(pipe, initial)
    count, context_limit = (horizon + 31) // 32, (history + 1) // 2
    contexts = [min(i, context_limit) for i in range(count)]
    # Exactly one single-frame VAE encode upfront and one causal VAE decode at the end.
    assert len(encode_calls) == 1 and torch.equal(encode_calls[0], initial.image)
    assert len(decode_calls) == 1 and decode_calls[0].shape == (2, 1 + 2 * count, 2, 2)
    assert result.semantics == "model_only_open_loop_action_as_state_latent_feedback"
    assert result.actions.shape == (horizon, 55)
    assert result.video.shape == (3, 1 + horizon // 4, 32, 32)
    torch.testing.assert_close(result.video[:, :1], initial.image)
    assert [record["anchor"][0] for record in result.blocks] == pytest.approx([2 + 32 * i for i in range(count)])
    assert [record["feedback_state"][0] for record in result.blocks] == pytest.approx(
        [2 + min(32 * (i + 1), horizon) for i in range(count)]
    )
    assert [record["context_blocks"] for record in result.blocks] == contexts
    assert [record["history_blocks"] for record in result.blocks] == [min(history, 1 + 2 * c) for c in contexts]
    assert [record["history_latent_frames"] for record in result.blocks] == [
        1 + 2 * min(i + 1, context_limit) for i in range(count)
    ]
    assert [record["history_pixel_frames"] for record in result.blocks] == [
        1 + 8 * min(i + 1, context_limit) for i in range(count)
    ]
    expected_latents = torch.full((2, 1, 2, 2), 10.0)
    for index, sample in enumerate(block_samples):
        assert "video" not in sample
        torch.testing.assert_close(sample["video_latents"][:, :-2], expected_latents[:, -(1 + 2 * context_limit) :])
        assert sample["video_latents"][:, -2:].eq(0).all()
        assert sample["history_blocks"] == history
        expected_latents = torch.cat((expected_latents, torch.full((2, 2, 2, 2), float(index + 1))), dim=1)
    torch.testing.assert_close(decode_calls[0], expected_latents)
    assert float(result.action_timestamps[-1]) == pytest.approx(horizon / 30)
    assert float(result.video_timestamps[-1]) == pytest.approx((horizon // 4) * 4 / 30)
    assert result.blocks[-1]["valid_steps"] == 3
    assert result.blocks[-1]["padded_action_steps"] == 29
    assert result.blocks[-1]["temporal_padding_frames"] == 8
    assert result.blocks[-1]["latent_shape"] == [2, 1 + 2 * (context_limit + 1), 2, 2]
    assert (processor.state_mapping is not None) == mapped_source


@pytest.mark.parametrize("task", ["forward_dynamics", "inverse_dynamics", "policy"])
def test_teacher_forcing_uses_measured_next_block_history_and_state(monkeypatch, task):
    import veomni.models.diffusers.causal_cosmos3.inference as inference_module

    initial, processor, source = feedback_fixture()
    states = torch.zeros(65, 55)
    states[:32, 0], states[32:, 0] = 2, 70
    raw = dict(
        video=torch.full((3, 17, 32, 32), 10, dtype=torch.uint8),
        state=states,
        action=states[1:].clone(),
        state_mask=initial.state_mask,
        action_mask=initial.action_mask,
        real_action_steps=64,
        timestamps=torch.arange(65) / 30,
    )
    sample = make_sample(
        raw,
        source=source,
        processor=processor,
        geometry=Geometry(),
        tokenize=lambda prompt: [1],
        caption="move",
        fps=30,
        task=task,
        history=1,
    )
    sample["ground_truth_actions"] = raw["action"].clone()
    original = copy.deepcopy(sample)
    seen = []

    class VAE:
        def encode_pack(self, samples):
            return [{**samples[0], "video_latents": torch.full((2, 5, 2, 2), 0.5)}]

        def decode(self, latents):
            return torch.full((3, 17, 32, 32), 99, dtype=torch.uint8)

    def controlled(model, encoded, block, **kwargs):
        seen.append(block)
        torch.testing.assert_close(encoded["states"], original["states"], atol=0, rtol=0)
        assert encoded["video_latents"].eq(0.5).all()
        return dict(video_latents=encoded["video_latents"] + 1, action=torch.ones(64, 55), seeds={})

    monkeypatch.setattr(inference_module, "sample_block", controlled)
    pipe = CausalCosmos3Pipeline(
        ConstantVelocity(), VAE(), processor, lambda prompt: [1], dict(source=source, sampling=dict(history=1))
    )
    result = teacher_forcing(pipe, sample)
    assert seen == [0, 1]
    assert [record["anchor"][0] for record in result.blocks] == [2, 70]
    assert all(record["padded_action_steps"] == record["temporal_padding_frames"] == 0 for record in result.blocks)
    assert result.actions[31, 0] == 102 and result.actions[32, 0] == 170
    torch.testing.assert_close(result.ground_truth_actions, raw["action"], atol=0, rtol=0)


@pytest.mark.parametrize("units", [None, ("m", "source_native"), ("custom_position", "custom_gripper")])
def test_feedback_does_not_require_or_interpret_unit_labels(units):
    initial, processor, source = feedback_fixture()
    source.pop("position_unit")
    source.pop("gripper_unit")
    if units is not None:
        source["position_unit"], source["gripper_unit"] = units
    before = initial.state.clone()
    validate_feedback(source, processor, Geometry(), initial.state_mask, initial.action_mask)
    torch.testing.assert_close(initial.state, before, atol=0, rtol=0)


@pytest.mark.parametrize("change", ["offset", "field", "mask", "mapping"])
def test_invalid_feedback_contract_is_rejected(change):
    initial, processor, source = feedback_fixture()
    pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, lambda text: [1], dict(source=source))
    if change == "offset":
        source["columns"]["target_offset"] = 0
    if change == "field":
        source["columns"]["state"] = "state_unified"
    if change == "mask":
        initial.action_mask[1] = True
    if change == "mapping":
        processor.action_mapping = [1, 0] + list(range(2, 55))
    with pytest.raises(ValueError):
        validate_feedback(source, processor, pipe.geometry, initial.state_mask, initial.action_mask)


def test_unipc_preserves_constant_velocity_solution_and_schedule():
    for steps in (1, 2, 8):
        scheduler = FlowUniPCMultistepScheduler()
        scheduler.set_timesteps(steps, device="cpu", shift=1.0)
        state = torch.ones(1, 9)
        for time in scheduler.timesteps:
            state = scheduler.step(torch.ones(9), time, state, return_dict=False)[0]
        torch.testing.assert_close(state, torch.ones_like(state) * 0.001, atol=2e-5, rtol=0)


@pytest.mark.parametrize("fail", [False, True])
def test_vae_decode_inverts_normalization_quantizes_and_clears_cache(fail):
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.vae import Cosmos3VideoVAE

    class Decoder(torch.nn.Module):
        dtype = torch.float32
        config = SimpleNamespace(z_dim=2)
        cleared = 0

        def decode(self, value):
            torch.testing.assert_close(value, torch.full_like(value, 0.2))
            if fail:
                raise OSError("decode failed")
            return SimpleNamespace(sample=value[:, :1].expand(-1, 3, -1, -1, -1))

        def clear_cache(self):
            self.cleared += 1

    vae = Cosmos3VideoVAE.__new__(Cosmos3VideoVAE)
    torch.nn.Module.__init__(vae)
    vae.vae = Decoder()
    vae.register_buffer("latent_mean", torch.full((1, 2, 1, 1, 1), 0.2))
    vae.register_buffer("latent_inv_std", torch.full((1, 2, 1, 1, 1), 0.5))
    if fail:
        with pytest.raises(OSError, match="decode failed"):
            vae.decode(torch.zeros(2, 3, 2, 2))
    else:
        pixels = vae.decode(torch.zeros(2, 3, 2, 2))
        assert pixels.dtype == torch.uint8 and pixels.shape == (3, 3, 2, 2)
        assert pixels.eq(153).all()
    assert vae.vae.cleared == 1


def test_real_cfg_uses_distinct_text_without_changing_known_first_frame():
    sample = payload_sample("policy", actions=32)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config()).eval()
    noise = dict(video=torch.randn_like(sample["video_latents"]), action=torch.randn_like(sample["action"]))
    plain = sample_block(model, sample, 0, steps=2, initial_noise=noise)
    guided = sample_block(
        model, sample, 0, steps=2, initial_noise=noise, guidance=2, negative_text_ids=torch.tensor([0])
    )
    assert torch.isfinite(guided["action"]).all()
    assert not torch.equal(plain["action"], guided["action"])
    torch.testing.assert_close(guided["video_latents"][:, 0], sample["video_latents"][:, 0], atol=0, rtol=0)


def test_one_frame_output_records_exact_fps_timestamps_and_physical_actions(tmp_path):
    import json

    import av
    import numpy as np

    from veomni.models.diffusers.causal_cosmos3.inference import InferenceResult, save_result

    initial, _, _ = feedback_fixture(horizon=3)
    actions = torch.zeros(3, 55)
    actions[:, 0] = torch.tensor([2.0, 3.0, 4.0])
    result = InferenceResult(
        torch.zeros(3, 1, 32, 32, dtype=torch.uint8),
        actions,
        initial.action_mask,
        12 + torch.arange(1, 4, dtype=torch.float64) / 25,
        torch.tensor([12.0], dtype=torch.float64),
        "model_only_open_loop",
        [dict(valid_steps=3, seconds=0.2)],
        video_fps=6.25,
        identity=dict(preprocessing=dict(canvas=[32, 32])),
    )
    output = save_result(
        result,
        tmp_path / "result",
        config=dict(source=dict(position_unit="mm")),
        checkpoint=tmp_path / "ckpt",
        identity={},
    )
    with av.open(str(output / "generated.mp4")) as container:
        assert float(container.streams.video[0].average_rate) == 6.25
        assert len(list(container.decode(video=0))) == 1
    with np.load(output / "actions.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["actions"], actions.numpy())
        np.testing.assert_array_equal(stored["action_timestamps"], result.action_timestamps.numpy())
        assert stored["actions"].shape[0] == 3
    run = json.loads((output / "run.json").read_text())
    assert run["video_fps"] == 6.25 and run["valid_actions"] == 3
    assert run["identity"]["preprocessing"]["canvas"] == [32, 32]
    assert (output / "actions.svg").stat().st_size > 0
    with pytest.raises(FileExistsError):
        save_result(result, output, config={}, checkpoint=tmp_path / "ckpt", identity={})


def test_cfg_default_off_and_explicit_cli_toggle_with_structured_negative_prompt(tmp_path, monkeypatch):
    import json

    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    initial, processor, source = feedback_fixture(horizon=32)
    raw = dict(
        video=torch.full((3, 9, 32, 32), 10, dtype=torch.uint8),
        state=torch.zeros(33, 55),
        action=torch.zeros(32, 55),
        state_mask=initial.state_mask,
        action_mask=initial.action_mask,
        real_action_steps=32,
    )
    tokenized_prompts = []

    def tracking_tokenize(text):
        tokenized_prompts.append(text)
        parsed = json.loads(text)
        return [2, 3] if parsed["actions"] else [1]

    sample = make_sample(
        raw,
        source=source,
        processor=processor,
        geometry=Geometry(),
        tokenize=tracking_tokenize,
        caption="pick up cup",
        fps=30.0,
        task="policy",
        history=1,
    )
    sample["video_latents"] = torch.zeros(2, 3, 2, 2)

    class ModalityVelocity(ConstantVelocity):
        def __init__(self):
            super().__init__()
            self.branches = []

        def forward(self, **inputs):
            branch = int(inputs["input_ids"][0])
            self.branches.append(branch)
            return SimpleNamespace(
                video=torch.full_like(inputs["video_tokens"], 2.0 if branch == 2 else 1.0),
                action=torch.full_like(inputs["action_tokens"], 3.0 if branch == 2 else 1.0),
            )

    # 1) Default pipeline state: CFG is OFF (cfg=1) even if guidance/action_guidance > 1 in config.
    off_cfg = dict(
        source=source,
        sampling=dict(enable_cfg=False, guidance=3.0, action_guidance=1.5, normalize_cfg=True, steps=1),
    )
    off_model = ModalityVelocity()
    off_pipe = CausalCosmos3Pipeline(off_model, None, processor, tracking_tokenize, off_cfg)
    assert off_pipe.sampling_options["enable_cfg"] is False
    assert off_pipe.sampling_options["guidance"] == 1.0
    assert off_pipe.sampling_options["video_guidance"] == 1.0
    assert off_pipe.sampling_options["action_guidance"] == 1.0
    noise = {"video": torch.zeros_like(sample["video_latents"]), "action": torch.zeros_like(sample["action"])}
    sample_block(off_model, sample, 0, initial_noise=noise, **off_pipe.sampling_options)
    assert off_model.branches == [2]  # Single forward pass, no negative branch.

    # 2) Explicit enable_cfg=True: builds training-aligned unconditional JSON and applies split video/action scales.
    on_cfg = dict(
        source=source,
        sampling=dict(
            enable_cfg=True,
            guidance=3.0,
            action_guidance=1.5,
            normalize_cfg=False,
            fixed_step_sampler_config=dict(t_list=[0.5]),
        ),
    )
    on_model = ModalityVelocity()
    on_pipe = CausalCosmos3Pipeline(on_model, None, processor, tracking_tokenize, on_cfg)
    assert on_pipe.sampling_options["enable_cfg"] is True
    assert on_pipe.sampling_options["video_guidance"] == 3.0
    assert on_pipe.sampling_options["action_guidance"] == 1.5
    tokenized_prompts.clear()
    guided = sample_block(on_model, sample, 0, initial_noise=noise, **on_pipe.sampling_options)
    assert on_model.branches == [2, 1]
    assert len(tokenized_prompts) == 1
    neg_json = json.loads(tokenized_prompts[0])
    pos_json = json.loads(sample["prompt"])
    assert neg_json["actions"] == []
    for key in ("cinematography", "fps", "resolution", "aspect_ratio"):
        assert neg_json[key] == pos_json[key]
    # video velocity = 1 + 3 * (2 - 1) = 4 -> -0.5 * 4 = -2.0; action velocity = 1 + 1.5 * (3 - 1) = 4 -> -2.0
    torch.testing.assert_close(guided["video_latents"][:, 1:], torch.full_like(noise["video"][:, 1:], -2.0))
    torch.testing.assert_close(guided["action"][:, 0], torch.full_like(noise["action"][:, 0], -2.0))

    # 3) CLI --cfg / --no-cfg toggle on infer_causal_cosmos3.yaml.
    yaml_path = tmp_path / "infer.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            dict(
                device="mock_device",
                source=source,
                sampling=dict(enable_cfg=False, guidance=3.0, action_guidance=1.5, guidance_interval=[250, 1000]),
            )
        )
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None), raising=False)
    resolved = []

    def fake_build(checkpoint, cfg):
        pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, tracking_tokenize, cfg)
        pipe.last_input_identity = {}
        pipe.loading_report = {}
        pipe.rollout = lambda **kwargs: SimpleNamespace(
            semantics="test", actions=torch.zeros(3, 55), video=torch.zeros(3, 1, 32, 32)
        )
        return pipe

    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(fake_build))
    monkeypatch.setattr(inference, "save_result", lambda result, output, **kwargs: resolved.append(kwargs["config"]))
    base_argv = [
        "inference",
        "--config",
        str(yaml_path),
        "--checkpoint",
        "unused",
        "--mode",
        "rollout",
        "--dataset",
        "unused",
        "--max-actions",
        "3",
    ]
    for idx, extra in enumerate(([], ["--cfg"], ["--cfg", "--no-cfg"])):
        monkeypatch.setattr(sys, "argv", [*base_argv, *extra, "--output", str(tmp_path / f"out_{idx}")])
        cli.main()
    assert resolved[0]["sampling"]["enable_cfg"] is False and resolved[0]["sampling"]["guidance"] == 1.0
    assert resolved[1]["sampling"]["enable_cfg"] is True and resolved[1]["sampling"]["video_guidance"] == 3.0
    assert resolved[1]["sampling"]["action_guidance"] == 1.5
    assert resolved[2]["sampling"]["enable_cfg"] is False and resolved[2]["sampling"]["action_guidance"] == 1.0


def test_inference_txt_steering_inherits_checkpoint_and_supports_runtime_override(tmp_path, monkeypatch):
    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    sample = payload_sample("policy", actions=32)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(enable_txt_steering=False, txt_steering_scale=1.5)).eval()
    noise = {"video": torch.randn_like(sample["video_latents"]), "action": torch.randn_like(sample["action"])}
    off_out = sample_block(model, sample, 0, steps=2, initial_noise=noise)
    observed_during_forward = []
    handle = model.register_forward_pre_hook(
        lambda mod, _args: observed_during_forward.append(
            (mod.config.enable_txt_steering, mod.config.txt_steering_method, mod.config.txt_steering_scale)
        )
    )
    try:
        on_out = sample_block(
            model, sample, 0, steps=2, initial_noise=noise, enable_txt_steering=True, txt_steering_scale=1.6
        )
        add_out = sample_block(
            model,
            sample,
            0,
            steps=2,
            initial_noise=noise,
            enable_txt_steering=True,
            txt_steering_method="addition",
            txt_steering_scale=1.6,
        )
    finally:
        handle.remove()
    # Runtime override is passed via forward kwargs without ever mutating shared model.config.
    assert observed_during_forward and all(
        state == (False, "multiplication", 1.5) for state in observed_during_forward
    )
    assert (
        model.config.enable_txt_steering is False
        and model.config.txt_steering_method == "multiplication"
        and model.config.txt_steering_scale == 1.5
    )
    assert (on_out["video_latents"][:, 1:3] - off_out["video_latents"][:, 1:3]).abs().max() > 1e-4
    assert (add_out["video_latents"][:, 1:3] - off_out["video_latents"][:, 1:3]).abs().max() > 1e-4
    assert (add_out["action"][:4] - on_out["action"][:4]).abs().max() > 1e-5
    with pytest.raises(ValueError, match="txt_steering_method"):
        sample_block(model, sample, 0, steps=1, initial_noise=noise, txt_steering_method="invalid")

    # Real make_sample attaches command-only text_steering_mask and clears it on the unconditional CFG pass.
    initial, processor, source = feedback_fixture()

    def byte_tokenize(text):
        return [1] + list(text.encode()) + [2]

    real_sample, _ = inference.rollout_sample(
        initial,
        initial.state,
        torch.zeros(2, 1, 2, 2),
        source=source,
        processor=processor,
        geometry=Geometry(),
        tokenize=byte_tokenize,
        history_blocks=1,
        valid=32,
    )
    steered_text = bytes(real_sample["text_token_ids"][real_sample["text_steering_mask"]].tolist()).decode()
    assert initial.caption in steered_text and "cinematography" not in steered_text
    seen_masks = []

    class MaskRecorder(ConstantVelocity):
        def forward(self, **inputs):
            seen_masks.append(bool(inputs["text_steering_mask"].any().item()))
            return super().forward(**inputs)

    sample_block(
        MaskRecorder(),
        real_sample,
        0,
        steps=1,
        enable_cfg=True,
        guidance=2.0,
        enable_txt_steering=True,
        tokenize=byte_tokenize,
    )
    assert seen_masks == [True, False]

    trained_steered = copy.deepcopy(model)
    trained_steered.config.enable_txt_steering = True
    trained_steered.config.txt_steering_method = "addition"
    pipe_inherit = CausalCosmos3Pipeline(trained_steered, None, processor, lambda _: [1, 2], dict(source=source))
    assert pipe_inherit.sampling_options["enable_txt_steering"] is True
    assert pipe_inherit.sampling_options["txt_steering_method"] == "addition"
    assert pipe_inherit.sampling_options["txt_steering_scale"] == 1.5
    with pytest.raises(ValueError, match="txt_steering_method"):
        CausalCosmos3Pipeline(
            trained_steered,
            None,
            processor,
            lambda _: [1, 2],
            dict(source=source, sampling=dict(txt_steering_method="invalid")),
        )

    yaml_path = tmp_path / "infer_txt_steering.yaml"
    yaml_path.write_text(
        yaml.safe_dump(dict(device="mock_device", source=source, sampling=dict(enable_txt_steering=None)))
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None), raising=False)
    resolved = []

    def fake_build(checkpoint, cfg):
        pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, lambda _: [1, 2], cfg)
        pipe.last_input_identity = {}
        pipe.loading_report = {}
        pipe.rollout = lambda **kwargs: SimpleNamespace(
            semantics="test", actions=torch.zeros(3, 55), video=torch.zeros(3, 1, 32, 32)
        )
        return pipe

    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(fake_build))
    monkeypatch.setattr(inference, "save_result", lambda result, output, **kwargs: resolved.append(kwargs["config"]))
    base_argv = [
        "inference",
        "--config",
        str(yaml_path),
        "--checkpoint",
        "unused",
        "--mode",
        "rollout",
        "--dataset",
        "unused",
        "--max-actions",
        "3",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base_argv,
            "--txt-steering",
            "--txt-steering-method",
            "addition",
            "--txt-steering-scale",
            "1.4",
            "--txt-steering-min-timestep",
            "300",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    cli.main()
    assert resolved[0]["sampling"]["enable_txt_steering"] is True
    assert resolved[0]["sampling"]["txt_steering_method"] == "addition"
    assert resolved[0]["sampling"]["txt_steering_scale"] == 1.4
    assert resolved[0]["sampling"]["txt_steering_min_timestep"] == 300.0


def test_soft_cfg_norm_interpolation_diagnostics_and_cli_parsing(tmp_path, monkeypatch):
    import json

    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference
    from veomni.models.diffusers.causal_cosmos3.inference import InferenceResult, save_result

    sample = payload_sample("policy", actions=32)
    sample["text_token_ids"] = torch.tensor([2, 3])

    class CollinearModalityVelocity(ConstantVelocity):
        def forward(self, **inputs):
            conditional = int(inputs["input_ids"][0]) == 2
            return SimpleNamespace(
                video=torch.full_like(inputs["video_tokens"], 2.0 if conditional else 1.0),
                action=torch.full_like(inputs["action_tokens"], 5.0 if conditional else 1.0),
            )

    noise = {"video": torch.zeros_like(sample["video_latents"]), "action": torch.zeros_like(sample["action"])}
    outputs_by_rho = {}
    for rho in (0.0, 0.5, 1.0):
        out = sample_block(
            CollinearModalityVelocity(),
            sample,
            0,
            enable_cfg=True,
            video_guidance=3.0,
            action_guidance=2.0,
            normalize_cfg=rho,
            cfg_diagnostics=True,
            negative_text_ids=torch.tensor([1]),
            initial_noise=noise,
            fixed_step_sampler_config=dict(t_list=[0.5]),
        )
        outputs_by_rho[rho] = out
        # Raw guided velocity: video = 1 + 3*(2 - 1) = 4 (hard scale 2/4 = 0.5),
        # action = 1 + 2*(5 - 1) = 9 (hard scale 5/9).
        scale_v = (1.0 - rho) + rho * 0.5
        scale_a = (1.0 - rho) + rho * (5.0 / 9.0)
        torch.testing.assert_close(
            out["video_latents"][:, 1:], torch.full_like(noise["video"][:, 1:], -0.5 * 4.0 * scale_v)
        )
        torch.testing.assert_close(out["action"][:, 0], torch.full_like(noise["action"][:, 0], -0.5 * 9.0 * scale_a))
        diag = out["cfg_diagnostics"]
        assert diag is not None and diag["normalize_cfg_rho"] == rho and diag["guided_steps"] == 1
        assert diag["action"]["cond_diff_cosine"] == pytest.approx(1.0, abs=1e-6)
        assert diag["action"]["scale_factor"] == pytest.approx(scale_a, abs=1e-6)
        # Collinear positive residual: rho=1.0 cancels 100% of v_cfg - v_cond; rho=0.5 retains 50%; rho=0.0 retains 100%.
        expected_retention = 1.0 - rho
        assert diag["video"]["delta_retention_ratio"] == pytest.approx(expected_retention, abs=1e-5)
        assert diag["video"]["delta_aligned_retention"] == pytest.approx(expected_retention, abs=1e-5)
        assert diag["action"]["delta_retention_ratio"] == pytest.approx(expected_retention, abs=1e-5)
        assert diag["action"]["delta_aligned_retention"] == pytest.approx(expected_retention, abs=1e-5)

    # Boolean False/True match rho=0.0 and rho=1.0 exactly; unguided pass emits None diagnostics.
    bool_false = sample_block(
        CollinearModalityVelocity(),
        sample,
        0,
        enable_cfg=True,
        video_guidance=3.0,
        action_guidance=2.0,
        normalize_cfg=False,
        negative_text_ids=torch.tensor([1]),
        initial_noise=noise,
        fixed_step_sampler_config=dict(t_list=[0.5]),
    )
    bool_true = sample_block(
        CollinearModalityVelocity(),
        sample,
        0,
        enable_cfg=True,
        video_guidance=3.0,
        action_guidance=2.0,
        normalize_cfg=True,
        negative_text_ids=torch.tensor([1]),
        initial_noise=noise,
        fixed_step_sampler_config=dict(t_list=[0.5]),
    )
    torch.testing.assert_close(bool_false["action"], outputs_by_rho[0.0]["action"], atol=0, rtol=0)
    torch.testing.assert_close(bool_true["action"], outputs_by_rho[1.0]["action"], atol=0, rtol=0)
    # Default cfg_diagnostics=False skips diagnostic collection while keeping outputs bit-for-bit identical.
    assert bool_false["cfg_diagnostics"] is None and bool_true["cfg_diagnostics"] is None
    unguided = sample_block(
        CollinearModalityVelocity(), sample, 0, steps=1, enable_cfg=False, cfg_diagnostics=True, initial_noise=noise
    )
    assert unguided["cfg_diagnostics"] is None

    diag_default_off = sample_block(
        CollinearModalityVelocity(),
        sample,
        0,
        enable_cfg=True,
        video_guidance=3.0,
        action_guidance=2.0,
        normalize_cfg=0.5,
        negative_text_ids=torch.tensor([1]),
        initial_noise=noise,
        fixed_step_sampler_config=dict(t_list=[0.5]),
    )
    assert diag_default_off["cfg_diagnostics"] is None
    torch.testing.assert_close(diag_default_off["video_latents"], outputs_by_rho[0.5]["video_latents"], atol=0, rtol=0)
    torch.testing.assert_close(diag_default_off["action"], outputs_by_rho[0.5]["action"], atol=0, rtol=0)
    with pytest.raises(ValueError, match="cfg_diagnostics"):
        sample_block(CollinearModalityVelocity(), sample, 0, steps=1, cfg_diagnostics="invalid")

    orig_item = torch.Tensor.item
    counts = {}
    for flag in (False, True):
        calls = 0

        def counting_item(self):
            nonlocal calls
            calls += 1
            return orig_item(self)

        monkeypatch.setattr(torch.Tensor, "item", counting_item)
        try:
            out_flag = sample_block(
                CollinearModalityVelocity(),
                sample,
                0,
                enable_cfg=True,
                video_guidance=3.0,
                action_guidance=2.0,
                normalize_cfg=0.5,
                cfg_diagnostics=flag,
                negative_text_ids=torch.tensor([1]),
                initial_noise=noise,
                fixed_step_sampler_config=dict(t_list=[0.9, 0.6, 0.3]),
            )
        finally:
            monkeypatch.setattr(torch.Tensor, "item", orig_item)
        counts[flag] = calls
        if flag:
            batched_diag_out = out_flag
    # Neither soft CFG rescaling nor cfg_diagnostics=True adds any per-step Tensor.item() calls.
    assert counts[True] == counts[False]
    assert batched_diag_out["cfg_diagnostics"]["guided_steps"] == 3

    for bad_rho in (-0.1, 1.2, float("nan"), "invalid"):
        with pytest.raises(ValueError, match="normalize_cfg"):
            sample_block(CollinearModalityVelocity(), sample, 0, steps=1, normalize_cfg=bad_rho)

    # save_result exports run.json cfg_diagnostics_summary and blocks.jsonl cfg_diagnostics.
    initial, processor, source = feedback_fixture(horizon=3)
    res = InferenceResult(
        torch.zeros(3, 1, 32, 32, dtype=torch.uint8),
        torch.zeros(3, 55),
        initial.action_mask,
        torch.arange(1, 4, dtype=torch.float64) / 25,
        torch.tensor([0.0], dtype=torch.float64),
        "model_only_open_loop",
        [dict(block=0, valid_steps=3, seconds=0.1, cfg_diagnostics=outputs_by_rho[0.5]["cfg_diagnostics"])],
        video_fps=6.25,
    )
    export_dir = save_result(res, tmp_path / "diag_export", config={}, checkpoint=tmp_path / "ckpt", identity={})
    run_meta = json.loads((export_dir / "run.json").read_text())
    assert run_meta["cfg_diagnostics_summary"]["normalize_cfg_rho"] == 0.5
    assert run_meta["cfg_diagnostics_summary"]["action"]["delta_aligned_retention"] == pytest.approx(0.5, abs=1e-5)
    block_row = json.loads((export_dir / "blocks.jsonl").read_text().splitlines()[0])
    assert len(block_row["cfg_diagnostics"]["steps"]) == 1

    # CLI accepts bare --normalize-cfg, --no-normalize-cfg, and --normalize-cfg 0.5, and rejects out-of-range rho.
    yaml_path = tmp_path / "infer_rho.yaml"
    yaml_path.write_text(yaml.safe_dump(dict(device="mock_device", source=source, sampling=dict(normalize_cfg=True))))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda _: None), raising=False)
    resolved_cli = []

    def fake_build(checkpoint, cfg):
        pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, lambda _: [1, 2], cfg)
        pipe.last_input_identity = {}
        pipe.loading_report = {}
        pipe.rollout = lambda **kwargs: SimpleNamespace(
            semantics="test", actions=torch.zeros(3, 55), video=torch.zeros(3, 1, 32, 32)
        )
        return pipe

    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(fake_build))
    monkeypatch.setattr(
        inference, "save_result", lambda result, output, **kwargs: resolved_cli.append(kwargs["config"])
    )
    base_argv = [
        "inference",
        "--config",
        str(yaml_path),
        "--checkpoint",
        "unused",
        "--mode",
        "rollout",
        "--dataset",
        "unused",
        "--max-actions",
        "3",
    ]
    for idx, extra in enumerate(
        ([], ["--no-normalize-cfg"], ["--normalize-cfg", "0.5"], ["--normalize-cfg"], ["--cfg-diagnostics"])
    ):
        monkeypatch.setattr(sys, "argv", [*base_argv, *extra, "--output", str(tmp_path / f"rho_{idx}")])
        cli.main()
    assert (
        resolved_cli[0]["sampling"]["normalize_cfg"] is True
        and resolved_cli[0]["sampling"]["cfg_diagnostics"] is False
    )
    assert resolved_cli[1]["sampling"]["normalize_cfg"] is False
    assert resolved_cli[2]["sampling"]["normalize_cfg"] == 0.5
    assert resolved_cli[3]["sampling"]["normalize_cfg"] is True
    assert resolved_cli[4]["sampling"]["cfg_diagnostics"] is True
    monkeypatch.setattr(sys, "argv", [*base_argv, "--normalize-cfg", "1.5", "--output", str(tmp_path / "bad_rho")])
    with pytest.raises(SystemExit):
        cli.main()


class VideoVelocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(patch_size=2)
        self.calls = []

    def forward(self, **inputs):
        assert not {"action_tokens", "state_tokens", "action_mask", "state_mask"} & inputs.keys()
        value = float(inputs["input_ids"][0])
        self.calls.append((value, inputs["video_timesteps"].clone()))
        return SimpleNamespace(video=torch.full_like(inputs["video_tokens"], value), action=None)


class VideoVAE:
    def __init__(self):
        self.seen = []
        self.decoded = 0

    def encode_pack(self, samples):
        self.seen.extend(copy.deepcopy(samples))
        return [
            {
                **{key: value for key, value in sample.items() if key != "video"},
                "video_latents": torch.full(
                    (
                        2,
                        1 + (sample["video"].shape[1] - 1) // 4,
                        sample["video"].shape[2] // 16,
                        sample["video"].shape[3] // 16,
                    ),
                    float(len(self.seen)),
                ),
            }
            for sample in samples
        ]

    def decode(self, latents):
        self.decoded += 1
        return torch.full(
            (3, 1 + (latents.shape[1] - 1) * 4, latents.shape[2] * 16, latents.shape[3] * 16),
            20 + self.decoded,
            dtype=torch.uint8,
        )


def test_video_stage_loader_and_make_video_sample_text_steering_mask(tmp_path):
    from veomni.data.causal_cosmos3.readers.observation import make_video_sample
    from veomni.data.causal_cosmos3.transforms.processing import VideoGeometry

    video_cfg = tiny_config(action_interface="none", state_dim=0)
    with ops_config_scope(eager_ops_config()):
        video_model = Cosmos3Model(video_cfg).eval()
    ckpt_dir = tmp_path / "video_ckpt"
    ckpt_dir.mkdir()
    video_cfg.save_pretrained(ckpt_dir)
    save_file({k: v.cpu() for k, v in video_model.state_dict().items()}, str(ckpt_dir / "model.safetensors"))

    with ops_config_scope(eager_ops_config()):
        loaded = load_trained_model(ckpt_dir, stage="video")
    assert loaded.config.action_interface == "none" and loaded.config.state_dim == 0
    with pytest.raises(ValueError, match="55D action/state"):
        load_trained_model(ckpt_dir, stage="action")

    # Verify make_video_sample isolates pure task-command tokens in text_steering_mask.
    sample = make_video_sample(
        None,
        source=dict(viewpoint="ego_view", resolution="256"),
        geometry=VideoGeometry(),
        tokenize=lambda text: [ord(ch) for ch in text],
        caption="Retrieve yellow box from the shelf using right arm",
        fps=30.0,
        history=32,
        real_frames=9,
        padded_frames=9,
        image_size=(256, 320),
    )
    assert "text_steering_mask" in sample
    steered_chars = "".join(
        chr(int(tok))
        for tok, keep in zip(sample["text_token_ids"].tolist(), sample["text_steering_mask"].tolist())
        if keep
    )
    assert "Retrieve yellow box from the shelf using right arm." in steered_chars
    assert "cinematography" not in steered_chars and "aspect_ratio" not in steered_chars


@pytest.mark.parametrize("frames,history", [(1, 2), (9, 2), (20, 3)])
@pytest.mark.parametrize("feedback_mode", ["latent", "pixel"])
def test_video_rollout_latent_and_pixel_feedback_and_artifact_export(tmp_path, frames, history, feedback_mode):
    import json

    import numpy as np

    from veomni.data.causal_cosmos3.readers.observation import InitialVideoObservation
    from veomni.models.diffusers.causal_cosmos3.inference import save_result

    vae = VideoVAE()
    pipe = CausalCosmos3Pipeline(
        VideoVelocity(),
        vae,
        None,
        lambda text: [ord(ch) for ch in text[:16]],
        dict(
            stage="video",
            feedback_mode=feedback_mode,
            source=dict(viewpoint="ego_view"),
            sampling=dict(
                history=history,
                steps=1,
                shift=3.0,
                enable_txt_steering=True,
                txt_steering_method="addition",
                txt_steering_scale=1.5,
            ),
        ),
    )
    initial = InitialVideoObservation(
        torch.full((3, 1, 32, 32), 7, dtype=torch.uint8), "pick up cup", 16.0, frames, 3.0, {}
    )
    result = (
        pipe.rollout_direct(initial)
        if hasattr(pipe, "rollout_direct")
        else (
            pipe.vae
            and (
                __import__(
                    "veomni.models.diffusers.causal_cosmos3.inference",
                    fromlist=["video_rollout", "video_rollout_pixel"],
                ).video_rollout(pipe, initial)
                if feedback_mode == "latent"
                else __import__(
                    "veomni.models.diffusers.causal_cosmos3.inference",
                    fromlist=["video_rollout", "video_rollout_pixel"],
                ).video_rollout_pixel(pipe, initial)
            )
        )
    )
    assert result.video.shape == (3, frames, 32, 32) and result.actions is None
    assert result.video[:, 0].eq(7).all()
    assert result.video_timestamps[-1] == pytest.approx(3.0 + (frames - 1) / 16.0)
    if feedback_mode == "latent":
        assert result.semantics == "video_open_loop_latent_feedback"
        assert len(vae.seen) == (0 if frames == 1 else 1)
        assert vae.decoded == (0 if frames == 1 else 1)
    else:
        assert result.semantics == "video_open_loop_pixel_feedback"
    output = save_result(
        result, tmp_path / f"video_{feedback_mode}_{frames}", config=pipe.config, checkpoint=tmp_path, identity={}
    )
    assert (output / "generated.mp4").exists()
    assert not (output / "actions.npz").exists() and not (output / "actions.svg").exists()
    with np.load(output / "video.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"video_timestamps"}
        np.testing.assert_array_equal(arrays["video_timestamps"], result.video_timestamps.numpy())
    assert json.loads((output / "run.json").read_text())["valid_actions"] == 0


def test_video_rollout_untruncated_vs_truncated_latent_history():
    from veomni.data.causal_cosmos3.readers.observation import InitialVideoObservation
    from veomni.models.diffusers.causal_cosmos3.inference import video_rollout

    def make_pipe(truncate_history):
        return CausalCosmos3Pipeline(
            VideoVelocity(),
            VideoVAE(),
            None,
            lambda text: [ord(ch) for ch in text[:16]],
            dict(
                stage="video",
                feedback_mode="latent",
                source=dict(viewpoint="ego_view"),
                sampling=dict(
                    history=2,
                    truncate_history=truncate_history,
                    steps=1,
                    shift=3.0,
                    enable_txt_steering=True,
                    txt_steering_method="addition",
                    txt_steering_scale=1.3,
                ),
            ),
        )

    # Within history budget (<= 1 + 2*4 = 9 frames), truncated and untruncated are identical.
    obs_short = InitialVideoObservation(
        torch.full((3, 1, 32, 32), 5, dtype=torch.uint8), "pick up cup", 16.0, 9, 0.0, {}
    )
    res_short_full = video_rollout(make_pipe(False), obs_short)
    res_short_trunc = video_rollout(make_pipe(True), obs_short)
    torch.testing.assert_close(res_short_full.video, res_short_trunc.video, atol=0, rtol=0)

    # Beyond history budget (25 frames = 3 blocks of 8 frames), untruncated preserves full latent prefix from t=0.
    obs_long = InitialVideoObservation(
        torch.full((3, 1, 32, 32), 5, dtype=torch.uint8), "pick up cup", 16.0, 25, 0.0, {}
    )
    res_full = video_rollout(make_pipe(False), obs_long)
    res_trunc = video_rollout(make_pipe(True), obs_long)
    assert [b["context_blocks"] for b in res_full.blocks] == [0, 1, 2]
    assert [b["history_latent_frames"] for b in res_full.blocks] == [3, 5, 7]
    assert [b["history_blocks"] for b in res_full.blocks] == [1, 2, 2]
    assert [b["truncate_history"] for b in res_full.blocks] == [False, False, False]

    assert [b["context_blocks"] for b in res_trunc.blocks] == [0, 1, 1]
    assert [b["history_latent_frames"] for b in res_trunc.blocks] == [3, 3, 3]
    assert [b["truncate_history"] for b in res_trunc.blocks] == [True, True, True]


def test_video_real_model_addsteer_modulates_video_and_preserves_causality():
    from veomni.data.causal_cosmos3.readers.observation import make_video_sample
    from veomni.data.causal_cosmos3.transforms.processing import VideoGeometry

    sample = make_video_sample(
        None,
        source=dict(viewpoint="ego_view", resolution="256"),
        geometry=VideoGeometry(),
        tokenize=lambda text: [ord(ch) % 31 for ch in text],
        caption="Grasp white plastic bag with left arm",
        fps=30.0,
        history=4,
        real_frames=17,
        padded_frames=17,
        image_size=(32, 32),
    )
    assert sample["text_steering_mask"].any() and not sample["text_steering_mask"].all()
    sample["video_latents"] = torch.randn(2, 5, 2, 2)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_interface="none", state_dim=0, enable_txt_steering=False)).eval()
    noise = dict(video=torch.randn_like(sample["video_latents"]))

    plain = sample_block(model, sample, 0, steps=2, shift=3.0, initial_noise=noise)
    steered = sample_block(
        model,
        sample,
        0,
        steps=2,
        shift=3.0,
        enable_txt_steering=True,
        txt_steering_method="addition",
        txt_steering_scale=1.5,
        initial_noise=noise,
    )
    assert model.config.enable_txt_steering is False
    torch.testing.assert_close(steered["video_latents"][:, 0], sample["video_latents"][:, 0], atol=0, rtol=0)
    assert not torch.allclose(plain["video_latents"][:, 1:3], steered["video_latents"][:, 1:3])

    # Causality check: perturbing unknown future latents must not change block 0 output under addsteer.
    perturbed = copy.deepcopy(sample)
    perturbed["video_latents"][:, 1:] += 500.0
    steered_perturbed = sample_block(
        model,
        perturbed,
        0,
        steps=2,
        shift=3.0,
        enable_txt_steering=True,
        txt_steering_method="addition",
        txt_steering_scale=1.5,
        initial_noise=noise,
    )
    torch.testing.assert_close(
        steered["video_latents"][:, 1:3], steered_perturbed["video_latents"][:, 1:3], atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--stage", "video", "--task", "policy"],
        ["--stage", "action", "--task", "video"],
        ["--stage", "video", "--max-actions", "32"],
        ["--stage", "action", "--num-frames", "17"],
        ["--stage", "video", "--num-frames", "0"],
        ["--stage", "action", "--feedback-mode", "pixel"],
    ],
)
def test_cli_rejects_stage_task_and_horizon_mismatches_before_loading(tmp_path, monkeypatch, flags):
    import tasks.infer.infer_causal_cosmos3 as cli

    path = tmp_path / "infer.yaml"
    path.write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer",
            "--config",
            str(path),
            "--checkpoint",
            "unused",
            "--mode",
            "rollout",
            "--dataset",
            "unused",
            "--output",
            str(tmp_path / "out"),
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
