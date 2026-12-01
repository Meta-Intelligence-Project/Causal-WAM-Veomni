"""Inference contracts: causality, frozen conditions, CFG and physical feedback."""

import copy
import math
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
    prepare_inference_block,
    rollout,
    teacher_forcing,
)
from veomni.models.diffusers.causal_cosmos3.inference import (
    sample_block as sample_current_block,
)
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


def sample_block(model, sample, index, **kwargs):
    """Adapt full-window test fixtures to the public current-block contract."""
    block = prepare_inference_block(sample, index)
    if noise := kwargs.get("initial_noise"):
        kwargs["initial_noise"] = dict(
            video=noise["video"][:, block.start_frame : block.start_frame + block.video_shape[1]]
        )
        if block.action is not None:
            first = block.action.start_step
            kwargs["initial_noise"]["action"] = noise["action"][first : first + block.action.num_steps]
    return sample_current_block(model, block, **kwargs)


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
def test_sampling_returns_only_current_block_and_freezes_conditions_and_invalid_channels(task, steps, fixed_step):
    sample = payload_sample(task, actions=64)
    model = ConstantVelocity()
    noise = {"video": torch.ones_like(sample["video_latents"]) * 3, "action": torch.ones_like(sample["action"]) * 4}
    before = copy.deepcopy(sample)
    rng = torch.get_rng_state()
    generated = sample_block(model, sample, 0, steps=steps, initial_noise=noise, fixed_step_sampler_config=fixed_step)
    assert generated["video_latents"].shape == sample["video_latents"][:, 1:3].shape
    assert generated["action"].shape == sample["action"][:32].shape
    assert not generated["action"][:, 1].any()
    if task == "id":
        torch.testing.assert_close(generated["video_latents"], sample["video_latents"][:, 1:3], atol=0, rtol=0)
    elif fixed_step is None:
        # Reference UniPC schedule starts at sigma=0.999; constant flow integrates exactly.
        torch.testing.assert_close(generated["video_latents"], noise["video"][:, 1:3] - 0.999, atol=2e-5, rtol=0)
    if task == "fd":
        torch.testing.assert_close(
            generated["action"], sample["action"][:32].masked_fill(~sample["action_mask"], 0), atol=0, rtol=0
        )
    elif fixed_step is None:
        torch.testing.assert_close(generated["action"][:, 0], noise["action"][:32, 0] - 0.999, atol=2e-5, rtol=0)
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
            assert set(action_times.unique().tolist()) == set(video_times.unique().tolist()) - {0.0}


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
def test_cfg_norm_caps_joint_active_video_action_norm_without_amplification(guidance):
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
    nv = sample["video_latents"][:, 1:].numel()
    na = len(sample["action"]) * int(sample["action_mask"].sum())
    v, a = 1 + guidance, 1 + guidance * 4
    scale = min(1, math.sqrt((nv * 2**2 + na * 5**2) / (nv * v**2 + na * a**2)))
    torch.testing.assert_close(generated["video_latents"], torch.full_like(noise["video"][:, 1:], -0.5 * v * scale))
    torch.testing.assert_close(generated["action"][:, 0], torch.full_like(noise["action"][:, 0], -0.5 * a * scale))
    assert not generated["action"][:, 1].any()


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
    del changed["action"]  # Policy needs no target actions, even as placeholders.
    changed["states"][1:] += 500
    second = sample_block(model, changed, 0, steps=2, initial_noise=noise)
    torch.testing.assert_close(first["video_latents"], second["video_latents"], atol=1e-6, rtol=1e-6)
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
def test_rollout_uses_decoded_pixels_and_final_valid_absolute_action(monkeypatch, mapped_source, history, horizon):
    import veomni.models.diffusers.causal_cosmos3.inference as inference_module

    initial, processor, source = feedback_fixture()
    initial.horizon = horizon
    if mapped_source:
        processor.state_mapping = processor.action_mapping = [1, 0] + list(range(2, 55))
    seen = []

    class VAE:
        def __call__(self, pixels):
            seen.append(pixels.clone())
            return torch.zeros(2, 1 + (pixels.shape[1] - 1) // 4, 2, 2)

        def decode(self, latents):
            return torch.ones(3, 1 + (latents.shape[1] - 1) * 4, 32, 32, dtype=torch.uint8) * (20 + 30 * len(seen))

    def controlled(model, block, **kwargs):
        assert block.video_condition is block.action.action_condition is None
        assert block.history_frames == history
        assert block.action.start_step == block.index * 32
        assert block.action.state_frame == block.index * 2
        anchor = initial.state.clone()
        anchor[0] = 2 + 32 * (len(seen) - 1)
        expected_state, _ = processor.normalize(anchor[None], initial.state_mask, "state")
        torch.testing.assert_close(block.action.state, expected_state)
        action = torch.zeros(block.action.num_steps, len(block.action.action_mask))
        action[:, 0] = torch.arange(1, 33) / 100
        return dict(video_latents=torch.zeros(block.video_shape), action=action, seeds={"video": 1, "action": 2})

    monkeypatch.setattr(inference_module, "sample_block", controlled)
    dummy = ConstantVelocity()
    pipe = CausalCosmos3Pipeline(
        dummy, VAE(), processor, lambda prompt: [1, 2], dict(source=source, sampling=dict(history=history))
    )
    result = rollout(pipe, initial)
    count, context_limit = (horizon + 31) // 32, (history + 1) // 2
    contexts = [min(i, context_limit) for i in range(count)]
    assert result.actions.shape == (horizon, 55)
    assert result.video.shape == (3, 1 + horizon // 4, 32, 32)
    assert [record["anchor"][0] for record in result.blocks] == pytest.approx([2 + 32 * i for i in range(count)])
    assert [record["feedback_state"][0] for record in result.blocks] == pytest.approx(
        [2 + min(32 * (i + 1), horizon) for i in range(count)]
    )
    assert [record["context_blocks"] for record in result.blocks] == contexts
    assert [record["history_blocks"] for record in result.blocks] == [min(history, 1 + 2 * c) for c in contexts]
    assert [record["history_pixel_frames"] for record in result.blocks] == [
        1 + 8 * min(i + 1, context_limit) for i in range(count)
    ]
    full_history = initial.image.clone()
    for index, pixels in enumerate(seen):
        # The VAE sees only real history, with no zero future frames appended.
        torch.testing.assert_close(pixels, full_history[:, -(1 + 8 * context_limit) :])
        full_history = torch.cat(
            (full_history, torch.full_like(initial.image.expand(-1, 8, -1, -1), 50 + 30 * index)), dim=1
        )
    assert float(result.action_timestamps[-1]) == pytest.approx(horizon / 30)
    assert float(result.video_timestamps[-1]) == pytest.approx((horizon // 4) * 4 / 30)
    assert result.blocks[-1]["valid_steps"] == 3
    assert result.blocks[-1]["padded_action_steps"] == 29
    assert result.blocks[-1]["temporal_padding_frames"] == 8
    assert result.blocks[-1]["latent_shape"] == [2, 1 + 2 * context_limit, 2, 2]
    assert (processor.state_mapping is not None) == mapped_source


@pytest.mark.parametrize("fixed_step", [None, dict(t_list=[0.999, 0.5])])
def test_policy_rollout_samples_from_history_and_state_without_target_payloads(fixed_step):
    initial, processor, source = feedback_fixture(horizon=33)
    encoded_pixels = []

    class VAE:
        def __call__(self, pixels):
            encoded_pixels.append(pixels.clone())
            return torch.full((2, 1 + (pixels.shape[1] - 1) // 4, 2, 2), 0.5)

        def decode(self, latents):
            assert torch.isfinite(latents).all()
            return torch.full((3, 1 + (latents.shape[1] - 1) * 4, 32, 32), 50, dtype=torch.uint8)

    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55)).eval()
    pipe = CausalCosmos3Pipeline(
        model,
        VAE(),
        processor,
        lambda prompt: [1, 2],
        dict(source=source, sampling=dict(history=1, steps=2, fixed_step_sampler_config=fixed_step)),
    )
    result = rollout(pipe, initial)
    assert result.actions.shape == (33, 55)
    assert torch.isfinite(result.actions).all()
    assert not result.actions[:, ~initial.action_mask].any()
    assert result.video.shape == (3, 9, 32, 32)
    torch.testing.assert_close(encoded_pixels[0], initial.image)
    torch.testing.assert_close(encoded_pixels[1][:, :1], initial.image)
    assert encoded_pixels[1].shape[1] == 9
    assert encoded_pixels[1][:, 1:].eq(50).all()
    assert [record["input_pixel_frames"] for record in result.blocks] == [1, 9]
    torch.testing.assert_close(torch.tensor(result.blocks[1]["anchor"]), result.actions[31])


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
            return torch.full((3, 1 + (latents.shape[1] - 1) * 4, 32, 32), 99, dtype=torch.uint8)

    def controlled(model, block, **kwargs):
        seen.append(block.index)
        torch.testing.assert_close(
            block.action.state, original["states"][block.index : block.index + 1], atol=0, rtol=0
        )
        assert block.history_video.eq(0.5).all()
        return dict(video_latents=torch.full(block.video_shape, 1.5), action=torch.ones(32, 55), seeds={})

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


def test_real_cfg_uses_distinct_text_without_changing_known_history():
    sample = payload_sample("policy", actions=32)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config()).eval()
    noise = dict(video=torch.randn_like(sample["video_latents"]), action=torch.randn_like(sample["action"]))
    history = sample["video_latents"][:, :1].clone()
    plain = sample_block(model, sample, 0, steps=2, initial_noise=noise)
    guided = sample_block(
        model, sample, 0, steps=2, initial_noise=noise, guidance=2, negative_text_ids=torch.tensor([0])
    )
    assert torch.isfinite(guided["action"]).all()
    assert not torch.equal(plain["action"], guided["action"])
    torch.testing.assert_close(history, sample["video_latents"][:, :1], atol=0, rtol=0)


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


@pytest.mark.parametrize("task", ["policy", "fd", "id", "video"])
@pytest.mark.parametrize("index", [0, 1])
def test_compact_sampler_matches_full_window_unipc_with_cfg(task, index):
    from tests.models.diffusers.test_causal_cosmos3_packing import video_payload_sample
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.packing import pack_model_inputs
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.patching import unpatchify_video

    torch.manual_seed(18)
    sample = video_payload_sample(frames=5) if task == "video" else payload_sample(task, actions=64)
    block = prepare_inference_block(sample, index)
    with ops_config_scope(eager_ops_config()):
        cfg = tiny_config(action_interface="none", state_dim=0) if task == "video" else tiny_config()
        model = Cosmos3Model(cfg).eval()
    video = sample["video_latents"]
    noise = dict(video=torch.randn_like(video))
    vm = torch.zeros_like(video, dtype=torch.bool)
    vm[:, block.start_frame : block.start_frame + block.video_shape[1]] = True
    vm[:, sample["condition_frame_indexes_vision"]] = False
    refs, noises, masks = [video], [noise["video"]], [vm]
    if task != "video":
        action = sample["action"].masked_fill(~sample["action_mask"], 0)
        noise["action"] = torch.randn_like(action)
        am = torch.zeros_like(action, dtype=torch.bool)
        am[block.action.start_step : block.action.start_step + block.action.num_steps] = sample["action_mask"]
        am[sample["condition_frame_indexes_action"]] = False
        refs.append(action)
        noises.append(noise["action"])
        masks.append(am)
    active = torch.cat([mask.flatten() for mask in masks])
    reference = torch.cat([ref.flatten() for ref in refs])
    state = torch.where(active, torch.cat([n.flatten() for n in noises]), reference)
    scheduler = FlowUniPCMultistepScheduler()
    scheduler.set_timesteps(3, device="cpu", shift=1.0)
    negative = torch.tensor([5])  # different length exercises text-dependent RoPE offsets

    def predict(value, time, text):
        branch = dict(
            sample,
            text_token_ids=text,
            token_length=sample["token_length"] + len(text) - len(sample["text_token_ids"]),
        )
        times = torch.zeros(video.shape[1])
        times[block.start_frame : block.start_frame + block.video_shape[1]] = time
        inputs, (span,), _ = pack_model_inputs(
            [branch],
            [value[: video.numel()].reshape_as(video)],
            None if task == "video" else [value[video.numel() :].reshape_as(action)],
            timesteps=[times],
            has_action=task != "video",
        )
        with torch.no_grad():
            output = model(**inputs, attention_backend="grouped")
        velocity = [unpatchify_video(output.video[span.current_video_rows], video.shape, 2).flatten()]
        if task != "video":
            velocity.append(output.action.flatten())
        return torch.cat(velocity).masked_fill(~active, 0)

    for time in scheduler.timesteps:
        conditional = predict(state, time, sample["text_token_ids"])
        unconditional = predict(state, time, negative)
        velocity = unconditional + 2 * (conditional - unconditional)
        state = scheduler.step(velocity, time, state.unsqueeze(0), return_dict=False)[0].squeeze(0)
        state = torch.where(active, state, reference)
    actual = sample_block(model, sample, index, steps=3, initial_noise=noise, guidance=2, negative_text_ids=negative)
    expected_video = state[: video.numel()].reshape_as(video)[
        :, block.start_frame : block.start_frame + block.video_shape[1]
    ]
    torch.testing.assert_close(actual["video_latents"], expected_video, atol=3e-6, rtol=3e-6)
    if task == "video":
        assert "action" not in actual
        # The history tensor remains unchanged even across conditional/CFG passes.
        torch.testing.assert_close(
            block.history_video, sample["video_latents"][:, : block.start_frame], atol=0, rtol=0
        )
    else:
        first = block.action.start_step
        torch.testing.assert_close(
            actual["action"],
            state[video.numel() :].reshape_as(action)[first : first + block.action.num_steps],
            atol=3e-6,
            rtol=3e-6,
        )


@pytest.mark.parametrize("fixed_step", [None, dict(t_list=[0.999, 0.5])])
def test_pure_video_rollout_and_teacher_forcing_without_action_fields(fixed_step):
    from veomni.data.causal_cosmos3.readers.observation import InitialVideoObservation, make_video_sample
    from veomni.models.diffusers.causal_cosmos3.inference import video_rollout, video_teacher_forcing

    encoded_pixels, decoded_latents = [], []

    class VAE:
        def __call__(self, pixels):
            encoded_pixels.append(pixels.clone())
            frames = 1 + (pixels.shape[1] - 1) // 4
            return torch.full((2, frames, 2, 2), 0.5)

        def encode_pack(self, samples):
            sample = samples[0]
            assert not {"action", "states", "action_mask", "state_mask"} & sample.keys()
            return [{**sample, "video_latents": self(sample["video"])}]

        def decode(self, latents):
            decoded_latents.append(latents.clone())
            return torch.full(
                (3, 1 + (latents.shape[1] - 1) * 4, 32, 32), 50 + len(decoded_latents), dtype=torch.uint8
            )

    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_interface="none", state_dim=0)).eval()
    pipe = CausalCosmos3Pipeline(
        model,
        VAE(),
        None,
        lambda text: [1, 2],
        dict(
            task="video",
            source=dict(viewpoint="ego_view"),
            sampling=dict(history=1, steps=2, fixed_step_sampler_config=fixed_step),
        ),
    )
    initial = InitialVideoObservation(torch.full((3, 1, 32, 32), 10, dtype=torch.uint8), "move", 30.0, 76, 2.0, {})
    result = video_rollout(pipe, initial)
    assert result.actions is result.action_mask is result.action_timestamps is None
    assert result.video.shape == (3, 20, 32, 32)
    assert [v.shape[1] for v in encoded_pixels] == [1, 9, 9]
    assert [v.shape[1] for v in decoded_latents] == [3, 5, 5]
    assert encoded_pixels[1][:, -8:].eq(51).all()
    assert encoded_pixels[2][:, -8:].eq(52).all()
    assert [b["valid_video_frames"] for b in result.blocks] == [8, 8, 3]
    assert float(result.video_timestamps[-1]) == pytest.approx(2 + 76 / 30)
    sample = make_video_sample(
        dict(
            video=torch.full((3, 17, 32, 32), 20, dtype=torch.uint8),
            real_video_frames=12,
            timestamps=torch.tensor([2.0]),
        ),
        source=pipe.source,
        geometry=pipe.geometry,
        tokenize=pipe.tokenize,
        caption="move",
        fps=30,
        history=1,
    )
    result = video_teacher_forcing(pipe, sample)
    assert result.video.shape == result.ground_truth_video.shape == result.reconstruction.shape == (3, 12, 32, 32)
    assert result.actions is None
    assert [b["valid_video_frames"] for b in result.blocks] == [8, 3]
    assert decoded_latents[-3][:, :1].eq(0.5).all()
    assert decoded_latents[-2][:, :3].eq(0.5).all()


def test_pure_video_checkpoint_load_does_not_require_action_parameters(tmp_path):
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_interface="none", state_dim=0)).eval()
    model.config.save_pretrained(tmp_path)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    loaded = load_trained_model(tmp_path, dtype=torch.float32)
    assert loaded.config.action_interface == "none"
    assert loaded.weight_loading_report["mode"] == "complete"


def test_pure_video_result_has_no_action_artifacts(tmp_path):
    import numpy as np

    from veomni.models.diffusers.causal_cosmos3.inference import InferenceResult, save_result

    result = InferenceResult(
        torch.zeros(3, 1, 32, 32, dtype=torch.uint8), None, None, None, torch.tensor([0.0]), "video", video_fps=7.5
    )
    output = save_result(result, tmp_path / "result", config={}, checkpoint=tmp_path, identity={})
    assert (output / "generated.mp4").exists()
    assert not (output / "actions.npz").exists() and not (output / "actions.svg").exists()
    with np.load(output / "video.npz") as data:
        assert data.files == ["video_timestamps"]


def test_video_pipeline_factory_skips_action_statistics(monkeypatch):
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_interface="none", state_dim=0)).eval()
    model.weight_loading_report = dict(mode="complete")
    monkeypatch.setattr(inference, "load_trained_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(inference, "Cosmos3VideoVAE", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        inference, "ActionProcessor", lambda *args, **kwargs: pytest.fail("Video must not load action statistics")
    )
    monkeypatch.setattr(inference, "build_prompt_tokenizer", lambda path: None)
    monkeypatch.setattr(inference, "tokenize_prompt", lambda text, tokenizer: [1])
    pipe = CausalCosmos3Pipeline.from_pretrained(
        "unused", dict(task="video", source={}, vae="unused", tokenizer="unused")
    )
    assert pipe.processor is None and pipe.video_only


def test_video_cli_uses_frame_horizon_without_robot_input(tmp_path, monkeypatch):
    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    path = tmp_path / "video.yaml"
    path.write_text(yaml.safe_dump(dict(device="mock_device", source={}, video_geometry=dict(video_stride=2))))
    called = {}

    def load(checkpoint, config):
        assert config["task"] == "video" and "statistics" not in config

        def rollout(**kwargs):
            called.update(kwargs)
            return SimpleNamespace(semantics="video", actions=None, video=torch.zeros(3, 6, 32, 32))

        return SimpleNamespace(config=config, rollout=rollout, last_input_identity={}, loading_report={})

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=lambda device: None), raising=False)
    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(load))
    monkeypatch.setattr(inference, "save_result", lambda *args, **kwargs: None)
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
            "--task",
            "video",
            "--input-npz",
            "images.npz",
            "--fps",
            "30",
            "--max-frames",
            "5",
            "--output",
            str(tmp_path / "out"),
        ],
    )
    cli.main()
    assert called["horizon"] == 10 and called["input_npz"] == "images.npz"
