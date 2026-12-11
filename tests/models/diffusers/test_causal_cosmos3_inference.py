"""Inference contracts: causality, frozen conditions, CFG and physical feedback."""

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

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


def text_condition(prompt, *, image=None):
    assert image is None
    return dict(text_token_ids=[1, 2], und_pixels=None, und_grid=None, und_image_start=None)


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
    torch.testing.assert_close(
        generated["video_latents"][:, 1:], torch.full_like(noise["video"][:, 1:], -0.5 * v * scale)
    )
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
    pipe = CausalCosmos3Pipeline(model, None, processor, text_condition, config)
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
        yaml.safe_dump(
            dict(
                device="mock_device",
                source=source,
                use_und_image=not normalize,
                sampling=dict(normalize_cfg=not normalize),
            )
        )
    )
    saved = {}
    devices = []
    und_text = "<|im_start|>user\nmove<|im_end|><|vision_start|>"
    decode = Mock(return_value=und_text)

    def build(checkpoint, config):
        pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, text_condition, config)
        pipe.last_input_identity = {}
        pipe.loading_report = {}
        pipe.prompt_processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=decode))
        pipe.rollout = lambda **kwargs: SimpleNamespace(
            semantics="test",
            actions=torch.zeros(3, 55),
            video=torch.zeros(3, 1, 32, 32),
            und_input_ids=torch.tensor([1, 2]),
        )
        return pipe

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "npu", SimpleNamespace(set_device=devices.append), raising=False)
    monkeypatch.setattr(inference.CausalCosmos3Pipeline, "from_pretrained", staticmethod(build))
    monkeypatch.setattr(inference, "save_result", lambda result, output, **kwargs: saved.update(kwargs))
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
            "--use-und-image" if normalize else "--no-use-und-image",
            "--fixed-step-sigmas",
            "0.999",
            "0.5",
            "--output",
            str(tmp_path / "result"),
        ],
    )
    cli.main()
    assert devices == ["mock_device"]
    decode.assert_called_once_with([1, 2], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert saved["und_text"] == und_text
    saved = saved["config"]
    assert saved["sampling"]["guidance"] == 1
    assert saved["sampling"]["guidance_interval"] == [200, 800]
    assert saved["sampling"]["normalize_cfg"] is normalize
    assert saved["use_und_image"] is normalize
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


@pytest.mark.parametrize(
    "markers, error",
    [
        ([], "No supported checkpoint"),
        (["adapter_model.safetensors"], "No supported checkpoint"),
        (["model/ckpt/__0_0.distcp"], "No supported checkpoint"),
        (["model/ckpt/.metadata", "model.safetensors"], "Ambiguous checkpoint format"),
        (["model/ckpt/.metadata", "model.safetensors.index.json"], "Ambiguous checkpoint format"),
    ],
)
def test_inference_rejects_missing_or_ambiguous_checkpoint_format(tmp_path, markers, error):
    for name in markers:
        marker = tmp_path / name
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    # Format errors should be reported before attempting config or model loading.
    with pytest.raises(ValueError, match=error):
        load_trained_model(tmp_path)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_dcp_loads_without_export(tmp_path, dtype):
    from torch.distributed.checkpoint import FileSystemWriter, save
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    config = tiny_config(
        action_dim=55, state_dim=55, fixed_step_sampler_config=dict(t_list=[0.999, 0.5], sample_type="sde")
    )
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    assets = tmp_path / "model_assets"
    config.save_pretrained(assets)
    step = tmp_path / "checkpoints/global_step_17"
    weights = step / "model/ckpt"
    # Same model namespace and state dict API as the training ModelState wrapper.
    save(
        {"model": get_model_state_dict(model)},
        storage_writer=FileSystemWriter(weights, single_file_per_rank=False),
        no_dist=True,
    )
    assert len(list(weights.glob("*.distcp"))) > 1
    before = sorted(tmp_path.rglob("*"))
    restored = load_trained_model(step, dtype=dtype)
    assert restored.config.fixed_step_sampler_config == config.fixed_step_sampler_config
    assert sorted(tmp_path.rglob("*")) == before  # No HF export or copied config.
    assert not torch.distributed.is_initialized()
    assert not restored.training and not any(parameter.requires_grad for parameter in restored.parameters())
    report = restored.weight_loading_report
    assert report["format"] == "dcp" and report["mode"] == "complete"
    assert report["initialized"] == report["skipped"] == []
    assert report["checkpoint"] == str(weights)
    assert report["model_config"] == str(assets / "config.json")
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value.to(dtype), atol=0, rtol=0)
    for key, value in model.named_buffers():
        torch.testing.assert_close(restored.get_buffer(key), value.to(restored.get_buffer(key)), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("external_config", [False, True])
def test_hf_loads_complete_weights(tmp_path, dtype, sharded, external_config):
    from veomni.models.checkpoint.weights import save_model_weights

    config = tiny_config(
        action_dim=55, state_dim=55, fixed_step_sampler_config=dict(t_list=[0.999, 0.5], sample_type="sde")
    )
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    checkpoint = tmp_path / "hf_weights"
    assets = tmp_path / "run/model_assets" if external_config else checkpoint
    config.save_pretrained(assets)
    save_model_weights(
        str(checkpoint), model.state_dict(), save_dtype=torch.float32, shard_size=1024 if sharded else 10**9
    )
    assert (checkpoint / "model.safetensors.index.json").is_file() == sharded
    assert (checkpoint / "config.json").is_file() != external_config
    before = sorted(tmp_path.rglob("*"))
    restored = load_trained_model(
        checkpoint, config_path=assets / "config.json" if external_config else None, dtype=dtype
    )
    assert sorted(tmp_path.rglob("*")) == before
    assert restored.config.fixed_step_sampler_config == config.fixed_step_sampler_config
    assert not restored.training and not any(parameter.requires_grad for parameter in restored.parameters())
    report = restored.weight_loading_report
    assert report["format"] == "hf" and report["mode"] == "complete"
    assert report["initialized"] == report["skipped"] == []
    assert report["checkpoint"] == str(checkpoint)
    assert report["model_config"] == str(assets / "config.json")
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value.to(dtype), atol=0, rtol=0)
    for key, value in model.named_buffers():
        torch.testing.assert_close(restored.get_buffer(key), value.to(restored.get_buffer(key)), atol=0, rtol=0)


@pytest.mark.parametrize("checkpoint_format", ["dcp", "hf"])
@pytest.mark.parametrize("fault", ["state", "action", "shape", "extra"])
def test_inference_rejects_incomplete_or_incompatible_weights(tmp_path, fault, checkpoint_format):
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import save

    config = tiny_config(action_dim=55, state_dim=55)
    # Inference must ignore the training-time permission to initialize missing weights.
    config.weight_loading = dict(initialize_missing_patterns=["*"])
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    config.save_pretrained(tmp_path / "model_assets")
    step = tmp_path / "checkpoints/global_step_17"
    state = model.state_dict()
    if fault in ("state", "action"):
        del state[f"{fault}_proj_in.weight"]
        error = "Missing key.*" + f"{fault}_proj_in.weight"
    elif fault == "shape":
        state["action_proj_in.weight"] = state["action_proj_in.weight"][:1]
        error = "size mismatch for action_proj_in.weight"
    else:
        state["unexpected.weight"] = torch.ones(1)
        error = "Unexpected key.*unexpected.weight"
    if checkpoint_format == "dcp":
        save({"model": state}, checkpoint_id=step / "model/ckpt", no_dist=True)
        with pytest.raises(RuntimeError, match=error):
            load_trained_model(step, dtype=torch.float32)
    else:
        checkpoint = tmp_path / "hf_weights"
        config.save_pretrained(checkpoint)
        save_file(state, checkpoint / "model.safetensors")
        error = {
            "state": "Missing Cosmos3 weights:.*state_proj_in.weight",
            "action": "Missing Cosmos3 weights:.*action_proj_in.weight",
            "shape": "Shape mismatch for action_proj_in.weight",
            "extra": "Unexpected Cosmos3 weight: unexpected.weight",
        }[fault]
        with pytest.raises(ValueError, match=error):
            load_trained_model(checkpoint, dtype=torch.float32)


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires NPU")
def test_inference_preserves_training_ops_on_npu(tmp_path):
    from torch.distributed.checkpoint import save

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
    checkpoint = tmp_path / "checkpoints/global_step_17"
    state = {key: value.cpu().contiguous() for key, value in trained.state_dict().items()}
    config.save_pretrained(tmp_path / "model_assets")
    save({"model": state}, checkpoint_id=checkpoint / "model/ckpt", no_dist=True)
    restored = load_trained_model(checkpoint, device="npu", dtype=torch.bfloat16, ops_implementation=inference_ops)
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
        def encode_pack(self, samples):
            sample = samples[0]
            seen.append(copy.deepcopy(sample))
            return [{**sample, "video_latents": torch.zeros(2, 1 + (sample["video"].shape[1] - 1) // 4, 2, 2)}]

        def decode(self, latents):
            return torch.ones(3, 1 + (latents.shape[1] - 1) * 4, 32, 32, dtype=torch.uint8) * (20 + 30 * len(seen))

    def controlled(model, sample, block, **kwargs):
        action = torch.zeros_like(sample["action"])
        action[-32:, 0] = torch.arange(1, 33) / 100
        return dict(video_latents=sample["video_latents"], action=action, seeds={"video": 1, "action": 2})

    monkeypatch.setattr(inference_module, "sample_block", controlled)
    dummy = ConstantVelocity()
    pipe = CausalCosmos3Pipeline(
        dummy, VAE(), processor, text_condition, dict(source=source, sampling=dict(history=history))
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
    for index, sample in enumerate(seen):
        torch.testing.assert_close(sample["video"][:, :-8], full_history[:, -(1 + 8 * context_limit) :])
        assert sample["video"][:, -8:].eq(0).all()
        assert sample["history_blocks"] == history
        full_history = torch.cat(
            (full_history, torch.full_like(initial.image.expand(-1, 8, -1, -1), 50 + 30 * index)), dim=1
        )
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
        tokenize=text_condition,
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
        ConstantVelocity(), VAE(), processor, text_condition, dict(source=source, sampling=dict(history=1))
    )
    result = teacher_forcing(pipe, sample)
    torch.testing.assert_close(result.und_input_ids, sample["text_token_ids"])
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


@pytest.mark.parametrize("change", ["mask", "mapping"])
def test_invalid_feedback_contract_is_rejected(change):
    initial, processor, source = feedback_fixture()
    pipe = CausalCosmos3Pipeline(ConstantVelocity(), None, processor, text_condition, dict(source=source))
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


@pytest.mark.parametrize("use_und_image", [False, True])
@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_rollout_freezes_initial_und_across_sliding_history_and_resets_each_request(
    monkeypatch, use_und_image, guidance
):
    import veomni.models.diffusers.causal_cosmos3.inference as inference
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.vision_encoder import EdgeVisionEncoder

    initial, processor, source = feedback_fixture(horizon=96)
    tokenized, vision_calls, loads, histories, conditions = [], [], [], [], []

    def tokenize(prompt, *, image=None):
        tokenized.append((prompt, None if image is None else image.clone()))
        negative = prompt == "negative"
        return dict(
            text_token_ids=[1, 2, 3, 4] if negative else [1, 2, 3],
            und_pixels=image.float().mean().reshape(1, 1) if image is not None else None,
            und_grid=(1, 1) if image is not None else None,
            und_image_start=(2 if negative else 1) if image is not None else None,
        )

    class Vision:
        def encode_pack(self, samples):
            assert not torch.is_grad_enabled()
            output = dict(samples[0])
            pixels = output.pop("und_pixels")
            vision_calls.append(pixels.clone())
            output["und_image_features"] = pixels.repeat(1, 8)
            return [output]

    def load(root, device, dtype):
        loads.append(root)
        return Vision()

    class VAE:
        def encode_pack(self, samples):
            sample = samples[0]
            histories.append(sample["video"][:, 0].clone())
            return [{**sample, "video_latents": torch.zeros(2, 1 + (sample["video"].shape[1] - 1) // 4, 2, 2)}]

        def decode(self, latents):
            return torch.full((3, 1 + (latents.shape[1] - 1) * 4, 32, 32), 77, dtype=torch.uint8)

    def predict(model, sample, block, *, negative_condition, **kwargs):
        conditions.append((sample.copy(), negative_condition))
        assert sample["token_length"] == sum(
            Geometry()
            .token_layout(len(sample["action"]), *sample["image_size"], len(sample["text_token_ids"]))
            .values()
        )
        return dict(video_latents=sample["video_latents"], action=sample["action"], seeds={})

    monkeypatch.setattr(EdgeVisionEncoder, "from_checkpoint", staticmethod(load))
    monkeypatch.setattr(inference, "sample_block", predict)
    pipe = CausalCosmos3Pipeline(
        ConstantVelocity(),
        VAE(),
        processor,
        tokenize,
        dict(
            source=source,
            processor_path="edge-root",
            use_und_image=use_und_image,
            sampling=dict(history=1, guidance=guidance, negative_prompt="negative"),
        ),
    )
    for marker in (10, 25):
        initial.image.fill_(marker)
        initial.caption = f"move {marker}"
        result = rollout(pipe, initial)
        assert histories[-3].eq(marker).all() and histories[-1].eq(77).all()
        positive = conditions[-3][0]
        torch.testing.assert_close(result.und_input_ids, positive["text_token_ids"])
        for sample, negative in conditions[-3:]:
            assert sample["text_token_ids"] is positive["text_token_ids"]
            if use_und_image:
                assert sample["und_image_features"] is positive["und_image_features"]
                assert sample["und_image_features"].eq(marker).all()
            if guidance == 1:
                assert negative is None
            elif use_und_image:
                assert negative["und_image_features"] is positive["und_image_features"]
                assert negative["und_image_start"] == 2 and sample["und_image_start"] == 1
    assert len(tokenized) == (2 if guidance == 1 else 4)
    assert len(vision_calls) == (2 if use_und_image else 0)
    assert loads == (["edge-root"] if use_und_image else [])
    if use_und_image:
        assert [int(image[0, 0, 0]) for _, image in tokenized] == ([10, 25] if guidance == 1 else [10, 10, 25, 25])


def test_image_cfg_packs_each_branch_positions_and_shared_features_with_real_model():
    sample = payload_sample("policy", actions=32)
    config = tiny_config()
    recorded = []

    class RecordedModel(Cosmos3Model):
        def forward(self, **inputs):
            recorded.append((inputs["und_image_rows"].clone(), inputs["und_image_features"].clone()))
            return super().forward(**inputs)

    with ops_config_scope(eager_ops_config()):
        model = RecordedModel(config).eval()
    features = torch.randn(2, config.hidden_size)
    sample["token_length"] += 4 - len(sample["text_token_ids"])
    sample.update(
        text_token_ids=torch.tensor([1, 2, 2, 3]), und_grid=(1, 2), und_image_start=1, und_image_features=features
    )
    negative = dict(
        text_token_ids=torch.tensor([0, 1, 2, 2, 3]), und_grid=(1, 2), und_image_start=2, und_image_features=features
    )
    generated = sample_block(model, sample, 0, steps=2, guidance=2, negative_condition=negative)
    assert torch.isfinite(generated["action"]).all()
    assert [rows.tolist() for rows, _ in recorded] == [[1, 2], [2, 3]] * 2
    for _, packed in recorded:
        torch.testing.assert_close(packed, features)
    assert sample["und_image_start"] == 1
    with pytest.raises(ValueError, match="complete negative_condition"):
        sample_block(model, sample, 0, guidance=2, negative_text_ids=torch.tensor([0]))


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
        und_text="<|im_start|>user\nmove<|im_end|>",
    )
    with av.open(str(output / "generated.mp4")) as container:
        assert float(container.streams.video[0].average_rate) == 6.25
        assert len(list(container.decode(video=0))) == 1
    with np.load(output / "actions.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["actions"], actions.numpy())
        np.testing.assert_array_equal(stored["action_timestamps"], result.action_timestamps.numpy())
        assert stored["actions"].shape[0] == 3
    run = json.loads((output / "run.json").read_text())
    assert run["und_text"] == "<|im_start|>user\nmove<|im_end|>"
    assert "und_input_ids" not in run
    assert run["video_fps"] == 6.25 and run["valid_actions"] == 3
    assert run["identity"]["preprocessing"]["canvas"] == [32, 32]
    assert (output / "actions.svg").stat().st_size > 0
    with pytest.raises(FileExistsError):
        save_result(result, output, config={}, checkpoint=tmp_path / "ckpt", identity={})
