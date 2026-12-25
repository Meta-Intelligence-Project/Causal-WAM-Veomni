"""Inference contracts: causality, frozen conditions, CFG and physical feedback."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from safetensors.torch import save_file

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tests.models.compare import eager_ops_config, ops_config_scope
from tests.models.diffusers.test_causal_cosmos3 import FULL_EXPERT, SPARSE_EXPERT, fixed_inputs, tiny_config
from tests.models.diffusers.test_causal_cosmos3_packing import payload_sample
from veomni.arguments.arguments_types import OpsImplementationConfig
from veomni.data.causal_cosmos3.readers.observation import InitialObservation, validate_feedback
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor, Geometry
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.fixed_step import FixedStepSampler
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.inference_cache import (
    CachedIDMInference,
    CachedPolicyInference,
)
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.packing import pack_model_inputs
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.patching import patchify_video
from veomni.models.diffusers.causal_cosmos3.cosmos3_core.unipc import FlowUniPCMultistepScheduler
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import Cosmos3Model
from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline, load_trained_model
from veomni.models.diffusers.causal_cosmos3.inference.offline_runner import CausalCosmos3OfflineRunner
from veomni.utils.device import IS_NPU_AVAILABLE


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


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
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(patch_size=2)
    model.config.fixed_step_sampler_config = dict(t_list=[0.999, 0.5], sample_type="sde")
    options = dict(guidance=3, guidance_interval=[200, 800], normalize_cfg=True, fixed_step_sampler_config=None)
    if override:
        options["fixed_step_sampler_config"] = dict(t_list=[0.75], sample_type="sde")
    config = dict(source=source, sampling=options)
    pipe = CausalCosmos3Pipeline(
        model, SimpleNamespace(reset_stream=lambda: None), processor, lambda text: [1, 2], config
    )
    expected = options["fixed_step_sampler_config"] if override else model.config.fixed_step_sampler_config
    assert pipe.sampling_options["fixed_step_sampler_config"] == expected
    assert pipe.config["sampling"]["fixed_step_sampler_config"] == expected
    assert pipe.sampling_options["guidance"] == pipe.config["sampling"]["guidance"] == 1
    assert pipe.sampling_options["guidance_interval"] == [200, 800]
    assert pipe.sampling_options["normalize_cfg"]
    assert config["sampling"]["guidance"] == 3


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("mode", ["teacher_forcing", "rollout"])
@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_cli_forwards_sampling_extensions_and_exports_resolved_config(tmp_path, monkeypatch, normalize, mode, task):
    import tasks.infer.infer_causal_cosmos3 as cli
    import veomni.models.diffusers.causal_cosmos3.inference as inference

    _, processor, source = feedback_fixture()
    path = tmp_path / "inference.yaml"
    path.write_text(
        yaml.safe_dump(
            dict(device="mock_device", source=source, sampling=dict(normalize_cfg=not normalize, npu_graph=True))
        )
    )
    saved = {}
    devices = []

    def build(checkpoint, config):
        model = torch.nn.Linear(1, 1)
        model.config = SimpleNamespace(patch_size=2)
        pipe = CausalCosmos3Pipeline(
            model, SimpleNamespace(reset_stream=lambda: None), processor, lambda text: [1, 2], config
        )
        pipe.loading_report = {}
        monkeypatch.setattr(
            CausalCosmos3OfflineRunner,
            mode,
            lambda *args, **kwargs: SimpleNamespace(
                semantics="test", actions=torch.zeros(3, 55), video=torch.zeros(3, 8, 32, 32)
            ),
        )
        return pipe

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setattr(torch, "get_device_module", lambda device: SimpleNamespace(set_device=devices.append))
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
            mode,
            "--task",
            task,
            "--return-video",
            "--dataset",
            "unused",
            "--max-actions",
            "3",
            "--context-mode",
            "sliding",
            "--window-source",
            "latent",
            "--max-blocks",
            "4",
            "--guidance",
            "3",
            "--guidance-interval",
            "200",
            "800",
            "--no-npu-graph",
            "--normalize-cfg" if normalize else "--no-normalize-cfg",
            "--fixed-step-sigmas",
            "0.999",
            "0.5",
            "--output",
            str(tmp_path / "result"),
        ],
    )
    cli.main()
    assert saved["task"] == task
    assert {"observation_mode", "kv_cache"}.isdisjoint(saved["sampling"])
    assert saved["sampling"]["max_blocks"] == 4
    assert saved["sampling"]["context_mode"] == "sliding"
    assert saved["sampling"]["window_source"] == "latent"
    assert "history" not in saved["sampling"]
    assert devices == ["mock_device"]
    assert saved["sampling"]["guidance"] == 1
    assert saved["sampling"]["guidance_interval"] == [200, 800]
    assert saved["sampling"]["npu_graph"] is False
    assert saved["sampling"]["normalize_cfg"] is normalize
    assert saved["sampling"]["fixed_step_sampler_config"] == dict(t_list=[0.999, 0.5], sample_type="sde")


@pytest.mark.parametrize("format_name", ["safetensors", "bin"])
@pytest.mark.parametrize("expert", [{}, dict(num_hidden_layers=4, **SPARSE_EXPERT)], ids=["shared", "sparse"])
def test_complete_checkpoint_loads_and_missing_action_or_state_fails(tmp_path, format_name, expert):
    config = tiny_config(
        action_dim=55, state_dim=55, fixed_step_sampler_config=dict(t_list=[0.999, 0.5], sample_type="sde"), **expert
    )
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    checkpoint = tmp_path / "weights"
    checkpoint.mkdir()
    config.save_pretrained(checkpoint)

    def save_weights(tensors):
        if format_name == "bin":
            torch.save(tensors, checkpoint / "pytorch_model.bin")
        else:
            save_file(tensors, checkpoint / "model.safetensors")

    state = model.state_dict()
    save_weights(state)
    restored = load_trained_model(checkpoint, dtype=torch.float32)
    assert restored.weight_loading_report["mode"] == "complete"
    assert restored.config.fixed_step_sampler_config == config.fixed_step_sampler_config
    for key, value in state.items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    inputs = fixed_inputs()
    for key in ("action_tokens", "state_tokens", "action_mask", "state_mask"):
        inputs[key] = torch.nn.functional.pad(inputs[key], (0, 51))
    with torch.no_grad():
        expected = model(**inputs, attention_backend="dense")
        actual = restored(**inputs, attention_backend="dense")
    torch.testing.assert_close(actual.video, expected.video, atol=0, rtol=0)
    torch.testing.assert_close(actual.action, expected.action, atol=0, rtol=0)
    required = ["state_proj_in.weight", "action_proj_out.weight"]
    if expert:
        required.append("layers.0.self_attn.action_q_proj.weight")
    for key in required:
        broken = {name: value for name, value in state.items() if name != key}
        save_weights(broken)
        with pytest.raises(ValueError, match="Missing Cosmos3 weights"):
            load_trained_model(checkpoint, dtype=torch.float32)


def test_safetensors_preserves_nonpersistent_buffers_and_requires_checkpoint_config(tmp_path, monkeypatch):
    from veomni.models.diffusers.causal_cosmos3.inference import pipeline

    config = tiny_config(action_dim=55, state_dim=55)
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(config)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    with pytest.raises(FileNotFoundError, match="model_assets/config.json") as error:
        load_trained_model(tmp_path)
    assert str(tmp_path / "config.json") in str(error.value)
    config.save_pretrained(tmp_path)
    original_builder = pipeline._empty_model
    buffer = torch.arange(8, dtype=torch.float32)

    def build_with_buffer(*args, **kwargs):
        result = original_builder(*args, **kwargs)
        result.register_buffer("derived_buffer", buffer.clone(), persistent=False)
        return result

    monkeypatch.setattr(pipeline, "_empty_model", build_with_buffer)
    restored = load_trained_model(tmp_path, dtype=torch.bfloat16)
    torch.testing.assert_close(restored.derived_buffer, buffer, atol=0, rtol=0)
    for key, value in model.state_dict().items():
        actual = restored.state_dict()[key]
        torch.testing.assert_close(actual, value.to(actual.dtype), atol=0, rtol=0)
    assert not torch.distributed.is_initialized()


def test_pipeline_rejects_external_model_config(tmp_path):
    with pytest.raises(ValueError, match="model_config is no longer supported"):
        CausalCosmos3Pipeline.from_pretrained(tmp_path, {"model_config": "/another/run/config.json"})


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

    if change == "offset":
        source["columns"]["target_offset"] = 0
    if change == "field":
        source["columns"]["state"] = "state_unified"
    if change == "mask":
        initial.action_mask[1] = True
    if change == "mapping":
        processor.action_mapping = [1, 0] + list(range(2, 55))
    if change in ("offset", "field"):
        validate_feedback(source, processor, Geometry(), initial.state_mask, initial.action_mask)
        return
    with pytest.raises(ValueError):
        validate_feedback(source, processor, Geometry(), initial.state_mask, initial.action_mask)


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
    assert vae.vae.cleared == 2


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


class RecordingVAE:
    """Track input provenance and return distinguishable observation/prediction pixels."""

    def __init__(self):
        self.inputs, self.decodes = [], []
        self.reset_stream()

    def reset_stream(self):
        self.first = True

    def encode_stream(self, pixels):
        self.inputs.append(pixels.clone())
        self.hw = pixels.shape[-2:]
        return pixels[:2, ::4, ::16, ::16].float()

    def decode_stream(self, latent, *, commit_cache=True):
        self.decodes.append((commit_cache, latent))
        frames = 1 + (latent.shape[1] - 1) * 4 if self.first else latent.shape[1] * 4
        if commit_cache:
            self.first = False
        return torch.full((3, frames, *self.hw), len(self.decodes), dtype=torch.uint8)


def block_fixture(*, return_video=False, sampling=None, task="policy"):
    from veomni.models.diffusers.causal_cosmos3.inference import BlockInput

    initial, processor, source = feedback_fixture()
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55))
    config = dict(source=source, fps=60, return_video=return_video, sampling={"steps": 1, **(sampling or {})})
    pipe = CausalCosmos3Pipeline(model, RecordingVAE(), processor, lambda prompt: [1, 2] if prompt else [3], config)
    return pipe, BlockInput(initial.image, initial.state, initial.state_mask, initial.action_mask, task)


@pytest.mark.parametrize(
    "variant,expert",
    [
        ("edge", {}),
        ("edge", FULL_EXPERT),
        ("edge", SPARSE_EXPERT),
        ("nano", dict(FULL_EXPERT, action_hidden_size=16, action_intermediate_size=32)),
    ],
    ids=["shared", "full", "sparse", "nano-narrow"],
)
@torch.no_grad()
def test_policy_cache_matches_dense_training_forward_across_blocks(variant, expert):
    """Check target-only time conditioning, sparse layers, state visibility and GQA."""
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(variant, num_hidden_layers=4, **expert)).eval()
    sample = payload_sample(actions=64, height=4, width=4, history=5)
    measured = sample["video_latents"]
    video = measured.flip(1)
    action = sample["action"].flip(0)
    times = torch.tensor([0.0, 750.0, 750.0, 0.0, 0.0])
    inputs, (span,), _ = pack_model_inputs([sample], [video], [action], timesteps=[times])
    expected = model(**inputs, attention_backend="dense")
    cache = CachedPolicyInference(
        model,
        (2, 4, 4),
        text_ids=sample["text_token_ids"],
        block_size=2,
        actions_per_block=32,
        conditioning_fps=sample["conditioning_fps"],
        conditioning_fps_action=sample["conditioning_fps_action"],
    )
    for block in range(2):
        start = 1 + block * 2
        left = max(0, start - 2)
        cache.update(measured[:, left:start], start_frame=left)
        rows = slice(32 * block, 32 * (block + 1))
        pred_video, pred_action = cache.predict_video_action(
            video[:, start : start + 2],
            action[rows],
            times[start],
            state=sample["states"][block : block + 1],
            state_mask=sample["state_mask"],
            action_mask=sample["action_mask"],
            tables=cache.prediction_tables(start),
        )
        patches = expected.video[span.current_video_rows].view(5, 4, -1)
        torch.testing.assert_close(patchify_video(pred_video, 2), patches[start : start + 2].flatten(0, 1))
        torch.testing.assert_close(pred_action, expected.action[rows])


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires NPU")
@torch.no_grad()
@pytest.mark.parametrize("source", ["rgb", "latent"])
def test_sparse_action_expert_cached_pipeline_on_npu(source):
    config = tiny_config(
        action_dim=55,
        state_dim=55,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        mrope_section=[16, 8, 8],
        use_action_expert=True,
        action_hidden_size=128,
        action_intermediate_size=256,
        action_num_attention_heads=2,
        action_layer_indices=[1],
    )
    path = Path(__file__).parents[3] / "configs/server/causal_cosmos3_server.yaml"
    ops = yaml.safe_load(path.read_text())["ops_implementation"]
    with ops_config_scope(OpsImplementationConfig(**ops)):
        model = Cosmos3Model(config).to(device="npu", dtype=torch.bfloat16)
    pipe, block = block_fixture(sampling=dict(max_blocks=4, window_source=source))
    pipe = CausalCosmos3Pipeline(
        model,
        pipe.vae,
        pipe.processor,
        pipe.tokenize,
        dict(pipe.config, attention_backend="npu_tnd"),
        device="npu",
    )
    for task in ("policy", "inverse_dynamics"):
        pipe.reset(prompt="move", fps=30)
        for index in range(6):
            pixels = block.pixels.expand(-1, 8, -1, -1) if index else block.pixels
            result = pipe.predict_next_block(replace(block, task=task, pixels=pixels))
            assert result.actions.shape == (32, 55) and torch.isfinite(result.actions).all()
            assert result.video_latents.shape == (2, 2, 2, 2) and torch.isfinite(result.video_latents).all()
            assert result.context_reset == (index >= 4)
        assert pipe.caches["cond"].frame_ids == (4, 5, 6, 7, 8, 9, 10)


@pytest.mark.parametrize(
    "options",
    [
        {"sampling": {"npu_graph": "false"}},
        {"sampling": {"npu_graph": True}},
        {"sampling": {"npu_graph": True, "max_blocks": 2}, "attention_backend": "npu_tnd", "device": "cpu"},
        {"sampling": {"npu_graph": True, "max_blocks": 2}, "attention_backend": "npu_tnd"},
        {"sampling": {"npu_graph": True, "max_blocks": 2}, "attention_backend": "grouped", "device": "npu:0"},
        {
            "sampling": {"npu_graph": True, "max_blocks": 2},
            "attention_backend": "npu_tnd",
            "dtype": "float32",
            "device": "npu:0",
        },
    ],
)
def test_invalid_policy_graph_rejected_before_loading(options):
    with pytest.raises(ValueError, match="npu_graph"):
        CausalCosmos3Pipeline.from_pretrained("unused", options)


@pytest.mark.parametrize("mode,source", [("reset", "rgb"), ("sliding", "rgb"), ("sliding", "latent")])
def test_policy_graph_rebinds_window_and_episode_inputs(monkeypatch, mode, source):
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core import inference_graph

    # Stand in for the device runtime only. Exercise the real layers and fixed-address buffers.
    def capture(video, run):
        output = run()

        def replay():
            for dst, src in zip(output, run(), strict=True):
                dst.copy_(src)

        return SimpleNamespace(replay=replay), output

    captures = Mock(side_effect=capture)
    monkeypatch.setattr(inference_graph, "_capture", captures)
    pipe, block = block_fixture(
        sampling=dict(steps=2, guidance=2, max_blocks=2, context_mode=mode, window_source=source)
    )
    assert pipe._policy_graphs is None
    graphs = {}

    def episode(pool, ids, fps):
        pipe._policy_graphs = pool
        pipe.tokenize = lambda prompt: ids
        pipe.reset(prompt="move", fps=fps)
        results = []
        for i in range(4):
            pixels = torch.full((3, 8 if i else 1, 32, 32), 10 + i + fps, dtype=torch.uint8)
            results.append(pipe.predict_next_block(replace(block, pixels=pixels)))
        return results

    for ids, fps, count in [([1, 2], 30, 4), ([3, 4], 25, 4), ([5, 6, 7], 25, 6)]:
        expected = episode(None, ids, fps)
        actual = episode(graphs, ids, fps)
        # Two positions for each branch. A longer prompt replaces only the conditional graphs.
        assert len(graphs) == 4 and captures.call_count == count
        for ref, result in zip(expected, actual, strict=True):
            torch.testing.assert_close(result.video_latents, ref.video_latents, atol=0, rtol=0)
            torch.testing.assert_close(result.actions, ref.actions, atol=0, rtol=0)

    graphs["cond", 1].graph.replay = Mock(side_effect=RuntimeError("injected replay failure"))
    with pytest.raises(RuntimeError, match="injected replay failure"):
        episode(graphs, ids, fps)
    assert pipe.needs_reset and not graphs and not pipe.caches
    episode(graphs, ids, fps)
    assert len(graphs) == 4 and not pipe.needs_reset


@pytest.mark.launch_plan(provider=LaunchSpec())
@pytest.mark.skipif(not IS_NPU_AVAILABLE, reason="requires NPU")
@pytest.mark.parametrize("mode", ["sliding", "reset"])
@torch.no_grad()
def test_policy_graph_matches_eager_on_npu(mode):
    config = tiny_config(
        action_dim=55, state_dim=55, hidden_size=256, intermediate_size=512, head_dim=64, mrope_section=[16, 8, 8]
    )
    path = Path(__file__).parents[3] / "configs/server/causal_cosmos3_server.yaml"
    ops = yaml.safe_load(path.read_text())["ops_implementation"]
    with ops_config_scope(OpsImplementationConfig(**ops)):
        model = Cosmos3Model(config).to(device="npu", dtype=torch.bfloat16)
    fixture, block = block_fixture(sampling=dict(max_blocks=2, steps=3, context_mode=mode))
    config = dict(fixture.config, attention_backend="npu_tnd")
    eager = CausalCosmos3Pipeline(model, RecordingVAE(), fixture.processor, fixture.tokenize, config, device="npu")
    config["sampling"]["npu_graph"] = True
    replay = CausalCosmos3Pipeline(model, RecordingVAE(), fixture.processor, fixture.tokenize, config, device="npu")
    eager.reset(prompt="move", fps=30)
    replay.reset(prompt="move", fps=30)
    for i in range(4):
        pixels = torch.full((3, 8 if i else 1, 32, 32), 10 + i, dtype=torch.uint8)
        current = replace(block, pixels=pixels)
        ref = eager.predict_next_block(current)
        result = replay.predict_next_block(current)
        durations = result.timing
        assert durations["denoise_ms"] > 0 and durations["kv_update_ms"] > 0
        assert durations["vae_encode_ms"] >= 0  # RecordingVAE only transfers a tiny CPU slice.
        torch.testing.assert_close(result.video_latents, ref.video_latents, atol=0, rtol=0)
        torch.testing.assert_close(result.actions, ref.actions, atol=0, rtol=0)
    assert len(replay._policy_graphs) == 2


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "4"])
def test_invalid_max_blocks_rejected_before_loading(invalid):
    with pytest.raises(ValueError, match="max_blocks"):
        CausalCosmos3Pipeline.from_pretrained("unused", {"sampling": {"max_blocks": invalid}})


@pytest.mark.parametrize("option", [{"history": 32}, {"context_mode": "bad"}, {"window_source": "bad"}])
def test_invalid_context_rejected_before_loading(option):
    with pytest.raises(ValueError, match=next(iter(option))):
        CausalCosmos3Pipeline.from_pretrained("unused", {"sampling": option})


@pytest.mark.parametrize("mode,source", [("reset", "rgb"), ("sliding", "rgb"), ("sliding", "latent")])
def test_rollout_reanchors_on_generated_endpoint_and_keeps_absolute_ranges(monkeypatch, mode, source):
    from veomni.models.diffusers.causal_cosmos3.inference import offline_runner

    pipe, _ = block_fixture(return_video=True, sampling=dict(max_blocks=2, context_mode=mode, window_source=source))
    initial, _, _ = feedback_fixture(horizon=67)
    monkeypatch.setattr(offline_runner, "read_initial_observation", lambda *args, **kwargs: initial)
    result = offline_runner.CausalCosmos3OfflineRunner(pipe).rollout(dataset="fixture", horizon=67)
    assert [record["context_reset"] for record in result.blocks] == [False, False, True]
    if mode == "reset":
        assert [pixels.shape[1] for pixels in pipe.vae.inputs] == [1, 8, 1]
        assert torch.equal(pipe.vae.inputs[-1], result.video[:, 15:16])
    elif source == "rgb":
        assert [pixels.shape[1] for pixels in pipe.vae.inputs] == [1, 8, 1, 8]
        assert torch.equal(pipe.vae.inputs[-2], result.video[:, 7:8])
        assert torch.equal(pipe.vae.inputs[-1], result.video[:, 8:16])
    else:
        assert [pixels.shape[1] for pixels in pipe.vae.inputs] == [1, 8, 8]
        assert torch.equal(pipe.vae.inputs[-1], result.video[:, 8:16])
    assert result.blocks[-1]["latent_range"] == (5, 7)
    assert result.blocks[-1]["action_range"] == (64, 96)
    assert result.blocks[-1]["video_range"] == (17, 25)
    assert len(result.actions) == 67 and result.video.shape[1] == 24


@pytest.mark.parametrize("return_video", [True, False])
def test_pipeline_commit_validation_and_independent_snapshots(return_video):
    pipe, block = block_fixture(return_video=return_video)
    for binding in ({}, {"prompt": "move"}, {"fps": 30}):
        pipe.reset(**binding)
        with pytest.raises(ValueError, match="prompt and fps"):
            pipe.predict_next_block(block)
    assert pipe.vae.inputs == []
    pipe.reset(prompt="move", fps=30)
    first = pipe.predict_next_block(block)
    first_timing = first.timing.copy()
    assert set(first_timing) == {"vae_encode_ms", "kv_update_ms", "denoise_ms"}
    assert all(isinstance(cache, CachedPolicyInference) for cache in pipe.caches.values())
    assert pipe.next_latent_index == 1 and first.latent_range == (1, 3) and first.action_range == (0, 32)
    assert first.video_range == (1, 9) and first.valid_video_frames == 8
    for binding in (
        {"fps": True},
        {"fps": float("nan")},
        {"fps": float("inf")},
        {"fps": 0},
        {"fps": -2},
        {"prompt": " "},
    ):
        with pytest.raises(ValueError):
            pipe.reset(**binding)
        assert pipe.caption == "move" and pipe.fps == 30 and pipe.next_latent_index == 1
    snapshot = pipe.get_video_prediction()
    assert snapshot.eq(2).all()
    if return_video:
        first.video.zero_()
    else:
        assert first.video is None
    snapshot.zero_()
    second = replace(block, pixels=block.pixels.expand(-1, 8, -1, -1))
    for invalid in (
        block,  # A feedback block requires more than the initial RGB frame.
        replace(second, task="inverse_dynamics"),
        replace(second, state_mask=~block.state_mask),
        replace(second, pixels=block.pixels.float()),
    ):
        with pytest.raises(ValueError):
            pipe.predict_next_block(invalid)
    assert len(pipe.vae.inputs) == 1 and not pipe.needs_reset
    result = pipe.predict_next_block(second)
    assert result.actions.shape == (32, 55) and result.action_range == (32, 64) and result.video_range == (9, 17)
    assert result.latent_range == (3, 5) and pipe.next_latent_index == 3
    assert [commit for commit, _ in pipe.vae.decodes] == [True, False, True, False]
    assert pipe.vae.decodes[-1][1] is result.video_latents
    assert result.seeds != first.seeds
    snapshot = pipe.get_video_prediction()
    third = pipe.predict_next_block(second)
    assert first.timing is not result.timing and result.timing is not third.timing
    assert third.actions.shape == (32, 55) and third.action_range == (64, 96)
    pipe.reset()
    assert pipe.get_video_prediction() is None and not pipe.caches and pipe.next_latent_index == 0
    assert snapshot[:, :8].eq(2).all() and snapshot[:, 8:].eq(4).all()
    pipe.reset(prompt="move", fps=30)
    pipe.predict_next_block(replace(block, task="inverse_dynamics"))
    assert first.timing == first_timing
    assert all(isinstance(cache, CachedIDMInference) for cache in pipe.caches.values())


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
@pytest.mark.parametrize(
    "mode,horizon", [("teacher_forcing", 3), ("teacher_forcing", 35), ("rollout", 3), ("rollout", 35)]
)
def test_runner_feedback_tail_and_export(monkeypatch, tmp_path, task, mode, horizon):
    import av
    import numpy as np

    from veomni.models.diffusers.causal_cosmos3.inference import offline_runner, save_result

    pipe, block = block_fixture(return_video=mode == "rollout", task=task)
    initial, _, _ = feedback_fixture(horizon)
    initial.timestamp = 3.0
    runner = offline_runner.CausalCosmos3OfflineRunner(pipe)
    if mode == "teacher_forcing":
        sample = dict(
            caption="move",
            conditioning_fps_action=30,
            real_action_steps=horizon,
            identity={"episode": 2},
            anchors=torch.stack((initial.state, initial.state + 3)),
            video=torch.arange(17, dtype=torch.uint8)[None, :, None, None].expand(3, -1, 32, 32),
            state_mask=block.state_mask,
            action_mask=block.action_mask,
            ground_truth_actions=torch.zeros(64, 55),
            timestamps=3 + torch.arange(65, dtype=torch.float64) / 20,
        )
        monkeypatch.setattr(offline_runner, "read_teacher_window", lambda *args, **kw: sample)
        result = runner.teacher_forcing("dataset", 2, 0, horizon, task=task)
        assert result.identity == sample["identity"]
        assert torch.equal(result.ground_truth_video_timestamps, sample["timestamps"][: horizon + 1 : 4])
        assert torch.equal(result.ground_truth_video, sample["video"][:, : 1 + horizon // 4])
        if horizon > 32:
            assert torch.equal(pipe.vae.inputs[1], sample["video"][:, 1:9])
            assert result.blocks[1]["anchor"] == sample["anchors"][1].tolist()
    else:

        def read(path, **options):
            assert options["fps"] == 30 and options["horizon"] == horizon
            initial.identity = {"input_npz": path}
            return initial

        monkeypatch.setattr(offline_runner, "read_npz_observation", read)
        result = runner.rollout(input_npz="initial.npz", fps=30, horizon=horizon, task=task)
        assert result.identity == {"input_npz": "initial.npz"}
        assert result.blocks[-1]["feedback_state"] == result.actions[-1].tolist()
        if horizon > 32:
            assert torch.equal(pipe.vae.inputs[1], result.video[:, :8])
            assert result.blocks[1]["anchor"] == result.actions[31].tolist()
    count = (horizon + 31) // 32
    assert [item.shape[1] for item in pipe.vae.inputs] == [1, 8][:count]
    assert result.video.shape == (3, count * 8, 32, 32) and result.video[:, :8].eq(2).all()
    assert [record["observation_start_frame"] for record in result.blocks] == [0, 1][:count]
    assert len(result.actions) == horizon and result.video_fps == 7.5
    assert result.blocks[-1]["valid_steps"] == 3
    assert result.blocks[-1]["geometry"]["padded_action_steps"] == 29
    assert result.action_timestamps.tolist() == (3 + torch.arange(1, horizon + 1, dtype=torch.float64) / 30).tolist()
    assert result.video_timestamps.tolist() == (3 + torch.arange(1, count * 8 + 1, dtype=torch.float64) / 7.5).tolist()
    assert pipe.next_latent_index == 0 and pipe.get_video_prediction() is None
    out = save_result(result, tmp_path, config=dict(pipe.config, task=task), checkpoint="fixture", identity={})
    records = [json.loads(line) for line in (out / "blocks.jsonl").read_text().splitlines()]
    for record, block_record in zip(records, result.blocks, strict=True):
        assert record["timing"] == block_record["timing"]
        assert set(record["timing"]) == {"vae_encode_ms", "kv_update_ms", "denoise_ms"}
    metadata = json.loads((out / "run.json").read_text())
    assert metadata["config"]["task"] == task
    assert "idm_algorithm" not in metadata
    with np.load(out / "actions.npz") as data:
        assert len(data["video_timestamps"]) == 8 * count and int(data["video_frames"]) == count * 8
        assert ("ground_truth_video_timestamps" in data) == (mode == "teacher_forcing")
    names = ["generated"] + (["ground_truth"] if mode == "teacher_forcing" else [])
    assert sorted(p.stem for p in out.glob("*.mp4")) == names
    for name in names:
        with av.open(str(out / f"{name}.mp4")) as container:
            assert float(container.streams.video[0].average_rate) == 7.5
            assert len(list(container.decode(video=0))) == (count * 8 if name == "generated" else 1 + horizon // 4)


@pytest.mark.parametrize("fixed", [False, True])
def test_idm_stages_have_independent_complete_schedules_and_scoped_suffix(monkeypatch, fixed):
    pipe, block = block_fixture(
        task="inverse_dynamics",
        sampling=dict(steps=20, guidance=2, fixed_step_sampler_config=dict(t_list=[0.9, 0.4]) if fixed else None),
    )
    events = []
    original_predict = CachedIDMInference.predict_video
    original_action = CachedIDMInference.predict_action
    state_projection = Mock(return_value=None)

    def video(cache, noisy, time, *, tables):
        assert cache._condition is None
        events.append(("video", len(cache.text_ids), float(time)))
        attend = cache.attend
        video_tokens = cache.block_size * cache.patches
        expected_keys = len(cache.text_ids) + len(cache.frame_ids) * cache.patches + video_tokens

        def video_attention(q, k, v):
            assert len(q) == video_tokens and len(k) == len(v) == expected_keys
            return attend(q, k, v)

        with monkeypatch.context() as scoped:
            scoped.setattr(cache, "attend", video_attention)
            return original_predict(cache, noisy, time, tables=tables)

    def action(cache, noisy, time, **kwargs):
        assert cache.frame_ids == (0,) and cache._condition[0] == 1
        assert kwargs["state"] is not None and kwargs["state_mask"] is not None
        assert all(len(layer.video_k) == 3 * cache.patches for layer in cache.layers)
        events.append(("action", len(cache.text_ids), float(time)))
        attend = cache.attend

        def action_attention(q, k, v):
            if len(q) == 1:  # Current state reads text and itself.
                assert len(k) == len(v) == len(cache.text_ids) + 1
            else:
                assert len(q) == len(noisy)
                assert len(k) == len(v) == len(cache.text_ids) + 3 * cache.patches + len(noisy) + 1
            return attend(q, k, v)

        with monkeypatch.context() as scoped:
            scoped.setattr(cache, "attend", action_attention)
            before = state_projection.call_count
            result = original_action(cache, noisy, time, **kwargs)
            assert state_projection.call_count == before + 1
            return result

    monkeypatch.setattr(CachedIDMInference, "predict_video", video)
    monkeypatch.setattr(CachedIDMInference, "predict_action", action)
    pipe.reset(prompt="move", fps=30)
    with pipe.model.state_proj_in.register_forward_pre_hook(state_projection):
        result = pipe.predict_next_block(block)
    assert state_projection.call_count == sum(stage == "action" for stage, _, _ in events)
    assert set(result.seeds) == {"video", "action"}
    assert "action" not in result.seeds["video"] and "video" not in result.seeds["action"]
    for name in pipe.caches:
        cache = pipe.caches[name]
        assert cache._condition is None and cache.frame_ids == (0,)
        assert all(len(layer.video_k) == cache.patches for layer in cache.layers)
        schedule = [(stage, t) for stage, width, t in events if width == len(cache.text_ids)]
        steps = 2 if fixed else 20
        assert [stage for stage, _ in schedule] == ["video"] * steps + ["action"] * steps
        assert [t for _, t in schedule[:steps]] == [t for _, t in schedule[steps:]]
    assert [commit for commit, _ in pipe.vae.decodes] == [True, False]


def test_matching_legacy_streaming_settings_are_omitted_from_effective_config():
    pipe, _ = block_fixture(sampling={"kv_cache": True, "observation_mode": "streaming"})
    assert {"observation_mode", "kv_cache"}.isdisjoint(pipe.config["sampling"])


@pytest.mark.parametrize("key,value", [("kv_cache", False), ("kv_cache", "true"), ("observation_mode", "window")])
def test_incompatible_legacy_settings_identify_yaml_key_before_loading(key, value):
    with pytest.raises(ValueError, match=rf"Remove sampling\.{key} "):
        CausalCosmos3Pipeline.from_pretrained("unused", {"sampling": {key: value}})


def test_removed_modes_and_entrypoints_fail_before_loading():
    from veomni.models.diffusers.causal_cosmos3 import inference
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core import inference_cache, vae
    from veomni.models.diffusers.causal_cosmos3.inference import BlockInput, sampling

    for options in (
        {"task": "all"},
        {"task": "forward_dynamics"},
        {"sampling": {"initial_noise": {}}},
    ):
        with pytest.raises(ValueError):
            CausalCosmos3Pipeline.from_pretrained("unused", options)
    for module, names in (
        (
            inference,
            (
                "encode_cached_observation",
                "create_policy_caches",
                "compact_policy_sample",
                "teacher_forcing",
                "rollout",
                "ObservationSequence",
            ),
        ),
        (inference_cache, ("OnlinePolicyKVCache",)),
        (vae, ("StreamingVideoEncoder",)),
        (CausalCosmos3Pipeline, ("teacher_forcing", "rollout", "decode_video")),
    ):
        assert all(not hasattr(module, name) for name in names)
    with pytest.raises(TypeError, match="initial_noise"):
        sampling.sample_block({}, {}, initial_noise={})
    with pytest.raises(TypeError, match="condition_video"):
        BlockInput(condition_video=object())


@pytest.mark.parametrize("failure", ["update", "observed_decode", "prefill", "action", "restore", "predicted_decode"])
def test_partial_failure_requires_reset_and_preserves_successful_rgb(monkeypatch, failure):
    from contextlib import contextmanager

    pipe, block = block_fixture(task="inverse_dynamics", sampling=dict(guidance=2))
    pipe.reset(prompt="move", fps=30)
    pipe.predict_next_block(block)
    branches = dict(pipe.caches)
    cache = branches["uncond"]

    def fail(*args, **kwargs):
        raise RuntimeError(f"injected {failure}")

    if failure == "update":
        monkeypatch.setattr(cache, "update", fail)
    elif failure.endswith("decode"):
        real_decode = pipe.vae.decode_stream

        def decode(latent, *, commit_cache=True):
            if commit_cache == (failure == "observed_decode"):
                fail()
            return real_decode(latent, commit_cache=commit_cache)

        monkeypatch.setattr(pipe.vae, "decode_stream", decode)
    elif failure == "action":
        monkeypatch.setattr(cache, "predict_action", fail)
    else:
        original = cache.temporary_video

        @contextmanager
        def faulty(*args):
            if failure == "prefill":
                fail()
            with original(*args):
                yield
            fail()

        monkeypatch.setattr(cache, "temporary_video", faulty)
    second = replace(block, pixels=block.pixels.expand(-1, 8, -1, -1))
    with pytest.raises(RuntimeError, match="injected"):
        pipe.predict_next_block(second)
    assert pipe.needs_reset and not pipe.caches and pipe.vae.first
    assert pipe.timing.totals is None and not pipe.timing.events
    assert pipe.next_latent_index == (1 if failure in ("update", "observed_decode") else 3)
    assert all(c._condition is None for c in branches.values())
    assert pipe.get_video_prediction().shape[1] == 8
    with pytest.raises(RuntimeError, match="reset"):
        pipe.predict_next_block(second)
    pipe.reset()
    assert pipe.next_latent_index == 0 and pipe.get_video_prediction() is None


@torch.no_grad()
def test_temporary_kv_alias_isolation_and_absolute_positions(monkeypatch):
    from contextlib import contextmanager

    from veomni.models.diffusers.causal_cosmos3.cosmos3_core import mrope

    pipe, block = block_fixture(task="inverse_dynamics", sampling=dict(guidance=2))
    pipe.reset(prompt="move", fps=30)
    calls = []
    impl = mrope.get_3d_mrope_ids_vae_tokens

    def positions(*args, **kwargs):
        result = impl(*args, **kwargs)
        calls.append((args[:4], kwargs["start_frame_offset"], kwargs["fps"], float(result[0][0, 0])))
        return result

    monkeypatch.setattr(mrope, "get_3d_mrope_ids_vae_tokens", positions)
    original = CachedIDMInference.temporary_video

    @contextmanager
    def scope(cache, *args):
        measured = cache.layers
        prefix = [(l.video_k.clone(), l.video_v.clone()) for l in measured]
        ids = cache.frame_ids
        with original(cache, *args):
            assert cache.frame_ids == ids
            for layer in cache.layers:
                layer.video_k[: cache.patches].zero_()
                layer.video_v[: cache.patches].zero_()
            yield
        assert cache.layers is measured and cache.frame_ids == ids
        assert all(
            torch.equal(k, l.video_k) and torch.equal(v, l.video_v) for (k, v), l in zip(prefix, measured, strict=True)
        )

    monkeypatch.setattr(CachedIDMInference, "temporary_video", scope)
    pipe.predict_next_block(block)
    pipe.predict_next_block(replace(block, pixels=block.pixels.expand(-1, 8, -1, -1)))
    for branch in pipe.caches.values():
        assert branch.frame_ids == (0, 1, 2)
        branch_calls = [
            (shape[:3], start, fps, t) for shape, start, fps, t in calls if shape[3] == branch.position_offset
        ]
        assert [start for _, start, _, _ in branch_calls] == [0, 1, 0, 1, 1, 3, 2, 33]
        assert branch_calls[0][-1] == branch.position_offset
        assert [fps for _, _, fps, _ in branch_calls] == [7.5, 7.5, 7.5, 30, 7.5, 7.5, 7.5, 30]


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
@pytest.mark.parametrize("mode,source", [("reset", "rgb"), ("sliding", "rgb"), ("sliding", "latent")])
def test_segment_local_mrope_keeps_global_ranges_and_seeds(monkeypatch, task, mode, source):
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core import mrope
    from veomni.models.diffusers.causal_cosmos3.inference.sampling import noise_seed

    pipe, block = block_fixture(
        task=task, sampling=dict(max_blocks=4, context_mode=mode, window_source=source, guidance=2)
    )
    pipe.reset(prompt="move", fps=30)
    feedback = replace(block, pixels=block.pixels.expand(-1, 8, -1, -1))
    calls = {}
    original = mrope.get_3d_mrope_ids_vae_tokens

    def positions(*args, **kwargs):
        calls.setdefault(args[3], []).append((kwargs["start_frame_offset"], kwargs["fps"]))
        return original(*args, **kwargs)

    monkeypatch.setattr(mrope, "get_3d_mrope_ids_vae_tokens", positions)
    for index in range(9):
        calls.clear()
        result = pipe.predict_next_block(feedback if index else block)
        local = min(index, 3) if mode == "sliding" else index % 4
        # Sliding rebuilds the anchor followed by three separate clean blocks.
        replay = mode == "sliding" and index >= 4
        starts = [0, 1, 3, 5] if replay else [2 * local - 1 if local else 0]
        expected = [(start, 7.5) for start in starts] + [
            (2 * local + 1, 7.5),
            (2 * local, 7.5),
            (32 * local + 1, 30),
        ]
        assert len(calls) == 2
        for branch in pipe.caches.values():
            assert calls[branch.position_offset] == expected
            assert branch.frame_ids == tuple(range(2 * (index - local), 2 * index + 1))
        start = 2 * index + 1
        assert pipe.next_latent_index == start
        assert result.latent_range == (start, start + 2)
        assert result.action_range == (32 * index, 32 * (index + 1))
        assert result.video_range == (8 * index + 1, 8 * index + 9)
        seeds = result.seeds if task == "policy" else result.seeds["video"]
        assert seeds["video"] == noise_seed(pipe.sampling_options["seed"], start, "video")


def test_rollout_npz_default_fps_and_disabled_return(monkeypatch):
    from veomni.models.diffusers.causal_cosmos3.inference import offline_runner

    pipe, _ = block_fixture()
    runner = offline_runner.CausalCosmos3OfflineRunner(pipe)
    with pytest.raises(ValueError, match="return_video"):
        runner.rollout(input_npz="initial.npz")
    pipe, _ = block_fixture(return_video=True)
    initial, _, _ = feedback_fixture(3)

    def read(path, *, fps, **options):
        assert fps == pipe.config["fps"] == 60
        initial.fps = fps
        return initial

    monkeypatch.setattr(offline_runner, "read_npz_observation", read)
    assert offline_runner.CausalCosmos3OfflineRunner(pipe).rollout(input_npz="initial.npz", horizon=3).video_fps == 15


@pytest.mark.parametrize(
    "setting",
    [
        ["--task", "all"],
        ["--task", "forward_dynamics"],
        ["--history", "32"],
        ["--kv-cache"],
        ["--no-kv-cache"],
        ["--observation-mode", "streaming"],
    ],
)
def test_cli_removed_capabilities_fail_before_weights(monkeypatch, tmp_path, setting):
    from tasks.infer import infer_causal_cosmos3 as cli

    config = tmp_path / "infer.yaml"
    config.write_text("device: cpu\n")
    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", lambda *args: pytest.fail("loader reached"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer",
            "--config",
            str(config),
            "--mode",
            "teacher_forcing",
            "--dataset",
            "unused",
            "--checkpoint",
            "unused",
            "--output",
            str(tmp_path),
            *setting,
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_device_reset_failure_cannot_resume_old_prefix(monkeypatch):
    pipe, block = block_fixture()
    pipe.reset(prompt="move", fps=30)
    pipe.predict_next_block(block)

    def fail():
        raise RuntimeError("device reset failed")

    with monkeypatch.context() as patch:
        patch.setattr(pipe.vae, "reset_stream", fail)
        with pytest.raises(RuntimeError, match="device reset failed"):
            pipe.reset()
    assert pipe.needs_reset and not pipe.caches
    with pytest.raises(RuntimeError, match="requires reset"):
        pipe.predict_next_block(block)
    pipe.reset()
    assert not pipe.needs_reset and pipe.next_latent_index == 0
