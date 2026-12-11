"""Measured serving: segment boundaries, native sampling, and WebSocket lifetime."""

import copy
import io
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tasks.client_server.server import session as session_module
from tasks.client_server.server.adapter import Unified55Adapter
from tasks.client_server.server.session import CAMERA_KEYS, CausalInferenceSession, build_adapter
from tests.models.compare import eager_ops_config, ops_config_scope
from tests.models.diffusers.test_causal_cosmos3 import tiny_config
from tests.models.diffusers.test_causal_cosmos3_inference import ConstantVelocity
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import Cosmos3Model
from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


class ObservedVAE:
    """Stateful encoder double that requires explicit reset before a new first frame."""

    def __init__(self):
        self.inputs = []
        self.resets = 0

    def stream_encoder(self):
        owner = self

        class Stream:
            def reset(self):
                self.features = None
                owner.resets += 1

            def encode(self, video):
                first = self.features is None
                assert video.shape[1] == (1 if first else 8)
                owner.inputs.append(video.clone())
                self.features = video[:, -1:].clone()
                selected = video if first else video[:, 3::4]
                return selected[:2, :, ::16, ::16].float() / 255

        return Stream()

    def decode(self, latents):
        # Native temporal expansion: one initial frame, then four per latent.
        return torch.zeros(3, 1 + 4 * (latents.shape[1] - 1), 4, 6, dtype=torch.uint8)


def serving_session(*, max_blocks=4, real_model=False, task="policy", sampling=None):
    mask = torch.zeros(55, dtype=torch.bool)
    mask[list(range(6)) + list(range(7, 13)) + [28, 29]] = True
    statistics = dict(
        state=dict(low=[-100.0] * 55, high=[100.0] * 55, valid=mask.tolist()),
        action=dict(low=[-1.0] * 55, high=[1.0] * 55, valid=mask.tolist()),
        provenance=dict(sources=[dict(state_mask=mask.tolist(), action_mask=mask.tolist())]),
    )
    config = dict(
        task=task,
        source=dict(viewpoint="concat_view", resolution="256"),
        statistics=statistics,
        sampling=dict(steps=1, seed=42, fixed_step_sampler_config=dict(t_list=[0.5])),
    )
    config["sampling"].update(sampling or {})
    model = ConstantVelocity()
    if real_model:
        torch.manual_seed(63)
        with ops_config_scope(eager_ops_config()):
            model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55))
    pipe = CausalCosmos3Pipeline(model, ObservedVAE(), ActionProcessor(statistics), lambda text: [1, 2], config)
    session = CausalInferenceSession(pipe, fps=30, max_blocks=max_blocks)
    compose = session._compose
    # Keep real camera composition, but reduce the canvas for CPU model tests.
    session._compose = lambda cameras: compose(cameras)[:, :, ::12, ::14].contiguous()
    return session


def observation(step=0):
    frames = range(step - 31, step + 1) if step else [0]
    return dict(
        obs={key: np.stack([np.full((4, 6, 3), i % 256, dtype=np.uint8) for i in frames]) for key in CAMERA_KEYS},
        state=dict(
            joint_action=dict(left_arm=[step / 10] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        ),
        observation_step=step,
        executed_steps=32 if step else 0,
    )


def test_idm_stage_options_and_effective_checkpoint_schedule():
    session = serving_session(
        task="inverse_dynamics",
        sampling=dict(
            fixed_step_sampler_config=None,
            steps=6,
            shift=1.5,
            video=dict(steps=3, guidance=2),
            action=dict(steps=7, shift=2.0),
        ),
    )
    assert {
        stage: {key: options[key] for key in ("steps", "shift", "guidance")}
        for stage, options in session.pipe.idm_sampling_options.items()
    } == dict(
        video=dict(steps=3, shift=1.5, guidance=2),
        action=dict(steps=7, shift=2.0, guidance=1.0),
    )
    pipe = session.pipe
    pipe.model.config.fixed_step_sampler_config = dict(t_list=[0.9, 0.5])
    config = copy.deepcopy(pipe.config)
    config["sampling"]["action"]["fixed_step_sampler_config"] = dict(t_list=[0.7])
    inherited = CausalCosmos3Pipeline(pipe.model, pipe.vae, pipe.processor, pipe.tokenize, config)
    fixed = CausalInferenceSession(inherited, fps=30)
    fixed._compose = session._compose
    assert fixed.metadata["steps"] == 6  # Common configured steps, not the sum of stage schedules.
    fixed.infer(dict(observation(), prompt="Move."))
    # The checkpoint's two video steps and the action override's single step
    # are actually executed, with distilled guidance avoiding extra CFG calls.
    assert [(float(v.max()), float(a.max())) for v, a in pipe.model.times] == [(900, 0), (500, 0), (0, 700)]


@pytest.mark.parametrize("overrides", [dict(steps=0), dict(shift=-1), dict(guidance=float("nan"))])
def test_idm_invalid_stage_values_fail_in_sampler(overrides):
    session = serving_session(task="inverse_dynamics", sampling=dict(fixed_step_sampler_config=None, action=overrides))
    with pytest.raises(ValueError, match="steps, shift and guidance"):
        session.infer(dict(observation(), prompt="Move."))


def test_idm_unknown_stage_option_fails_at_startup():
    with pytest.raises(ValueError):
        serving_session(task="inverse_dynamics", sampling=dict(action=dict(shfit=3)))


def test_idm_action_stage_failure_requires_reset(monkeypatch):
    from veomni.models.diffusers.causal_cosmos3 import inference

    session = serving_session(task="inverse_dynamics")
    original = inference.sample_block
    stages = []

    def fail_action(*args, **kwargs):
        stages.append(kwargs["progress_label"])
        if kwargs["progress_label"] == "idm_action":
            raise RuntimeError("action stage failed")
        return original(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(inference, "sample_block", fail_action)
        with pytest.raises(RuntimeError, match="action stage failed"):
            session.infer(dict(observation(), prompt="Move.", record_video=True, reset=True))
    assert stages == ["idm_video", "idm_action"]
    assert session.needs_reset and session.latents is None and session.encoder.features is None
    assert session.revision == 0 and not session.video_segments
    with pytest.raises(ValueError, match="send reset"):
        session.infer(observation())
    assert session.infer(dict(observation(), prompt="Move.", reset=True))["revision"] == 1


@pytest.fixture
def sampled(monkeypatch):
    seen = []

    def zero_delta(model, sample, block, **options):
        seen.append((copy.deepcopy(sample), block, options["seed_block"]))
        return dict(
            action=torch.zeros_like(sample["action"]), video_latents=torch.full_like(sample["video_latents"], 999)
        )

    monkeypatch.setattr(session_module, "sample_block", zero_delta)
    monkeypatch.setattr(session_module, "sample_idm_block", zero_delta)
    return seen


@pytest.mark.parametrize("max_blocks", [1, 2, 4])
@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_segment_restart_resets_vae_history_and_positions_but_preserves_global_steps(sampled, max_blocks, task):
    session = serving_session(max_blocks=max_blocks, task=task)
    session.infer(dict(reset=True, prompt="Move the bottle.", control_mode="joint"))
    resets = session.pipe.vae.resets
    for index in range(2 * max_blocks + 1):
        step = index * 32
        result = session.infer(observation(step))
        block = index % max_blocks
        start = step - block * 32
        assert result["revision"] == index + 1
        assert result["observation_step"] == step
        assert result["segment_start_step"] == start
        assert result["block_index"] == block
        assert result["context_reset"] == (index > 0 and block == 0)
        assert session.pipe.vae.resets == resets + index // max_blocks
        assert session.latents.shape[1] == 1 + 2 * block
        sample, sampled_block, seed_block = sampled[-1]
        assert sample["mode"] == task
        assert sampled_block == block and seed_block == index
        assert sample["video_latents"].shape[1] == 1 + 2 * (block + 1)
        assert sample["condition_frame_indexes_vision"] == list(range(1 + 2 * block))
        assert sample["state_latent_indexes"] == list(range(0, 2 * block + 1, 2))
        assert sample["action_frame_ids"][-1] == 2 * (block + 1)
        assert sample["history_blocks"] == 1 + 2 * (max_blocks - 1)
        # State and output actions re-anchor to the current observation, even at rollover.
        np.testing.assert_allclose(result["action"]["joint"][:, :6], step / 10, atol=1e-5)
        pixels = session.pipe.vae.inputs[-1]
        expected = [step % 256] if block == 0 else [i % 256 for i in range(step - 28, step + 1, 4)]
        assert pixels[0, :, 0, 0].tolist() == expected
        # Only measured endpoint latents survive; generated video is never committed.
        expected_history = [start % 256] + [i % 256 for i in range(start + 16, step + 1, 16)]
        torch.testing.assert_close(session.latents[0, :, 0, 0] * 255, torch.tensor(expected_history).float())
        assert not sample["video_latents"][:, -2:].any()
    assert session.metadata["segment_steps"] == max_blocks * 32
    assert not session.metadata["kv_cache"]


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(observation_step=96), "observation_step=128"),
        (dict(observation_step=True), "observation_step=128"),
        (dict(executed_steps=16), "exactly 32"),
        (dict(prompt="Another task"), "requires reset"),
        (dict(control_mode="eef"), "Unsupported control_mode"),
        (dict(action_mask=[1] * 55), "Masks"),
        (dict(obs=[]), "32 RGB frames"),
    ],
)
def test_invalid_boundary_feedback_does_not_clear_or_advance_context(sampled, change, match):
    session = serving_session()
    for step in range(0, 128, 32):
        session.infer(dict(observation(step), prompt="Move."))
    before = session.latents.clone()
    resets = session.pipe.vae.resets
    with pytest.raises(ValueError, match=match):
        session.infer(dict(observation(128), **change))
    assert session.revision == 4 and session.observation_step == 96
    assert session.pipe.vae.resets == resets and not session.needs_reset
    torch.testing.assert_close(session.latents, before)
    assert session.infer(observation(128))["context_reset"]


@pytest.mark.parametrize("failure", ["encode", "sample"])
@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_inference_failure_clears_vae_and_requires_explicit_reset(sampled, monkeypatch, failure, task):
    session = serving_session(task=task)
    session.infer(dict(observation(), prompt="Move.", reset=True, record_video=True))
    assert session.video_segments

    def fail(*args, **kwargs):
        raise RuntimeError("broken")

    with monkeypatch.context() as patch:
        if failure == "encode":
            patch.setattr(session.encoder, "encode", fail)
        else:
            patch.setattr(session_module, "sample_idm_block" if task == "inverse_dynamics" else "sample_block", fail)
        with pytest.raises(RuntimeError, match="broken"):
            session.infer(observation(32))
    assert session.needs_reset and session.latents is None and session.encoder.features is None
    assert not session.record_video and not session.video_segments
    with pytest.raises(ValueError, match="send reset"):
        session.infer(observation())
    assert session.infer(dict(observation(), reset=True, prompt="Move."))["revision"] == 1


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_native_model_sampling_runs_across_segment_boundary(task, monkeypatch):
    session = serving_session(max_blocks=2, real_model=True, task=task)
    monkeypatch.setattr(session.pipe.vae, "decode", lambda *args: pytest.fail("sampling must not decode video"))
    for step in (0, 32, 64):
        result = session.infer(dict(observation(step), prompt="Move."))
        assert result["action"]["joint"].shape == (32, 14)
        assert np.isfinite(result["action"]["joint"]).all()
    assert result["context_reset"] and result["block_index"] == 0


@pytest.mark.parametrize("max_blocks", [1, 2, 4])
@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_recorded_predictions_survive_restarts_and_decode_with_separate_anchors(
    sampled, monkeypatch, max_blocks, task
):
    session = serving_session(max_blocks=max_blocks, task=task)
    session.infer(dict(reset=True, record_video=True, prompt="Move."))
    for index in range(2 * max_blocks + 1):
        session.infer(observation(index * 32))
    assert [len(segment) for segment in session.video_segments] == [max_blocks + 1, max_blocks + 1, 2]
    decoded, written = [], []

    def decode(latents):
        decoded.append(latents.clone())
        return torch.full((3, 1 + 4 * (latents.shape[1] - 1), 4, 6), len(decoded), dtype=torch.uint8)

    def write(path, pixels, fps):
        written.append((pixels.clone(), fps))
        path.write_bytes(b"encoded-mp4")

    monkeypatch.setattr(session.pipe.vae, "decode", decode)
    monkeypatch.setattr(session_module, "write_video", write)
    history = session.latents.clone()
    features = session.encoder.features.clone()
    revision = session.revision
    response = session.infer(dict(finish_video=True))
    assert response == dict(video_mp4=b"encoded-mp4", video_frames=1 + 8 * (2 * max_blocks + 1), video_fps=7.5)
    assert [latent.shape[1] for latent in decoded] == [1 + 2 * max_blocks, 1 + 2 * max_blocks, 3]
    for index, latent in enumerate(decoded):
        assert latent.device.type == "cpu"
        torch.testing.assert_close(
            latent[:, :1], torch.full_like(latent[:, :1], (index * max_blocks * 32) % 256 / 255)
        )
        assert (latent[:, 1:] == 999).all()  # Record predictions, not real-feedback history.
    pixels, fps = written[0]
    assert pixels[0, :, 0, 0].tolist() == [1] * (1 + 8 * max_blocks) + [2] * (8 * max_blocks) + [3] * 8
    assert fps == 7.5
    assert not session.video_segments and not session.record_video
    torch.testing.assert_close(session.latents, history)
    torch.testing.assert_close(session.encoder.features, features)
    assert session.revision == revision
    assert session.infer(observation(revision * 32))["revision"] == revision + 1
    assert not session.video_segments


def test_recording_opt_in_empty_finish_and_explicit_reset(sampled):
    session = serving_session()
    session.infer(dict(observation(), prompt="Move."))
    assert not session.video_segments
    with pytest.raises(ValueError, match="No prediction video"):
        session.infer(dict(finish_video=True))
    session.infer(dict(reset=True, prompt="Move.", record_video=True))
    with pytest.raises(ValueError, match="No prediction video"):
        session.infer(dict(finish_video=True))
    session.infer(observation())
    assert session.video_segments
    session.infer(dict(reset=True))
    assert not session.record_video and not session.video_segments
    assert session.latents is None and session.encoder.features is None


@pytest.mark.parametrize("failure", ["decode", "write"])
def test_failed_video_export_can_retry_without_resetting_inference(sampled, monkeypatch, failure):
    session = serving_session()
    session.infer(dict(observation(), reset=True, record_video=True, prompt="Move."))
    history = session.latents.clone()
    features = session.encoder.features.clone()

    def fail(*args):
        raise RuntimeError("export failed")

    with monkeypatch.context() as patch:
        if failure == "decode":
            patch.setattr(session.pipe.vae, "decode", fail)
        else:
            patch.setattr(session_module, "write_video", fail)
        with pytest.raises(RuntimeError, match="export failed"):
            session.infer(dict(finish_video=True))
    assert session.record_video and session.video_segments and not session.needs_reset
    torch.testing.assert_close(session.latents, history)
    torch.testing.assert_close(session.encoder.features, features)
    result = session.infer(dict(finish_video=True))
    import av

    with av.open(io.BytesIO(result["video_mp4"])) as container:
        assert len(list(container.decode(video=0))) == result["video_frames"] == 9
        assert float(container.streams.video[0].average_rate) == result["video_fps"] == 7.5
    with pytest.raises(ValueError, match="No prediction video"):
        session.infer(dict(finish_video=True))


def test_adapter_requires_exact_source_masks_and_matching_statistics():
    session = serving_session()
    pipe = session.pipe
    pipe.config["statistics"]["provenance"]["sources"].append(dict(state_mask=[0] * 55, action_mask=[0] * 55))
    with pytest.raises(ValueError, match="identical source masks"):
        build_adapter(pipe)
    pipe.config["adapter"] = dict(
        state_mask=session.adapter.state_mask.tolist(), action_mask=session.adapter.action_mask.tolist()
    )
    assert build_adapter(pipe).available_control_modes == ["joint"]
    pipe.processor.statistics_geometry["actions_per_block"] = 16
    with pytest.raises(ValueError, match="actions_per_block"):
        build_adapter(pipe)


def test_eef_adapter_preserves_xyzw_poses_and_interleaved_grippers():
    template = serving_session().pipe.processor.template
    mask = torch.zeros(55, dtype=torch.bool)
    mask[14:30] = True
    adapter = Unified55Adapter(template, state_mask=mask, action_mask=mask)
    state = adapter.assemble_state(
        dict(
            endpose=dict(
                left_endpose=[1, 2, 3, 0, 0, 0, 1],
                right_endpose=[4, 5, 6, 0, 0, 0, 1],
                left_gripper=0.1,
                right_gripper=0.2,
            )
        )
    )
    result = adapter.split_actions(state[None])["eef"]
    np.testing.assert_allclose(result[0], [1, 2, 3, 0, 0, 0, 1, 0.1, 4, 5, 6, 0, 0, 0, 1, 0.2])


@pytest.mark.parametrize("fps", [None, 0, -30, float("nan"), float("inf"), True, "30"])
def test_server_rejects_invalid_fps_before_loading(tmp_path, monkeypatch, fps):
    from tasks.client_server.server import server as module

    config = tmp_path / "server.yaml"
    config.write_text(yaml.safe_dump(dict(device="cpu", fps=fps)))
    monkeypatch.setattr(sys, "argv", ["server", "--config", str(config), "--checkpoint", "unused"])
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", lambda *args: pytest.fail("must not load weights"))
    with pytest.raises(ValueError, match="fps"):
        module.main()


@pytest.mark.parametrize("checkpoint", ["RUN/checkpoints/global_step_1", "exports/hf_weights"])
@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_server_cli_preserves_checkpoint_loader_and_overrides(monkeypatch, checkpoint, task):
    from tasks.client_server.server import server as module

    filename = "causal_cosmos3_server_idm.yaml" if task == "inverse_dynamics" else "causal_cosmos3_server.yaml"
    config = Path(__file__).resolve().parents[3] / "configs/server" / filename
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--config",
            str(config),
            "--checkpoint",
            checkpoint,
            "--device",
            "cpu",
            "--max-blocks",
            "2",
            "--fps",
            "60",
            "--model-config",
            "trained.json",
            "--steps",
            "7",
        ],
    )
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    loaded, served = [], []

    def load(checkpoint, options):
        loaded.append((checkpoint, options))
        return serving_session(task=task, sampling=options["sampling"]).pipe

    @contextmanager
    def server(session, **kwargs):
        served.append(session)
        yield SimpleNamespace(
            socket=SimpleNamespace(getsockname=lambda: ("127.0.0.1", 8000)), serve_forever=lambda: None
        )

    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", load)
    monkeypatch.setattr(module, "create_server", server)
    module.main()
    assert loaded[0][0] == checkpoint
    assert loaded[0][1]["model_config"] == "trained.json"
    assert served[0].max_blocks == 2 and served[0].fps == 60
    assert served[0].metadata["mode"] == task
    if task == "inverse_dynamics":
        assert served[0].metadata["steps"] == 7
        assert all(stage["steps"] == 7 for stage in served[0].pipe.idm_sampling_options.values())


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_websocket_boundary_errors_single_client_and_reconnect(sampled, task):
    pytest.importorskip("websockets", minversion="15")
    pytest.importorskip("msgpack")
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    from tasks.client_server.server.server import create_server
    from tasks.client_server.wire import packb, unpackb

    session = serving_session(max_blocks=1, task=task)
    with create_server(session, host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        try:
            with connect(uri, proxy=None) as client:
                metadata = unpackb(client.recv(timeout=5))
                assert metadata["segment_steps"] == 32
                assert metadata["video_decode_mode"] == "whole_sequence"
                assert metadata["prediction_video_fps"] == 7.5
                with connect(uri, proxy=None) as busy:
                    with pytest.raises(ConnectionClosed):
                        busy.recv(timeout=5)
                    assert busy.close_code == 1013
                client.send(packb(dict(observation(), prompt="Move.", reset=True, record_video=True)))
                first = unpackb(client.recv(timeout=5))
                assert first["revision"] == 1 and "structured_prompt" in first
                assert first["server_timing"]["infer_ms"] >= 0
                client.send(packb(observation()))
                error = unpackb(client.recv(timeout=5))
                assert "observation_step=32" in error["error"] and not error["reset_required"]
                client.send(packb(observation(32)))
                result = unpackb(client.recv(timeout=5))
                assert result["context_reset"] and result["segment_start_step"] == 32
                assert isinstance(result["action"]["joint"], np.ndarray)
                client.send(packb(dict(finish_video=True)))
                video = unpackb(client.recv(timeout=5))
                assert isinstance(video["video_mp4"], bytes) and video["video_mp4"]
                assert video["video_frames"] == 17 and video["video_fps"] == 7.5
                assert video["server_timing"]["infer_ms"] >= 0
                # Disconnect discards even an unfinished recording.
                client.send(packb(dict(observation(), prompt="Move.", reset=True, record_video=True)))
                assert unpackb(client.recv(timeout=5))["revision"] == 1
            # Wait on the actual session reservation, not an arbitrary reconnect sleep.
            with server._lifecycle:
                assert server._lifecycle.wait_for(lambda: not server._connections, timeout=5)
            assert not session.record_video and not session.video_segments
            with connect(uri, proxy=None) as client:
                client.recv(timeout=5)
                client.send(packb(dict(observation(), prompt="New task.")))
                assert unpackb(client.recv(timeout=5))["revision"] == 1
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
