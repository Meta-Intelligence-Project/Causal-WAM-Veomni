"""RoboTwin measured feedback, native sampling and real local wire transport."""

import copy
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tasks.client_server.server.adapter import Unified55Adapter
from tasks.client_server.server.session import CausalInferenceSession, build_adapter
from tests.models.compare import eager_ops_config, ops_config_scope
from tests.models.diffusers.test_causal_cosmos3 import tiny_config
from tests.models.diffusers.test_causal_cosmos3_inference import ConstantVelocity
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import Cosmos3Model
from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize("fps", [None, 0, -30, float("nan"), float("inf"), True, "30"])
def test_server_rejects_missing_or_invalid_fps_before_loading_weights(tmp_path, monkeypatch, fps):
    import yaml

    from tasks.client_server.server import server as server_module

    config = dict(device="cpu")
    if fps is not None:
        config["fps"] = fps
    path = tmp_path / "server.yaml"
    path.write_text(yaml.safe_dump(config))
    calls = []
    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["server", "--config", str(path), "--checkpoint", "unused"])
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(ValueError, match=r"fps.*--fps"):
        server_module.main()
    assert calls == []


@pytest.mark.parametrize("fps_override", [None, 60])
@pytest.mark.parametrize("task", ["policy"])
def test_server_startup_uses_yaml_fps_or_cli_override(monkeypatch, caplog, fps_override, task):
    import logging

    from tasks.client_server.server import server as server_module

    config = Path(__file__).resolve().parents[3] / "configs/server/causal_cosmos3_server_robotwin.yaml"
    args = ["server", "--config", str(config), "--checkpoint", "unused", "--device", "cpu"]
    args.extend(["--task", task])
    expected_fps = 30 if fps_override is None else fps_override
    if fps_override is not None:
        args.extend(["--fps", str(fps_override)])
    pipe = policy_fixture().pipe
    loaded, served = [], []

    def load(checkpoint, options):
        loaded.append(options)
        return pipe

    @contextmanager
    def server(policy, **kwargs):
        served.append(policy)
        yield SimpleNamespace(
            socket=SimpleNamespace(getsockname=lambda: ("127.0.0.1", 8000)), serve_forever=lambda: None
        )

    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", load)
    monkeypatch.setattr(server_module, "create_server", server)
    with caplog.at_level(logging.INFO, logger=server_module.__name__):
        server_module.main()
    assert loaded[0]["fps"] == expected_fps
    assert served[0].task == task
    assert loaded[0]["task"] == task
    assert served[0].fps == expected_fps
    assert str(config.resolve()) in caplog.text
    assert f"fps={expected_fps}" in caplog.text


class ObservedVAE:
    def __init__(self):
        self.inputs = []

    def encode_pack(self, samples):
        results = []
        for sample in samples:
            self.inputs.append(sample["video"].clone())
            latent = sample["video"][:, ::4, ::16, ::16].float()
            if getattr(self, "real_model", False):
                latent = latent[:2] / 255
            results.append(dict(sample, video_latents=latent))
        return results

    def stream_encoder(self):
        owner = self

        class Stream:
            def __init__(self):
                self.initial = True

            def encode(self, video):
                owner.inputs.append(video.clone())
                selected = video if self.initial else video[:, 3::4]
                self.initial = False
                return selected[:2, :, ::16, ::16].float() / 255

        return Stream()

    def decode(self, latent):
        return torch.zeros((3, 1 + (latent.shape[1] - 1) * 4, 16, 16), dtype=torch.uint8)


def policy_fixture(history=2, *, cached=False, guidance=1, task="policy", observation_mode=None, real_model=False):
    mask = torch.zeros(55, dtype=torch.bool)
    mask[list(range(6)) + list(range(7, 13)) + [28, 29]] = True
    statistics = dict(
        state=dict(low=[-10.0] * 55, high=[10.0] * 55, valid=mask.tolist()),
        action=dict(low=[-1.0] * 55, high=[1.0] * 55, valid=mask.tolist()),
        provenance=dict(sources=[dict(state_mask=mask.tolist(), action_mask=mask.tolist())]),
    )
    config = dict(
        source=dict(viewpoint="concat_view", resolution="256"),
        statistics=statistics,
        sampling=dict(
            kv_cache=cached,
            observation_mode=observation_mode or ("streaming" if cached else "window"),
            history=history,
            steps=1,
            seed=42,
            guidance=guidance,
            fixed_step_sampler_config=None if cached or real_model else dict(t_list=[0.5]),
        ),
    )
    model = ConstantVelocity()
    if cached or real_model:
        torch.manual_seed(63)
        with ops_config_scope(eager_ops_config()):
            model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55))
    pipe = CausalCosmos3Pipeline(
        model, ObservedVAE(), ActionProcessor(statistics), lambda text: [1, 2] if text else [3], config
    )
    pipe.vae.real_model = cached or real_model
    policy = CausalInferenceSession(pipe, fps=30, task=task)
    if cached or real_model:
        compose = policy._compose
        policy._compose = lambda cameras: compose(cameras)[:, :, ::12, ::10].contiguous()
    return policy


def observation(step=0):
    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    frames = [
        {key: np.full((4, 6, 3), index, dtype=np.uint8) for key in keys}
        for index in range(max(1, step - 31), step + 1)
    ]
    return dict(
        obs=frames if step else {key: np.zeros((4, 6, 3), dtype=np.uint8) for key in keys},
        state=dict(
            joint_action=dict(left_arm=[step / 10] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        ),
        observation_step=step,
        executed_steps=32 if step else 0,
    )


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("task", ["policy"])
@pytest.mark.parametrize("sampled", [False, True])
def test_preencoded_observations_preserve_actions_and_episode_state(cached, task, sampled):
    policy = policy_fixture(cached=cached, task=task, observation_mode="streaming", real_model=True)
    actions = []
    for preencode in (False, True):
        policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        result = [policy.infer(observation())["action"]["joint"]]
        for step in (32, 64, 96):
            feedback = observation(step)
            if preencode:
                for start in (0, 16):
                    ack = policy.infer(
                        dict(
                            observe_only=True,
                            obs=(
                                feedback["obs"][start + 3 : start + 16 : 4]
                                if sampled
                                else feedback["obs"][start : start + 16]
                            ),
                            observation_stride=4 if sampled else 1,
                            observation_step=step - 32 + start + 16,
                        )
                    )
                    assert ack["observed"] and ack["pending_steps"] == start + 16
                    assert policy.revision == step // 32
                    assert policy.observations.revision == step // 32
                    assert policy.observation_step == step - 32
                    frame = policy.pending_frame
                    assert frame.shape[1] == 1
                    assert frame.untyped_storage().nbytes() == frame.numel() * frame.element_size()
                    assert frame[0, 0, 0, 0].item() == step - 32 + 4
                feedback.pop("obs")
            result.append(policy.infer(feedback)["action"]["joint"])
            assert policy.pending_frame is None and not policy.pending_latents and policy.pending_steps == 0
            assert policy.history is None
        actions.append(np.concatenate(result))
    np.testing.assert_array_equal(*actions)
    policy.reset()
    assert not policy.pending_latents and policy.pending_steps == 0


@pytest.mark.parametrize("camera_arrays", [False, True])
@pytest.mark.parametrize("stride", [1, 2, 4])
def test_client_samples_before_serialization_using_video_stride(camera_arrays, stride):
    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.wire import packb, unpackb

    client = InferenceClient.__new__(InferenceClient)
    client.metadata = dict(video_stride=stride)
    sent = []
    client.connection = SimpleNamespace(send=sent.append, recv=lambda: packb({}))
    frames = observation(32)["obs"]
    obs = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]} if camera_arrays else frames
    request = dict(obs=obs, observation_step=32, executed_steps=32)
    client.infer(request)
    received = unpackb(sent.pop())
    assert "observation_stride" not in request
    assert received.get("observation_stride", 1) == stride
    expected = np.arange(stride, 33, stride)
    for key in frames[0]:
        actual = received["obs"][key] if camera_arrays else np.stack([frame[key] for frame in received["obs"]])
        np.testing.assert_array_equal(actual[:, 0, 0, 0], expected)
    # The independent first frame is never sampled, including reset+obs requests.
    for reset in (False, True):
        client.infer(dict(observation(), reset=reset))
        assert "observation_stride" not in unpackb(sent.pop())
    if stride > 1:
        with pytest.raises(ValueError, match="complete video_stride"):
            client.infer(dict(request, obs=frames[:17]))
        assert not sent


@pytest.mark.parametrize("stride", [0, 2, 8, True, 4.0, "4"])
def test_sampled_feedback_rejects_invalid_stride_without_advancing(stride):
    policy = policy_fixture(cached=True)
    policy.infer(dict(reset=True, prompt="Move."))
    policy.infer(observation())
    with pytest.raises(ValueError, match="observation_stride"):
        policy.infer(
            dict(observe_only=True, obs=observation(32)["obs"][3:16:4], observation_step=16, observation_stride=stride)
        )
    assert policy.pending_steps == 0 and policy.revision == 1 and not policy.needs_reset


@pytest.mark.parametrize("observation_mode", ["streaming", "window"])
def test_sampled_full_block_preserves_pixels_actions_and_rejects_wrong_counts(observation_mode):
    policy = policy_fixture(observation_mode=observation_mode, real_model=True)
    results = []
    for sampled in (False, True):
        policy.infer(dict(reset=True, prompt="Move."))
        if sampled:
            with pytest.raises(ValueError, match="initial frame"):
                policy.infer(dict(observation(), observation_stride=4))
        policy.infer(observation())
        feedback = observation(32)
        if sampled:
            with pytest.raises(ValueError, match="8 RGB frames"):
                policy.infer(dict(feedback, obs=feedback["obs"][3:28:4], observation_stride=4))
            assert policy.revision == 1 and not policy.needs_reset
            feedback.update(obs=feedback["obs"][3::4], observation_stride=4)
        results.append(policy.infer(feedback)["action"]["joint"])
    np.testing.assert_array_equal(*results)


def test_preencoded_observations_reject_duplicates_incomplete_and_mixed_feedback():
    policy = policy_fixture(cached=True)
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    feedback = observation(32)
    request = dict(observe_only=True, obs=feedback["obs"][:16], observation_step=16)
    with pytest.raises(ValueError, match="initial inference"):
        policy.infer(request)
    policy.infer(observation())
    with pytest.raises(ValueError, match="complete groups"):
        policy.infer(dict(request, observation_step=15))
    policy.infer(request)
    with pytest.raises(ValueError, match="must advance"):
        policy.infer(request)
    with pytest.raises(ValueError, match="Do not resend"):
        policy.infer(feedback)
    with pytest.raises(ValueError, match="Complete the streamed"):
        policy.infer({k: v for k, v in feedback.items() if k != "obs"})
    assert policy.pending_steps == 16 and not policy.needs_reset
    policy.infer(dict(request, obs=feedback["obs"][16:], observation_step=32))
    policy.infer({k: v for k, v in feedback.items() if k != "obs"})
    policy.infer(dict(observe_only=True, obs=observation(64)["obs"][:16], observation_step=48))
    policy.reset()
    assert policy.pending_frame is None and not policy.pending_latents and policy.pending_steps == 0


def test_failed_preencode_discards_both_vae_and_kv_state(monkeypatch):
    policy = policy_fixture(cached=True)
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    policy.infer(observation())

    def fail(video):
        raise RuntimeError("preencode failed")

    monkeypatch.setattr(policy.observations.encoder, "encode", fail)
    with pytest.raises(RuntimeError, match="preencode failed"):
        policy.infer(dict(observe_only=True, obs=observation(32)["obs"][:16], observation_step=16))
    assert policy.needs_reset and not policy.kv_caches and not policy.pending_latents
    with pytest.raises(ValueError, match="send reset"):
        policy.infer(observation())


@pytest.mark.parametrize("task", ["policy"])
def test_cached_server_reuses_text_and_measured_history_across_requests_and_reset(task):
    policy = policy_fixture(history=3, cached=True, guidance=2, task=task)
    assert policy.metadata["mode"] == task
    assert policy.metadata["kv_cache"] is True
    text_calls = []
    handle = policy.pipe.model.embed_tokens.register_forward_pre_hook(
        lambda module, args: text_calls.append(len(args[0]))
    )
    try:
        policy.infer(dict(reset=True, prompt="Move.", control_mode="joint", record_video=True))
        first = policy.infer(observation())
        caches = dict(policy.kv_caches)
        for step in (32, 64, 96):
            result = policy.infer(observation(step))
            assert result["action"]["joint"].shape == (32, 14)
            assert all(policy.kv_caches[name] is cache for name, cache in caches.items())
        assert text_calls == [2, 1]  # One text prefill per CFG branch for the entire episode.
        assert [pixels.shape[1] for pixels in policy.pipe.vae.inputs] == [1, 8, 8, 8]
        for index, pixels in enumerate(policy.pipe.vae.inputs[1:], 1):
            torch.testing.assert_close(
                pixels[0, :, 0, 0], torch.arange((index - 1) * 32 + 4, index * 32 + 1, 4, dtype=torch.uint8)
            )
        assert all(cache.frame_ids == (4, 5, 6) and cache.next_frame == 7 for cache in caches.values())
        assert policy.history is None  # Streaming history lives in VAE/KV, not RGB.
        policy.infer(dict(finish_video=True))
        policy.infer(observation(128))
        assert text_calls == [2, 1]
        policy.reset()
        assert not policy.kv_caches and policy.history is None
        policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        repeated = policy.infer(observation())
        np.testing.assert_array_equal(repeated["action"]["joint"], first["action"]["joint"])
    finally:
        handle.remove()


@pytest.mark.parametrize("task", ["policy"])
def test_native_sampler_uses_measured_history_latest_anchor_and_bounded_context(task):
    policy = policy_fixture(task=task)
    policy.infer(dict(reset=True, prompt="Move the bottle.", control_mode="joint"))
    first = policy.infer(observation())
    assert first["action"]["joint"].shape == (32, 14)
    assert first["action"]["eef"] is None
    assert first["structured_prompt"]["fps"] == 7.5
    assert first["structured_prompt"]["resolution"] == dict(H=384, W=320)
    for step in (32, 64, 96):
        result = policy.infer(observation(step))
        assert result["observation_step"] == step
        assert result["revision"] == step // 32 + 1
        assert "structured_prompt" not in result
        # The same per-block seed is independent of context length, and the
        # decoder must add the latest measured joint anchor, not a past prediction.
        assert np.isfinite(result["action"]["joint"]).all()
    assert policy.history.shape == (3, 9, 384, 320)
    torch.testing.assert_close(policy.history[0, :, 0, 0], torch.arange(64, 97, 4, dtype=torch.uint8))
    assert [x.shape[1] for x in policy.pipe.vae.inputs] == [9, 17, 17, 17]
    # Future placeholders are black; previous generated frames never enter real history.
    for encoded in policy.pipe.vae.inputs:
        assert not encoded[:, -8:].any()
    policy.reset()
    policy.infer(dict(reset=True, prompt="Move the bottle.", control_mode="joint"))
    repeated = policy.infer(observation())
    np.testing.assert_array_equal(first["action"]["joint"], repeated["action"]["joint"])


def test_decode_reanchors_joints_and_preserves_absolute_grippers(monkeypatch):
    import tasks.client_server.server.session as module

    policy = policy_fixture()

    def zero_delta(model, encoded, block, **kwargs):
        return dict(action=torch.zeros_like(encoded["action"]), video_latents=encoded["video_latents"])

    monkeypatch.setattr(module, "sample_window_block", zero_delta)
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    policy.infer(observation())
    result = policy.infer(observation(32))["action"]["joint"]
    np.testing.assert_allclose(result[:, :6], 3.2)
    np.testing.assert_allclose(result[:, 6], 0)
    np.testing.assert_allclose(result[:, 7:], 0)


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(observation_step=0), "observation_step=32"),
        (dict(observation_step=True), "observation_step=32"),
        (dict(executed_steps=16), "exactly 32"),
        (dict(prompt="Another task"), "requires reset"),
        (dict(control_mode="eef"), "Unsupported control_mode"),
        (dict(action_mask=[1] * 55), "Masks"),
        (dict(obs=[]), "32 RGB frames"),
    ],
)
def test_invalid_feedback_is_rejected_without_advancing_session(change, match):
    policy = policy_fixture()
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    policy.infer(observation())
    before = policy.history.clone()
    with pytest.raises(ValueError, match=match):
        policy.infer(dict(observation(32), **change))
    assert policy.revision == 1 and policy.observation_step == 0
    assert not policy.needs_reset
    torch.testing.assert_close(policy.history, before)
    assert policy.infer(observation(32))["revision"] == 2


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("task", ["policy"])
def test_sampling_error_requires_reset_and_drops_history(monkeypatch, cached, task):
    import tasks.client_server.server.session as module

    policy = policy_fixture(cached=cached, task=task)
    sampler_name = "sample_rollout_block" if cached else "sample_window_block"
    original = getattr(module, sampler_name)
    monkeypatch.setattr(module, sampler_name, lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("broken")))
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    with pytest.raises(RuntimeError, match="broken"):
        policy.infer(observation())
    assert policy.history is None and policy.needs_reset
    assert not policy.kv_caches
    with pytest.raises(ValueError, match="send reset"):
        policy.infer(observation())
    monkeypatch.setattr(module, sampler_name, original)
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    assert policy.infer(observation())["revision"] == 1


def test_masks_come_from_exact_source_and_statistics_geometry_is_checked():
    policy = policy_fixture()
    pipe = policy.pipe
    pipe.config["statistics"]["provenance"]["sources"].append(dict(state_mask=[0] * 55, action_mask=[0] * 55))
    with pytest.raises(ValueError, match="identical source masks"):
        build_adapter(pipe)
    pipe.config["adapter"] = dict(
        state_mask=policy.adapter.state_mask.tolist(), action_mask=policy.adapter.action_mask.tolist()
    )
    assert build_adapter(pipe).available_control_modes == ["joint"]
    pipe.processor.statistics_geometry["actions_per_block"] = 16
    with pytest.raises(ValueError, match="actions_per_block"):
        build_adapter(pipe)


def test_eef_adapter_preserves_dataset_xyzw_and_interleaved_grippers():
    policy = policy_fixture()
    mask = torch.zeros(55, dtype=torch.bool)
    mask[14:30] = True
    adapter = Unified55Adapter(policy.pipe.processor.template, state_mask=mask, action_mask=mask)
    assert adapter.available_control_modes == ["eef"]
    state = adapter.assemble_state(
        dict(
            endpose=dict(
                left_endpose=[1, 2, 3, 0, 0, 0, 1],
                right_endpose=[4, 5, 6, 0, 0, 1, 0],
                left_gripper=0.1,
                right_gripper=0.2,
            )
        )
    )
    result = adapter.split_actions(np.repeat(state[None], 32, axis=0))
    assert result["joint"] is None
    np.testing.assert_allclose(result["eef"][0], [1, 2, 3, 0, 0, 0, 1, 0.1, 4, 5, 6, 0, 0, 1, 0, 0.2])


def test_prediction_video_is_explicit_and_decoded_once(tmp_path):
    policy = policy_fixture()
    policy.infer(dict(reset=True, prompt="Move.", record_video=True))
    for step in (0, 32):
        policy.infer(observation(step))
    result = policy.infer(dict(finish_video=True))
    assert result["video_frames"] == 17 and result["video_fps"] == 7.5
    assert b"ftyp" in result["video_mp4"][:32]
    with pytest.raises(ValueError, match="No prediction video"):
        policy.infer(dict(finish_video=True))


@pytest.mark.parametrize("task", ["policy"])
def test_real_websocket_metadata_single_client_errors_and_reconnect(task):
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets.sync.client")
    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.server.server import create_server
    from tasks.client_server.wire import packb, unpackb

    policy = policy_fixture(cached=True, task=task)
    with create_server(policy, host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        try:
            with InferenceClient(uri) as client:
                assert client.metadata["execute_steps"] == 32
                assert client.metadata["mode"] == task
                with pytest.raises(Exception, match="1013"):
                    InferenceClient(uri)
                client.reset(prompt="Move.")
                result = client.infer(observation())
                assert client.actions(result).shape == (32, 14)
                with pytest.raises(RuntimeError, match="observation_step=32"):
                    client.infer(observation())
                assert client.infer(observation(32))["revision"] == 2
                feedback = observation(64)
                assert client.observe(feedback["obs"][:16], observation_step=48)["pending_steps"] == 16
                assert client.observe(feedback["obs"][16:], observation_step=64)["pending_steps"] == 32
                feedback.pop("obs")
                assert client.infer(feedback)["revision"] == 3
            with InferenceClient(uri) as client:
                client.reset(prompt="New episode.")
                assert client.infer(observation())["revision"] == 1
            array = np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2]
            restored = unpackb(packb(dict(value=array)))["value"]
            np.testing.assert_array_equal(restored, array)
            assert restored.dtype == array.dtype
        finally:
            server.shutdown()
            thread.join(timeout=10)
    assert not thread.is_alive()


@pytest.mark.parametrize("entrypoint", ["script", "module"])
def test_simulator_help_does_not_import_torch_or_veomni(tmp_path, entrypoint):
    pytest.importorskip("msgpack")
    root = Path(__file__).resolve().parents[3]
    target = root / "tasks/client_server/client/robotwin/__main__.py"
    invocation = (
        f"runpy.run_path({str(target)!r}, run_name='__main__')"
        if entrypoint == "script"
        else "runpy.run_module('tasks.client_server.client.robotwin', run_name='__main__')"
    )
    script = (
        f"import runpy,sys; sys.argv=[{str(target)!r},'--help']; "
        f"\ntry: {invocation}"
        "\nexcept SystemExit as e: assert e.code == 0"
        "\nassert 'torch' not in sys.modules and 'veomni' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path if entrypoint == "script" else root,
        env=dict(os.environ, PYTHONPATH=""),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--robotwin-root" in result.stdout


def test_server_shutdown_closes_connected_idle_client_and_resets_session():
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets.sync.client")
    from websockets.protocol import State

    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.server.server import create_server

    policy = policy_fixture()
    server = create_server(policy, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    client = InferenceClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
    try:
        client.reset(prompt="Move.")
        server.shutdown()
        thread.join(timeout=10)
        assert client.connection.state is State.CLOSED
        assert policy.prompt is None
    finally:
        client.close()
        server.shutdown()
        thread.join(timeout=10)


def test_server_shutdown_waits_for_inflight_inference(monkeypatch):
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets.sync.client")
    from websockets.exceptions import ConnectionClosed

    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.server.server import create_server

    policy = policy_fixture()
    entered, release, stopped = threading.Event(), threading.Event(), threading.Event()
    errors = []
    original = policy.infer

    def blocked(request):
        entered.set()
        assert release.wait(10)
        return original(request)

    server = create_server(policy, host="127.0.0.1", port=0)
    listener = threading.Thread(target=server.serve_forever)
    listener.start()
    client = InferenceClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}")
    client.reset(prompt="Move.")
    monkeypatch.setattr(policy, "infer", blocked)

    def request():
        try:
            client.infer(observation())
        except ConnectionClosed as error:
            errors.append(error)

    def stop():
        server.shutdown()
        stopped.set()

    worker = threading.Thread(target=request)
    shutdown = threading.Thread(target=stop)
    try:
        worker.start()
        assert entered.wait(10)
        shutdown.start()
        # Closing the socket releases the client while model cleanup must wait.
        worker.join(timeout=10)
        assert not worker.is_alive() and len(errors) == 1
        assert not stopped.is_set()
    finally:
        release.set()
        worker.join(timeout=10)
        if shutdown.ident is not None:
            shutdown.join(timeout=10)
        client.close()
        server.shutdown()
        listener.join(timeout=10)
    assert stopped.is_set() and policy.history is None


@pytest.mark.parametrize("observation_mode", ["window", "streaming"])
def test_simulator_rollout_returns_real_post_action_frames_and_stops_mid_block(observation_mode):
    pytest.importorskip("msgpack")
    from tasks.client_server.client.robotwin import simulator

    class Env:
        step_lim = 35
        take_action_cnt = 0
        eval_success = False
        continued = threading.Event()

        def get_instruction(self):
            return "Move."

        def get_obs(self):
            frame = np.full((4, 6, 3), self.take_action_cnt, dtype=np.uint8)
            return dict(
                observation={key: dict(rgb=frame) for key in ("head_camera", "left_camera", "right_camera")},
                joint_action=dict(left_arm=[self.take_action_cnt] * 6),
                endpose={},
            )

        def take_action(self, action, *, action_type):
            assert action_type == "qpos"
            self.take_action_cnt += 1
            if self.take_action_cnt == 17:
                self.continued.set()

    class Client:
        control_mode = "joint"
        metadata = dict(
            actions_per_block=32,
            execute_steps=32,
            left_arm_dof=6,
            right_arm_dof=6,
            observation_mode=observation_mode,
            observation_streaming=observation_mode == "streaming",
            observation_chunk_steps=16,
        )

        def __init__(self):
            self.requests = []
            self.observations = []

        def observe(self, observations, *, observation_step):
            if observation_step == 16:
                assert env.continued.wait(timeout=5), "Observation encoding must not block action execution"
            self.observations.extend(copy.deepcopy(observations))

        def reset(self, *, prompt):
            assert prompt == "Move."

        def infer(self, request):
            self.requests.append(copy.deepcopy(request))
            return dict(action=dict(joint=np.zeros((32, 14))), execute_steps=32)

        def actions(self, response):
            return response["action"]["joint"]

    env, client = Env(), Client()
    result = simulator.rollout(env, client)
    stream_observations = observation_mode == "streaming"
    assert result["executed_steps"] == 35
    assert [r["observation_step"] for r in client.requests] == [0, 32]
    feedback = client.requests[1]
    frames = client.observations if stream_observations else feedback["obs"]
    assert [int(frame["cam_high"][0, 0, 0]) for frame in frames] == list(range(1, 33))
    if stream_observations:
        assert "obs" not in feedback
    else:
        assert client.observations == []
    assert feedback["state"]["joint_action"]["left_arm"] == [32] * 6


@pytest.mark.parametrize("stop", [16, 17, 32, 48, 64])
@pytest.mark.parametrize("fail_pending", [False, True])
def test_episode_stops_before_submitting_terminal_observations_and_drains_pending(stop, fail_pending):
    from tasks.client_server.client.runtime import run_episode

    done = threading.Event()
    completed = threading.Event()
    observed = []

    class Device:
        step = 0

        def observe(self):
            return {}, {}

        def execute(self, action):
            self.step += 1
            if self.step == stop:
                done.set()

        def is_done(self):
            return done.is_set()

        def is_success(self):
            return self.is_done()

    class Client:
        control_mode = "joint"
        metadata = dict(
            execute_steps=32,
            actions_per_block=32,
            left_arm_dof=6,
            right_arm_dof=6,
            observation_mode="streaming",
            observation_streaming=True,
            observation_chunk_steps=16,
        )

        def reset(self, **kwargs):
            pass

        def infer(self, request):
            return dict(action=dict(joint=np.zeros((32, 14))), execute_steps=32)

        def actions(self, response):
            return response["action"]["joint"]

        def observe(self, images, *, observation_step):
            assert observation_step < stop, "Terminal feedback must never be submitted"
            observed.append(observation_step)
            if stop in (17, 32):
                assert done.wait(timeout=5), "The pending request must overlap the remaining actions"
            completed.set()
            if fail_pending:
                raise RuntimeError("pending observation failed")

    if fail_pending and stop > 16:
        with pytest.raises(RuntimeError, match="pending observation failed"):
            run_episode(Device(), Client(), prompt="Move.")
        assert completed.is_set()
    else:
        result = run_episode(Device(), Client(), prompt="Move.")
        assert result["success"] and result["executed_steps"] == stop
        assert observed == list(range(16, stop, 16))
        assert completed.is_set() == bool(observed)


def test_simulator_eef_conversion_round_trips_translated_rotated_base():
    pytest.importorskip("msgpack")
    from tasks.client_server.client.robotwin.simulator import RobotwinPoseConverter

    converter = RobotwinPoseConverter(
        eef_pose_frame="base",
        T_world_base=dict(position=[1, 2, 3], quaternion_wxyz=[2**-0.5, 0, 0, 2**-0.5]),
    )
    world = np.array([1, 3, 3, 2**-0.5, 0, 0, 2**-0.5], dtype=np.float32)
    dataset = converter.to_dataset(world)
    np.testing.assert_allclose(dataset, [1, 0, 0, 0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(converter.to_world(dataset), world, atol=1e-6)
    actions = np.tile(np.r_[dataset, 0.2, dataset, 0.3], (32, 1))
    native = converter.actions_to_world(actions)
    np.testing.assert_allclose(native[0], np.r_[world, 0.2, world, 0.3], atol=1e-6)


@pytest.mark.parametrize("task", ["policy"])
@pytest.mark.parametrize("observation_mode", ["streaming", "window"])
@pytest.mark.parametrize("fixed_step", [False, True])
def test_server_cache_switch_keeps_observations_noise_and_outputs_aligned(task, observation_mode, fixed_step):
    enabled = policy_fixture(
        history=3, cached=True, guidance=2, task=task, observation_mode=observation_mode, real_model=True
    )
    disabled = policy_fixture(
        history=3, cached=False, guidance=2, task=task, observation_mode=observation_mode, real_model=True
    )
    disabled.pipe.model.load_state_dict(enabled.pipe.model.state_dict())
    if fixed_step:
        for session in (enabled, disabled):
            session.pipe.sampling_options["fixed_step_sampler_config"] = dict(t_list=[0.9, 0.5])
    full_forwards = [0, 0]

    def count(index):
        def hook(module, args):
            full_forwards[index] += 1

        return hook

    handles = [p.pipe.model.register_forward_pre_hook(count(i)) for i, p in enumerate((enabled, disabled))]
    try:
        for session in (enabled, disabled):
            session.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        for step in (0, 32, 64, 96):
            a, b = enabled.infer(observation(step)), disabled.infer(observation(step))
            np.testing.assert_allclose(a["action"]["joint"], b["action"]["joint"], atol=5e-5, rtol=5e-5)
        assert full_forwards[0] == 0 and full_forwards[1] > 0
        assert len(enabled.pipe.vae.inputs) == len(disabled.pipe.vae.inputs)
        for a, b in zip(enabled.pipe.vae.inputs, disabled.pipe.vae.inputs, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        if observation_mode == "streaming":
            assert disabled.observations.caches == {}
            assert enabled.observations.latents == []  # Serving with KV must not retain an unbounded latent archive.
            assert [p.shape[1] for p in disabled.pipe.vae.inputs] == [1, 8, 8, 8]
        assert enabled.metadata["observation_mode"] == disabled.metadata["observation_mode"] == observation_mode
    finally:
        for handle in handles:
            handle.remove()


@pytest.mark.parametrize("cached", [False, True])
def test_segmented_max_blocks_reset_matches_preencoded_and_direct(cached):
    policy = policy_fixture(history=32, cached=cached, task="policy", observation_mode="streaming", real_model=True)
    session = CausalInferenceSession(policy.pipe, fps=30, task="policy", max_blocks=2)
    session._compose = policy._compose
    assert session.metadata["max_blocks"] == 2
    assert session.metadata["history_latents"] == 3  # 1 + (2 - 1) * 2

    actions = []
    for preencode in (False, True):
        session.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        outputs = []
        r0 = session.infer(observation(0))
        assert (r0["revision"], r0["segment_block"], r0["segment_start_step"], r0["context_reset"]) == (1, 0, 0, False)
        outputs.append(r0["action"]["joint"])

        for step, expected in (
            (32, (2, 1, 0, False)),
            (64, (3, 0, 64, True)),
            (96, (4, 1, 64, False)),
            (128, (5, 0, 128, True)),
        ):
            feedback = observation(step)
            if preencode:
                for start in (0, 16):
                    ack = session.infer(
                        dict(
                            observe_only=True,
                            obs=feedback["obs"][start : start + 16],
                            observation_step=step - 32 + start + 16,
                        )
                    )
                    assert ack["observed"] and ack["pending_steps"] == start + 16
                if expected[3]:
                    # Resetting blocks skip VAE preencoding and keep the latest frame.
                    assert not session.pending_latents
                    assert session.pending_frame[0, 0, 0, 0].item() == step
                feedback.pop("obs")
            res = session.infer(feedback)
            assert (res["revision"], res["segment_block"], res["segment_start_step"], res["context_reset"]) == expected
            assert session.observations.revision == expected[1] + 1
            outputs.append(res["action"]["joint"])
        actions.append(np.concatenate(outputs))
    np.testing.assert_array_equal(*actions)


@pytest.mark.parametrize("cached", [False, True])
def test_rtc_current_frame_server_matches_fresh_initial_forecast(cached):
    from tasks.client_server.client.runtime import run_episode

    session = policy_fixture(history=3, cached=cached, real_model=True)
    session.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=16, rtc_action_prefix=False)
    rtc = CausalInferenceSession(session.pipe, fps=30, task="policy", max_blocks=4)
    rtc._compose = session._compose
    assert rtc.metadata["rtc_async"] is True
    assert rtc.metadata["rtc_history"] == "current_frame"
    assert rtc.metadata["max_blocks"] == 4
    assert rtc.metadata["async_infer"] == dict(
        rtc_enabled=True, rtc_delay=16, rtc_action_prefix=False, rtc_history_blocks=0
    )

    fresh = policy_fixture(history=3, cached=cached, real_model=True)
    fresh.pipe.model.load_state_dict(rtc.pipe.model.state_dict())

    rtc.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    with pytest.raises(ValueError, match="client overrides are not supported"):
        rtc.infer(dict(rtc_enabled=False, observation_step=0))
    with pytest.raises(ValueError, match="client overrides are not supported"):
        rtc.infer(dict(rtc_action_prefix=True, observation_step=0))

    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    for rev, step in enumerate((0, 16, 32)):
        frame_obs = {key: np.full((4, 6, 3), step + 5, dtype=np.uint8) for key in keys}
        state = dict(
            joint_action=dict(left_arm=[step / 10] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        )
        rtc_out = rtc.infer(dict(obs=frame_obs, state=state, observation_step=step))
        assert rtc_out["observation_step"] == step
        assert rtc_out["revision"] == rev + 1
        assert rtc_out["action_prefix_steps"] == 0
        assert rtc_out["segment_start_step"] == step
        assert rtc_out["segment_block"] == 0
        assert rtc.pipe.vae.inputs[-1].shape[1] == 1

        # A fresh session using the same single current frame (and matching seed_block=rev)
        # must produce identical actions, confirming no cross-request history is retained.
        fresh.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        fresh.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=16, rtc_action_prefix=False)
        fresh.rtc_enabled, fresh.rtc_delay, fresh.rtc_action_prefix = True, 16, False
        fresh.revision = rev
        fresh.observation_step = step - 16 if rev else 0
        fresh_out = fresh.infer(dict(obs=frame_obs, state=state, observation_step=step))
        np.testing.assert_allclose(rtc_out["action"]["joint"], fresh_out["action"]["joint"], atol=1e-6, rtol=1e-6)

    with pytest.raises(ValueError, match="Out-of-order RTC decision"):
        rtc.infer(dict(obs=frame_obs, state=state, observation_step=64))

    class RtcClient:
        metadata = rtc.metadata

    with pytest.raises(ValueError, match="run_episode requires async_infer.rtc_enabled=false"):
        run_episode(SimpleNamespace(), RtcClient(), prompt="Move.")


def test_rtc_streaming_history_blocks_dual_parity_and_cache_parity():
    cached_base = policy_fixture(history=8, cached=True, real_model=True)
    cached_base.pipe.config["async_infer"] = dict(
        rtc_enabled=True, rtc_delay=8, rtc_action_prefix=True, rtc_history_blocks=2
    )
    rtc_cached = CausalInferenceSession(cached_base.pipe, fps=30, task="policy", max_blocks=4)
    rtc_cached._compose = cached_base._compose

    uncached_base = policy_fixture(history=8, cached=False, real_model=True)
    uncached_base.pipe.model.load_state_dict(rtc_cached.pipe.model.state_dict())
    uncached_base.pipe.config["async_infer"] = dict(
        rtc_enabled=True, rtc_delay=8, rtc_action_prefix=True, rtc_history_blocks=2
    )
    rtc_uncached = CausalInferenceSession(uncached_base.pipe, fps=30, task="policy", max_blocks=4)
    rtc_uncached._compose = uncached_base._compose

    assert rtc_cached.metadata["rtc_history"] == "streaming_blocks"
    assert rtc_cached.metadata["async_infer"]["rtc_history_blocks"] == 2

    # Warmup must run cleanly and leave the session completely reset for the first client.
    rtc_cached.warmup(image_shape=(4, 6, 3))
    assert rtc_cached.revision == 0
    assert rtc_cached.rtc_streams == [None, None]
    assert rtc_cached._post_infer_tasks == []

    rtc_cached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    rtc_uncached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))

    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    expected_blocks = [0, 0, 1, 1, 2, 2, 0, 0]
    expected_resets = [False, False, False, False, False, False, True, True]
    prev_action = None
    for idx, step in enumerate(range(0, 128, 16)):
        state = dict(
            joint_action=dict(left_arm=[step / 100] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        )
        if step == 0:
            req = dict(
                obs={key: np.full((4, 6, 3), 5, dtype=np.uint8) for key in keys},
                state=state,
                observation_step=0,
            )
        else:
            frames = [
                {key: np.full((4, 6, 3), (step + f) % 250, dtype=np.uint8) for key in keys} for f in range(4)
            ]
            req = dict(
                obs=frames,
                state=state,
                observation_step=step,
                observation_stride=4,
                action_prefix=dict(joint=prev_action[16 : 16 + 8]),
            )
        out_c = rtc_cached.infer(req)
        out_u = rtc_uncached.infer(req)
        assert out_c["segment_block"] == expected_blocks[idx]
        assert out_c["context_reset"] is expected_resets[idx]
        assert out_u["segment_block"] == expected_blocks[idx]
        assert out_u["context_reset"] is expected_resets[idx]
        np.testing.assert_allclose(out_c["action"]["joint"], out_u["action"]["joint"], atol=1e-4, rtol=1e-4)
        prev_action = out_c["action"]["joint"]


@pytest.mark.parametrize("rtc_delay", [8, 16])
def test_rtc_action_prefix_server_conditioning_and_cache_parity(rtc_delay):
    cached_base = policy_fixture(history=3, cached=True, real_model=True)
    cached_base.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=rtc_delay, rtc_action_prefix=True)
    rtc_cached = CausalInferenceSession(cached_base.pipe, fps=30, task="policy", max_blocks=4)
    rtc_cached._compose = cached_base._compose

    uncached_base = policy_fixture(history=3, cached=False, real_model=True)
    uncached_base.pipe.model.load_state_dict(rtc_cached.pipe.model.state_dict())
    uncached_base.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=rtc_delay, rtc_action_prefix=True)
    rtc_uncached = CausalInferenceSession(uncached_base.pipe, fps=30, task="policy", max_blocks=4)
    rtc_uncached._compose = uncached_base._compose

    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    frame0 = {key: np.full((4, 6, 3), 5, dtype=np.uint8) for key in keys}
    state0 = dict(joint_action=dict(left_arm=[0.1] * 6, right_arm=[0.0] * 6, left_gripper=0.05, right_gripper=0.05))

    # Validation checks on initial and subsequent requests.
    rtc_cached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    with pytest.raises(ValueError, match="Initial RTC request must not include action_prefix"):
        rtc_cached.infer(
            dict(
                obs=frame0, state=state0, observation_step=0, action_prefix=np.zeros((rtc_delay, 14), dtype=np.float32)
            )
        )

    rtc_cached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    rtc_uncached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))

    out0_c = rtc_cached.infer(dict(obs=frame0, state=state0, observation_step=0))
    out0_u = rtc_uncached.infer(dict(obs=frame0, state=state0, observation_step=0))
    assert out0_c["action_prefix_steps"] == 0
    np.testing.assert_allclose(out0_c["action"]["joint"], out0_u["action"]["joint"], atol=1e-5, rtol=1e-5)

    # Missing action_prefix on step > 0 must raise.
    frame1 = {key: np.full((4, 6, 3), 21, dtype=np.uint8) for key in keys}
    state1 = dict(joint_action=dict(left_arm=[0.15] * 6, right_arm=[0.02] * 6, left_gripper=0.06, right_gripper=0.04))
    with pytest.raises(ValueError, match="requires action_prefix"):
        rtc_cached.infer(dict(obs=frame1, state=state1, observation_step=16))

    # Reset and run a full 3-round sequence with exact action prefix conditioning.
    rtc_cached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    rtc_uncached.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    prev_action = None
    for rev, step in enumerate((0, 16, 32)):
        frame = {key: np.full((4, 6, 3), step + 5, dtype=np.uint8) for key in keys}
        state = dict(
            joint_action=dict(
                left_arm=[0.1 + step * 0.002] * 6, right_arm=[0.0] * 6, left_gripper=0.05, right_gripper=0.05
            )
        )
        req = dict(obs=frame, state=state, observation_step=step)
        if rev > 0:
            # Use an in-range physical prefix (within normalized [-1.5, 1.5] bounds) so round-trip is exact.
            base_joint = np.clip(prev_action["joint"][16 : 16 + rtc_delay], -0.5, 0.5)
            prefix = dict(joint=base_joint)
            req["action_prefix"] = prefix
        res_c = rtc_cached.infer(req)
        res_u = rtc_uncached.infer(req)
        assert res_c["action_prefix_steps"] == (0 if rev == 0 else rtc_delay)
        np.testing.assert_allclose(res_c["action"]["joint"], res_u["action"]["joint"], atol=1e-5, rtol=1e-5)
        if rev > 0:
            # Conditioned prefix steps must remain pinned to the supplied physical prefix.
            np.testing.assert_allclose(res_c["action"]["joint"][:rtc_delay], prefix["joint"], atol=1e-4, rtol=1e-4)
        prev_action = res_c["action"]


def test_rtc_with_4step_distilled_sampler_and_max_blocks():
    fixed_cfg = dict(t_list=[1.0, 0.75, 0.5, 0.25], sample_type="ode")
    cached_base = policy_fixture(history=3, cached=True, real_model=True)
    cached_base.pipe.sampling_options.update(
        steps=4, residual_reuse_full_steps=None, fixed_step_sampler_config=fixed_cfg
    )
    cached_base.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=16, rtc_action_prefix=True)
    rtc_cached = CausalInferenceSession(cached_base.pipe, fps=30, task="policy", max_blocks=2)
    rtc_cached._compose = cached_base._compose

    uncached_base = policy_fixture(history=3, cached=False, real_model=True)
    uncached_base.pipe.model.load_state_dict(rtc_cached.pipe.model.state_dict())
    uncached_base.pipe.sampling_options.update(
        steps=4, residual_reuse_full_steps=None, fixed_step_sampler_config=fixed_cfg
    )
    uncached_base.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=16, rtc_action_prefix=True)
    rtc_uncached = CausalInferenceSession(uncached_base.pipe, fps=30, task="policy", max_blocks=2)
    rtc_uncached._compose = uncached_base._compose

    rtc_cached.infer(dict(reset=True, prompt="Pick tape.", control_mode="joint"))
    rtc_uncached.infer(dict(reset=True, prompt="Pick tape.", control_mode="joint"))

    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    prev_action = None
    # Run 5 RTC requests (steps 0..64, exceeding max_blocks=2) to confirm stateless rollover compatibility.
    for rev, step in enumerate((0, 16, 32, 48, 64)):
        frame = {key: np.full((4, 6, 3), step + 3, dtype=np.uint8) for key in keys}
        state = dict(
            joint_action=dict(left_arm=[0.05] * 6, right_arm=[0.0] * 6, left_gripper=0.05, right_gripper=0.05)
        )
        req = dict(obs=frame, state=state, observation_step=step)
        if rev > 0:
            req["action_prefix"] = dict(joint=np.clip(prev_action["joint"][16:32], -0.5, 0.5))
        res_c = rtc_cached.infer(req)
        res_u = rtc_uncached.infer(req)
        np.testing.assert_allclose(res_c["action"]["joint"], res_u["action"]["joint"], atol=1e-5, rtol=1e-5)
        if rev > 0:
            np.testing.assert_allclose(
                res_c["action"]["joint"][:16], req["action_prefix"]["joint"], atol=1e-4, rtol=1e-4
            )
        prev_action = res_c["action"]


def test_rtc_prediction_recording_decodes_on_disconnect(tmp_path):
    import json

    session = policy_fixture(history=3, cached=True, real_model=True)
    session.pipe.config["async_infer"] = dict(rtc_enabled=True, rtc_delay=16, rtc_action_prefix=True)
    session.pipe.config["prediction_debug_root"] = str(tmp_path)
    rtc = CausalInferenceSession(session.pipe, fps=30, task="policy", max_blocks=4)
    rtc._compose = session._compose

    reset_reply = rtc.infer(
        dict(reset=True, prompt="Move.", control_mode="joint", record_video=True, prediction_run_id="rtc_diag")
    )
    debug_dir = Path(reset_reply["prediction_debug_dir"])
    assert debug_dir.is_dir()

    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    prev_action = None
    for rev, step in enumerate((0, 16)):
        frame_obs = {key: np.full((4, 6, 3), step + 1, dtype=np.uint8) for key in keys}
        state = dict(joint_action=dict(left_arm=[0.1] * 6, right_arm=[0.0] * 6, left_gripper=0.1, right_gripper=0.2))
        req = dict(obs=frame_obs, state=state, observation_step=step)
        if rev > 0:
            req["action_prefix"] = dict(joint=np.clip(prev_action["joint"][16:32], -0.5, 0.5))
        prev_action = rtc.infer(req)["action"]

    manifest = json.loads((debug_dir / "manifest.json").read_text())
    assert manifest["status"] == "recording"
    assert manifest["history"] == "current_frame"
    assert manifest["action_prefix"] is True
    assert [c["action_prefix_steps"] for c in manifest["clips"]] == [0, 16]
    assert [c["observation_frame_control_steps"] for c in manifest["clips"]] == [[0], [16]]

    rtc.finish_prediction_recordings()
    manifest = json.loads((debug_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    for clip in manifest["clips"]:
        assert clip["status"] == "complete"
        assert (debug_dir / clip["prediction"]).is_file()
        assert (debug_dir / clip["observation"]).is_file()


def test_rtc_streaming_blocks_prediction_recording_and_prefix_cache_validation(tmp_path):
    import json

    from veomni.models.diffusers.causal_cosmos3.cosmos3_core.inference_cache import PolicyBlockKVCache

    session = policy_fixture(history=8, cached=True, real_model=True)
    session.pipe.config["async_infer"] = dict(
        rtc_enabled=True, rtc_delay=8, rtc_action_prefix=True, rtc_history_blocks=2
    )
    session.pipe.config["prediction_debug_root"] = str(tmp_path)
    rtc = CausalInferenceSession(session.pipe, fps=30, task="policy", max_blocks=4)
    rtc._compose = session._compose

    reset_reply = rtc.infer(
        dict(reset=True, prompt="Move.", control_mode="joint", record_video=True, prediction_run_id="rtc_stream_diag")
    )
    debug_dir = Path(reset_reply["prediction_debug_dir"])
    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    prev_action = None
    for idx, step in enumerate((0, 16, 32)):
        state = dict(joint_action=dict(left_arm=[0.1] * 6, right_arm=[0.0] * 6, left_gripper=0.1, right_gripper=0.2))
        if step == 0:
            req = dict(obs={key: np.full((4, 6, 3), 5, dtype=np.uint8) for key in keys}, state=state, observation_step=0)
        else:
            frames = [{key: np.full((4, 6, 3), step + f, dtype=np.uint8) for key in keys} for f in range(4)]
            req = dict(
                obs=frames,
                state=state,
                observation_step=step,
                observation_stride=4,
                action_prefix=dict(joint=np.clip(prev_action["joint"][16:24], -0.5, 0.5)),
            )
        prev_action = rtc.infer(req)["action"]
        rtc.run_post_infer()

    manifest = json.loads((debug_dir / "manifest.json").read_text())
    assert manifest["history"] == "streaming_blocks"
    rtc.finish_prediction_recordings()
    manifest = json.loads((debug_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert all(clip["status"] == "complete" for clip in manifest["clips"])

    # PolicyBlockKVCache must reject non-contiguous or full-block action condition indices.
    history_cache = rtc.rtc_streams[0].observations.caches["cond"]
    bad_sample = dict(
        action_mask=torch.ones(55, dtype=torch.bool),
        state_mask=torch.ones(55, dtype=torch.bool),
        states=torch.zeros(1, 55),
        action=torch.zeros(32, 55),
        condition_frame_indexes_action=[1, 2],
    )
    with torch.no_grad():
        with pytest.raises(ValueError, match="contiguous prefix"):
            PolicyBlockKVCache(history_cache, bad_sample)
        bad_sample["condition_frame_indexes_action"] = list(range(32))
        with pytest.raises(ValueError, match="contiguous prefix"):
            PolicyBlockKVCache(history_cache, bad_sample)
