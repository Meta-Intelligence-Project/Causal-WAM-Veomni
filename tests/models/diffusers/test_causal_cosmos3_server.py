"""Measured serving: RGB ring-buffer sliding window, receding horizon, and WebSocket lifetime."""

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
    """Stateless window encoder double matching Cosmos3VideoVAE.forward contract."""

    def __init__(self):
        self.inputs = []

    def __call__(self, video):
        assert video.dtype == torch.uint8 and video.ndim == 4 and video.shape[0] == 3
        assert video.shape[1] >= 1 and (video.shape[1] - 1) % 4 == 0
        self.inputs.append(video.clone())
        return video[:2, ::4, ::16, ::16].float() / 255

    def decode(self, latents):
        # Native temporal expansion: one initial frame, then four per latent.
        return torch.zeros(3, 1 + 4 * (latents.shape[1] - 1), 4, 6, dtype=torch.uint8)


def serving_session(*, max_blocks=4, receding_horizon=None, real_model=False):
    mask = torch.zeros(55, dtype=torch.bool)
    mask[list(range(6)) + list(range(7, 13)) + [28, 29]] = True
    statistics = dict(
        state=dict(low=[-100.0] * 55, high=[100.0] * 55, valid=mask.tolist()),
        action=dict(low=[-1.0] * 55, high=[1.0] * 55, valid=mask.tolist()),
        provenance=dict(sources=[dict(state_mask=mask.tolist(), action_mask=mask.tolist())]),
    )
    config = dict(
        source=dict(viewpoint="concat_view", resolution="256"),
        statistics=statistics,
        sampling=dict(steps=1, seed=42, fixed_step_sampler_config=dict(t_list=[0.5])),
    )
    model = ConstantVelocity()
    if real_model:
        torch.manual_seed(63)
        with ops_config_scope(eager_ops_config()):
            model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55))
    pipe = CausalCosmos3Pipeline(model, ObservedVAE(), ActionProcessor(statistics), lambda text: [1, 2], config)
    session = CausalInferenceSession(pipe, fps=30, max_blocks=max_blocks, receding_horizon=receding_horizon)
    compose = session._compose
    # Keep real camera composition, but reduce the canvas for CPU model tests.
    session._compose = lambda cameras: compose(cameras)[:, :, ::12, ::14].contiguous()
    return session


def observation(step=0, executed_steps=32):
    frames = range(step - executed_steps + 1, step + 1) if step else [0]
    return dict(
        obs={key: np.stack([np.full((4, 6, 3), i % 256, dtype=np.uint8) for i in frames]) for key in CAMERA_KEYS},
        state=dict(
            joint_action=dict(left_arm=[step / 10] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        ),
        observation_step=step,
        executed_steps=executed_steps if step else 0,
    )


@pytest.fixture
def sampled(monkeypatch):
    seen = []

    def zero_delta(model, sample, block, **options):
        seen.append((copy.deepcopy(sample), block, options["seed_block"]))
        return dict(
            action=torch.zeros_like(sample["action"]), video_latents=torch.full_like(sample["video_latents"], 999)
        )

    monkeypatch.setattr(session_module, "sample_block", zero_delta)
    return seen


@pytest.mark.parametrize("max_blocks", [1, 2, 4])
def test_sliding_window_reencodes_ring_buffer_without_hard_resets(sampled, max_blocks):
    session = serving_session(max_blocks=max_blocks)
    session.infer(dict(reset=True, prompt="Move the bottle.", control_mode="joint"))
    capacity = (max_blocks - 1) * 32 + 1
    assert session.rgb_buffer_capacity == capacity
    for index in range(2 * max_blocks + 2):
        step = index * 32
        result = session.infer(observation(step))
        block = min(max_blocks - 1, index)
        start = step - block * 32
        assert result["revision"] == index + 1
        assert result["observation_step"] == step
        assert result["segment_start_step"] == start
        assert result["block_index"] == block
        assert result["context_reset"] is False
        assert result["execute_steps"] == 32
        assert result["receding_horizon"] == 32
        assert len(session.rgb_buffer) == min(capacity, step + 1)
        assert session.latents.shape[1] == 1 + 2 * block
        sample, sampled_block, seed_block = sampled[-1]
        assert sampled_block == block and seed_block == index
        assert sample["video_latents"].shape[1] == 1 + 2 * (block + 1)
        assert sample["condition_frame_indexes_vision"] == list(range(1 + 2 * block))
        assert sample["state_latent_indexes"] == list(range(0, 2 * block + 1, 2))
        assert sample["action_frame_ids"][-1] == 2 * (block + 1)
        assert sample["history_blocks"] == 1 + 2 * (max_blocks - 1)
        np.testing.assert_allclose(result["action"]["joint"][:, :6], step / 10, atol=1e-5)
        pixels = session.pipe.vae.inputs[-1]
        expected = [i % 256 for i in range(start, step + 1, 4)]
        assert pixels[0, :, 0, 0].tolist() == expected
        expected_history = [i % 256 for i in range(start, step + 1, 16)]
        torch.testing.assert_close(session.latents[0, :, 0, 0] * 255, torch.tensor(expected_history).float())
        assert not sample["video_latents"][:, -2:].any()
    assert session.metadata["observation_mode"] == "window"
    assert session.metadata["context_reset"] == "sliding_window"
    assert session.metadata["rgb_buffer_capacity"] == capacity
    assert session.metadata["execute_steps"] == 32
    assert session.metadata["receding_horizon"] == 32
    assert session.metadata["segment_steps"] == max_blocks * 32
    assert not session.metadata["kv_cache"]


@pytest.mark.parametrize("horizon", [16, 8, 10, 1])
def test_receding_horizon_slices_historical_blocks_from_97_frame_ring_buffer(sampled, horizon):
    session = serving_session(max_blocks=4, receding_horizon=horizon)
    assert session.rgb_buffer_capacity == 97
    assert session.metadata["execute_steps"] == horizon
    assert session.metadata["receding_horizon"] == horizon
    record_video = horizon % 4 == 0
    if not record_video:
        with pytest.raises(ValueError, match="video_stride"):
            session.infer(dict(reset=True, record_video=True, prompt="Pick up.", control_mode="joint"))
        assert not session.record_video and not session.needs_reset
    session.infer(dict(reset=True, record_video=record_video, prompt="Pick up.", control_mode="joint"))
    # Ensure we cover early (<32), intermediate (32..95), and full ring-buffer (>=96, past 128) steps.
    num_steps = max(14, (132 // horizon) + 1)
    for index in range(num_steps):
        step = index * horizon
        result = session.infer(observation(step, executed_steps=horizon))
        block = min(3, step // 32)
        start = step - block * 32
        assert result["execute_steps"] == horizon
        assert result["receding_horizon"] == horizon
        assert result["block_index"] == block
        assert result["segment_start_step"] == start
        assert result["context_reset"] is False
        assert len(session.rgb_buffer) == min(97, step + 1)
        pixels = session.pipe.vae.inputs[-1]
        assert pixels.shape[1] == 1 + block * 8
        assert pixels[0, :, 0, 0].tolist() == [i % 256 for i in range(start, step + 1, 4)]
        assert result["action"]["joint"].shape == (32, 14)
        np.testing.assert_allclose(result["action"]["joint"][:, :6], step / 10, atol=1e-5)
    if record_video:
        video = session.infer(dict(finish_video=True))
        expected_video_frames = 1 + ((num_steps * horizon) // 4)
        assert video["video_frames"] == expected_video_frames
        assert video["video_fps"] == 7.5


@pytest.mark.parametrize("bad_horizon", [0, -1, 33, True, 16.0, "16"])
def test_invalid_receding_horizon_rejected_in_session_and_cli(tmp_path, monkeypatch, bad_horizon):
    session_pipe = serving_session().pipe
    with pytest.raises(ValueError, match="receding_horizon"):
        CausalInferenceSession(session_pipe, fps=30, max_blocks=4, receding_horizon=bad_horizon)

    from tasks.client_server.server import server as module

    config = tmp_path / "server.yaml"
    config.write_text(
        yaml.safe_dump(dict(device="cpu", fps=30, geometry=dict(actions_per_block=32), receding_horizon=bad_horizon))
    )
    monkeypatch.setattr(sys, "argv", ["server", "--config", str(config), "--checkpoint", "unused"])
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", lambda *args: pytest.fail("must not load weights"))
    with pytest.raises(ValueError, match="receding_horizon"):
        module.main()


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(observation_step=48), "observation_step=64"),
        (dict(observation_step=True), "observation_step=64"),
        (dict(executed_steps=32), "exactly 16"),
        (dict(prompt="Another task"), "requires reset"),
        (dict(control_mode="eef"), "Unsupported control_mode"),
        (dict(action_mask=[1] * 55), "Masks"),
        (dict(obs=[]), "16 RGB frames"),
    ],
)
def test_invalid_feedback_does_not_mutate_ring_buffer_or_context(sampled, change, match):
    session = serving_session(receding_horizon=16)
    for step in range(0, 64, 16):
        session.infer(dict(observation(step, executed_steps=16), prompt="Move."))
    before_latents = session.latents.clone()
    before_buffer = [frame.clone() for frame in session.rgb_buffer]
    with pytest.raises(ValueError, match=match):
        session.infer(dict(observation(64, executed_steps=16), **change))
    assert session.revision == 4 and session.observation_step == 48 and not session.needs_reset
    assert len(session.rgb_buffer) == len(before_buffer)
    for current, saved in zip(session.rgb_buffer, before_buffer, strict=True):
        torch.testing.assert_close(current, saved)
    torch.testing.assert_close(session.latents, before_latents)
    valid = session.infer(observation(64, executed_steps=16))
    assert valid["revision"] == 5 and not valid["context_reset"]


@pytest.mark.parametrize("failure", ["encode", "sample"])
def test_inference_failure_clears_buffer_and_requires_explicit_reset(sampled, monkeypatch, failure):
    session = serving_session()
    session.infer(dict(observation(), prompt="Move.", reset=True, record_video=True))
    assert session.video_clips and len(session.rgb_buffer) == 1

    def fail(*args, **kwargs):
        raise RuntimeError("broken")

    with monkeypatch.context() as patch:
        if failure == "encode":
            patch.setattr(ObservedVAE, "__call__", fail)
        else:
            patch.setattr(session_module, "sample_block", fail)
        with pytest.raises(RuntimeError, match="broken"):
            session.infer(observation(32))
    assert session.needs_reset and session.latents is None and not session.rgb_buffer
    assert not session.record_video and not session.video_clips
    with pytest.raises(ValueError, match="send reset"):
        session.infer(observation())
    assert session.infer(dict(observation(), reset=True, prompt="Move."))["revision"] == 1


def test_native_model_sampling_runs_across_receding_horizon_and_ring_buffer_slide():
    session = serving_session(max_blocks=2, receding_horizon=16, real_model=True)
    for index, step in enumerate((0, 16, 32, 48, 64)):
        result = session.infer(dict(observation(step, executed_steps=16), prompt="Move."))
        assert result["action"]["joint"].shape == (32, 14)
        assert np.isfinite(result["action"]["joint"]).all()
        assert result["block_index"] == (0 if step < 32 else 1)
        assert not result["context_reset"]
        assert result["revision"] == index + 1


@pytest.mark.parametrize("max_blocks,horizon", [(1, 32), (2, 32), (4, 32), (4, 16)])
def test_recorded_predictions_decode_per_step_with_anchors_and_preserve_session(
    sampled, monkeypatch, max_blocks, horizon
):
    session = serving_session(max_blocks=max_blocks, receding_horizon=horizon)
    session.infer(dict(reset=True, record_video=True, prompt="Move."))
    num_steps = 5
    for index in range(num_steps):
        session.infer(observation(index * horizon, executed_steps=horizon))
    assert len(session.video_clips) == num_steps
    decoded, written = [], []

    def decode(latents):
        decoded.append(latents.clone())
        total_frames = 1 + 4 * (latents.shape[1] - 1)
        clip = torch.full((3, total_frames, 4, 6), len(decoded), dtype=torch.uint8)
        clip[:, 0] = 200
        if total_frames > 9:
            clip[:, 1 : total_frames - 8] = 250
        return clip

    def write(path, pixels, fps):
        written.append((pixels.clone(), fps))
        path.write_bytes(b"encoded-mp4")

    monkeypatch.setattr(session.pipe.vae, "decode", decode)
    monkeypatch.setattr(session_module, "write_video", write)
    history = session.latents.clone()
    buffer_len = len(session.rgb_buffer)
    revision = session.revision
    response = session.infer(dict(finish_video=True))
    expected_frames = 1 + (num_steps * horizon) // 4
    assert response == dict(video_mp4=b"encoded-mp4", video_frames=expected_frames, video_fps=7.5)
    expected_history_counts = [1 + 2 * min(max_blocks - 1, (index * horizon) // 32) for index in range(num_steps)]
    assert [latent.shape[1] for latent in decoded] == [count + 2 for count in expected_history_counts]
    for index, (latent, history_latents) in enumerate(zip(decoded, expected_history_counts, strict=True)):
        assert latent.device.type == "cpu"
        step = index * horizon
        block = min(max_blocks - 1, step // 32)
        start = step - block * 32
        expected_history = torch.tensor([i % 256 / 255 for i in range(start, step + 1, 16)]).float()
        torch.testing.assert_close(
            latent[:, :history_latents], expected_history[None, :, None, None].expand_as(latent[:, :history_latents])
        )
        assert (latent[:, history_latents:] == 999).all()  # Record predictions, not real-feedback history.
    pixels, fps = written[0]
    per_step = horizon // 4
    expected_pixel_ids = [200] + [1] * per_step
    for step_idx in range(2, num_steps + 1):
        expected_pixel_ids.extend([step_idx] * per_step)
    assert pixels[0, :, 0, 0].tolist() == expected_pixel_ids
    assert fps == 7.5
    assert not session.video_clips and not session.record_video
    torch.testing.assert_close(session.latents, history)
    assert len(session.rgb_buffer) == buffer_len
    assert session.revision == revision
    assert session.infer(observation(revision * horizon, executed_steps=horizon))["revision"] == revision + 1
    assert not session.video_clips


def test_finish_video_truncates_last_clip_on_early_termination(sampled, monkeypatch):
    def run_clips(steps_list):
        session = serving_session(max_blocks=4, receding_horizon=16)
        session.infer(dict(reset=True, record_video=True, prompt="Move."))
        for step in steps_list:
            session.infer(observation(step, executed_steps=16))
        decoded, written = [], []

        def decode(latents):
            decoded.append(latents.clone())
            total_frames = 1 + 4 * (latents.shape[1] - 1)
            clip = torch.full((3, total_frames, 4, 6), len(decoded), dtype=torch.uint8)
            clip[:, 0] = 200
            if total_frames > 9:
                clip[:, 1 : total_frames - 8] = 250
            return clip

        def write(path, pixels, fps):
            written.append((pixels.clone(), fps))
            path.write_bytes(b"encoded-mp4")

        monkeypatch.setattr(session.pipe.vae, "decode", decode)
        monkeypatch.setattr(session_module, "write_video", write)
        return session, decoded, written

    session, decoded, written = run_clips([0, 16, 32])
    for bad in (-1, 17, True, "4"):
        with pytest.raises(ValueError, match="final_executed_steps"):
            session.infer(dict(finish_video=True, final_executed_steps=bad))
    assert len(session.video_clips) == 3 and session.record_video
    result = session.infer(dict(finish_video=True, final_executed_steps=5))
    assert result["video_frames"] == 10
    assert [latent.shape[1] for latent in decoded] == [3, 3, 5]
    assert written[0][0][0, :, 0, 0].tolist() == [200, 1, 1, 1, 1, 2, 2, 2, 2, 3]

    session, decoded, written = run_clips([0, 16])
    result = session.infer(dict(finish_video=True, final_executed_steps=0))
    assert result["video_frames"] == 5 and len(decoded) == 1
    assert written[0][0][0, :, 0, 0].tolist() == [200, 1, 1, 1, 1]

    session, decoded, written = run_clips([0])
    result = session.infer(dict(finish_video=True, final_executed_steps=3))
    assert result["video_frames"] == 1 and len(decoded) == 1
    assert written[0][0][0, :, 0, 0].tolist() == [200]


def test_recording_opt_in_empty_finish_and_explicit_reset(sampled):
    session = serving_session()
    session.infer(dict(observation(), prompt="Move."))
    assert not session.video_clips
    with pytest.raises(ValueError, match="No prediction video"):
        session.infer(dict(finish_video=True))
    session.infer(dict(reset=True, prompt="Move.", record_video=True))
    with pytest.raises(ValueError, match="No prediction video"):
        session.infer(dict(finish_video=True))
    session.infer(observation())
    assert session.video_clips
    session.infer(dict(reset=True))
    assert not session.record_video and not session.video_clips
    assert session.latents is None and not session.rgb_buffer


@pytest.mark.parametrize("failure", ["decode", "write"])
def test_failed_video_export_can_retry_without_resetting_inference(sampled, monkeypatch, failure):
    session = serving_session()
    session.infer(dict(observation(), reset=True, record_video=True, prompt="Move."))
    history = session.latents.clone()
    buffer_len = len(session.rgb_buffer)

    def fail(*args):
        raise RuntimeError("export failed")

    with monkeypatch.context() as patch:
        if failure == "decode":
            patch.setattr(session.pipe.vae, "decode", fail)
        else:
            patch.setattr(session_module, "write_video", fail)
        with pytest.raises(RuntimeError, match="export failed"):
            session.infer(dict(finish_video=True))
    assert session.record_video and session.video_clips and not session.needs_reset
    torch.testing.assert_close(session.latents, history)
    assert len(session.rgb_buffer) == buffer_len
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


def test_server_cli_preserves_checkpoint_loader_and_overrides(monkeypatch):
    from tasks.client_server.server import server as module

    config = Path(__file__).resolve().parents[3] / "configs/server/causal_cosmos3_server.yaml"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--config",
            str(config),
            "--checkpoint",
            "RUN/checkpoints/global_step_1",
            "--device",
            "cpu",
            "--max-blocks",
            "2",
            "--receding-horizon",
            "16",
            "--fps",
            "60",
            "--model-config",
            "trained.json",
        ],
    )
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    loaded, served = [], []

    def load(checkpoint, options):
        loaded.append((checkpoint, options))
        return serving_session().pipe

    @contextmanager
    def server(session, **kwargs):
        served.append(session)
        yield SimpleNamespace(
            socket=SimpleNamespace(getsockname=lambda: ("127.0.0.1", 8000)), serve_forever=lambda: None
        )

    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", load)
    monkeypatch.setattr(module, "create_server", server)
    module.main()
    assert loaded[0][0] == "RUN/checkpoints/global_step_1"
    assert loaded[0][1]["model_config"] == "trained.json"
    assert loaded[0][1]["source"]["resolution"] == "256"
    assert loaded[0][1]["sampling"]["shift"] == 1.0
    assert served[0].max_blocks == 2 and served[0].receding_horizon == 16 and served[0].fps == 60
    assert served[0].rgb_buffer_capacity == 33


@pytest.mark.parametrize("bad_shift", ["0", "-1", "nan"])
def test_server_cli_resolution_and_shift_overrides(monkeypatch, bad_shift):
    from tasks.client_server.server import server as module

    config = Path(__file__).resolve().parents[3] / "configs/server/causal_cosmos3_server.yaml"
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    loaded = []

    def load(checkpoint, options):
        loaded.append((checkpoint, options))
        return serving_session().pipe

    @contextmanager
    def server(session, **kwargs):
        yield SimpleNamespace(
            socket=SimpleNamespace(getsockname=lambda: ("127.0.0.1", 8000)), serve_forever=lambda: None
        )

    monkeypatch.setattr(CausalCosmos3Pipeline, "from_pretrained", load)
    monkeypatch.setattr(module, "create_server", server)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--config",
            str(config),
            "--checkpoint",
            "RUN/checkpoints/global_step_1",
            "--device",
            "cpu",
            "--resolution",
            "480",
            "--shift",
            "5.0",
        ],
    )
    module.main()
    assert loaded[0][1]["source"]["resolution"] == "480"
    assert loaded[0][1]["sampling"]["shift"] == 5.0

    loaded.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "server",
            "--config",
            str(config),
            "--checkpoint",
            "RUN/checkpoints/global_step_1",
            "--device",
            "cpu",
            "--shift",
            bad_shift,
        ],
    )
    with pytest.raises(ValueError, match="shift must be finite and positive"):
        module.main()
    assert not loaded


def test_websocket_boundary_errors_single_client_and_reconnect(sampled):
    pytest.importorskip("websockets", minversion="15")
    pytest.importorskip("msgpack")
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    from tasks.client_server.server.server import create_server
    from tasks.client_server.wire import packb, unpackb

    session = serving_session(max_blocks=2, receding_horizon=16)
    with create_server(session, host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        try:
            with connect(uri, proxy=None) as client:
                metadata = unpackb(client.recv(timeout=5))
                assert metadata["observation_mode"] == "window"
                assert metadata["execute_steps"] == 16
                assert metadata["receding_horizon"] == 16
                assert metadata["rgb_buffer_capacity"] == 33
                assert metadata["segment_steps"] == 64
                assert metadata["video_decode_mode"] == "whole_sequence"
                assert metadata["prediction_video_fps"] == 7.5
                with connect(uri, proxy=None) as busy:
                    with pytest.raises(ConnectionClosed):
                        busy.recv(timeout=5)
                    assert busy.close_code == 1013
                client.send(packb(dict(observation(executed_steps=16), prompt="Move.", reset=True, record_video=True)))
                first = unpackb(client.recv(timeout=5))
                assert first["revision"] == 1 and "structured_prompt" in first
                assert first["execute_steps"] == 16 and first["receding_horizon"] == 16
                assert first["server_timing"]["infer_ms"] >= 0
                client.send(packb(observation(executed_steps=16)))
                error = unpackb(client.recv(timeout=5))
                assert "observation_step=16" in error["error"] and not error["reset_required"]
                client.send(packb(observation(16, executed_steps=16)))
                result = unpackb(client.recv(timeout=5))
                assert not result["context_reset"] and result["block_index"] == 0
                assert result["segment_start_step"] == 16
                assert isinstance(result["action"]["joint"], np.ndarray)
                client.send(packb(observation(32, executed_steps=16)))
                result2 = unpackb(client.recv(timeout=5))
                assert not result2["context_reset"] and result2["block_index"] == 1
                assert result2["segment_start_step"] == 0
                client.send(packb(dict(finish_video=True)))
                video = unpackb(client.recv(timeout=5))
                assert isinstance(video["video_mp4"], bytes) and video["video_mp4"]
                assert video["video_frames"] == 13 and video["video_fps"] == 7.5
                assert video["server_timing"]["infer_ms"] >= 0
                # Disconnect discards even an unfinished recording.
                client.send(packb(dict(observation(executed_steps=16), prompt="Move.", reset=True, record_video=True)))
                assert unpackb(client.recv(timeout=5))["revision"] == 1
            # Wait on the actual session reservation, not an arbitrary reconnect sleep.
            with server._lifecycle:
                assert server._lifecycle.wait_for(lambda: not server._connections, timeout=5)
            assert not session.record_video and not session.video_clips
            with connect(uri, proxy=None) as client:
                client.recv(timeout=5)
                client.send(packb(dict(observation(executed_steps=16), prompt="New task.")))
                assert unpackb(client.recv(timeout=5))["revision"] == 1
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()
