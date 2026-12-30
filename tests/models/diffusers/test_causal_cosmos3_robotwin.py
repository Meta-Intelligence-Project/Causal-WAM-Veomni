"""RoboTwin measured feedback, native sampling and real local wire transport."""

import copy
import json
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
from tests.models.diffusers.test_causal_cosmos3 import SPARSE_EXPERT, tiny_config
from veomni.data.causal_cosmos3.transforms.processing import ActionProcessor
from veomni.models.diffusers.causal_cosmos3.cosmos3_transformer.modeling_cosmos3_transformer import Cosmos3Model
from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.mark.parametrize(
    "setting", [["--history", "32"], ["--kv-cache"], ["--no-kv-cache"], ["--observation-mode", "streaming"]]
)
def test_server_rejects_removed_streaming_flags(setting):
    from tasks.client_server.server.server import parser

    with pytest.raises(SystemExit) as error:
        parser().parse_args(["--checkpoint", "unused", *setting])
    assert error.value.code == 2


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
@pytest.mark.parametrize(
    "task,graph_flag,expected_graph",
    [
        ("policy", None, True),
        ("policy", "--npu-graph", True),
        ("policy", "--no-npu-graph", False),
        ("inverse_dynamics", "--no-npu-graph", False),
    ],
)
def test_server_startup_uses_yaml_or_cli_override(monkeypatch, caplog, fps_override, task, graph_flag, expected_graph):
    import logging

    from tasks.client_server.server import server as server_module

    config = Path(__file__).resolve().parents[3] / "configs/server/causal_cosmos3_server.yaml"
    args = ["server", "--config", str(config), "--checkpoint", "unused", "--device", "cpu"]
    args.extend(["--task", task])
    if graph_flag:
        args.append(graph_flag)
    expected_fps = 30 if fps_override is None else fps_override
    if fps_override is not None:
        source_path = config.parents[1] / "data/posttraining/robotwin_absolute_joint.yaml"
        args.extend(["--source-config", str(source_path)])
        args.extend(
            ["--fps", str(fps_override), "--max-blocks", "2", "--context-mode", "reset", "--window-source", "latent"]
        )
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
    if fps_override is not None:
        assert loaded[0]["source"]["action_template"] == "robotwin-absolute-joint-v1"
        assert loaded[0]["statistics"] == loaded[0]["source"]["statistics"]
    else:
        assert "action_template" not in loaded[0]["source"]
    assert loaded[0]["sampling"]["npu_graph"] is expected_graph
    assert loaded[0]["sampling"]["max_blocks"] == (4 if fps_override is None else 2)
    assert "history" not in loaded[0]["sampling"]
    assert loaded[0]["sampling"]["context_mode"] == ("sliding" if fps_override is None else "reset")
    assert loaded[0]["sampling"]["window_source"] == ("rgb" if fps_override is None else "latent")
    assert served[0].task == task
    assert loaded[0]["task"] == task
    assert served[0].fps == expected_fps
    assert str(config.resolve()) in caplog.text
    assert f"fps={expected_fps}" in caplog.text


class ObservedVAE:
    def __init__(self):
        self.inputs = []
        self.resets = 0

    def reset_stream(self):
        self.resets += 1
        self.initial = True

    def encode_stream(self, video):
        self.inputs.append(video.clone())
        self.shape = video.shape[-2:]
        return video[:2, ::4, ::16, ::16].float() / 255

    def decode_stream(self, latent, *, commit_cache=True):
        count = 1 + 4 * (latent.shape[1] - 1) if self.initial else 4 * latent.shape[1]
        if commit_cache:
            self.initial = False
        return torch.zeros((3, count, *self.shape), dtype=torch.uint8)


def policy_fixture(
    *,
    context_mode="sliding",
    window_source="rgb",
    guidance=1,
    task="policy",
    return_video=False,
    max_blocks=None,
    expert=None,
):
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
        return_video=return_video,
        sampling=dict(
            context_mode=context_mode,
            window_source=window_source,
            max_blocks=max_blocks,
            steps=1,
            seed=42,
            guidance=guidance,
        ),
    )
    with ops_config_scope(eager_ops_config()):
        model = Cosmos3Model(tiny_config(action_dim=55, state_dim=55, **(expert or {})))
    pipe = CausalCosmos3Pipeline(
        model, ObservedVAE(), ActionProcessor(statistics), lambda text: [1, 2] if text else [3], config
    )
    policy = CausalInferenceSession(pipe, fps=30, task=task)
    compose = policy._compose
    policy._compose = lambda cameras: compose(cameras)[:, :, ::12, ::10].contiguous()
    return policy


def observation(step=0):
    keys = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    frames = [
        {key: np.full((4, 6, 3), index, dtype=np.uint8) for key in keys}
        for index in range(max(4, step - 28), step + 1, 4)
    ]
    return dict(
        obs=frames if step else {key: np.zeros((4, 6, 3), dtype=np.uint8) for key in keys},
        state=dict(
            joint_action=dict(left_arm=[step / 10] * 6, right_arm=[0] * 6, left_gripper=0.1, right_gripper=0.2)
        ),
        observation_step=step,
        executed_steps=32 if step else 0,
    )


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_cached_server_reuses_text_and_measured_history_across_requests_and_reset(task):
    policy = policy_fixture(guidance=2, task=task)
    assert policy.metadata["mode"] == task
    assert policy.metadata["kv_cache"] is True
    assert policy.metadata["observation_mode"] == "streaming"
    text_calls = []
    handle = policy.pipe.model.embed_tokens.register_forward_pre_hook(
        lambda module, args: text_calls.append(len(args[0]))
    )
    try:
        policy.infer(dict(reset=True, prompt="Move.", control_mode="joint", record_video=True))
        first = policy.infer(observation())
        caches = dict(policy.pipe.caches)
        for step in (32, 64, 96):
            result = policy.infer(observation(step))
            assert result["action"]["joint"].shape == (32, 14)
            assert all(policy.pipe.caches[name] is cache for name, cache in caches.items())
        assert text_calls == [2, 1]  # One text prefill per CFG branch for the entire episode.
        assert [pixels.shape[1] for pixels in policy.pipe.vae.inputs] == [1, 8, 8, 8]
        for index, pixels in enumerate(policy.pipe.vae.inputs[1:], 1):
            torch.testing.assert_close(
                pixels[0, :, 0, 0], torch.arange((index - 1) * 32 + 4, index * 32 + 1, 4, dtype=torch.uint8)
            )
        assert all(cache.frame_ids == tuple(range(7)) for cache in caches.values())
        assert policy.pipe.next_latent_index == 7
        policy.infer(dict(finish_video=True))
        assert not policy.infer(observation(128))["context_reset"]
        assert all(cache.frame_ids == tuple(range(9)) for cache in caches.values())
        assert text_calls == [2, 1]
        policy.reset()
        assert not policy.pipe.caches and policy.pipe.next_latent_index == 0
        policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
        repeated = policy.infer(observation())
        assert repeated["observation_step"] == first["observation_step"] == 0
        assert policy.infer(observation(32))["observation_step"] == 32
    finally:
        handle.remove()


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
@pytest.mark.parametrize("context_mode,window_source", [("reset", "rgb"), ("sliding", "rgb"), ("sliding", "latent")])
@pytest.mark.parametrize("max_blocks", [4, 1])
def test_video_context_restart_keeps_episode_time_and_text(monkeypatch, task, context_mode, window_source, max_blocks):
    from veomni.models.diffusers.causal_cosmos3.inference import pipeline

    # One millisecond per timed interval, independent of model speed.
    ticks = iter(range(1000))
    monkeypatch.setattr(pipeline, "perf_counter", lambda: next(ticks) / 1000)
    session = policy_fixture(
        context_mode=context_mode, window_source=window_source, max_blocks=max_blocks, task=task, guidance=2
    )
    assert session.metadata["max_blocks"] == max_blocks and "history_latents" not in session.metadata
    assert session.metadata["context_mode"] == context_mode and session.metadata["window_source"] == window_source
    session.reset("Move.", "joint")
    pipe = session.pipe
    resets = pipe.vae.resets
    for index in range(7):
        step = index * 32
        sliding = context_mode == "sliding"
        restart = index >= max_blocks if sliding else index > 0 and index % max_blocks == 0
        origin = max(0, index - max_blocks + 1) if sliding else index - index % max_blocks
        if restart:
            with pytest.raises(ValueError, match="executed_steps"):
                session.infer(dict(observation(step), executed_steps=1))
            assert pipe.vae.resets == resets
        before = len(pipe.vae.inputs)
        result = session.infer(observation(step))
        chunks = max_blocks if restart and sliding else 1
        idm = task == "inverse_dynamics"
        assert result["server_timing"] == pytest.approx(
            dict(vae_encode_ms=chunks if window_source == "rgb" else 1, kv_update_ms=chunks + idm, denoise_ms=1 + idm)
        )
        assert result["context_reset"] is restart
        assert result["observation_step"] == step and session.observation_step == step + 32
        assert pipe.next_latent_index == 1 + 2 * index
        if restart and window_source == "rgb":
            resets += 1
            expected = list(range(32 * origin, step + 1, 4))
        else:
            expected = list(range(step - 28, step + 1, 4)) if index else [0]
        assert pipe.vae.resets == resets
        pixels = torch.cat(pipe.vae.inputs[before:], dim=1)
        assert pixels[0, :, 0, 0].tolist() == expected
        assert len(pipe._feedback) == (min(index, max_blocks - 1) if sliding else 0)
        if index == 0:
            text = {name: branch.layers[0].text_k for name, branch in pipe.caches.items()}
            assert set(text) == {"cond", "uncond"}
        ids = tuple(range(2 * origin, 2 * index + 1))
        for name, branch in pipe.caches.items():
            assert branch.layers[0].text_k is text[name]
            assert branch.frame_ids == ids
            for layer in branch.layers:
                assert len(layer.video_k) == len(layer.video_v) == len(ids) * branch.patches
    assert pipe.get_video_prediction().shape[1] == 7 * 8
    session.reset("New episode.", "joint")
    assert not pipe._feedback
    assert not session.infer(observation())["context_reset"]
    assert pipe.next_latent_index == 1 and pipe.get_video_prediction().shape[1] == 8


@pytest.mark.parametrize(
    "change,match",
    [
        (dict(observation_step=0), "observation_step=32"),
        (dict(observation_step=True), "observation_step=32"),
        (dict(executed_steps=16), "executed_steps=32"),
        (dict(prompt="Another task"), "requires reset"),
        (dict(control_mode="eef"), "Expected control_mode"),
        (dict(action_mask=[1] * 55), "action_mask"),
        (dict(obs=[]), "8 RGB frames"),
        (dict(obs=[{}] * 32), "8 RGB frames"),
    ],
)
def test_invalid_feedback_is_rejected_without_advancing_session(change, match):
    policy = policy_fixture()
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    policy.infer(observation())
    with pytest.raises(ValueError, match=match):
        policy.infer(dict(observation(32), **change))
    assert policy.pipe.next_latent_index == 1 and policy.observation_step == 32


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


def test_c2r_eval_defaults_to_all_randomized_tasks_with_joint_commands():
    from tasks.client_server.client.robotwin.simulator import parser

    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        ["bash", "scripts/causal_cosmos3/robotwin_c2r.sh", "eval"],
        cwd=root,
        env={"PATH": os.environ["PATH"], "PYTHON_BIN": "echo"},
        check=True,
        capture_output=True,
        text=True,
    )
    args = parser().parse_args(result.stdout.split()[2:])
    assert len(set(args.task_name)) == 50 and args.episodes == 100
    assert args.task_config == ["demo_randomized"] and args.instruction_type == "unseen"
    assert args.control_mode == ["joint"] and args.state_source == "command"


def test_absolute_joint_adapter_keeps_physical_targets_and_gripper_order():
    pipe = policy_fixture().pipe
    stats = pipe.config["statistics"]
    stats["provenance"].update(template_id="robotwin-absolute-joint-v1", action_reference="absolute")
    pipe.processor = ActionProcessor(stats, template="robotwin-absolute-joint-v1")
    adapter = build_adapter(pipe)
    assert adapter.available_control_modes == ["joint"]
    mask = adapter.action_mask
    actions = torch.arange(55).float()[None] / 55
    decoded = pipe.processor.decode(actions, torch.ones_like(actions), mask)
    result = adapter.split_actions(decoded)
    assert result["eef"] is None
    np.testing.assert_allclose(result["joint"], actions[:, [*range(6), 28, *range(7, 13), 29]], atol=1e-6)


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


def test_prediction_video_is_repeatable(tmp_path):
    policy = policy_fixture()
    policy.infer(dict(reset=True, prompt="Move.", record_video=True))
    for step in (0, 32):
        policy.infer(observation(step))
    result = policy.infer(dict(finish_video=True))
    assert result["video_frames"] == 16 and result["video_fps"] == 7.5
    assert b"ftyp" in result["video_mp4"][:32]
    assert policy.infer(dict(finish_video=True))["video_frames"] == 16


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
@pytest.mark.parametrize("expert", [None, dict(num_hidden_layers=4, **SPARSE_EXPERT)], ids=["shared", "sparse"])
def test_real_websocket_metadata_single_client_errors_and_reconnect(task, expert):
    pytest.importorskip("msgpack")
    pytest.importorskip("websockets.sync.client")
    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.server.server import create_server
    from tasks.client_server.wire import packb, unpackb

    policy = policy_fixture(task=task, max_blocks=1, expert=expert)
    with create_server(policy, host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        try:
            with InferenceClient(uri) as client:
                assert client.metadata["protocol"] == "cosmos-causal-action-v3"
                assert client.metadata["video_stride"] == 4
                assert client.metadata["execute_steps"] == 32
                assert client.metadata["max_blocks"] == 1
                assert client.metadata["mode"] == task
                assert "idm_algorithm" not in client.metadata
                with pytest.raises(Exception, match="1013"):
                    InferenceClient(uri)
                assert set(client.reset(prompt="Move.")["server_timing"]) == {"infer_ms"}
                result = client.infer(observation())
                timing = result["server_timing"]
                assert set(timing) == {"infer_ms", "denoise_ms", "kv_update_ms", "vae_encode_ms"}
                assert all(np.isfinite(ms) and ms > 0 for ms in timing.values())
                assert timing["infer_ms"] >= sum(ms for key, ms in timing.items() if key != "infer_ms")
                assert "revision" not in result
                assert client.actions(result).shape == (32, 14)
                with pytest.raises(RuntimeError, match="observation_step=32"):
                    client.infer(observation())
                with pytest.raises(Exception, match="1008"):
                    client.infer(observation(32))
            with InferenceClient(uri) as client:
                assert policy.pipe.next_latent_index == 0
                initial = client.infer(dict(observation(), prompt="New episode."))
                assert initial["observation_step"] == 0
                feedback = client.infer(observation(initial["execute_steps"]))
                assert feedback["observation_step"] == 32
                assert not initial["context_reset"] and feedback["context_reset"]
                assert client.actions(feedback).shape == (32, 14)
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


@pytest.fixture
def resume_client(tmp_path, monkeypatch):
    from tasks.client_server.client.robotwin import simulator

    class Unstable(Exception):
        pass

    state = SimpleNamespace(
        attempts=[],
        connections=0,
        interrupt=None,
        metadata=dict(left_arm_dof=6, right_arm_dof=6, context_mode="sliding"),
    )

    @contextmanager
    def connect(*args, **kwargs):
        state.connections += 1
        yield SimpleNamespace(metadata=state.metadata)

    class Env:
        robot = SimpleNamespace(left_arm_joints=range(6), right_arm_joints=range(6))
        step_lim = 400

        def setup_demo(self, *, seed, **kwargs):
            self.seed = seed
            self.plan_success = seed != 101

        def play_once(self):
            state.attempts.append((self.test_num, self.seed))
            if self.seed == 102:
                raise Unstable
            return {}

        def check_success(self):
            return True

        def set_instruction(self, **kwargs):
            pass

    helpers = SimpleNamespace(
        load_task_args=lambda options: (dict(camera={}, data_type={}), None),
        resolve_eval_instruction=lambda *args: "seen",
        class_decorator=lambda task: Env(),
        build_instruction=lambda *args: "Move the bottle.",
        safe_close_env=lambda env: None,
        UnStableError=Unstable,
    )

    def rollout(env, client, *, output, **kwargs):
        output.mkdir(exist_ok=True)
        if state.interrupt == env.seed:
            raise KeyboardInterrupt
        return dict(success=env.seed != 103, requests=[], requests_path=str(output / "requests.json"))

    monkeypatch.setattr(simulator, "InferenceClient", connect)
    monkeypatch.setattr(simulator, "load_robotwin", lambda root: helpers)
    monkeypatch.setattr(simulator, "rollout", rollout)
    state.path = tmp_path / "adjust_bottle/demo_clean/joint/metrics.json"

    def run(count, *extra):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "client",
                "--robotwin-root",
                str(tmp_path),
                "--output",
                str(tmp_path),
                "--seed",
                "100",
                "--episodes",
                str(count),
                *extra,
            ],
        )
        simulator.main()
        return json.loads(state.path.read_text())

    state.run = run
    return state


def test_client_resumes_finished_skipped_and_interrupted_seeds(resume_client):
    client = resume_client
    client.interrupt = 104
    with pytest.raises(KeyboardInterrupt):
        client.run(3)
    partial = json.loads(client.path.read_text())
    assert partial["completed_episodes"] == 2 and partial["success_rate"] == 0.5
    assert partial["episodes"][-1]["status"] == "interrupted"
    assert [row["status"] for row in partial["skipped_seeds"]] == ["skipped_expert", "skipped_unstable"]
    assert client.attempts == [(0, 100), (1, 101), (1, 102), (1, 103), (2, 104)]
    client.interrupt = None
    client.attempts.clear()
    result = client.run(3)
    assert client.attempts == [(2, 104)]
    assert result["episodes"][:2] == partial["episodes"][:2]
    assert result["skipped_seeds"] == partial["skipped_seeds"]
    assert result["completed_episodes"] == 3 and result["success_rate"] == 2 / 3
    assert [row["seed"] for row in result["episodes"]] == [100, 103, 104]
    assert client.run(3, "--resume") == client.run(1) == result
    assert client.connections == 2


def test_client_resumes_legacy_metrics_and_retries_error(resume_client):
    client = resume_client
    client.path.parent.mkdir(parents=True)
    client.path.write_text(
        json.dumps(
            dict(
                episodes=[
                    dict(episode=0, seed=100, status="finished", success=False),
                    dict(episode=1, seed=103, status="error"),
                ],
                skipped_seeds=[
                    dict(episode=1, seed=101, status="skipped_expert"),
                    dict(episode=1, seed=102, status="skipped_unstable"),
                ],
            )
        )
    )
    result = client.run(2)
    assert client.attempts == [(1, 103)]
    assert result["completed_episodes"] == 2 and result["success_rate"] == 0
    assert len(result["episodes"]) == 2


def test_client_resume_recovers_info_and_ignores_stale_outputs(resume_client):
    client = resume_client
    partial = client.run(2)
    result = client.run(3)
    # Simulate a kill after seed104/info.json was committed but before metrics.json.
    client.path.write_text(json.dumps(partial))
    client.attempts.clear()
    assert client.run(3) == result
    assert client.attempts == [] and client.connections == 2
    fresh = client.run(2, "--no-resume")
    assert fresh["run_id"] != partial["run_id"]
    assert client.attempts == [(0, 100), (1, 101), (1, 102), (1, 103)]
    assert client.run(3)["completed_episodes"] == 3
    assert client.attempts[-1] == (2, 104)


def test_client_resume_does_not_overwrite_incompatible_or_corrupt_metrics(resume_client):
    client = resume_client
    client.run(1)
    original = client.path.read_bytes()
    with pytest.raises(ValueError, match="initial_seed"):
        client.run(2, "--seed", "200")
    client.metadata["context_mode"] = "reset"
    with pytest.raises(ValueError, match="context_mode"):
        client.run(2)
    assert client.path.read_bytes() == original
    client.path.write_text("{")
    with pytest.raises(ValueError, match="--no-resume"):
        client.run(2)
    assert client.path.read_text() == "{"
    assert client.run(1, "--no-resume")["completed_episodes"] == 1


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
    assert stopped.is_set() and policy.pipe.next_latent_index == 0


@pytest.mark.parametrize("stride", [1, 2, 4, 8])
def test_simulator_rollout_returns_real_post_action_frames_and_stops_mid_block(monkeypatch, stride):
    pytest.importorskip("msgpack")
    from tasks.client_server.client.robotwin import simulator
    from tasks.client_server.client.runtime import VideoRecorder

    recorded = []
    monkeypatch.setattr(
        VideoRecorder, "append", lambda self, images: recorded.append(int(images["cam_high"][0, 0, 0]))
    )

    class Env:
        step_lim = 35
        take_action_cnt = 0
        eval_success = False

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

    class Client:
        control_mode = "joint"
        metadata = dict(actions_per_block=32, execute_steps=32, video_stride=stride, left_arm_dof=6, right_arm_dof=6)

        def __init__(self):
            self.requests = []

        def reset(self, *, prompt):
            assert prompt == "Move."

        def infer(self, request):
            self.requests.append(copy.deepcopy(request))
            return dict(action=dict(joint=np.zeros((32, 14))), execute_steps=32)

        def actions(self, response):
            return response["action"]["joint"]

    env, client = Env(), Client()
    result = simulator.rollout(env, client)
    assert result["executed_steps"] == 35
    assert recorded == list(range(36))
    assert [r["observation_step"] for r in client.requests] == [0, 32]
    feedback = client.requests[1]
    assert feedback["executed_steps"] == 32
    for key in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        assert [int(frame[key][0, 0, 0]) for frame in feedback["obs"]] == list(range(stride, 33, stride))
    assert feedback["state"]["joint_action"]["left_arm"] == [32] * 6


@pytest.mark.parametrize("stride", [None, True, 0, -1, 3, 4.0])
def test_client_rejects_invalid_stride_before_execution(stride):
    pytest.importorskip("msgpack")
    from tasks.client_server.client.runtime import run_episode

    client = SimpleNamespace(metadata=dict(video_stride=stride, execute_steps=32))
    with pytest.raises(ValueError, match="video_stride"):
        run_episode(None, client, prompt="move")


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


def test_idm_action_stage_failure_discards_prefilled_episode(monkeypatch):
    from veomni.models.diffusers.causal_cosmos3.cosmos3_core import inference_cache

    policy = policy_fixture(task="inverse_dynamics", guidance=2, max_blocks=2)
    policy.infer(dict(reset=True, prompt="Move.", control_mode="joint"))
    policy.infer(observation())
    old_caches = dict(policy.pipe.caches)

    def broken(*args, **kwargs):
        raise RuntimeError("failed action denoising after video prefill")

    monkeypatch.setattr(inference_cache.CachedIDMInference, "predict_action", broken)
    with pytest.raises(RuntimeError, match="failed action"):
        policy.infer(observation(32))
    assert policy.pipe.needs_reset and not policy.pipe.caches and not policy.pipe._feedback
    assert policy.pipe.get_video_prediction().shape[1] == 8
    assert all(c._condition is None for c in old_caches.values())
    policy.reset()
    assert policy.pipe.get_video_prediction() is None


@pytest.mark.parametrize("return_video", [False, True])
def test_client_saves_complete_last_prediction_even_if_execution_ends_early(tmp_path, monkeypatch, return_video):
    import av

    from tasks.client_server.client.runtime import InferenceClient, VideoRecorder, run_episode

    # Observed-camera recording belongs to the separate simulator environment (OpenCV).
    monkeypatch.setattr(VideoRecorder, "append", lambda self, images: None)
    from tasks.client_server.server.server import create_server

    policy = policy_fixture(return_video=return_video)

    class Device:
        steps = 0

        def observe(self):
            obs = observation()
            return obs["obs"], obs["state"]

        def execute(self, action):
            self.steps += 1

        def is_done(self):
            return self.steps == 35

        def is_success(self):
            return self.is_done()

    with create_server(policy, host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with InferenceClient(f"ws://127.0.0.1:{server.socket.getsockname()[1]}") as client:
                assert client.metadata["video_decode_mode"] == "whole_sequence"
                assert client.metadata["video_includes_initial_observation"] is False
                metrics = run_episode(Device(), client, prompt="move", output=tmp_path)
                requests = json.loads((tmp_path / "requests.json").read_text())
                assert len(requests) == 2
                for record in requests:
                    assert {
                        "infer_ms",
                        "denoise_ms",
                        "kv_update_ms",
                        "vae_encode_ms",
                        "client_round_trip_ms",
                    } <= record.keys()
                assert metrics["return_video"] is return_video and metrics["executed_steps"] == 35
                assert metrics["prediction_video_frames"] == 16
                assert len(list(tmp_path.glob("step*_prediction.mp4"))) == (2 if return_video else 0)
                with av.open(str(tmp_path / "prediction.mp4")) as container:
                    assert len(list(container.decode(video=0))) == 16
        finally:
            server.shutdown()
            thread.join(timeout=10)


@pytest.mark.parametrize(
    "failure", ["validation", "prediction", "conversion", "mp4", "serialization", "initialization", "error_delivery"]
)
def test_terminal_error_releases_reservation_without_disconnect_reset(monkeypatch, failure):
    from tasks.client_server.server import server as service
    from tasks.client_server.server import session
    from tasks.client_server.wire import packb, unpackb

    policy = policy_fixture()
    with service.create_server(policy, host="127.0.0.1", port=0) as server:
        listener = threading.Thread(target=server.serve_forever)
        listener.start()

        class Socket:
            def __init__(self):
                self.sent = []
                self.closed = None
                self.messages = [packb(dict(observation(), prompt="move")), packb(dict(finish_video=True))]

            def __iter__(self):
                return iter(self.messages)

            def close(self, *, code, reason):
                self.closed = code
                if failure == "error_delivery" and self is socket:
                    raise OSError("secondary close failure")

            def send(self, data):
                self.sent.append(unpackb(data))
                if failure == "error_delivery" and self is socket and "error" in self.sent[-1]:
                    raise OSError("secondary send failure")

        socket = Socket()

        def fail(*args, **kw):
            raise ValueError("injected failure")

        with monkeypatch.context() as patch:
            if failure in ("validation", "error_delivery"):
                socket.messages[1] = packb(observation())
            elif failure == "prediction":
                patch.setattr(policy.pipe.vae, "encode_stream", fail)
            elif failure == "conversion":
                patch.setattr(policy.adapter, "split_actions", fail)
            elif failure == "mp4":
                patch.setattr(session, "write_video", fail)
            elif failure == "serialization":

                def pack(response):
                    if "server_timing" in response:
                        fail()
                    return packb(response)

                patch.setattr(service, "packb", pack)
            else:
                patch.setattr(policy, "reset", fail)
            server._handler(socket)
        assert socket.closed == (1008 if failure in ("validation", "error_delivery") else 1011)
        error = socket.sent[-1]
        assert error["reset_required"] and error["connection_closing"] and error["error_code"]
        if failure == "initialization":
            assert len(socket.sent) == 1
        elif failure != "prediction":
            assert policy.pipe.get_video_prediction().shape[1] == 8
        next_socket = Socket()
        next_socket.messages = [packb(dict(finish_video=True))]
        server._handler(next_socket)
        assert next_socket.closed == 1008 and "No prediction video" in next_socket.sent[-1]["error"]
        assert "protocol" in next_socket.sent[0] and policy.pipe.next_latent_index == 0
    listener.join(timeout=10)
    assert not listener.is_alive()


def test_disconnect_keeps_inflight_reservation_and_next_connection_resets(monkeypatch):
    from websockets.exceptions import ConnectionClosed

    from tasks.client_server.client.runtime import InferenceClient
    from tasks.client_server.server.server import create_server

    policy = policy_fixture()
    entered, release = threading.Event(), threading.Event()
    prediction = policy.pipe.predict_next_block

    def blocked(block):
        entered.set()
        assert release.wait(10)
        return prediction(block)

    monkeypatch.setattr(policy.pipe, "predict_next_block", blocked)
    with create_server(policy, host="127.0.0.1", port=0) as server:
        listener = threading.Thread(target=server.serve_forever)
        listener.start()
        uri = f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
        client = InferenceClient(uri)
        from tasks.client_server.wire import packb

        try:
            client.connection.send(packb(dict(observation(), prompt="first")))
            assert entered.wait(10)
            client.close()
            with pytest.raises(ConnectionClosed, match="1013"):
                InferenceClient(uri)
            release.set()
            with server._lifecycle:
                assert server._lifecycle.wait_for(lambda: not server._connections, timeout=10)
            assert policy.pipe.get_video_prediction().shape[1] == 8
            with InferenceClient(uri) as fresh:
                assert policy.pipe.get_video_prediction() is None
                with pytest.raises(RuntimeError, match="No prediction video"):
                    fresh.infer(dict(finish_video=True))
        finally:
            release.set()
            client.close()
            server.shutdown()
            listener.join(timeout=10)


@pytest.mark.parametrize("task", ["policy", "inverse_dynamics"])
def test_online_and_dataset_runner_submit_same_canonical_inputs(monkeypatch, task):
    from tasks.client_server.server import policy as legacy
    from veomni.data.causal_cosmos3.readers.observation import InitialObservation
    from veomni.models.diffusers.causal_cosmos3.inference import offline_runner

    session = policy_fixture(task=task, return_video=True)
    assert legacy.CausalPolicy is legacy.CausalInferenceSession is type(session)
    pipe = session.pipe
    inputs = []
    predict = pipe.predict_next_block

    def record(block):
        inputs.append((block, pipe.caption, pipe.fps, pipe.sampling_options["seed"]))
        return predict(block)

    monkeypatch.setattr(pipe, "predict_next_block", record)
    request = dict(observation(), prompt="move")
    session.infer(request)
    session.reset()
    pixels = session._compose({key: value[None] for key, value in request["obs"].items()})
    anchor = torch.from_numpy(session.adapter.assemble_state(request["state"]))
    initial = InitialObservation(
        pixels,
        anchor,
        session.adapter.state_mask,
        session.adapter.action_mask,
        "move",
        30.0,
        32,
        0.0,
        {"dataset": "fixture"},
    )
    monkeypatch.setattr(offline_runner, "read_initial_observation", lambda *args, **kwargs: initial)
    result = offline_runner.CausalCosmos3OfflineRunner(pipe).rollout(dataset="fixture", task=task, horizon=32)
    assert result.identity == initial.identity
    (online, *binding), (offline, *other_binding) = inputs
    assert binding == other_binding
    assert online.task == offline.task == task
    for field in ("pixels", "anchor_state", "state_mask", "action_mask"):
        assert torch.equal(getattr(online, field), getattr(offline, field))
