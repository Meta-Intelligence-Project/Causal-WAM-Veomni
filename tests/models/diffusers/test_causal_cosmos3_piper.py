"""Piper protocol regression tests: no robot, cameras or model weights."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.ci.accelerator.launch_plan import LaunchSpec
from tasks.client_server.client.piper.protocol import CosmosProtocol
from tasks.client_server.client.runtime import InferenceClient
from tasks.client_server.wire import packb, unpackb


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture(autouse=True)
def isolated_robot_lock(tmp_path, monkeypatch):
    from tasks.client_server.client.piper import __main__ as entry

    # Mocked robot runs must never contend with a live robot client.
    monkeypatch.setattr(entry, "open", lambda *args: (tmp_path / "robot.lock").open("a+"), raising=False)


class Connection:
    def __init__(self):
        self.requests = []
        self.fail = False

    def send(self, payload):
        self.requests.append(unpackb(payload))

    def recv(self):
        return packb({"error": "failed"} if self.fail else {"execute_steps": 32})


def protocol(streaming=False):
    client = object.__new__(InferenceClient)
    client.connection = Connection()
    client.control_mode = "joint"
    client.metadata = dict(actions_per_block=32, execute_steps=32, fps=30, video_stride=4)
    if streaming:
        client.metadata.update(observation_mode="streaming", observation_streaming=True, observation_chunk_steps=16)
    return CosmosProtocol(client, SimpleNamespace(model_fps=30, prompt="pick box", control_mode="movej"))


def frame(index):
    return {
        key: np.full((2, 2, 3), index, dtype=np.uint8) for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
    }


@pytest.fixture
def measured_piper():
    def arm(pose):
        return SimpleNamespace(get_flange_pose=lambda: SimpleNamespace(msg=pose))

    def gripper(width):
        return SimpleNamespace(
            get_gripper_status=lambda: SimpleNamespace(msg=SimpleNamespace(mode="width", value=width))
        )

    return SimpleNamespace(
        get_joint_angles=lambda: np.arange(12) / 10,
        robot_l=arm([0.05, -0.02, 0.20, 0, 0, np.pi / 2]),
        robot_r=arm([0.30, 0.10, 0.40, 0, 0, 0]),
        gripper_l=gripper(0.03),
        gripper_r=gripper(0.06),
    )


@pytest.mark.parametrize("position_scale", [None, 1.0, 1000.0])
def test_piper_eef_positions_use_dataset_units(measured_piper, position_scale):
    from tasks.client_server.client.piper.protocol import cosmos_state

    kwargs = {} if position_scale is None else dict(position_scale=position_scale)
    state = cosmos_state(measured_piper, **kwargs)
    scale = 1.0 if position_scale is None else position_scale
    left_q = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]
    right_q = [0, 0, 0, 1]
    np.testing.assert_allclose(state["endpose"]["left_endpose"], [0.05 * scale, -0.02 * scale, 0.20 * scale, *left_q])
    np.testing.assert_allclose(state["endpose"]["right_endpose"], [0.30 * scale, 0.10 * scale, 0.40 * scale, *right_q])
    np.testing.assert_allclose(state["joint_action"]["left_arm"], np.arange(6) / 10)
    np.testing.assert_allclose(state["joint_action"]["right_arm"], np.arange(6, 12) / 10)
    assert state["joint_action"]["left_gripper"] == 0.03
    assert state["joint_action"]["right_gripper"] == 0.06

    # Independent absolute targets catch a matching error in upload and decode.
    p = protocol()
    p.cfg.control_mode = "eef"
    p.cfg.eef_position_scale = scale
    target = [0.05 * scale, -0.02 * scale, 0.20 * scale, *left_q, 0.03]
    target += [0.30 * scale, 0.10 * scale, 0.40 * scale, *right_q, 0.06]
    result = dict(action=dict(eef=np.tile(target, (32, 1))), execute_steps=32)
    actions, start, count = p.plan(result, first=True, remaining=32)
    expected = [0.05, -0.02, 0.20, 0, 0, np.pi / 2, 0.03, 0.30, 0.10, 0.40, 0, 0, 0, 0.06]
    np.testing.assert_allclose(actions, np.tile(expected, (32, 1)), atol=1e-15)
    assert (start, count) == (0, 32)


@pytest.mark.parametrize("position_scale", [None, 1.0, 1000.0])
def test_piper_configuration_position_units(tmp_path, measured_piper, position_scale):
    import json

    from tasks.client_server.client.piper.__main__ import configuration
    from tasks.client_server.client.piper.protocol import cosmos_state

    config_file = tmp_path / "client.json"
    client = {} if position_scale is None else dict(eef_position_scale=position_scale)
    config_file.write_text(json.dumps(dict(client=client)))
    args = SimpleNamespace(
        config_file=str(config_file),
        control_mode=None,
        prompt="pick cable",
        max_chunks=None,
        host=None,
        port=None,
        output=None,
    )
    hardware = SimpleNamespace(
        CONFIG_MAP=dict(
            movej=lambda: SimpleNamespace(
                can_left="left", can_right="right", max_chunks=32, action_dt=0.025, wait_tol_deg=3
            )
        )
    )
    cfg = configuration(args, hardware)
    assert cfg.control_mode == "movej"
    # Joint control also uploads EEF state; omitted configuration must use metres.
    state = cosmos_state(measured_piper, cfg.eef_position_scale)
    expected = [50, -20, 200] if position_scale == 1000 else [0.05, -0.02, 0.20]
    np.testing.assert_allclose(state["endpose"]["left_endpose"][:3], expected)


def test_piper_full_block_feedback_and_reset():
    p = protocol()
    p.reset()
    initial = dict(images=frame(0), state={"measured": 0})
    p.infer(initial)
    first = p.client.connection.requests[-1]
    assert first["observation_step"] == 0
    assert "observation_stride" not in first
    for step in (32, 64):
        feedback = [dict(images=frame(i)) for i in range(1, 33)]
        final = dict(images=frame(32), state={"measured": step})
        p.finish_block(feedback)
        p.infer(final)
        request = p.client.connection.requests[-1]
        assert request["observation_step"] == step
        assert request["executed_steps"] == 32
        assert request["state"] == {"measured": step}
        assert request["observation_stride"] == 4
        assert [int(f["cam_high"][0, 0, 0]) for f in request["obs"]] == list(range(4, 33, 4))
    p.reset()
    p.infer(initial)
    assert p.client.connection.requests[-1]["observation_step"] == 0


def test_piper_rejects_partial_feedback_and_server_errors():
    p = protocol()
    with pytest.raises(ValueError, match="one feedback frame"):
        p.finish_block([dict(images=frame(1))])
    assert p.observation_step == 0
    p.client.connection.fail = True
    with pytest.raises(RuntimeError, match="failed"):
        p.infer(dict(images=frame(0), state={}))
    assert p.predicted_chunks == 0


def test_piper_rejects_partial_horizon():
    p = protocol()
    p.client.metadata["execute_steps"] = 16
    with pytest.raises(ValueError, match="full-block"):
        CosmosProtocol(p.client, p.cfg)


class StreamingConnection(Connection):
    """A blocking RPC double: concurrent socket access fails immediately."""

    def __init__(self):
        import threading

        super().__init__()
        self.active = False
        self.started = threading.Event()
        self.release = threading.Event()
        self.bad_ack = False

    def send(self, payload):
        assert not self.active, "Concurrent requests on the inference socket"
        self.active = True
        super().send(payload)

    def recv(self):
        request = self.requests[-1]
        try:
            if request.get("observe_only"):
                self.started.set()
                assert self.release.wait(5), "Action execution blocked on the observation upload"
                if self.fail:
                    return packb(dict(error="observation failed"))
                return packb(dict(observed=True, observation_step=-1 if self.bad_ack else request["observation_step"]))
            return packb(dict(execute_steps=32, action=dict(joint=np.zeros((32, 14)))))
        finally:
            self.active = False


@pytest.mark.parametrize("motion_reached", [False, True])
@pytest.mark.parametrize("save_media", [False, True])
@pytest.mark.parametrize("duplicate_mapping", [False, True])
def test_piper_loop_uploads_during_motion_and_preserves_feedback(
    tmp_path, monkeypatch, caplog, duplicate_mapping, save_media, motion_reached
):
    import json
    import sys

    from tasks.client_server.client.piper import protocol as module

    p = protocol(streaming=True)
    p.client.connection = wire = StreamingConnection()
    cfg = p.cfg
    cfg.save_key_frame_media = save_media
    media_calls, action_calls = [], []
    cfg.__dict__.update(
        max_chunks=2,
        model_family="causal-cosmos",
        report_dir=str(tmp_path),
        wait_tol_deg=1,
        action_dt=0.03,
        left_gripper_scale=1,
        right_gripper_scale=1,
        gripper_close_threshold=0,
    )
    report = module.RunReport(cfg)
    logger = SimpleNamespace(
        save_dir=tmp_path,
        log_key_frame=lambda *args: media_calls.append(args),
        log_key_action=lambda action: action_calls.append(action),
    )
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * 3
    camera = SimpleNamespace(get_frames=lambda: frames)
    captured = []

    def observe(*args, feedback_only=False):
        if feedback_only:
            captured.append(len(captured) + 1)
            return dict(images=frame(captured[-1]))
        return dict(images=frame(0), state=dict(measured=len(captured)))

    p.observe = observe
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    feedback = dict(reached=motion_reached, max_error_deg=0.0 if motion_reached else 10.0)
    monkeypatch.setattr(
        module, "MoveJGuard", lambda _: SimpleNamespace(read=lambda: None, wait=lambda *args: feedback)
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(imwrite=lambda *args: True))
    commands = []
    factor = 2 if duplicate_mapping else 1

    def send(*args):
        commands.append(True)
        if len(commands) == 16 // factor + 1:
            assert wire.started.wait(5)
            assert wire.active  # A later motion command ran before the upload completed.
            wire.release.set()

    smoother = (
        SimpleNamespace(smooth_full_action=lambda raw: (raw[::2], np.arange(32) // 2)) if duplicate_mapping else None
    )
    try:
        total = module.run_loop(None, camera, p, cfg, logger, smoother, send, lambda: False, report)
    finally:
        wire.release.set()
        p.close()
    assert total == len(commands) == 64 // factor
    assert report.data["status"] == "complete"
    motion_records = [json.loads(line) for line in (tmp_path / "motion_feedback.jsonl").read_text().splitlines()]
    assert motion_records
    assert all(record["reached"] == motion_reached for record in motion_records)
    assert all(record["max_error_deg"] == feedback["max_error_deg"] for record in motion_records)
    assert report.data["last_motion_feedback"] == feedback
    warnings = [record for record in caplog.records if "MOVE_J: target not reached" in record.message]
    assert len(warnings) == (0 if motion_reached else len(motion_records))
    assert all(record.levelname == "WARNING" and "continuing execution" in record.message for record in warnings)
    assert bool(media_calls) == save_media
    assert bool(action_calls) != save_media
    assert (tmp_path / "key_frames").exists() == save_media
    uploads = [r for r in wire.requests if r.get("observe_only")]
    assert [r["observation_step"] for r in uploads] == [16, 32, 48, 64]
    actual = [int(f["cam_high"][0, 0, 0]) for r in uploads for f in r["obs"]]
    expected = np.repeat(np.arange(1, 64 // factor + 1), factor)[3::4].tolist()
    assert actual == expected
    inference = [r for r in wire.requests if "state" in r]
    assert "obs" in inference[0] and "obs" not in inference[1]
    assert inference[1]["state"] == dict(measured=32 // factor)


@pytest.mark.parametrize("group", [None, True, 0, 3, 64])
def test_piper_rejects_invalid_streaming_metadata(group):
    p = protocol(streaming=True)
    p.client.metadata["observation_chunk_steps"] = group
    with pytest.raises(ValueError, match="complete streamed observation groups"):
        CosmosProtocol(p.client, p.cfg)


@pytest.mark.parametrize("bad_ack", [False, True])
def test_piper_upload_error_prevents_later_requests(bad_ack):
    p = protocol(streaming=True)
    p.client.connection = wire = StreamingConnection()
    wire.bad_ack = bad_ack
    wire.fail = not bad_ack
    p.reset()
    p.infer(dict(images=frame(0), state={}))
    feedback = [dict(images=frame(i)) for i in range(32)]
    try:
        p.submit_feedback(feedback)
        assert wire.started.wait(5)
        with pytest.raises(ValueError, match="Finish the observation block"):
            p.infer(dict(images=frame(0), state={}))
        wire.release.set()
        with pytest.raises((RuntimeError, ValueError), match="observation"):
            p.finish_block(feedback)
        with pytest.raises((RuntimeError, ValueError), match="observation"):
            p.check_feedback()
    finally:
        wire.release.set()
        with pytest.raises((RuntimeError, ValueError), match="observation"):
            p.close()
    assert [r["observation_step"] for r in wire.requests if r.get("observe_only")] == [16]


@pytest.mark.parametrize("operation", ["close", "reset"])
def test_piper_stop_or_reset_drains_active_upload_and_cancels_queue(operation):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    p = protocol(streaming=True)
    p.client.connection = wire = StreamingConnection()
    p.reset()
    p.infer(dict(images=frame(0), state={}))
    p.submit_feedback([dict(images=frame(i)) for i in range(32)])
    assert wire.started.wait(5)
    # Observe cancellation directly so the release is deterministic, without sleeps.
    cancelled = threading.Event()
    p._uploads[-1].add_done_callback(lambda future: cancelled.set() if future.cancelled() else None)
    with ThreadPoolExecutor(max_workers=1) as cleanup:
        closing = cleanup.submit(getattr(p, operation))
        try:
            assert cancelled.wait(5)
            assert not closing.done()
        finally:
            wire.release.set()
        closing.result(timeout=5)
    assert [r["observation_step"] for r in wire.requests if r.get("observe_only")] == [16]
    if operation == "reset":
        assert wire.requests[-1]["reset"] is True
        p.infer(dict(images=frame(0), state={}))
        assert wire.requests[-1]["observation_step"] == 0
    p.close()


def test_incompatible_server_never_enables_hardware(tmp_path, monkeypatch):
    from tasks.client_server.client.piper import __main__ as entry

    class RejectedClient:
        def __init__(self, *args, **kwargs):
            raise ValueError("incompatible server")

    calls = []
    hardware = SimpleNamespace(
        InferenceLogger=lambda *args: None,
        PiperController=lambda **kwargs: calls.append("hardware"),
    )
    cfg = SimpleNamespace(
        report_dir=str(tmp_path),
        save_dir=str(tmp_path),
        prompt="pick box",
        model_family="causal-cosmos",
        control_mode="movej",
        server_host="localhost",
        server_port=8000,
    )
    monkeypatch.setattr(entry, "PiperPolicyClient", RejectedClient)
    assert entry.run(cfg, hardware, tmp_path / "stop.json") == 1
    assert calls == []


def test_piper_connection_interrupt_closes_partial_socket(monkeypatch):
    from tasks.client_server.client.piper import __main__ as entry

    closed = []

    def connect(self, *args, **kwargs):
        self.connection = SimpleNamespace(close=lambda: closed.append(True))
        raise KeyboardInterrupt("Stop requested")

    monkeypatch.setattr(entry.InferenceClient, "__init__", connect)
    with pytest.raises(KeyboardInterrupt, match="Stop requested"):
        entry.PiperPolicyClient("ws://unused")
    assert closed == [True]


def test_piper_stop_during_connection_retry(monkeypatch):
    from threading import Event

    from tasks.client_server.client.piper import __main__ as entry

    stopped = Event()
    calls = []

    def connect(*args, **kwargs):
        calls.append(True)
        raise ConnectionRefusedError("offline")

    monkeypatch.setattr(entry.InferenceClient, "__init__", connect)
    monkeypatch.setattr(entry.time, "sleep", lambda _: stopped.set())
    with pytest.raises(KeyboardInterrupt, match="Stop requested"):
        entry.PiperPolicyClient("ws://unused", stop_check=stopped.is_set)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "mode, stop_after",
    [(mode, stage) for mode in ("movej", "eef", "cpv") for stage in ("client", "connect", "enable")]
    + [
        ("movej", "left.speed"),
        ("eef", "left.auto_mode"),
        ("cpv", "left.setup_cpv"),
        ("cpv", "joints"),
        ("cpv", "left.send_cpv"),
        ("cpv", "camera.start"),
        ("cpv", None),
    ],
)
def test_piper_startup_stop_prevents_later_hardware_commands(tmp_path, monkeypatch, mode, stop_after):
    import json
    import sys

    from tasks.client_server.client.piper import __main__ as entry

    stop_file = tmp_path / "stop.json"
    calls = []

    def step(name):
        calls.append(name)
        if name == stop_after:
            stop_file.write_text('{"emergency_stop": true}')

    def robot(side):
        return SimpleNamespace(
            side=side,
            set_speed_percent=lambda _: step(side + ".speed"),
            set_auto_set_motion_mode_enabled=lambda _: step(side + ".auto_mode"),
            set_motion_mode=lambda _: step(side + ".motion_mode"),
        )

    piper = SimpleNamespace(
        connect=lambda: step("connect"),
        enable=lambda: step("enable"),
        close=lambda: step("piper.close"),
        robot_l=robot("left"),
        robot_r=robot("right"),
        get_joint_angles=lambda: (step("joints"), [0.0] * 12)[1],
    )
    client = SimpleNamespace(
        metadata=dict(actions_per_block=32, execute_steps=32, fps=30, video_stride=4, left_arm_dof=6, right_arm_dof=6),
        close=lambda: step("client.close"),
    )
    hardware = SimpleNamespace(
        InferenceLogger=lambda *args: SimpleNamespace(start=lambda _: None, finish=lambda *args: None),
        PiperController=lambda **kwargs: (step("construct"), piper)[1],
        CameraManager=lambda **kwargs: SimpleNamespace(start=lambda: step("camera.start"), stop=lambda: None),
        restore_movej_mode=lambda arm: step(arm.side + ".restore"),
        setup_cpv_mode=lambda arm, *args: step(arm.side + ".setup_cpv"),
        send_cpv_joints=lambda arm, joints: step(arm.side + ".send_cpv"),
        send_action=lambda *args: pytest.fail("The startup test must not execute model actions"),
    )
    cfg = SimpleNamespace(
        report_dir=str(tmp_path),
        prompt="Move.",
        model_family="causal-cosmos",
        control_mode=mode,
        server_host="unused",
        server_port=8000,
        model_fps=30,
        can_left="left",
        can_right="right",
        movej_speed_percent=0.25,
        cpv_acc=0.5,
        cpv_dcc=0.5,
        cpv_cv=0.5,
        smooth_method="none",
        cam_high="head",
        cam_left="left",
        cam_right="right",
        cam_width=6,
        cam_height=4,
        cam_fps=30,
    )
    monkeypatch.setattr(entry, "PiperPolicyClient", lambda *args, **kwargs: (step("client"), client)[1])
    monkeypatch.setattr(entry.time, "sleep", lambda _: None)
    monkeypatch.setitem(sys.modules, "rospy", SimpleNamespace(core=SimpleNamespace(is_initialized=lambda: True)))

    def loop(*args):
        step("loop")
        args[-1].update(status="complete")

    assert entry.run(cfg, hardware, stop_file, loop=loop) == (130 if stop_after else 0)
    if stop_after:
        after_stop = calls[calls.index(stop_after) + 1 :]
        allowed_cleanup = {"client.close", "piper.close"}
        if mode == "cpv":
            allowed_cleanup.update(side + ".restore" for side in ("left", "right") if side + ".setup_cpv" in calls)
        assert set(after_stop) <= allowed_cleanup
    else:
        assert "left.send_cpv" in calls and "right.send_cpv" in calls and "loop" in calls
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["status"] == ("stopped" if stop_after else "complete")
    assert report["robot_commands_sent"] == 0


def test_piper_stop_while_waiting_for_server_metadata():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Thread

    from websockets.exceptions import ConnectionClosed
    from websockets.sync.server import serve

    from tasks.client_server.client.piper.__main__ import PiperPolicyClient

    entered, stopped, closed = Event(), Event(), Event()

    def handler(socket):
        entered.set()
        try:
            socket.recv()
        except ConnectionClosed:
            closed.set()

    with serve(handler, "127.0.0.1", 0) as server:
        listener = Thread(target=server.serve_forever)
        listener.start()
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                future = worker.submit(
                    PiperPolicyClient,
                    f"ws://127.0.0.1:{server.socket.getsockname()[1]}",
                    stop_check=stopped.is_set,
                )
                try:
                    assert entered.wait(2)
                    stopped.set()
                    with pytest.raises(KeyboardInterrupt, match="Stop requested"):
                        future.result(timeout=2)
                    assert closed.wait(2)
                finally:
                    stopped.set()
                    server.shutdown()
        finally:
            server.shutdown()
            listener.join(timeout=5)


def test_piper_failed_video_export_does_not_poison_cleanup():
    p = protocol()

    def export(path):
        raise RuntimeError("video encoder failed")

    p.client.save_prediction_video = export
    with pytest.raises(RuntimeError, match="video encoder failed"):
        p.save_prediction_video("unused.mp4", stop_check=lambda: False)
    p.close()
    assert p._request is None and p._sender is None


@pytest.mark.parametrize("record_real", [False, True])
@pytest.mark.parametrize("custom_video_dir", [False, True])
@pytest.mark.parametrize("exit_kind", ["complete", "stop", "sigint", "sigterm", "error", "pending", "export_error"])
def test_piper_exports_video_on_exit(tmp_path, monkeypatch, exit_kind, custom_video_dir, record_real):
    import json
    from threading import Event

    from tasks.client_server.client.piper import __main__ as entry

    entered, released = Event(), Event()
    stop_file = tmp_path / "stop.json"

    cleaned = []
    recording_events = []

    class Recorder:
        settle_warning = None

        def __init__(self, destination, prompt, fps, mode, **kwargs):
            assert destination == str(tmp_path / "rollouts")
            assert kwargs["family"] == "veomni"
            assert fps == 30
            recording_events.append("created")

        def wrap_sender(self, sender, camera, stop_check):
            recording_events.append("wrapped")
            return sender

        def stop_sampling(self):
            assert not cleaned, "Drain recording before camera or robot shutdown"
            recording_events.append("stopped")

        def finish(self):
            assert cleaned == ["camera", "piper", "logger"]
            assert recording_events == ["created", "wrapped", "stopped"]
            recording_events.append("finished")
            return str(tmp_path / "rollouts" / "episode")

    def export(path):
        assert cleaned == ["camera", "piper", "logger"]
        assert not released.is_set(), "Export must precede transport close"
        entered.set()
        stop_file.write_text('{"emergency_stop": true}')
        if exit_kind == "export_error":
            raise RuntimeError("encoder failed")
        path.write_bytes(b"test mp4")
        return dict(prediction_video_frames=9, prediction_video_fps=7.5)

    client = SimpleNamespace(
        metadata=dict(actions_per_block=32, execute_steps=32, fps=30, video_stride=4, left_arm_dof=6, right_arm_dof=6),
        save_prediction_video=export,
        close=released.set,
    )
    robot = SimpleNamespace(set_speed_percent=lambda _: None)
    piper = SimpleNamespace(
        connect=lambda: None, enable=lambda: None, close=lambda: cleaned.append("piper"), robot_l=robot, robot_r=robot
    )
    hardware = SimpleNamespace(
        InferenceLogger=lambda *args: SimpleNamespace(
            start=lambda _: None, finish=lambda *args: cleaned.append("logger")
        ),
        PiperController=lambda **kwargs: piper,
        CameraManager=lambda **kwargs: SimpleNamespace(start=lambda: None, stop=lambda: cleaned.append("camera")),
        restore_movej_mode=lambda _: None,
    )
    cfg = SimpleNamespace(
        report_dir=str(tmp_path),
        prompt="Move.",
        model_family="causal-cosmos",
        control_mode="movej",
        server_host="unused",
        server_port=8000,
        model_fps=30,
        save_prediction_video=True,
        prediction_video_dir=str(tmp_path / "generated" / "veomni") if custom_video_dir else "",
        save_real_video=record_real,
        real_rollout_task_dir=str(tmp_path / "rollouts"),
        real_video_fps=30,
        can_left="left",
        can_right="right",
        movej_speed_percent=0.06,
        smooth_method="none",
        cam_high="head",
        cam_left="left",
        cam_right="right",
        cam_width=6,
        cam_height=4,
        cam_fps=30,
    )
    monkeypatch.setattr(entry, "PiperPolicyClient", lambda *args, **kwargs: client)
    import sys

    monkeypatch.setitem(sys.modules, "rospy", SimpleNamespace(core=SimpleNamespace(is_initialized=lambda: True)))
    monkeypatch.setitem(sys.modules, "cosmos_recording", SimpleNamespace(TimedPolicyEpisode=Recorder))

    def loop(piper, camera, protocol, cfg, logger, smoother, send, check_stop, report):
        protocol.predicted_chunks = 1
        report.update(status="complete")
        if exit_kind == "pending":
            protocol.predicted_chunks = 0
            protocol._request = protocol._submit(lambda: None)
        if exit_kind in ("stop", "pending"):
            stop_file.write_text('{"emergency_stop": true}')
            raise KeyboardInterrupt("Stop requested")
        if exit_kind in ("sigint", "sigterm"):
            import os
            import signal

            os.kill(os.getpid(), signal.SIGINT if exit_kind == "sigint" else signal.SIGTERM)
        if exit_kind == "error":
            raise RuntimeError("execution failed")

    hardware.send_action = lambda *args: None
    expected_code = 130 if exit_kind in ("stop", "pending", "sigint", "sigterm") else 1 if exit_kind == "error" else 0
    assert entry.run(cfg, hardware, stop_file, loop=loop) == expected_code
    assert entered.is_set() and released.is_set()
    report = json.loads((tmp_path / "report.json").read_text())
    assert recording_events == (["created", "wrapped", "stopped", "finished"] if record_real else [])
    if record_real:
        assert report["real_dataset_dir"] == str(tmp_path / "rollouts" / "episode")
    if exit_kind == "export_error":
        assert report["prediction_video_error"] == "encoder failed"
    else:
        from pathlib import Path

        assert Path(report["prediction_video_path"]).read_bytes() == b"test mp4"
        expected_dir = Path(cfg.prediction_video_dir) if custom_video_dir else tmp_path
        assert Path(report["prediction_video_path"]).parent == expected_dir
    assert report["status"] == ("stopped" if expected_code == 130 else "failed" if expected_code else "complete")


@pytest.mark.parametrize("operation", ["reset", "serial", "feedback"])
def test_piper_stop_interrupts_every_request_wait(operation):
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    from threading import Event

    entered, release, stopped = Event(), Event(), Event()
    p = protocol(streaming=True)

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        raise RuntimeError("transport closed")

    p.client.infer = p.client.reset = p.client.observe = blocked
    p.client.close = release.set
    initial = dict(images=frame(0), state={})
    if operation == "reset":
        invoke = partial(p.reset, stop_check=stopped.is_set)
    elif operation == "feedback":
        feedback = [dict(images=frame(i)) for i in range(32)]
        p.predicted_chunks = 1
        p.submit_feedback(feedback)
        invoke = partial(p.finish_block, feedback, stop_check=stopped.is_set)
    else:
        invoke = partial(p.infer, initial, stop_check=stopped.is_set)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(invoke)
        try:
            assert entered.wait(2), "Request never reached the transport"
            stopped.set()
            with pytest.raises(KeyboardInterrupt, match="Stop requested"):
                future.result(timeout=2)
            assert not release.is_set(), "Stop must interrupt the wait before the server responds"
        finally:
            p.close(abort=True)
    assert p._sender is None


@pytest.mark.parametrize("record_real", [False, True])
@pytest.mark.parametrize("save_prediction", [False, True])
def test_web_recording_configuration(tmp_path, record_real, save_prediction):
    import json

    from tasks.client_server.client.piper.__main__ import configuration

    client = dict(
        save_real_video=record_real,
        save_prediction_video=save_prediction,
        save_key_frame_media=False,
        prediction_video_dir=str(tmp_path / "predictions"),
    )
    if record_real:
        client.update(real_rollout_task_dir=str(tmp_path / "rollouts"), real_video_fps=30)
    path = tmp_path / "web_config.json"
    path.write_text(json.dumps(dict(prompt="pick cable", client=client)))
    args = SimpleNamespace(
        config_file=str(path), control_mode=None, prompt=None, max_chunks=None, host=None, port=None, output=None
    )
    hardware = SimpleNamespace(
        CONFIG_MAP=dict(
            movej=lambda: SimpleNamespace(
                can_left="left", can_right="right", max_chunks=32, action_dt=0.033333, wait_tol_deg=3
            )
        )
    )
    cfg = configuration(args, hardware)
    for key, value in client.items():
        assert getattr(cfg, key) == value
    # Compatibility must not turn validation into silently accepting typos.
    client["save_predicton_video"] = True
    path.write_text(json.dumps(dict(prompt="pick cable", client=client)))
    with pytest.raises(ValueError, match="Unknown client configuration"):
        configuration(args, hardware)


@pytest.mark.parametrize("rtc_delay", [8, 16])
@pytest.mark.parametrize("rtc_action_prefix", [False, True])
def test_piper_rtc_current_frame_loop_prefetch_and_timings(
    tmp_path, monkeypatch, measured_piper, rtc_delay, rtc_action_prefix
):
    import json
    import sys

    from tasks.client_server.client.piper.__main__ import configuration
    from tasks.client_server.client.piper.protocol import CosmosProtocol, RunReport, run_loop

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            COLOR_BGR2RGB=0, cvtColor=lambda image, code: image[..., ::-1].copy(), imwrite=lambda *_: True
        ),
    )

    # Client JSON must reject legacy RTC keys.
    for bad_key in ("rtc_enabled", "rtc_action_prefix"):
        bad_cfg = tmp_path / f"bad_{bad_key}.json"
        bad_cfg.write_text(json.dumps(dict(prompt="pick", client={bad_key: True})))
        args = SimpleNamespace(
            config_file=str(bad_cfg),
            control_mode=None,
            prompt=None,
            max_chunks=None,
            host=None,
            port=None,
            output=None,
        )
        hw = SimpleNamespace(
            CONFIG_MAP=dict(
                movej=lambda: SimpleNamespace(
                    can_left="l", can_right="r", max_chunks=4, action_dt=0.01, wait_tol_deg=3
                )
            )
        )
        with pytest.raises(ValueError, match="Move RTC settings"):
            configuration(args, hw)

    requests = []

    class FakeRtcClient:
        metadata = dict(
            actions_per_block=32,
            execute_steps=32,
            fps=30.0,
            video_stride=4,
            observation_mode="streaming",
            observation_streaming=True,
            observation_chunk_steps=16,
            async_infer=dict(rtc_enabled=True, rtc_delay=rtc_delay, rtc_action_prefix=rtc_action_prefix),
            rtc_async=True,
            rtc_history="current_frame",
            rtc_prediction_video="per_request_on_disconnect",
            left_arm_dof=6,
            right_arm_dof=6,
        )

        def reset(self, **kwargs):
            return dict(reset=True, observation_step=0)

        def infer(self, req):
            requests.append(req)
            step = req["observation_step"]
            # Each action row encodes (step + row_index) in joint 0 for exact slicing checks.
            joint = np.zeros((32, 14), dtype=np.float64)
            joint[:, 0] = step + np.arange(32)
            return dict(
                action=dict(joint=joint),
                execute_steps=32,
                observation_step=step,
                server_timing=dict(infer_ms=5.0),
            )

        def close(self):
            pass

    cfg = SimpleNamespace(
        model_family="causal-cosmos",
        control_mode="cpv",
        smooth_method="none",
        model_fps=30.0,
        action_dt=0.0001,
        max_chunks=3,
        wait_tol_deg=3,
        left_gripper_scale=1.0,
        right_gripper_scale=1.0,
        gripper_close_threshold=0.02,
        eef_position_scale=1.0,
        save_prediction_video=False,
        save_key_frame_media=False,
        prompt="pick cable",
        report_dir=str(tmp_path),
    )
    sent_joint0 = []

    class FakeCamera:
        def get_frames(self):
            frame = np.zeros((4, 6, 3), dtype=np.uint8)
            return frame, frame, frame

    class FakeLogger:
        save_dir = tmp_path

        def log_key_action(self, action):
            pass

    monkeypatch.setattr(
        "tasks.client_server.client.piper.protocol.wait_robot_target",
        lambda *a, **k: dict(reached=True, max_error_deg=0.0),
    )
    monkeypatch.setattr("tasks.client_server.client.piper.protocol.time.sleep", lambda *_: None)

    protocol = CosmosProtocol(FakeRtcClient(), cfg)
    report = RunReport(cfg)
    total = run_loop(
        measured_piper,
        FakeCamera(),
        protocol,
        cfg,
        FakeLogger(),
        None,
        lambda piper, left, right, gl, gr, mode, first: sent_joint0.append(left[0]),
        lambda: False,
        report,
    )
    protocol.close()

    # 3 chunks: chunk 0 executes [0:16+d], chunk 1 executes [d:16+d], chunk 2 (last) executes [d:32].
    expected_steps = (16 + rtc_delay) + 16 + (32 - rtc_delay)
    assert total == expected_steps
    assert sent_joint0 == list(range(expected_steps))
    assert [r["observation_step"] for r in requests] == [0, 16, 32]
    assert "action_prefix" not in requests[0]
    for req, prev_step in zip(requests[1:], (0, 16), strict=True):
        if rtc_action_prefix:
            assert "action_prefix" in req
            prefix = req["action_prefix"]["joint"]
            assert prefix.shape == (rtc_delay, 14)
            np.testing.assert_array_equal(prefix[:, 0], prev_step + np.arange(16, 16 + rtc_delay))
        else:
            assert "action_prefix" not in req

    summary = protocol.timings.save(tmp_path / "piper_timings.json")
    assert summary["completed_requests"] == 3
    assert summary["evaluated_handoffs"] == 2
    # Current-frame RTC skips intermediate per-keyframe arrival waits and settles once on the final chunk.
    assert summary["arrival_wait_ms"]["count"] == 1
    assert (tmp_path / "piper_timings.json").is_file()


@pytest.mark.parametrize("rtc_delay", [8, 16])
@pytest.mark.parametrize("upsample", [1, 2])
def test_piper_rtc_with_smoother_prefetch_prefix_and_handoff_blend(
    tmp_path, monkeypatch, measured_piper, rtc_delay, upsample
):
    import sys

    from tasks.client_server.client.piper.protocol import CosmosProtocol, RunReport, run_loop

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            COLOR_BGR2RGB=0, cvtColor=lambda image, code: image[..., ::-1].copy(), imwrite=lambda *_: True
        ),
    )

    requests = []

    class FakeRtcClient:
        metadata = dict(
            actions_per_block=32,
            execute_steps=32,
            fps=30.0,
            video_stride=4,
            observation_mode="streaming",
            observation_streaming=True,
            observation_chunk_steps=16,
            async_infer=dict(rtc_enabled=True, rtc_delay=rtc_delay, rtc_action_prefix=True),
            rtc_async=True,
            rtc_history="current_frame",
            rtc_prediction_video="per_request_on_disconnect",
            left_arm_dof=6,
            right_arm_dof=6,
        )

        def reset(self, **kwargs):
            return dict(reset=True, observation_step=0)

        def infer(self, req):
            requests.append(req)
            step = req["observation_step"]
            joint = np.zeros((32, 14), dtype=np.float64)
            # Introduce a deliberate 0.5 rad jump on joint 0 for chunks > 0 to verify handoff blending.
            jump = 0.5 if step > 0 else 0.0
            joint[:, 0] = (step + np.arange(32)) * 0.01 + jump
            joint[:, 6] = 0.05  # Left gripper must not be modified by joint handoff blending.
            return dict(
                action=dict(joint=joint),
                execute_steps=32,
                observation_step=step,
                server_timing=dict(infer_ms=5.0),
            )

        def close(self):
            pass

    cfg = SimpleNamespace(
        model_family="causal-cosmos",
        control_mode="cpv",
        smooth_method="spline",
        model_fps=30.0,
        action_dt=0.0001,
        max_chunks=3,
        wait_tol_deg=3,
        left_gripper_scale=1.0,
        right_gripper_scale=1.0,
        gripper_close_threshold=0.02,
        eef_position_scale=1.0,
        save_prediction_video=False,
        save_key_frame_media=False,
        prompt="pick tape",
        report_dir=str(tmp_path),
    )

    class FakeSmoother:
        def smooth_full_action(self, raw):
            # Shift joint 0 by +0.002 to distinguish smoothed output from raw, and optionally upsample.
            base = raw.copy()
            base[:, 0] += 0.002
            if upsample == 1:
                return base, np.arange(len(raw))
            t_in = np.arange(len(raw), dtype=np.float64)
            t_out = np.linspace(0.0, len(raw) - 1, (len(raw) - 1) * upsample + 1)
            out = np.column_stack([np.interp(t_out, t_in, base[:, j]) for j in range(14)])
            return out, np.arange(len(raw)) * upsample

    sent_joint0, sent_gl = [], []

    class FakeCamera:
        def get_frames(self):
            frame = np.zeros((4, 6, 3), dtype=np.uint8)
            return frame, frame, frame

    class FakeLogger:
        save_dir = tmp_path

        def log_key_action(self, action):
            pass

    monkeypatch.setattr(
        "tasks.client_server.client.piper.protocol.wait_robot_target",
        lambda *a, **k: dict(reached=True, max_error_deg=0.0),
    )
    monkeypatch.setattr("tasks.client_server.client.piper.protocol.time.sleep", lambda *_: None)

    protocol = CosmosProtocol(FakeRtcClient(), cfg)
    report = RunReport(cfg)
    total = run_loop(
        measured_piper,
        FakeCamera(),
        protocol,
        cfg,
        FakeLogger(),
        FakeSmoother(),
        lambda piper, left, right, gl, gr, mode, first: (sent_joint0.append(left[0]), sent_gl.append(gl)),
        lambda: False,
        report,
    )
    protocol.close()

    assert [r["observation_step"] for r in requests] == [0, 16, 32]
    assert "action_prefix" not in requests[0]
    for req in requests[1:]:
        prefix = req["action_prefix"]["joint"]
        assert prefix.shape == (rtc_delay, 14)
    # Chunk 0 prefix must come from smoothed output (+0.002 shift relative to raw).
    expected_prefix0 = (np.arange(16, 16 + rtc_delay) * 0.01) + 0.002
    np.testing.assert_allclose(requests[1]["action_prefix"]["joint"][:, 0], expected_prefix0, atol=1e-12)
    # Handoff blend must absorb the 0.5 rad chunk-1 jump smoothly (no single-step 0.5 rad spike).
    diffs = np.abs(np.diff(sent_joint0))
    assert diffs.max() < 0.25
    assert total == len(sent_joint0)
    assert all(np.isclose(g, 0.05) for g in sent_gl)


@pytest.mark.parametrize("rtc_delay", [8, 16])
def test_piper_rtc_history_blocks_sends_stride_keyframes(tmp_path, monkeypatch, measured_piper, rtc_delay):
    import sys

    from tasks.client_server.client.piper.protocol import CosmosProtocol, RunReport, run_loop

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            COLOR_BGR2RGB=0, cvtColor=lambda image, code: image[..., ::-1].copy(), imwrite=lambda *_: True
        ),
    )

    requests = []

    class FakeRtcHistoryClient:
        metadata = dict(
            actions_per_block=32,
            execute_steps=32,
            fps=30.0,
            video_stride=4,
            observation_mode="streaming",
            observation_streaming=True,
            observation_chunk_steps=16,
            async_infer=dict(rtc_enabled=True, rtc_delay=rtc_delay, rtc_action_prefix=True, rtc_history_blocks=2),
            rtc_async=True,
            rtc_history="streaming_blocks",
            rtc_prediction_video="per_request_on_disconnect",
            left_arm_dof=6,
            right_arm_dof=6,
        )

        def reset(self, **kwargs):
            return dict(reset=True, observation_step=0)

        def infer(self, req):
            requests.append(req)
            step = req["observation_step"]
            joint = np.zeros((32, 14), dtype=np.float64)
            joint[:, 0] = (step + np.arange(32)) * 0.01
            return dict(
                action=dict(joint=joint),
                execute_steps=32,
                observation_step=step,
                server_timing=dict(infer_ms=5.0),
            )

        def close(self):
            pass

    cfg = SimpleNamespace(
        model_family="causal-cosmos",
        control_mode="movejs",
        smooth_method="none",
        model_fps=30.0,
        action_dt=0.0001,
        max_chunks=4,
        wait_tol_deg=3,
        left_gripper_scale=1.0,
        right_gripper_scale=1.0,
        gripper_close_threshold=0.02,
        eef_position_scale=1.0,
        save_prediction_video=False,
        save_key_frame_media=False,
        prompt="pick tape",
        report_dir=str(tmp_path),
    )

    class FakeCamera:
        def __init__(self):
            self.counter = 0

        def get_frames(self):
            self.counter += 1
            frame = np.full((4, 6, 3), self.counter % 250, dtype=np.uint8)
            return frame, frame, frame

    class FakeLogger:
        save_dir = tmp_path

        def log_key_action(self, action):
            pass

    guard_reads = []
    monkeypatch.setattr(
        "tasks.client_server.client.piper.protocol.MoveJGuard",
        lambda _: SimpleNamespace(
            read=lambda: guard_reads.append(True),
            wait=lambda *a, **k: dict(reached=True, max_error_deg=0.0),
        ),
    )
    monkeypatch.setattr("tasks.client_server.client.piper.protocol.time.sleep", lambda *_: None)

    protocol = CosmosProtocol(FakeRtcHistoryClient(), cfg)
    report = RunReport(cfg)
    run_loop(
        measured_piper,
        FakeCamera(),
        protocol,
        cfg,
        FakeLogger(),
        None,
        lambda *args: None,
        lambda: False,
        report,
    )
    protocol.close()

    assert len(guard_reads) > 0  # MoveJGuard CAN health check is active for movejs too.
    assert [r["observation_step"] for r in requests] == [0, 16, 32, 48]
    assert isinstance(requests[0]["obs"], dict)
    assert "observation_stride" not in requests[0]
    for req in requests[1:]:
        assert isinstance(req["obs"], list)
        assert len(req["obs"]) == 4
        assert req["observation_stride"] == 4


def test_piper_handoff_blend_steps_config_and_disable(tmp_path):
    import json

    from tasks.client_server.client.piper.__main__ import configuration
    from tasks.client_server.client.piper.protocol import _blend_rtc_handoff

    hw = SimpleNamespace(
        CONFIG_MAP=dict(
            movej=lambda: SimpleNamespace(can_left="l", can_right="r", max_chunks=4, action_dt=0.033, wait_tol_deg=3)
        )
    )
    path = tmp_path / "client.json"
    path.write_text(json.dumps(dict(prompt="pick tape", client=dict(handoff_blend_steps=0))))
    args = SimpleNamespace(
        config_file=str(path), control_mode=None, prompt=None, max_chunks=None, host=None, port=None, output=None
    )
    cfg = configuration(args, hw)
    assert cfg.handoff_blend_steps == 0

    for bad in (-1, True, 1.5):
        path.write_text(json.dumps(dict(prompt="pick tape", client=dict(handoff_blend_steps=bad))))
        with pytest.raises(ValueError, match="handoff_blend_steps"):
            configuration(args, hw)

    prev = np.zeros((4, 14), dtype=np.float64)
    cur = np.ones((16, 14), dtype=np.float64)
    np.testing.assert_array_equal(_blend_rtc_handoff(cur, 0, 16, prev, blend_steps=0), cur)
    blended = _blend_rtc_handoff(cur, 0, 16, prev, blend_steps=8)
    assert blended[0, 0] == 0.0 and blended[8, 0] == 1.0


def test_piper_rtc_allows_smoother_with_dual_joint_and_eef_prefix():
    from tasks.client_server.client.piper.protocol import CosmosProtocol, _build_rtc_prefix

    client = SimpleNamespace(
        metadata=dict(
            actions_per_block=32,
            execute_steps=32,
            fps=30.0,
            video_stride=4,
            async_infer=dict(rtc_enabled=True, rtc_delay=8, rtc_action_prefix=True, rtc_history_blocks=0),
            rtc_async=True,
            available_control_modes=["joint", "eef"],
        )
    )
    cfg = SimpleNamespace(model_fps=30.0, control_mode="movejs", smooth_method="spline")
    protocol = CosmosProtocol(client, cfg)
    assert protocol.rtc_enabled and protocol.rtc_action_prefix

    raw_eef = np.arange(32 * 16, dtype=np.float64).reshape(32, 16)
    smoothed_joint = np.ones((32, 14), dtype=np.float64) * 3.0
    result = dict(action=dict(joint=np.zeros((32, 14)), eef=raw_eef))
    prefix = _build_rtc_prefix(result, smoothed_joint, np.arange(32), 16, 8, smoother=object())
    np.testing.assert_array_equal(prefix["joint"], smoothed_joint[16:24])
    np.testing.assert_array_equal(prefix["eef"], raw_eef[16:24])


def test_piper_run_report_persists_resume_and_final_metadata(tmp_path):
    import json

    from tasks.client_server.client.piper.protocol import RunReport

    cfg = SimpleNamespace(
        report_dir=str(tmp_path),
        prompt="pick up tape",
        model_family="causal-cosmos",
        control_mode="movejs",
    )
    report = RunReport(cfg)
    report_path = tmp_path / "report.json"
    assert json.loads(report_path.read_text())["status"] == "starting"

    # Steady-state chunk transitions stay out of disk writes.
    report.update(status="inferring", completed_chunks=1, round=1)
    assert json.loads(report_path.read_text())["status"] == "starting"

    # Pause and resume both persist so external readers do not get stuck on "paused".
    report.update(status="paused")
    assert json.loads(report_path.read_text())["status"] == "paused"
    report.update(status="executing")
    assert json.loads(report_path.read_text())["status"] == "executing"

    # Post-loop finally updates (timings / RTC debug / upload errors) must persist.
    report.update(status="complete")
    report.update(prediction_debug_dir="/tmp/rtc_debug", prediction_decode="on_disconnect")
    report.update(timing_path=str(tmp_path / "piper_timings.json"), timing_summary={"rounds": 1})
    report.update(observation_upload_error="upload failed")
    saved = json.loads(report_path.read_text())
    assert saved["status"] == "complete"
    assert saved["prediction_debug_dir"] == "/tmp/rtc_debug"
    assert saved["prediction_decode"] == "on_disconnect"
    assert saved["timing_path"] == str(tmp_path / "piper_timings.json")
    assert saved["timing_summary"] == {"rounds": 1}
    assert saved["observation_upload_error"] == "upload failed"


def test_piper_run_loop_propagates_async_action_log_error(tmp_path, monkeypatch):
    import sys

    from tasks.client_server.client.piper import protocol as module

    p = protocol(streaming=False)
    cfg = p.cfg
    cfg.__dict__.update(
        max_chunks=1,
        model_family="causal-cosmos",
        report_dir=str(tmp_path),
        wait_tol_deg=1,
        action_dt=0.0,
        left_gripper_scale=1,
        right_gripper_scale=1,
        gripper_close_threshold=0,
        save_key_frame_media=False,
    )
    report = module.RunReport(cfg)
    logger = SimpleNamespace(save_dir=tmp_path, log_key_action=lambda action: None)
    frames = [np.zeros((2, 2, 3), dtype=np.uint8)] * 3
    camera = SimpleNamespace(get_frames=lambda: frames)
    p.observe = lambda *args, feedback_only=False: (
        dict(images=frame(1)) if feedback_only else dict(images=frame(0), state=dict(measured=0))
    )
    p.reset = lambda stop_check=None: None
    p.infer = lambda obs, stop_check=None: dict(
        action=dict(joint=np.zeros((p.block, 14), dtype=np.float64)),
        execute_steps=p.execute_steps,
        observation_step=0,
    )
    p.finish_block = lambda observations, stop_check=None: None
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(imwrite=lambda *args: True))
    monkeypatch.setattr(
        module,
        "MoveJGuard",
        lambda _: SimpleNamespace(read=lambda: None, wait=lambda *args: dict(reached=True, max_error_deg=0.0)),
    )

    def fail_savez(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module.np, "savez_compressed", fail_savez)
    with pytest.raises(OSError, match="disk full"):
        module.run_loop(
            SimpleNamespace(),
            camera,
            p,
            cfg,
            logger,
            None,
            lambda *args: None,
            lambda: False,
            report,
        )


@pytest.mark.parametrize("initial_offset_deg,expect_first_movej", [(1.0, False), (8.0, True)])
def test_piper_movejs_only_uses_movej_when_first_step_exceeds_tolerance(
    tmp_path, monkeypatch, initial_offset_deg, expect_first_movej
):
    import sys

    from tasks.client_server.client.piper.protocol import CosmosProtocol, RunReport, run_loop

    class FakeRtcClient:
        metadata = dict(
            actions_per_block=32,
            execute_steps=32,
            fps=30.0,
            video_stride=4,
            async_infer=dict(rtc_enabled=True, rtc_delay=14, rtc_action_prefix=False, rtc_history_blocks=0),
            rtc_async=True,
            available_control_modes=["joint"],
        )

        def reset(self, **kwargs):
            return dict(reset=True)

        def infer(self, request):
            return dict(
                action=dict(joint=np.zeros((32, 14), dtype=np.float64)),
                execute_steps=32,
                observation_step=request["observation_step"],
            )

        def close(self):
            pass

    cfg = SimpleNamespace(
        model_family="causal-cosmos",
        control_mode="movejs",
        smooth_method="none",
        model_fps=30.0,
        action_dt=0.0001,
        max_chunks=2,
        wait_tol_deg=3,
        left_gripper_scale=1.0,
        right_gripper_scale=1.0,
        gripper_close_threshold=0.02,
        eef_position_scale=1.0,
        save_prediction_video=False,
        save_key_frame_media=False,
        prompt="pick bag",
        report_dir=str(tmp_path),
    )

    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    measured = np.zeros(12, dtype=np.float64)
    measured[0] = np.radians(initial_offset_deg)
    wait_calls = []
    first_flags = []

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(imwrite=lambda *args: True))
    monkeypatch.setattr(
        "tasks.client_server.client.piper.protocol.cosmos_state",
        lambda *a, **k: dict(joint_action={}),
    )
    monkeypatch.setattr(
        "tasks.client_server.client.piper.protocol.MoveJGuard",
        lambda _: SimpleNamespace(
            read=lambda: (measured, np.zeros(6, dtype=np.float64)),
            wait=lambda *a, **k: (wait_calls.append(a[0]), dict(reached=True, max_error_deg=0.0))[1],
        ),
    )
    monkeypatch.setattr("tasks.client_server.client.piper.protocol.time.sleep", lambda *_: None)

    protocol = CosmosProtocol(FakeRtcClient(), cfg)
    protocol.observe = lambda piper, frames, feedback_only=False: (
        dict(images=dict(cam_high=frame, cam_left_wrist=frame, cam_right_wrist=frame))
        if feedback_only
        else dict(
            images=dict(cam_high=frame, cam_left_wrist=frame, cam_right_wrist=frame), state=dict(joint_action={})
        )
    )
    report = RunReport(cfg)
    run_loop(
        SimpleNamespace(),
        SimpleNamespace(get_frames=lambda: (frame, frame, frame)),
        protocol,
        cfg,
        SimpleNamespace(save_dir=tmp_path, log_key_action=lambda action: None),
        None,
        lambda piper, left, right, gl, gr, mode, first_flag: first_flags.append(first_flag),
        lambda: False,
        report,
    )
    protocol.close()

    assert len(first_flags) == 30 + 18
    assert first_flags[0] is expect_first_movej
    assert not any(first_flags[1:])
    # Final chunk still settles once at the end; initial step only waits when move_j start was needed.
    assert len(wait_calls) == (2 if expect_first_movej else 1)
