"""Piper hardware execution based on LingBot's real_robot_inference_merged.py.

Only this explicit executable connects hardware. The RoboTwin simulator client
remains available separately; Cosmos real-robot runs use this module.
"""

import argparse
import fcntl
import importlib.util
import json
import logging
import math
import re
import signal
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from tasks.client_server.client.piper.eef import send_eef_action
from tasks.client_server.client.piper.protocol import (
    CosmosProtocol,
    RunReport,
    run_loop,
)
from tasks.client_server.client.runtime import InferenceClient
from tasks.common.causal_cosmos3_args import FORBIDDEN_CLIENT_RTC_KEYS


class PiperPolicyClient(InferenceClient):
    """Cosmos wire protocol with Lingbot's connection and receive waits."""

    def __init__(self, uri, *, control_mode="joint", stop_check=None):
        while True:
            if stop_check is not None and stop_check():
                raise KeyboardInterrupt("Stop requested")
            try:
                super().__init__(uri, control_mode=control_mode, metadata_stop_check=stop_check)
                return
            except ValueError:
                # A wire-protocol mismatch cannot be fixed by retrying a socket.
                raise
            except BaseException as exc:
                connection = getattr(self, "connection", None)
                if connection is not None:
                    try:
                        connection.close()
                    except Exception:
                        logging.exception("Failed to close the previous Cosmos connection")
                    self.connection = None
                if not isinstance(exc, Exception):
                    raise
                logging.info("Waiting for Cosmos server... (%s)", exc)
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if stop_check is not None and stop_check():
                        raise KeyboardInterrupt("Stop requested") from None
                    time.sleep(0.1)


def load_lingbot(directory):
    directory = Path(directory).resolve()
    sys.path.insert(0, str(directory))
    name = "_cosmos_lingbot_hardware"
    spec = importlib.util.spec_from_file_location(name, directory / "real_robot_inference_merged.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stop_requested(path, report=None):
    """At a control checkpoint, keep the current execution open until resume or stop."""
    previous = None
    while True:
        try:
            control = json.loads(Path(path).read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            control = {"paused": previous is not None}
        if control.get("emergency_stop"):
            return True
        if report is None or not control.get("paused"):
            if previous is not None:
                report.update(status=previous)
            return False
        if previous is None:
            previous = report.data["status"]
            report.update(status="paused")
        time.sleep(0.05)


def configuration(args, hardware):
    raw = json.loads(Path(args.config_file).read_text()) if args.config_file else {}
    values = dict(raw.get("client", raw))
    if FORBIDDEN_CLIENT_RTC_KEYS & values.keys():
        raise ValueError("Move RTC settings from client JSON to the server YAML async_infer section")
    aliases = {"left_can": "can_left", "right_can": "can_right", "fps": "model_fps"}
    aliases["dagger_fps"] = "real_video_fps"  # Archived DAgger runs.
    values = {aliases.get(k, k): v for k, v in values.items()}
    mode = args.control_mode or values.get("control_mode", "movej")
    hardware_mode = "movej" if mode == "eef" else mode
    if hardware_mode not in hardware.CONFIG_MAP:
        raise ValueError("Invalid control mode")
    cfg = SimpleNamespace(**vars(hardware.CONFIG_MAP[hardware_mode]()))
    for key in FORBIDDEN_CLIENT_RTC_KEYS:
        vars(cfg).pop(key, None)
    cfg.__dict__.update(
        model_family="causal-cosmos",
        model_fps=30.0,
        report_dir="",
        left_gripper_scale=0.8,
        right_gripper_scale=0.9,
        gripper_close_threshold=0.02,
        save_prediction_video=False,
        prediction_video_dir="",
        save_key_frame_media=True,
        save_real_video=False,
        real_rollout_task_dir="",
        real_video_fps=None,
        eef_position_scale=1.0,
        server_port=8000,
        cpv_acc=0.5,
        cpv_dcc=0.5,
        cpv_cv=0.5,
        handoff_blend_steps=12,
    )
    if not hasattr(cfg, "movej_speed_percent"):
        cfg.movej_speed_percent = 0.06
    allowed = set(vars(cfg))
    if set(values) - allowed:
        raise ValueError("Unknown client configuration: " + str(sorted(set(values) - allowed)))
    cfg.__dict__.update(values)
    if cfg.real_video_fps is None and cfg.real_rollout_task_dir:
        cfg.real_video_fps = cfg.cam_fps
    if cfg.real_video_fps is not None and (type(cfg.real_video_fps) is not int or not 1 <= cfg.real_video_fps <= 60):
        raise ValueError("real_video_fps must be an integer from 1 to 60")
    if type(cfg.save_prediction_video) is not bool:
        raise ValueError("save_prediction_video must be boolean")
    if type(cfg.save_real_video) is not bool:
        raise ValueError("save_real_video must be boolean")
    if type(cfg.save_key_frame_media) is not bool or not isinstance(cfg.prediction_video_dir, str):
        raise ValueError("Invalid media storage configuration")
    cfg.control_mode = mode
    cfg.prompt = args.prompt if args.prompt is not None else raw.get("prompt", "")
    if not isinstance(cfg.prompt, str) or not cfg.prompt.strip():
        raise ValueError("A nonempty prompt is required")
    if args.max_chunks is not None:
        cfg.max_chunks = args.max_chunks
    if type(cfg.max_chunks) is not int or cfg.max_chunks < 0:
        raise ValueError("max_chunks must be a nonnegative integer (one chunk = one Server response)")
    if type(cfg.handoff_blend_steps) is not int or cfg.handoff_blend_steps < 0:
        raise ValueError("handoff_blend_steps must be a nonnegative integer")
    if args.host:
        cfg.server_host = args.host
    if args.port:
        cfg.server_port = args.port
    cfg.report_dir = args.output or cfg.report_dir
    for key in ["action_dt", "model_fps", "movej_speed_percent", "wait_tol_deg", "eef_position_scale"]:
        value = getattr(cfg, key, None)
        if value is None and key == "movej_speed_percent" and mode == "cpv":
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(key + " must be finite and positive")
    if hasattr(cfg, "movej_speed_percent") and cfg.movej_speed_percent > 1:
        raise ValueError("movej_speed_percent must be <= 1")
    if cfg.can_left == cfg.can_right:
        raise ValueError("Left/right CAN interfaces must differ")
    for key in ["left_gripper_scale", "right_gripper_scale", "gripper_close_threshold"]:
        value = getattr(cfg, key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(key + " must be finite and nonnegative")
    return cfg


def prediction_video_path(directory, started_at):
    """Name by local run start time; number recordings sharing the same second."""
    directory = Path(directory)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started_at))
    prefix = stamp + "_"
    numbers = []
    paths = list(directory.parent.glob("run-*/" + prefix + "*.mp4"))
    paths.extend(directory.parent.glob("[0-9]*/" + prefix + "*.mp4"))
    paths.extend(directory.glob(prefix + "*.mp4"))
    for path in paths:
        suffix = path.stem[len(prefix) :]
        if suffix.isdigit():
            numbers.append(int(suffix))
    number = max(numbers, default=0) + 1
    return directory / (prefix + f"{number:02d}.mp4")


def run(cfg, hardware, stop_file, loop=None):
    started_at = time.time()
    report = RunReport(cfg)
    piper = camera = client = logger = protocol = None
    handlers = {}
    code, error = 0, None
    logger_started = False
    cpv_robots = []
    lock = open("/tmp/piper-real-robot.lock", "a+")
    recording = None
    real_video_fps = getattr(cfg, "real_video_fps", None)
    interrupted_flag = False

    def check_stop():
        return interrupted_flag or stop_requested(stop_file, report)

    def check_startup_stop():
        if check_stop():
            raise KeyboardInterrupt("Stop requested")

    def interrupted(signum, frame):
        nonlocal interrupted_flag
        interrupted_flag = True
        if not (recording and getattr(recording, "writing_frame", False)):
            raise KeyboardInterrupt("Stop requested")

    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, interrupted)
        check_startup_stop()
        directory = cfg.report_dir or str(Path(cfg.save_dir) / time.strftime("%Y%m%d_%H%M%S"))
        if getattr(cfg, "save_real_video", False):
            sys.path.insert(0, "/home/agilex/cobot_magic/collect_data")
            task_dir = cfg.real_rollout_task_dir
            options = dict(source_run=Path(directory).name if task_dir else None, family="veomni")
            if real_video_fps is not None:
                from cosmos_recording import TimedPolicyEpisode as episode_type

                options["is_paused"] = lambda: report.data["status"] in ("paused", "stopped", "complete", "failed")
            else:
                from cosmos_recording import RealEpisode as episode_type
            recording = episode_type(
                task_dir or Path(directory) / "lerobot_v21",
                cfg.prompt,
                real_video_fps or max(1, round(1 / cfg.action_dt)),
                cfg.control_mode,
                **options,
            )
        logger = hardware.InferenceLogger(directory, cfg.prompt)
        sanitized_run = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(directory).name).lstrip("_-")[:96]
        cfg.prediction_run_id = sanitized_run or None
        client = PiperPolicyClient(
            f"ws://{cfg.server_host}:{cfg.server_port}",
            control_mode="eef" if cfg.control_mode == "eef" else "joint",
            stop_check=check_stop,
        )
        check_startup_stop()
        if any(client.metadata.get(k) != 6 for k in ("left_arm_dof", "right_arm_dof")):
            raise ValueError("Piper requires six joints per arm")
        protocol = CosmosProtocol(client, cfg)
        report.update(
            async_infer=dict(
                rtc_enabled=protocol.rtc_enabled,
                rtc_delay=protocol.rtc_delay,
                rtc_action_prefix=protocol.rtc_action_prefix,
                rtc_history_blocks=protocol.rtc_history_blocks,
            ),
            rtc_history=client.metadata.get("rtc_history"),
            observation_upload_mode="rtc_async"
            if protocol.rtc_stride
            else "async_groups"
            if protocol.stream_observations
            else "full_block",
            observation_chunk_steps=protocol.observation_group if protocol.stream_observations else None,
        )
        piper = hardware.PiperController(can_left=cfg.can_left, can_right=cfg.can_right)
        check_startup_stop()
        piper.connect()
        check_startup_stop()
        piper.enable()
        if cfg.control_mode == "eef":
            for robot in (piper.robot_l, piper.robot_r):
                check_startup_stop()
                robot.set_speed_percent(int(cfg.movej_speed_percent * 100))
                check_startup_stop()
                robot.set_auto_set_motion_mode_enabled(True)
                check_startup_stop()
                robot.set_motion_mode("p")
        elif cfg.control_mode in ("origin", "movej", "movejs"):
            for robot in (piper.robot_l, piper.robot_r):
                check_startup_stop()
                robot.set_speed_percent(int(cfg.movej_speed_percent * 100))
                check_startup_stop()
                hardware.restore_movej_mode(robot)
        else:
            for robot in (piper.robot_l, piper.robot_r):
                check_startup_stop()
                # A setup failure can still leave this arm partially configured.
                cpv_robots.append(robot)
                hardware.setup_cpv_mode(robot, cfg.cpv_acc, cfg.cpv_dcc, cfg.cpv_cv)
            check_startup_stop()
            joints = piper.get_joint_angles()
            for robot, target in ((piper.robot_l, joints[:6]), (piper.robot_r, joints[6:12])):
                check_startup_stop()
                hardware.send_cpv_joints(robot, target)
            time.sleep(0.2)
        check_startup_stop()
        import rospy

        if not rospy.core.is_initialized():
            rospy.init_node("cosmos_piper_client", anonymous=True, disable_signals=True)
        camera = hardware.CameraManager(
            cam_high_topic=cfg.cam_high,
            cam_left_topic=cfg.cam_left,
            cam_right_topic=cfg.cam_right,
            width=cfg.cam_width,
            height=cfg.cam_height,
            fps=cfg.cam_fps,
        )
        camera.start()
        check_startup_stop()
        smoother = None
        if cfg.smooth_method != "none" and cfg.control_mode != "eef":
            smoother = hardware.JointTrajectorySmoother(
                smooth_method=cfg.smooth_method,
                smooth_factor=cfg.smooth_factor,
                v_max=cfg.v_max,
                dt=cfg.action_dt,
                outlier_threshold_deg=cfg.outlier_threshold,
                savgol_window=cfg.savgol_window,
                savgol_order=cfg.savgol_order,
                butter_cutoff=cfg.butter_cutoff,
            )
        logger.start(cfg.control_mode)
        logger_started = True
        check_startup_stop()
        if cfg.control_mode == "eef":
            info_path = Path(directory) / "task_info.json"
            if info_path.is_file():
                info = json.loads(info_path.read_text())
                info.update(action_space="eef_14_xyzrpy_metres_radians", quaternion_order="xyzw")
                info_path.write_text(json.dumps(info, indent=2) + "\n")
        send = send_eef_action if cfg.control_mode == "eef" else hardware.send_action
        if recording is not None:
            # The control loop checks pause before sampling. Only a stop may
            # interrupt the interval between the measured frame and its command.
            send = recording.wrap_sender(send, camera, lambda: interrupted_flag or stop_requested(stop_file))
        (loop or run_loop)(
            piper,
            camera,
            protocol,
            cfg,
            logger,
            smoother,
            send,
            check_stop,
            report,
        )
    except BaseException as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        error = str(exc) or type(exc).__name__
        report.update(status="stopped" if code == 130 else "failed", error=error)
        if code != 130:
            traceback.print_exc()
    finally:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        if real_video_fps is not None and recording is not None:
            try:
                recording.stop_sampling()
            except Exception:
                traceback.print_exc()
        # Restore only arms whose CPV setup began; cleanup remains allowed after a stop.
        for robot in cpv_robots:
            try:
                hardware.restore_movej_mode(robot)
            except Exception:
                traceback.print_exc()
        for resource, method, args in [
            (camera, "stop", ()),
            (piper, "close", ()),
        ]:
            if resource is not None:
                try:
                    getattr(resource, method)(*args)
                except Exception:
                    traceback.print_exc()
        save_video = protocol is not None and getattr(cfg, "save_prediction_video", False) and not protocol.rtc_enabled
        export_video = save_video and (protocol.predicted_chunks or protocol._request is not None)
        # The worker shares the inference socket: no video/close RPC may overlap it.
        if protocol is not None:
            if protocol.prediction_debug_dir:
                report.update(prediction_debug_dir=protocol.prediction_debug_dir, prediction_decode="on_disconnect")
                print("RTC 预测已记录，断开连接后服务端解码：" + protocol.prediction_debug_dir, flush=True)
            try:
                protocol.close(abort=bool(code) and not save_video)
            except Exception as exc:
                if not code:
                    code, error = 1, str(exc)
                    report.update(status="failed", error=error)
                else:
                    report.update(observation_upload_error=str(exc))
                traceback.print_exc()
        if protocol is not None and logger is not None:
            try:
                timing_path = logger.save_dir / "piper_timings.json"
                summary = protocol.timings.save(timing_path)
                # Populate the legacy logger too, so it does not report a misleading zero.
                if hasattr(logger, "timings"):
                    events = protocol.timings.snapshot()["events"]
                    logger.timings["server_infer_s"] = [
                        row["server_infer_ms"] / 1000
                        for row in events
                        if row["event"] == "request_completed" and row["server_infer_ms"] is not None
                    ]
                    starts = {row["round"]: row["at_s"] for row in events if row["event"] == "execution_start"}
                    logger.timings["action_exec_s"] = [
                        row["at_s"] - starts[row["round"]]
                        for row in events
                        if row["event"] == "execution_end" and row["round"] in starts
                    ]
                report.update(timing_path=str(timing_path), timing_summary=summary)
                print("PIPER_TIMINGS " + json.dumps(summary), flush=True)
            except Exception:
                traceback.print_exc()
        if logger is not None and logger_started:
            try:
                logger.finish(report.data["robot_commands_sent"], not code, error)
            except Exception:
                traceback.print_exc()
        if export_video:
            previous_status = report.data["status"]
            report.update(status="saving_video")
            try:
                video_dir = Path(getattr(cfg, "prediction_video_dir", "") or directory)
                video_dir.mkdir(parents=True, exist_ok=True)
                destination = prediction_video_path(video_dir, started_at)
                temporary = destination.with_name("." + destination.name)
                metrics = protocol.save_prediction_video(temporary)
                temporary.replace(destination)
                metrics["prediction_video_path"] = str(destination)
                report.update(**metrics)
                print("模型生成视频已保存：" + metrics["prediction_video_path"], flush=True)
            except Exception as exc:
                report.update(prediction_video_error=str(exc))
                traceback.print_exc()
            finally:
                report.update(status=previous_status)
        if client is not None:
            try:
                client.close()
            except Exception:
                traceback.print_exc()
        if recording is not None:
            try:
                destination = recording.finish()
                if getattr(recording, "settle_warning", None):
                    report.update(real_recording_warning=recording.settle_warning)
                if destination:
                    report.update(real_dataset_dir=destination)
                    print("实拍 LeRobot v2.1 已保存：" + destination, flush=True)
            except Exception as exc:
                code = 1
                report.update(status="failed", real_recording_error=str(exc))
                traceback.print_exc()
        lock.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lingbot-client-dir", default="/home/agilex/models/lingbot-va-piper/client")
    parser.add_argument("--config-file", help="Flat client JSON or archived Cosmos website configuration")
    parser.add_argument("--prompt")
    parser.add_argument("--control-mode", "--control_mode", choices=["origin", "movej", "movejs", "cpv", "eef"])
    parser.add_argument("--max-chunks", "--max_chunks", type=int)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--output")
    parser.add_argument("--stop-file", default="/home/agilex/models/lingbot-va-piper/client/runtime_config.json")
    parser.add_argument(
        "--check", action="store_true", help="Validate dependencies/config; no socket or hardware connections"
    )
    args = parser.parse_args()
    hardware = load_lingbot(args.lingbot_client_dir)
    cfg = configuration(args, hardware)
    if args.check:
        print("Cosmos Piper client imports/config OK; no connections opened")
        return 0
    return run(cfg, hardware, args.stop_file)


if __name__ == "__main__":
    raise SystemExit(main())
