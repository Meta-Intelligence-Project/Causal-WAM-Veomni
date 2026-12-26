# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Run causal policy rollouts in an existing RoboTwin simulator installation.

RoboTwin/SAPIEN imports are deferred until main(), so --help and fake-environment
tests work without a simulator. Run this entry point in the RoboTwin Python env.
"""

import argparse
import importlib.util
import json
import os
import sys
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np

from tasks.client_server.client.runtime import InferenceClient, run_episode


# Shared ALOHA base pose in RoboTwin world coordinates, matching the processed
# dataset's meta/info.json custom.eef_enrichment.T_world_base.
# RobotwinPoseConverter normalizes the recorded wxyz quaternion before use.
T_WORLD_BASE = {
    "position": [0.0, -0.65, 0.0],
    "quaternion_wxyz": [0.707, 0.0, 0.0, 0.707],
}


class RobotwinPoseConverter:
    """Convert RoboTwin world xyz+wxyz poses to/from dataset xyz+xyzw poses."""

    def __init__(self, *, eef_pose_frame="base", T_world_base=None):
        if eef_pose_frame not in ("base", "world"):
            raise ValueError("eef_pose_frame must be 'base' or 'world'")
        self.eef_pose_frame = eef_pose_frame
        self.T_world_base = None
        if eef_pose_frame == "base":
            if T_world_base is None:
                T_world_base = T_WORLD_BASE
            if not isinstance(T_world_base, dict):
                raise ValueError("Base-frame EEF requires T_world_base with position and quaternion_wxyz")
            position = np.asarray(T_world_base.get("position"), dtype=np.float64)
            quaternion = np.asarray(T_world_base.get("quaternion_wxyz"), dtype=np.float64)
            if position.shape != (3,) or quaternion.shape != (4,):
                raise ValueError("T_world_base needs position[3] and quaternion_wxyz[4]")
            if (
                not np.isfinite(position).all()
                or not np.isfinite(quaternion).all()
                or np.linalg.norm(quaternion) < 1e-8
            ):
                raise ValueError("T_world_base must be finite with a nonzero quaternion")
            quaternion = quaternion / np.linalg.norm(quaternion)
            self.T_world_base = dict(position=position.tolist(), quaternion_wxyz=quaternion.tolist())
            self._base_position, self._base_quaternion = position, quaternion
        elif T_world_base is not None:
            raise ValueError("T_world_base only applies to eef_pose_frame='base'")

    def _transform_pose(self, pose, *, to_world):
        """Transform position and orientation in xyz+wxyz order."""
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape[-1:] != (7,):
            raise ValueError("EEF pose must contain seven values")
        if self.eef_pose_frame == "world":
            return pose.astype(np.float32)
        rotation = self._base_quaternion.copy()
        xyz = pose[..., :3]
        if not to_world:
            rotation[1:] *= -1
            xyz = xyz - self._base_position
        uv = np.cross(rotation[1:], xyz)
        xyz = xyz + 2 * (rotation[0] * uv + np.cross(rotation[1:], uv))
        if to_world:
            xyz = xyz + self._base_position
        q = pose[..., 3:7]
        w = rotation[:1] * q[..., :1] - (rotation[1:] * q[..., 1:]).sum(axis=-1, keepdims=True)
        v = rotation[:1] * q[..., 1:] + q[..., :1] * rotation[1:] + np.cross(rotation[1:], q[..., 1:])
        return np.concatenate([xyz, w, v], axis=-1).astype(np.float32)

    def to_dataset(self, pose):
        pose = self._transform_pose(pose, to_world=False)
        return pose[..., [0, 1, 2, 4, 5, 6, 3]]

    def to_world(self, pose):
        pose = np.asarray(pose)[..., [0, 1, 2, 6, 3, 4, 5]]
        return self._transform_pose(pose, to_world=True)

    def actions_to_world(self, actions):
        actions = np.asarray(actions, dtype=np.float32).copy()
        for start in (0, 8):
            actions[..., start : start + 7] = self.to_world(actions[..., start : start + 7])
        return actions


def camera_images(observation):
    cameras = observation["observation"]
    # Detach each frame from renderer buffers before taking the next observation.
    return {
        target: np.asarray(cameras[source]["rgb"]).copy()
        for source, target in (
            ("head_camera", "cam_high"),
            ("left_camera", "cam_left_wrist"),
            ("right_camera", "cam_right_wrist"),
        )
    }


def native_state(observation, env, *, state_source="command", pose_converter=None):
    joint = dict(observation["joint_action"])
    if state_source == "measured":
        left = list(env.robot.get_left_arm_real_jointState())
        right = list(env.robot.get_right_arm_real_jointState())
        joint.update(
            left_arm=left[:-1],
            left_gripper=left[-1],
            right_arm=right[:-1],
            right_gripper=right[-1],
            vector=np.asarray(left + right),
        )
    elif state_source != "command":
        raise ValueError(f"Unknown state_source: {state_source}")
    pose_converter = pose_converter or RobotwinPoseConverter()
    endpose = dict(observation["endpose"])
    for side in ("left", "right"):
        key = f"{side}_endpose"
        if key in endpose:
            endpose[key] = pose_converter.to_dataset(endpose[key])
    return dict(joint_action=joint, endpose=endpose)


def episode_finished(env):
    return env.eval_success or env.take_action_cnt >= env.step_lim


class RoboTwinDevice:
    """Adapt RoboTwin observations, action execution and task completion to RobotDevice."""

    def __init__(self, env, *, control_mode="joint", state_source="command", pose_converter=None):
        self.env = env
        self.control_mode = control_mode
        self.action_type = {"joint": "qpos", "eef": "ee"}[control_mode]
        self.state_source = state_source
        self.pose_converter = pose_converter or RobotwinPoseConverter()

    def observe(self):
        observation = self.env.get_obs()
        images = camera_images(observation)
        state = native_state(observation, self.env, state_source=self.state_source, pose_converter=self.pose_converter)
        return images, state

    def execute(self, action):
        if self.control_mode == "eef":
            action = self.pose_converter.actions_to_world(action)
        self.env.take_action(action, action_type=self.action_type)

    def is_done(self):
        return episode_finished(self.env)

    def is_success(self):
        return bool(self.env.eval_success)


def rollout(
    env, client, *, state_source="command", pose_converter=None, output=None, video_fps=30, enable_active_failure=False
):
    """Run the generic episode loop with RoboTwin-specific observation and execution."""
    device = RoboTwinDevice(
        env, control_mode=client.control_mode, state_source=state_source, pose_converter=pose_converter
    )
    return run_episode(
        device,
        client,
        prompt=env.get_instruction(),
        output=output,
        video_fps=video_fps,
        enable_active_failure=enable_active_failure,
    )


def load_robotwin(root):
    """Reuse this RoboTwin checkout's task/config helpers, without its RPC loop."""
    root = Path(root).expanduser().resolve()
    helper = root / "scripts/eval_policy_xpolicylab.py"
    if not helper.is_file():
        raise FileNotFoundError(f"Expected RoboTwin task/config helpers: {helper}")
    # RoboTwin asset and robot paths are resolved against its repository root.
    os.chdir(root)
    sys.path.insert(0, str(root))
    name = "_veomni_robotwin_eval_helpers"
    spec = importlib.util.spec_from_file_location(name, helper)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return parsed


def comma_separated(value):
    values = [item.strip() for item in value.split(",")]
    if any(not item for item in values):
        raise argparse.ArgumentTypeError("Expected nonempty comma-separated values")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("Duplicate comma-separated values are not allowed")
    return values


def control_modes(value):
    values = comma_separated(value)
    if any(item not in ("joint", "eef") for item in values):
        raise argparse.ArgumentTypeError("Control modes must be 'joint' or 'eef'")
    return values


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robotwin-root", required=True, help="Path to the RoboTwin simulator repository")
    p.add_argument("--server-uri", default="ws://127.0.0.1:8000")
    p.add_argument("--task-name", type=comma_separated, default="adjust_bottle", help="Comma-separated task names")
    p.add_argument("--task-config", type=comma_separated, default="demo_clean", help="Comma-separated task configs")
    p.add_argument("--instruction", help="Override RoboTwin-generated instruction; reused across episodes")
    p.add_argument("--instruction-type", choices=["seen", "unseen"], help="Default: task config eval_instruction")
    p.add_argument("--seed", type=int, default=100000, help="First simulator seed; incremented after every attempt")
    p.add_argument(
        "--episodes",
        type=positive_int,
        default=1,
        help="Total finished episodes per task/config/control-mode combination",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continue from metrics.json by default. Use --no-resume to run again from the initial seed.",
    )
    p.add_argument("--control-mode", type=control_modes, default="joint", help="Comma-separated modes: joint, eef")
    p.add_argument("--state-source", choices=["command", "measured"], default="command")
    p.add_argument(
        "--enable-active-failure", action="store_true", help="Stop EEF episodes when predicted actions have low motion"
    )
    p.add_argument(
        "--max-steps", type=positive_int, help="Optional per-episode limit, capped by RoboTwin's task limit"
    )
    p.add_argument("--render-freq", type=int, default=0)
    p.add_argument("--video-fps", type=positive_int, default=30, help="Saved observation video playback FPS")
    p.add_argument("--output", default="outputs/robotwin_sim")
    return p


def main():
    args = parser().parse_args()
    if args.render_freq < 0:
        raise ValueError("render-freq must be nonnegative")
    if args.instruction is not None and not args.instruction.strip():
        raise ValueError("instruction override must not be empty")
    pose_converter = RobotwinPoseConverter()
    # Resolve output before load_robotwin changes cwd for simulator asset loading.
    output = Path(args.output).expanduser().resolve()
    args.robotwin_root = str(Path(args.robotwin_root).expanduser().resolve())
    combinations = list(product(args.task_name, args.task_config, args.control_mode))
    for task_name, task_config, control_mode in combinations:
        run_args = argparse.Namespace(**vars(args))
        run_args.task_name, run_args.task_config, run_args.control_mode = task_name, task_config, control_mode
        run_output = output / task_name / task_config / control_mode
        print(f"Task {task_name}, config {task_config}, control mode {control_mode}, output: {run_output}", flush=True)
        run(run_args, output=run_output, pose_converter=pose_converter)


def _write_json(path, value):
    """Replace a complete snapshot so an interruption cannot truncate the previous one."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_metrics(path, summary):
    finished = [item for item in summary["episodes"] if item.get("status") == "finished"]
    summary["completed_episodes"] = len(finished)
    summary["successful_episodes"] = sum(item["success"] for item in finished)
    summary["success_rate"] = summary["successful_episodes"] / len(finished) if finished else None
    _write_json(path, summary)


def _check_settings(saved, current, path):
    changed = [key for key, value in current.items() if key in saved and saved[key] != value]
    if changed:
        raise ValueError(
            f"Cannot resume {path}: different {', '.join(changed)}. Use a different --output or --no-resume."
        )


def _restore_progress(path, summary):
    """Resume a serial seed sequence, including metrics from before --resume existed."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid {path}. Restore the file or use --no-resume to start over.") from error
    keys = (
        "task",
        "task_config",
        "control_mode",
        "state_source",
        "instruction",
        "initial_seed",
        "max_steps",
        "enable_active_failure",
    )
    _check_settings(saved, {key: summary[key] for key in keys}, path)
    finished = [entry for entry in saved["episodes"] if entry.get("status") == "finished"]
    skipped = saved["skipped_seeds"]
    if any(entry["status"] not in ("skipped_expert", "skipped_unstable") for entry in skipped):
        raise ValueError(f"Unexpected skipped seed in {path}")
    seed = summary["initial_seed"]
    episode = 0
    for entry in sorted(finished + skipped, key=lambda row: row["seed"]):
        if entry["seed"] != seed or entry["episode"] != episode:
            raise ValueError(f"Inconsistent episode or seed in {path}, expected episode {episode}, seed {seed}")
        seed += 1
        episode += entry["status"] == "finished"
    summary.update(episodes=finished, skipped_seeds=skipped)
    if "run_id" in saved:
        summary["run_id"] = saved["run_id"]
        # A process may have exited after committing info.json but before metrics.json.
        # Never import stale seed directories left behind by --no-resume.
        info_path = path.parent / f"seed{seed}" / "info.json"
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                info = {}  # An incomplete seed must run again.
            if info.get("run_id") == summary["run_id"] and info.get("status") == "finished":
                _check_settings(info, dict(seed=seed, episode=episode), info_path)
                finished.append({key: value for key, value in info.items() if key not in _INFO_FIELDS})
                _save_metrics(path, dict(saved, episodes=finished))
    return saved


_INFO_FIELDS = {
    "task",
    "task_config",
    "server_uri",
    "control_mode",
    "state_source",
    "eef_pose_frame",
    "T_world_base",
    "step_limit",
    "client_args",
    "server_metadata",
    "run_id",
}


def run(args, *, output, pose_converter):
    """Run one task/config/control-mode combination with its own connection and artifacts."""
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    summary = dict(
        run_id=uuid4().hex,
        initial_seed=args.seed,
        max_steps=args.max_steps,
        enable_active_failure=args.enable_active_failure,
        task=args.task_name,
        task_config=args.task_config,
        instruction=args.instruction,
        server_uri=args.server_uri,
        control_mode=args.control_mode,
        state_source=args.state_source,
        eef_pose_frame=pose_converter.eef_pose_frame,
        T_world_base=pose_converter.T_world_base,
        video_fps=args.video_fps,
        episodes=[],
        skipped_seeds=[],
    )
    saved = {}
    if args.resume and metrics_path.is_file():
        saved = _restore_progress(metrics_path, summary)
    episode = len(summary["episodes"])
    seed = args.seed + episode + len(summary["skipped_seeds"])
    if episode >= args.episodes:
        print(f"Already finished {episode}/{args.episodes} episodes in {output}, skipping.", flush=True)
        return
    if saved:
        print(f"Resuming {episode}/{args.episodes} finished episodes at seed {seed}", flush=True)
    with InferenceClient(args.server_uri, control_mode=args.control_mode) as client:
        helpers = load_robotwin(args.robotwin_root)
        task_args, _ = helpers.load_task_args(
            dict(
                task_name=args.task_name,
                task_config=args.task_config,
                policy_name="veomni_causal",
                ckpt_setting="causal_action",
            )
        )
        task_args.update(eval_mode=True, eval_video_log=False, eval_video_save_dir=None, render_freq=args.render_freq)
        task_args["camera"].update(collect_head_camera=True, collect_wrist_camera=True)
        task_args["data_type"].update(rgb=True, qpos=True, endpose=True)
        instruction_type = (
            helpers.resolve_eval_instruction(dict(instruction_type=args.instruction_type), task_args)
            if args.instruction is None
            else None
        )
        server_keys = (
            "mode",
            "steps",
            "seed",
            "fps",
            "actions_per_block",
            "video_stride",
            "max_blocks",
            "context_mode",
            "window_source",
        )
        settings = {key: client.metadata.get(key) for key in server_keys}
        _check_settings(saved, dict(instruction_type=instruction_type), metrics_path)
        _check_settings(saved.get("server_settings", {}), settings, metrics_path)
        summary.update(instruction_type=instruction_type, server_settings=settings)
        _save_metrics(metrics_path, summary)
        while episode < args.episodes:
            env = None
            record = dict(episode=episode, seed=seed)
            try:
                env = helpers.class_decorator(args.task_name)
                env.suc, env.test_num = 0, episode
                setup_args = dict(now_ep_num=episode, seed=seed, is_test=True, **task_args)
                env.setup_demo(**(dict(setup_args, render_freq=0) if args.instruction is None else setup_args))
                for side in ("left", "right"):
                    actual = len(getattr(env.robot, f"{side}_arm_joints"))
                    if actual != client.metadata[f"{side}_arm_dof"]:
                        raise ValueError(f"{side} arm DOF differs between RoboTwin ({actual}) and server")
                instruction = args.instruction
                if instruction is None:
                    # RoboTwin tasks populate object/arm placeholders in play_once().
                    # Generate text before closing, then restore the initial scene;
                    # expert observations must never enter the policy's video cache.
                    try:
                        episode_info = env.play_once()
                        if not (env.plan_success and env.check_success()):
                            raise RuntimeError("Expert check failed")
                    except helpers.UnStableError:
                        raise
                    except Exception as error:
                        record.update(status="skipped_expert", error=f"{type(error).__name__}: {error}")
                        print(
                            f"Episode {episode}, skipping expert-failed seed {seed}: {error}; retrying seed {seed + 1}",
                            flush=True,
                        )
                        continue
                    instruction = helpers.build_instruction(
                        task_args, episode_info, instruction_type, args.episodes, seed
                    )
                    if not isinstance(instruction, str) or not instruction.strip() or instruction == args.task_name:
                        raise ValueError("RoboTwin instruction generation failed; supply --instruction to override")
                    record.update(
                        instruction=instruction, instruction_source="robotwin", instruction_type=instruction_type
                    )
                    helpers.safe_close_env(env)
                    env.setup_demo(**setup_args)
                else:
                    record.update(instruction=instruction, instruction_source="override", instruction_type=None)
                if args.max_steps is not None:
                    env.step_lim = min(env.step_lim, args.max_steps)
                env.set_instruction(instruction=instruction)
                print(f"Episode {episode}, seed {seed}, instruction: {instruction}", flush=True)
                record.update(
                    rollout(
                        env,
                        client,
                        state_source=args.state_source,
                        pose_converter=pose_converter,
                        output=output / f"seed{seed}",
                        video_fps=args.video_fps,
                        enable_active_failure=args.enable_active_failure,
                    )
                )
                record.pop("requests")
                requests_path = Path(record["requests_path"])
                info_path = requests_path.with_name("info.json")
                record["info_path"] = str(info_path)
                info = dict(
                    run_id=summary["run_id"],
                    task=args.task_name,
                    task_config=args.task_config,
                    server_uri=args.server_uri,
                    control_mode=args.control_mode,
                    state_source=args.state_source,
                    eef_pose_frame=pose_converter.eef_pose_frame,
                    T_world_base=pose_converter.T_world_base,
                    step_limit=env.step_lim,
                    client_args=vars(args),
                    server_metadata=client.metadata,
                    **record,
                )
                _write_json(info_path, dict(info, status="finished"))
                record["status"] = "finished"
                print(json.dumps(record, ensure_ascii=False), flush=True)
            except helpers.UnStableError as error:
                record.update(status="skipped_unstable", error=f"{type(error).__name__}: {error}")
                print(
                    f"Episode {episode}, skipping unstable seed {seed}: {error}; retrying seed {seed + 1}", flush=True
                )
                continue
            except Exception as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                if env is not None:
                    helpers.safe_close_env(env)
                record.setdefault("status", "interrupted")
                summary[
                    "skipped_seeds" if record.get("status") in ("skipped_unstable", "skipped_expert") else "episodes"
                ].append(record)
                _save_metrics(metrics_path, summary)
                print(f"Metrics saved: {metrics_path}", flush=True)
                seed += 1
            episode += 1


if __name__ == "__main__":
    main()
