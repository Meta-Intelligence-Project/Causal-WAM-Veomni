# SPDX-License-Identifier: OpenMDW-1.1
"""Serve sliding-window Policy inference to one unified55 client."""

import argparse
import logging
import math
import os
import threading
import time
from pathlib import Path

import yaml


logger = logging.getLogger(__name__)


class InferenceServer:
    """Own the listening socket, connected clients and the model session lifetime."""

    def __init__(self, policy, *, host, port, ping_interval=120, ping_timeout=600):
        from websockets.sync.server import serve

        self.session = policy
        self._reservation = threading.Lock()
        self._lifecycle = threading.Condition()
        self._connections = set()
        self._stopping = False
        self._server = serve(
            self._handler,
            host,
            port,
            compression=None,
            max_size=128 * 1024 * 1024,
            ping_interval=ping_interval,
            ping_timeout=ping_timeout,
            close_timeout=5,
        )

    @property
    def socket(self):
        return self._server.socket

    def _handler(self, connection):
        from websockets.exceptions import ConnectionClosed

        from tasks.client_server.wire import packb, unpackb

        with self._lifecycle:
            stopping = self._stopping
            if not stopping:
                self._connections.add(connection)
        if stopping:
            connection.close(code=1001, reason="Server shutting down")
            return
        try:
            if not self._reservation.acquire(blocking=False):
                connection.close(code=1013, reason="An inference client is already connected")
                return
            try:
                # Device selection is thread-local on accelerators.
                if self.session.pipe.device.type != "cpu":
                    import torch

                    torch.get_device_module(self.session.pipe.device).set_device(self.session.pipe.device)
                self.session.reset()
                connection.send(packb(self.session.metadata))
                for message in connection:
                    started = time.perf_counter()
                    try:
                        result = self.session.infer(unpackb(message))
                        result["server_timing"] = dict(infer_ms=(time.perf_counter() - started) * 1000)
                    except Exception as error:
                        logger.exception("Inference request failed")
                        result = dict(error=str(error), reset_required=self.session.needs_reset)
                    connection.send(packb(result))
            except ConnectionClosed:
                pass
            finally:
                try:
                    self.session.reset()
                finally:
                    self._reservation.release()
        finally:
            with self._lifecycle:
                self._connections.discard(connection)
                self._lifecycle.notify_all()

    def serve_forever(self):
        self._server.serve_forever()

    def shutdown(self):
        # websockets.sync.Server.shutdown() only closes its listener. Explicitly
        # close live clients, then wait until any in-flight model call finishes.
        with self._lifecycle:
            first_shutdown = not self._stopping
            self._stopping = True
            connections = list(self._connections)
        if first_shutdown:
            self._server.shutdown()
        for connection in connections:
            connection.close(code=1001, reason="Server shutting down")
        with self._lifecycle:
            self._lifecycle.wait_for(lambda: not self._connections)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.shutdown()


def create_server(policy, *, host="0.0.0.0", port=8000, ping_interval=120, ping_timeout=600):
    return InferenceServer(policy, host=host, port=port, ping_interval=ping_interval, ping_timeout=ping_timeout)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/server/causal_cosmos3_server.yaml")
    p.add_argument("--checkpoint", required=True, help="VeOmni DCP RUN/checkpoints/global_step_N directory")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model-config", help="Explicit trained config.json override")
    p.add_argument("--device")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--attention-backend", choices=("dense", "grouped", "npu_tnd"))
    p.add_argument("--statistics")
    p.add_argument("--adapter-config", help="JSON with canonical unified55 masks and optional arm DOFs")
    p.add_argument("--fps", type=float, help="Training-aligned action/control FPS")
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--max-blocks",
        type=int,
        help="Maximum blocks in the sliding window; match training candidates.max_blocks",
    )
    p.add_argument(
        "--receding-horizon",
        type=int,
        help="Executed action steps per inference call (1..actions_per_block); default actions_per_block",
    )
    p.add_argument(
        "--resolution",
        choices=("256", "480"),
        help="Input resolution bucket matching training ('256' or '480'); overrides source.resolution",
    )
    p.add_argument(
        "--shift",
        type=float,
        help="Positive UniPC flow-matching timestep shift; overrides sampling.shift",
    )
    p.add_argument("--seed", type=int)
    return p


def main():
    args = parser().parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Inference serving requires one process; launch with python, not multi-rank torchrun")
    logging.basicConfig(level=logging.INFO)
    config_path = Path(args.config).expanduser().resolve()
    logger.info("Inference configuration: %s", config_path)
    config = yaml.safe_load(config_path.read_text())
    if config.get("task", "policy") != "policy":
        raise ValueError("This server supports Policy inference")
    sampling = config.setdefault("sampling", {})
    if sampling.get("kv_cache", False) or sampling.get("observation_mode", "window") != "window":
        raise ValueError("This server uses sliding-window VAE re-encoding with non-KV Transformer inference")
    max_blocks = args.max_blocks if args.max_blocks is not None else config.get("max_blocks", 4)
    if type(max_blocks) is not int or max_blocks < 1:
        raise ValueError("max_blocks must be a positive integer matching the training window")
    receding_horizon = args.receding_horizon if args.receding_horizon is not None else config.get("receding_horizon")
    if receding_horizon is not None:
        if type(receding_horizon) is not int or receding_horizon < 1:
            raise ValueError("receding_horizon must be a positive integer")
        actions_per_block = config.get("geometry", {}).get("actions_per_block")
        if type(actions_per_block) is int and receding_horizon > actions_per_block:
            raise ValueError(f"receding_horizon must be in [1, {actions_per_block}]")
    for name in ("device", "dtype", "attention_backend", "statistics", "fps", "model_config"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    if args.resolution is not None:
        config.setdefault("source", {})["resolution"] = args.resolution
    if args.shift is not None:
        if not math.isfinite(args.shift) or args.shift <= 0:
            raise ValueError("shift must be finite and positive")
        config.setdefault("sampling", {})["shift"] = args.shift
    for name in ("steps", "seed"):
        value = getattr(args, name)
        if value is not None:
            if name == "steps" and value < 1:
                raise ValueError(f"{name} must be positive")
            config.setdefault("sampling", {})[name] = value
    if args.adapter_config:
        import json

        config["adapter"] = json.loads(Path(args.adapter_config).read_text())
    fps = config.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"{config_path}: fps must be a finite positive action/control rate. "
            "Set fps in this YAML or pass --fps matching the training-aligned action/control rate."
        )
    logger.info(
        "Inference fps=%s, max_blocks=%s, receding_horizon=%s, resolution=%s, shift=%s, "
        "sliding-window VAE, non-KV Transformer",
        fps,
        max_blocks,
        receding_horizon if receding_horizon is not None else "default",
        config.get("source", {}).get("resolution", "256"),
        config.get("sampling", {}).get("shift", 1.0),
    )
    import torch

    if str(config["device"]).split(":")[0] == "npu":
        import torch_npu  # noqa: F401

    device = torch.device(config["device"])
    if device.type != "cpu":
        torch.get_device_module(device).set_device(device)
    from tasks.client_server.server.session import CausalInferenceSession
    from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline

    pipe = CausalCosmos3Pipeline.from_pretrained(args.checkpoint, config)
    session = CausalInferenceSession(pipe, fps=fps, max_blocks=max_blocks, receding_horizon=receding_horizon)
    with create_server(session, host=args.host, port=args.port) as server:
        logger.info("Causal inference listening on ws://%s:%s", args.host, server.socket.getsockname()[1])
        server.serve_forever()


if __name__ == "__main__":
    main()
