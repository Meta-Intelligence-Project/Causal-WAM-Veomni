"""Serve Policy inference to one unified55 client."""

import argparse
import logging
import math
import os
import threading
import time
from pathlib import Path

import yaml

from tasks.client_server.wire import packb, unpackb
from tasks.common.causal_cosmos3_args import add_inference_arguments, apply_cli_overrides, parse_async_infer


logger = logging.getLogger(__name__)


class InferenceServer:
    """Own the listening socket, connected clients and the model session lifetime."""

    def __init__(self, policy, *, host, port):
        # Keep the legacy keyword for callers; the object is a task-neutral session.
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
            ping_interval=20,
            ping_timeout=20,
            close_timeout=5,
        )

    @property
    def socket(self):
        return self._server.socket

    def _handler(self, connection):
        from websockets.exceptions import ConnectionClosed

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
                    try:
                        finalize = getattr(self.session, "finish_prediction_recordings", None)
                        if finalize is not None:
                            finalize()
                    except Exception:
                        logger.exception("Prediction export failed; saved latents remain on disk")
                    finally:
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


def create_server(policy, *, host="0.0.0.0", port=8000):
    return InferenceServer(policy, host=host, port=port)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/server/causal_cosmos3_server_robotwin.yaml")
    p.add_argument(
        "--checkpoint", required=True, help="Native/HF checkpoint directory or DCP global_step_N/model/ckpt"
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--adapter-config", help="JSON with canonical unified55 masks and optional arm DOFs")
    p.add_argument("--task", choices=("policy",), help="Override YAML task (default: policy)")
    p.add_argument(
        "--max-blocks",
        type=int,
        help="Blocks per segment before resetting VAE/KV/RoPE context (match training candidates.max_blocks)",
    )
    add_inference_arguments(p)
    return p


def main():
    args = parser().parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Inference serving requires one process; launch with python, not multi-rank torchrun")
    logging.basicConfig(level=logging.INFO)
    config_path = Path(args.config).expanduser().resolve()
    logger.info("Inference configuration: %s", config_path)
    config = yaml.safe_load(config_path.read_text())
    task = args.task if args.task is not None else config.get("task", "policy")
    if task != "policy":
        raise ValueError("Server task must be policy")
    config["task"] = task
    apply_cli_overrides(config, args)
    async_infer = parse_async_infer(config.get("async_infer", {}))
    if args.adapter_config:
        import json

        config["adapter"] = json.loads(Path(args.adapter_config).read_text())
    fps = config.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"{config_path}: fps must be a finite positive action/control rate. "
            "Set fps in this YAML or pass --fps matching the training-aligned action/control rate. "
            "The launcher reads INFER_CONFIG, which may select an offline inference YAML without fps."
        )
    max_blocks = args.max_blocks if args.max_blocks is not None else config.get("max_blocks")
    if max_blocks is not None and (type(max_blocks) is not int or max_blocks < 1):
        raise ValueError("max_blocks must be None or a positive integer matching training candidates.max_blocks")
    logger.info(
        "Inference fps=%s, task=%s, kv_cache=%s, max_blocks=%s, async_infer=%s",
        fps,
        task,
        config.get("sampling", {}).get("kv_cache", True),
        max_blocks,
        async_infer,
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
    session = CausalInferenceSession(pipe, fps=fps, task=task, max_blocks=max_blocks)
    with create_server(session, host=args.host, port=args.port) as server:
        logger.info("Causal inference listening on ws://%s:%s", args.host, server.socket.getsockname()[1])
        server.serve_forever()


if __name__ == "__main__":
    main()
