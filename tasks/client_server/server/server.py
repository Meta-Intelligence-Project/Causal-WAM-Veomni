# SPDX-License-Identifier: OpenMDW-1.1
"""Serve segmented Policy inference to one unified55 client."""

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

    def __init__(self, policy, *, host, port):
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


def create_server(policy, *, host="0.0.0.0", port=8000):
    return InferenceServer(policy, host=host, port=port)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/server/causal_cosmos3_server.yaml")
    p.add_argument("--checkpoint", required=True, help="VeOmni DCP step directory or local HF weights directory")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--model-config", help="Explicit trained config.json override")
    p.add_argument("--device")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--attention-backend", choices=("dense", "grouped", "npu_tnd"))
    p.add_argument("--statistics")
    p.add_argument("--adapter-config", help="JSON with canonical unified55 masks and optional arm DOFs")
    p.add_argument("--fps", type=float, help="Training-aligned action/control FPS")
    p.add_argument("--steps", type=int, help="UniPC steps; overrides both stage step counts in IDM")
    p.add_argument("--max-blocks", type=int, help="Blocks per segment; match training candidates.max_blocks")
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
    if config.get("task", "policy") not in ("policy", "inverse_dynamics"):
        raise ValueError("This server supports policy or inverse_dynamics inference")
    sampling = config.setdefault("sampling", {})
    if sampling.get("kv_cache", False) or sampling.get("observation_mode", "streaming") != "streaming":
        raise ValueError("This server uses streaming VAE with non-KV Transformer inference")
    max_blocks = args.max_blocks if args.max_blocks is not None else config.get("max_blocks", 4)
    if type(max_blocks) is not int or max_blocks < 1:
        raise ValueError("max_blocks must be a positive integer matching the training window")
    for name in ("device", "dtype", "attention_backend", "statistics", "fps", "model_config"):
        if getattr(args, name) is not None:
            config[name] = getattr(args, name)
    for name in ("steps", "seed"):
        value = getattr(args, name)
        if value is not None:
            if name == "steps" and value < 1:
                raise ValueError(f"{name} must be positive")
            config.setdefault("sampling", {})[name] = value
            if name == "steps" and config.get("task") == "inverse_dynamics":
                for stage in ("video", "action"):
                    sampling.setdefault(stage, {})["steps"] = value
    if args.adapter_config:
        import json

        config["adapter"] = json.loads(Path(args.adapter_config).read_text())
    fps = config.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(
            f"{config_path}: fps must be a finite positive action/control rate. "
            "Set fps in this YAML or pass --fps matching the training-aligned action/control rate."
        )
    logger.info("Inference fps=%s, max_blocks=%s, streaming VAE, non-KV Transformer", fps, max_blocks)
    import torch

    if str(config["device"]).split(":")[0] == "npu":
        import torch_npu  # noqa: F401

    device = torch.device(config["device"])
    if device.type != "cpu":
        torch.get_device_module(device).set_device(device)
    from tasks.client_server.server.session import CausalInferenceSession
    from veomni.models.diffusers.causal_cosmos3.inference import CausalCosmos3Pipeline

    pipe = CausalCosmos3Pipeline.from_pretrained(args.checkpoint, config)
    session = CausalInferenceSession(pipe, fps=fps, max_blocks=max_blocks)
    with create_server(session, host=args.host, port=args.port) as server:
        logger.info("Causal inference listening on ws://%s:%s", args.host, server.socket.getsockname()[1])
        server.serve_forever()


if __name__ == "__main__":
    main()
