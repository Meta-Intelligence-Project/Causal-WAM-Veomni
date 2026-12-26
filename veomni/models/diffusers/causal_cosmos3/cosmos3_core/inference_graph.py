# SPDX-License-Identifier: OpenMDW-1.1
"""Fixed-address NPU replay of one Policy Transformer denoising step."""

import copy

import torch

from veomni.utils import logging
from veomni.utils.device import IS_NPU_AVAILABLE

from .inference_cache import LayerKV


logger = logging.get_logger(__name__)


def _prefix(layers, tables):
    for entry in layers:
        yield entry.text_k
        yield entry.text_v
        yield entry.video_k
        yield entry.video_v
    yield from tables


def _capture(video, run):
    if not IS_NPU_AVAILABLE or video.device.type != "npu" or video.dtype != torch.bfloat16:
        raise ValueError("Policy graph replay requires BF16 on Ascend NPU")
    with torch.npu.device(video.device):
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            for _ in range(3):
                reference = run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run()
        graph.replay()
        torch.npu.synchronize()
        if not all(torch.equal(a, b) for a, b in zip(output, reference, strict=True)):
            raise RuntimeError("Policy NPUGraph replay differs from eager denoising")
    return graph, output


class PolicyGraph:
    """One slot per CFG branch and window length, owned by a serial pipeline."""

    @classmethod
    def bind(cls, graphs, name, cache, tables):
        # Re-anchoring can replace every KV tensor without changing any shape.
        # Bind only after all observation updates, once per block, never per step.
        # 按 CFG 分支和历史 latent 数查找图。
        slot = (name, len(cache.frame_ids))
        # 校验每层文本和视频 KV 以及 RoPE 表的形状、精度和设备。
        inputs = tuple((t.shape, t.dtype, t.device) for t in _prefix(cache.layers, tables))
        signature = (cache.model, cache.frame_shape, cache.block_size, cache.actions_per_block, inputs)
        graph = graphs.get(slot)
        # 按需创建图对象，第一次去噪时再录图。
        if graph is None or graph.signature != signature:
            graph = cls(cache.layers, tables, signature)
            graphs[slot] = graph
        else:
            for dst, src in zip(_prefix(graph.layers, graph.tables), _prefix(cache.layers, tables), strict=True):
                dst.copy_(src)
        return graph

    def __init__(self, layers, tables, signature):
        self.signature = signature
        self.layers = [
            LayerKV(e.text_k.clone(), e.text_v.clone(), e.video_k.clone(), e.video_v.clone()) for e in layers
        ]
        self.tables = tuple(t.clone() for t in tables)
        self.graph = None

    def _initialize(self, cache, video, action_state):
        self.video = video.clone()
        self.action_state = action_state.clone()
        # Keep observation updates on the original cache and the default TND path.
        static = copy.copy(cache)
        static.layers = self.layers
        static._sync_attention = True

        def run():
            return static._denoise_tokens(self.video, self.action_state, self.tables)

        self.graph, self.output = _capture(video, run)
        logger.info(
            "Captured Policy NPUGraph for %d text tokens and %d video history tokens",
            len(self.layers[0].text_k),
            len(self.layers[0].video_k),
        )

    def run(self, cache, video, action_state):
        if self.graph is None:
            self._initialize(cache, video, action_state)
        else:
            self.video.copy_(video)
            self.action_state.copy_(action_state)
            self.graph.replay()
        # Both outputs are consumed by the output projections before the next replay.
        return self.output
