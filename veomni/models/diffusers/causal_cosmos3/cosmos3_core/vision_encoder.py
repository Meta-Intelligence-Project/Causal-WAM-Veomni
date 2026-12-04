# SPDX-License-Identifier: OpenMDW-1.1
"""Cosmos3-Edge's frozen SigLIP2 and spatial patch projector."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import Siglip2VisionConfig, Siglip2VisionModel


class EdgeVisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = Siglip2VisionConfig(**config["vision_config"], vision_use_head=False)
        vision._attn_implementation = "eager"
        self.visual = Siglip2VisionModel(vision)
        proj = config["projector_config"]
        self.merge = proj["spatial_merge_size"]
        width = proj["input_hidden_size"]
        merged_width = width * self.merge**2
        intermediate = proj["merger_intermediate_size"]
        self.projector = nn.Sequential()
        self.projector.add_module("norm", nn.LayerNorm(width, eps=1e-6))
        self.projector.add_module("flatten", nn.Flatten(start_dim=1))
        self.projector.add_module("linear_fc1", nn.Linear(merged_width, intermediate))
        self.projector.add_module("act", nn.GELU())
        self.projector.add_module("linear_fc2", nn.Linear(intermediate, proj["out_hidden_size"]))

    @classmethod
    def from_checkpoint(cls, root, device, dtype):
        root = Path(root)
        config = json.loads((root / "config.json").read_text())
        if config["model_type"] != "cosmos3_edge" or config["projector_config"].get("use_postshuffle_norm"):
            raise ValueError("Expected a Cosmos3-Edge checkpoint with pre-shuffle projector normalization")
        with torch.device("meta"):
            encoder = cls(config)
        state = load_file(str(root / "vision_encoder/model.safetensors"))
        encoder.load_state_dict({key.removeprefix("model."): value for key, value in state.items()}, assign=True)
        return encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)

    @torch.no_grad()
    def encode_pack(self, samples):
        """Encode optional images separately; copy metadata and replace pixels with features."""
        encoded = []
        for sample in samples:
            output = dict(sample)
            pixels = output.pop("und_pixels", None)
            if pixels is not None:
                device = next(self.parameters()).device
                output["und_image_features"] = self(pixels.to(device), output["und_grid"])
            encoded.append(output)
        return encoded

    def forward(self, pixels, grid):
        h, w = grid  # UND token grid after spatial merge
        m = self.merge
        shapes = torch.tensor([[h * m, w * m]], device="cpu")
        # Edge processor groups patches by merge block. SigLIP2 position embeddings use raster order.
        pixels = pixels.reshape(h, w, m, m, pixels.shape[-1]).permute(0, 2, 1, 3, 4).reshape(h * w * m * m, -1)
        patches = self.visual(pixels.unsqueeze(0), pixel_attention_mask=None, spatial_shapes=shapes).last_hidden_state
        patches = patches.reshape(h, m, w, m, -1).permute(0, 2, 1, 3, 4)
        return self.projector(patches.reshape(h * w, m * m, -1))
