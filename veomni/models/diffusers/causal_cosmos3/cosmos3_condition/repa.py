# SPDX-License-Identifier: OpenMDW-1.1
"""Frozen DINOv3 patch targets for Cosmos3 policy post-training."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DINOv3ViTModel


class DinoRepaTeacher(nn.Module):
    """Encode the same uint8 RGB frames as the VAE, without mixing cameras in ViT attention."""

    def __init__(self, path, *, device, dtype, batch_size):
        super().__init__()
        self.batch_size = batch_size
        self.encoder = DINOv3ViTModel.from_pretrained(
            path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
        ).to(device)
        self.prefix = 1 + self.encoder.config.num_register_tokens
        for name, values in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
            self.register_buffer(
                name, torch.tensor(values, device=device, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
            )
        self.requires_grad_(False).eval()

    def _encode_views(self, images):
        """Encode the three cameras as independent 224×224 images in one batch."""
        height = images.shape[-2]
        head, wrists = images.split([height * 2 // 3, height // 3], dim=2)
        views = [
            F.interpolate(view.float() / 255, size=(224, 224), mode="bilinear", align_corners=False)
            for view in (head, *wrists.chunk(2, dim=3))
        ]
        features = []
        for batch in torch.cat(views).split(self.batch_size):
            pixels = (batch - self.mean) / self.std
            hidden = self.encoder(pixel_values=pixels.to(self.encoder.dtype)).last_hidden_state[:, self.prefix :]
            features.append(hidden.transpose(1, 2).reshape(len(batch), -1, 14, 14))
        return torch.cat(features).chunk(3)

    @torch.no_grad()
    def forward(self, sample):
        """Return [future latents, spatial tokens, D] and a valid-group mask."""
        video = sample["video"]
        height, width = video.shape[-2:]
        # First frame is a standalone condition latent. The rest form consecutive groups of four.
        valid = sample["video_valid_steps"][1:].to(device=self.mean.device).reshape(-1, 4)
        images = video[:, 1:].transpose(0, 1).to(device=self.mean.device)
        if self.encoder.training:
            self.encoder.eval()
        head, left, right = self._encode_views(images)
        # Match the VAE + DiT stride of 32 in the original camera canvas.
        wrist_h, wrist_w = (
            (height // 3) // 32,
            (width // 2) // 32,
        )  # 计算腕部的宽和高，因为Tshape，整张图片是腕部高度3倍，宽度2倍
        top = F.adaptive_avg_pool2d(head.float(), (2 * wrist_h, 2 * wrist_w))
        bottom = torch.cat([F.adaptive_avg_pool2d(view.float(), (wrist_h, wrist_w)) for view in (left, right)], dim=3)
        grid = torch.cat([top, bottom], dim=2).permute(0, 2, 3, 1)
        # Flatten row-major within each timestep, exactly as patchify_video does.
        groups = grid.flatten(1, 2).unflatten(0, (-1, 4))
        pooled = groups.masked_fill(~valid[:, :, None, None], 0).sum(1) / valid.sum(1).clamp_min(1)[:, None, None]
        return pooled.to(self.encoder.dtype), valid.any(1)
