# SPDX-License-Identifier: OpenMDW-1.1
"""CloudRobo-WM style RGB augmentation on decoded camera rectangles."""

import math
import random
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as vision


def _shift_hue_(frames, shift):
    """Rotate HSV hue in turns, avoiding a six-sector RGB lookup per pixel."""
    red, green, blue = frames.unbind(1)
    high = red.maximum(green).maximum(blue)
    low = red.minimum(green).minimum(blue)
    chroma = high - low
    span = chroma.clamp_min(1e-8)
    sector = torch.where(
        high == red,
        (green - blue) / span,
        torch.where(high == green, (blue - red) / span + 2, (red - green) / span + 4),
    )
    sector.add_(6 * shift)
    sector.sub_(torch.floor(sector / 6), alpha=6)
    # Each channel peaks at its own sector and falls linearly to zero
    # between one and two sectors away around the hue circle.
    for channel, peak in zip((red, green, blue), (0, 2, 4), strict=True):
        distance = (sector - peak).abs_()
        weight = torch.minimum(distance, 6 - distance).neg_().add_(2).clamp_(0, 1)
        torch.addcmul(low, chroma, weight, out=channel)


@dataclass(frozen=True)
class ImageAugmentation:
    """One gate per video window, independent camera draws, fixed across time."""

    enabled: bool = False
    probability: float = 0.8
    crop_linear_scale: tuple[float, float] = (0.95, 1.0)
    rotation_degrees: tuple[float, float] = (-5.0, 5.0)
    brightness: tuple[float, float] = (0.6, 1.4)
    contrast: tuple[float, float] = (0.6, 1.4)
    saturation: tuple[float, float] = (0.6, 1.4)
    hue_degrees: tuple[float, float] = (-36.0, 36.0)
    gamma: tuple[float, float] = (0.7, 1.4)
    exposure_stops: tuple[float, float] = (-0.5, 0.5)
    red_blue_gain: tuple[float, float] = (0.85, 1.15)
    blur_probability: float = 0.3
    blur_kernel: int = 5
    blur_sigma: tuple[float, float] = (0.1, 2.0)
    noise_sigma: float = 0.03
    adain_probability: float = 0.5
    adain_target_mean: tuple[float, float] = (0.2, 0.8)
    adain_target_std: tuple[float, float] = (0.05, 0.3)
    adain_blend: tuple[float, float] = (0.2, 0.5)
    fft_probability: float = 0.5
    fft_amplitude: tuple[float, float] = (0.5, 1.5)

    def __post_init__(self):
        def finite(x):
            return type(x) in (int, float) and math.isfinite(x)

        if type(self.enabled) is not bool:
            raise ValueError("image_augmentation.enabled must be a boolean")
        if type(self.blur_kernel) is not int or self.blur_kernel < 1 or self.blur_kernel % 2 != 1:
            raise ValueError("image_augmentation.blur_kernel must be a positive odd integer")
        if not finite(self.noise_sigma) or self.noise_sigma < 0:
            raise ValueError("image_augmentation.noise_sigma must be finite and nonnegative")
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if name.endswith("probability") and not (finite(value) and 0 <= value <= 1):
                raise ValueError(f"image_augmentation.{name} must be in [0, 1]")
            if not isinstance(field.default, tuple):
                continue
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 2
                or not all(map(finite, value))
                or value[0] > value[1]
            ):
                raise ValueError(f"image_augmentation.{name} requires an ordered pair of finite numbers")
            lo, hi = value
            if name in ("adain_target_mean", "adain_blend"):
                if lo < 0 or hi > 1:
                    raise ValueError(f"image_augmentation.{name} must be in [0, 1]")
            elif name == "hue_degrees":
                if lo < -180 or hi > 180:
                    raise ValueError("image_augmentation.hue_degrees must be in [-180, 180]")
            elif name not in ("rotation_degrees", "exposure_stops") and lo <= 0:
                raise ValueError(f"image_augmentation.{name} must be positive")
            object.__setattr__(self, name, tuple(value))
        if self.crop_linear_scale[1] > 1:
            raise ValueError("image_augmentation.crop_linear_scale cannot exceed 1")

    def __call__(self, video, cameras):
        if not self.enabled or self.probability == 0 or random.random() >= self.probability:
            return video
        if video.dtype != torch.uint8 or video.ndim != 4 or video.shape[0] != 3:
            raise ValueError("image_augmentation expects RGB uint8 video [3,T,H,W]")
        # Use the worker seed without advancing the Dataset's window/task RNG.
        rng = np.random.default_rng(random.getrandbits(64))
        result = video.clone()
        for index, cam in enumerate(cameras):
            if cam.key is None:
                continue
            region = result[:, :, cam.top : cam.top + cam.height, cam.left : cam.left + cam.width]
            frames = region.transpose(0, 1).to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255)
            valid = None
            # camera_layout always puts the head first, including in ego_view.
            if index == 0:
                frames, valid = self._warp_head(frames, rng)
            self._appearance(frames, rng)
            if valid is not None:
                frames.masked_fill_(~valid, 0)
            region.copy_(frames.mul_(255).round_().transpose(0, 1))
        return result

    def _warp_head(self, frames, rng):
        scale = rng.uniform(*self.crop_linear_scale)
        angle = math.radians(rng.uniform(*self.rotation_degrees))
        if scale == 1 and angle == 0:
            return frames, None
        t, _, h, w = frames.shape
        dx, dy = rng.uniform(-1, 1, size=2) * (1 - scale)
        c, s = scale * math.cos(angle), scale * math.sin(angle)
        # Correct for the aspect ratio in normalized coordinates so rotation
        # stays rigid in pixel coordinates. Crop and rotation share one resampling.
        theta = frames.new_tensor([[c, -s * h / w, dx * (w - 1) / w], [s * w / h, c, dy * (h - 1) / h]])
        grid = F.affine_grid(theta[None], (1, 3, h, w), align_corners=False)
        valid = ((grid >= -1) & (grid < 1)).all(dim=-1)
        return F.grid_sample(frames, grid.expand(t, -1, -1, -1), align_corners=False), valid

    def _appearance(self, frames, rng):
        frames.mul_(rng.uniform(*self.brightness)).clamp_(0, 1)
        contrast = rng.uniform(*self.contrast)
        saturation = rng.uniform(*self.saturation)
        hue = rng.uniform(*self.hue_degrees) / 360
        gamma = rng.uniform(*self.gamma)
        exposure = 2 ** rng.uniform(*self.exposure_stops)
        red, blue = rng.uniform(*self.red_blue_gain, size=2)
        gain = frames.new_tensor([red, 1, blue])[:, None, None]
        blur = rng.random() < self.blur_probability
        sigma = rng.uniform(*self.blur_sigma)
        # Share even the noise pattern across frames, including repeated tail frames.
        noise = torch.from_numpy(rng.standard_normal(frames.shape[1:], dtype=np.float32)).mul_(self.noise_sigma)
        for chunk in frames.split(4):
            if contrast != 1:
                anchor = vision.rgb_to_grayscale(chunk).mean(dim=(1, 2, 3), keepdim=True)
                chunk.lerp_(anchor, 1 - contrast).clamp_(0, 1)
            if saturation != 1:
                chunk.lerp_(vision.rgb_to_grayscale(chunk), 1 - saturation).clamp_(0, 1)
            if hue:
                _shift_hue_(chunk, hue)
            if gamma != 1:
                # Equivalent to x**gamma for positive gamma, including x=0.
                chunk.log_().mul_(gamma).exp_()
            chunk.mul_(exposure).clamp_(0, 1).mul_(gain).clamp_(0, 1)
            if blur:
                chunk.copy_(vision.gaussian_blur(chunk, [self.blur_kernel] * 2, [sigma] * 2))
            chunk.add_(noise).clamp_(0, 1)
        if rng.random() < self.adain_probability:
            target_mean = frames.new_tensor(rng.uniform(*self.adain_target_mean, size=3))[:, None, None]
            target_std = frames.new_tensor(rng.uniform(*self.adain_target_std, size=3))[:, None, None]
            alpha = rng.uniform(*self.adain_blend)
            inv_sqrt_hw = 1.0 / math.sqrt(frames.shape[2] * frames.shape[3])
            for chunk in frames.split(4):
                mean = chunk.mean(dim=(2, 3), keepdim=True)
                chunk.sub_(mean)
                # Compute each frame's spatial std independently to avoid leaking future statistics.
                std = torch.linalg.vector_norm(chunk, dim=(2, 3), keepdim=True).mul_(inv_sqrt_hw)
                # Fuse normalization and the linear blend to avoid a second video buffer.
                scale = target_std / std.clamp_min_(1e-6)
                chunk.mul_(1 - alpha + alpha * scale).add_(mean.lerp(target_mean, alpha)).clamp_(0, 1)
        if rng.random() < self.fft_probability:
            self._jitter_spectrum(frames, rng)

    def _jitter_spectrum(self, frames, rng):
        _, channels, h, w = frames.shape
        gain = torch.from_numpy(rng.uniform(*self.fft_amplitude, size=(channels, h, w // 2 + 1)).astype(np.float32))
        # rfft2 stores both conjugate rows only for DC and (even width) Nyquist columns.
        pairs = (h - 1) // 2
        for column in (0, w // 2) if w % 2 == 0 else (0,):
            gain[:, h - pairs :, column] = gain[:, 1 : pairs + 1, column].flip(1)
        for chunk in frames.split(4):
            spectrum = torch.fft.rfft2(chunk)
            chunk.copy_(torch.fft.irfft2(spectrum.mul_(gain), s=(h, w))).clamp_(0, 1)
