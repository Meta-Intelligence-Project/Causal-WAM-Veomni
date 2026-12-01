# SPDX-License-Identifier: OpenMDW-1.1
"""Direct inference packing: text, clean history, and exactly one current block.

Unlike training packing, history and current video are distinct inputs with
different lengths. No full-window current stream or post-packing pruning exists.
Frame/step offsets refer to the original window, not the compact token offsets.
"""

from dataclasses import dataclass

import torch

from . import mrope
from .attention import CausalLayout
from .packing import SampleSpans
from .patching import patchify_video


@dataclass(frozen=True)
class ActionBlock:
    """Action geometry, current state and optional FDM condition; absent for pure video."""

    num_steps: int  # current-block action steps; width comes from action_mask
    state: torch.Tensor  # [1, state_dim]
    action_mask: torch.Tensor  # [action_dim]
    state_mask: torch.Tensor  # [state_dim]
    fps: float
    start_step: int  # original zero-based action step, before compaction
    state_frame: int  # original video latent index of the state anchor
    action_condition: torch.Tensor | None = None  # [num_steps, action_dim], FDM only


@dataclass(frozen=True)
class InferenceBlock:
    """Known context and current-block dimensions, without dummy target tensors.

    ``history_video`` includes the independent first latent. IDM supplies a
    ``video_condition``; FDM supplies ``action.action_condition``. Policy and
    pure video require no target values. ``mode`` determines fixed modalities.
    ``history_frames`` is the attention history budget, measured in latents.
    """

    mode: str  # policy / inverse_dynamics / forward_dynamics / video
    text_ids: torch.Tensor
    history_video: torch.Tensor  # [C, 1 + index * block_size, H, W]
    video_shape: tuple[int, int, int, int]  # [C, current_frames, H, W]
    index: int
    block_size: int
    history_frames: int
    video_fps: float
    video_condition: torch.Tensor | None = None  # current block, IDM only
    action: ActionBlock | None = None

    @property
    def start_frame(self):
        return 1 + self.index * self.block_size


def pack_inference_inputs(
    block: InferenceBlock,
    current_video: torch.Tensor,
    current_action: torch.Tensor | None = None,
    *,
    timestep: torch.Tensor,
    patch_size=2,
    base_fps=24.0,
    temporal_compression=4,
    temporal_modality_margin=15000,
):
    """Build [Text | Clean history | Current video | optional Action | State].

    Return model inputs and output spans. No training targets/loss masks are
    built. Fixed values are restored here and their timesteps are zero. RoPE
    coordinates retain the original frame/action indexes and FP32 arithmetic.
    """
    history = block.history_video
    device = history.device
    video_frames = block.video_shape[1]
    video_is_condition = block.mode == "inverse_dynamics"
    if video_is_condition:
        current_video = block.video_condition
    history_tokens = patchify_video(history, patch_size)
    video_tokens = patchify_video(current_video, patch_size)
    patches = video_tokens.shape[0] // video_frames
    video_times = torch.zeros(video_frames, dtype=torch.float32, device=device)
    if not video_is_condition:
        video_times = timestep.to(device).reshape(1).expand(video_frames)
    # 组织输入的dict
    inputs = dict(
        input_ids=block.text_ids.to(device),
        video_tokens=torch.cat((history_tokens, video_tokens)),
        video_timesteps=torch.cat(
            (
                torch.zeros(len(history_tokens), dtype=torch.float32, device=device),
                video_times.repeat_interleave(patches),
            )
        ),
    )

    blocks, roles, modalities, frames = [], [], [], []

    # 用来给block中的token增加标记位的函数
    def register(modality, block_ids, token_roles, frame_ids=None):
        start = len(blocks)
        blocks.extend(block_ids)
        roles.extend(token_roles)
        modalities.extend([modality] * len(block_ids))
        frames.extend([-1] * len(block_ids) if frame_ids is None else frame_ids)
        return slice(start, len(blocks))

    # 每个类别标号 文本 0 视频 1 action 2 state 3
    # 这里要区别，span是表示每个类别在什么位置[index]，roles表示每个位置是什么角色[待生成，条件]
    text_span = register(0, [-1] * len(block.text_ids), [-1] * len(block.text_ids))
    history_frames = [f for f in range(block.start_frame) for _ in range(patches)]
    clean_span = register(
        1, [(f - 1) // block.block_size for f in history_frames], [0] * len(history_frames), history_frames
    )
    current_frames = [f for f in range(block.start_frame, block.start_frame + video_frames) for _ in range(patches)]
    current_roles = [2 if video_is_condition else 1] * (video_frames * patches)
    current_span = register(1, [block.index] * len(current_frames), current_roles, current_frames)
    action_span = state_span = slice(len(blocks), len(blocks))

    # Use the same coordinate primitive as training, with original index offsets.
    with torch.device("cpu"):
        text_positions, text_end = mrope.get_3d_mrope_ids_text_tokens(len(block.text_ids), 0, use_float_positions=True)
        offset = text_end + temporal_modality_margin
        grid_h, grid_w = ((d + patch_size - 1) // patch_size for d in block.video_shape[2:])

        def video_positions(count, start):
            return mrope.get_3d_mrope_ids_vae_tokens(
                count,
                grid_h,
                grid_w,
                offset,
                fps=block.video_fps,
                base_fps=base_fps,
                temporal_compression_factor=temporal_compression,
                actual_temporal_compression_factor=temporal_compression,
                start_frame_offset=start,
            )[0]

        positions = [
            text_positions,
            video_positions(block.start_frame, 0),
            video_positions(video_frames, block.start_frame),
        ]
        if block.action is not None:
            action = block.action
            action_is_condition = block.mode == "forward_dynamics"
            if action_is_condition:
                current_action = action.action_condition
            action_mask = action.action_mask.to(device).expand(action.num_steps, -1)
            action_times = torch.zeros(action.num_steps, dtype=torch.float32, device=device)
            if not action_is_condition:
                action_times = timestep.to(device).reshape(1).expand(action.num_steps)
            inputs.update(
                action_tokens=current_action.to(device).masked_fill(~action_mask, 0),
                action_timesteps=action_times,
                action_mask=action_mask,
                state_tokens=action.state.to(device),
                state_mask=action.state_mask.to(device).expand_as(action.state),
            )
            action_span = register(
                2,
                [block.index] * action.num_steps,
                [2 if action_is_condition else 1] * action.num_steps,
            )
            state_span = register(3, [block.index], [3])
            positions.append(
                mrope.get_3d_mrope_ids_vae_tokens(
                    action.num_steps,
                    1,
                    1,
                    offset,
                    fps=action.fps,
                    base_fps=base_fps,
                    temporal_compression_factor=1,
                    base_temporal_compression_factor=temporal_compression,
                    start_frame_offset=action.start_step + 1,
                )[0]
            )
            state_positions = torch.zeros(3, 1, dtype=torch.float32)
            state_positions[0, 0] = video_positions(1, action.state_frame)[0, 0]
            positions.append(state_positions)

    inputs.update(
        position_ids=torch.cat(positions, dim=1).to(device),
        layout=CausalLayout(
            sample_ids=(0,) * len(blocks),
            block_ids=tuple(blocks),
            roles=tuple(roles),
            modalities=tuple(modalities),
            history_blocks=(block.history_frames,),
            frame_ids=tuple(frames),
            block_sizes=(block.block_size,),
        ),
    )
    spans = SampleSpans(
        text_span,
        clean_span,
        current_span,
        action_span,
        state_span,
        slice(len(history_tokens), len(history_tokens) + len(video_tokens)),
        None if block.action is None else slice(0, block.action.num_steps),
    )
    return inputs, spans
