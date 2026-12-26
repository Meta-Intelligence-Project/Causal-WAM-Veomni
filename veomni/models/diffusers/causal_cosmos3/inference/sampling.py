# SPDX-License-Identifier: OpenMDW-1.1
"""Single-block cached Policy and IDM denoising."""

import hashlib
import math

import torch
from tqdm import tqdm

from ..cosmos3_core.fixed_step import FixedStepSampler
from ..cosmos3_core.inference_graph import PolicyGraph
from ..cosmos3_core.unipc import FlowUniPCMultistepScheduler


def noise_seed(seed, start_frame, stream):
    key = f"cosmos3-latent-start-v2:{seed}:{start_frame}:{stream}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16) % 2**63


def sample_block(
    caches,
    tables_by_branch,
    *,
    predict,
    start_frame,
    state,
    state_mask,
    action_mask,
    steps,
    shift,
    guidance,
    guidance_interval,
    normalize_cfg,
    fixed_step_sampler_config,
    seed,
    policy_graphs=None,
):
    if steps < 1 or not all(math.isfinite(x) and x > 0 for x in (shift, guidance)):
        raise ValueError("steps, shift and guidance must be finite and positive")
    if guidance_interval is not None and (
        len(guidance_interval) != 2
        or not all(math.isfinite(t) for t in guidance_interval)
        or not 0 <= guidance_interval[0] < guidance_interval[1]
    ):
        raise ValueError("guidance_interval requires finite nonnegative ordered bounds")
    if predict not in ("video_action", "video", "action"):
        raise ValueError(f"Unknown prediction stage {predict!r}")
    if set(caches) != ({"cond"} if guidance == 1 else {"cond", "uncond"}) or tables_by_branch.keys() != caches.keys():
        raise RuntimeError("Incomplete CFG branches")
    branch = caches["cond"]
    device = branch.device
    if any(not c.frame_ids or c.frame_ids[-1] != start_frame - 1 for c in caches.values()):
        raise RuntimeError("Prediction requires current observed history on every branch")

    if predict == "action" and not all(cache.has_temporary_video(start_frame) for cache in caches.values()):
        raise RuntimeError("Action prediction requires current temporary video on every branch")

    graphs = {}
    if predict == "video_action" and policy_graphs is not None:
        for name, cache in caches.items():
            graphs[name] = PolicyGraph.bind(policy_graphs, name, cache, tables_by_branch[name])

    seeds = {}

    def generator(name):
        stream = f"{predict}/sampler" if name == "sampler" else name
        if predict == "action":
            stream = f"idm-action-stage/{stream}"
        seeds[name] = noise_seed(seed, start_frame, stream)
        return torch.Generator(device=device).manual_seed(seeds[name])

    parts = []
    video_size = 0
    channels, height, width = branch.frame_shape
    shape = (channels, branch.block_size, height, width)
    if predict != "action":
        video = torch.randn(shape, generator=generator("video"), device=device, dtype=torch.float32)
        video_size = video.numel()
        parts.append(video.flatten())
    if predict != "video":
        action_shape = (branch.actions_per_block, action_mask.numel())
        action = torch.randn(action_shape, generator=generator("action"), device=device, dtype=torch.float32)
        parts.append(action[:, action_mask].flatten())
    latent = torch.cat(parts)

    def unpack(current):
        video = current[:video_size].reshape(shape) if video_size else None
        action = None
        if predict != "video":
            action = current.new_zeros(action_shape)
            action[:, action_mask] = current[video_size:].reshape(branch.actions_per_block, -1)
        return video, action

    def velocity(name, video, action, timestep):
        cache = caches[name]
        if predict == "action":
            output = cache.predict_action(
                action, timestep, state=state, state_mask=state_mask, start_frame=start_frame, action_mask=action_mask
            )
            return output[:, action_mask].flatten().float()
        tables = tables_by_branch[name]
        if predict == "video":
            return cache.predict_video(video, timestep, tables=tables).flatten().float()
        pred_video, pred_action = cache.predict_video_action(
            video,
            action,
            timestep,
            state=state,
            action_mask=action_mask,
            state_mask=state_mask,
            tables=tables,
            graph=graphs.get(name),
        )
        return torch.cat((pred_video.flatten(), pred_action[:, action_mask].flatten())).float()

    step_options = {}
    if fixed_step_sampler_config is None:
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    else:
        scheduler = FixedStepSampler(**fixed_step_sampler_config)
        step_options["generator"] = generator("sampler")
    scheduler.set_timesteps(steps, device=device, shift=shift)
    # Frame 0 is the initial observation. Block numbers stay absolute across window resets.
    block_number = (start_frame - 1) // branch.block_size + 1
    desc = f"Denoising block {block_number} ({predict})"
    for timestep in tqdm(scheduler.timesteps, desc=desc, unit="step", dynamic_ncols=True):
        video, action = unpack(latent)
        update = velocity("cond", video, action, timestep)
        if guidance != 1 and (
            guidance_interval is None or guidance_interval[0] < float(timestep) < guidance_interval[1]
        ):
            uncond = velocity("uncond", video, action, timestep)
            guided = uncond + guidance * (update - uncond)
            if normalize_cfg:
                guided *= (torch.norm(update) / (torch.norm(guided) + 1e-8)).clamp(0, 1)
            update = guided
        latent = (
            scheduler.step(update, timestep, latent.unsqueeze(0), return_dict=False, **step_options)[0]
            .squeeze(0)
            .float()
        )
        if not torch.isfinite(latent).all():
            raise ValueError("Nonfinite sampling state")
    video, action = unpack(latent)
    return video, action, seeds
