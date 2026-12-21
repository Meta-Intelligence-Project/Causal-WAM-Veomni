# SPDX-License-Identifier: OpenMDW-1.1
"""Step-level diagnostics for fixed weighted Cosmos3 packs."""

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor


def replay_metrics(records, dataset, parallel):
    """Reduce raw sums and counts before division. Records are detached FP32 losses."""
    names = dataset.names
    indexes = {name: i for i, name in enumerate(names)}
    sums = records[0][1].new_zeros((len(names), 4))
    for sources, video, action in records:
        rows = [indexes[s] for s in sources]
        for offset, values, ids in ((0, video, rows), (2, action, [i for i in rows if dataset.policy[i]])):
            if values is None:
                continue
            # Small packs. Avoid accelerator scatter atomics and per-item host synchronizations.
            for i, value in zip(ids, values.unbind(), strict=True):
                sums[i, offset] += value
                sums[i, offset + 1] += 1
    if parallel.dp_size > 1:
        dist.all_reduce(sums, group=parallel.dp_group)
    sums = sums.cpu()
    total = float(sums[:, 1].sum())
    metrics = {}

    def losses(prefix, row):
        v, n, a, m = row.tolist()
        if n:
            metrics[prefix + "video_loss"] = v / n
        if m:
            metrics[prefix + "action_loss"] = a / m

    for name, row in zip(names, sums, strict=True):
        prefix = f"source/{name}/"
        losses(prefix, row)
        metrics[prefix + "sample_count"] = int(row[1])
        metrics[prefix + "sample_fraction"] = float(row[1]) / total
    for tag, mask in (("policy", dataset.policy), ("video", ~dataset.policy)):
        losses(f"objective/{tag}/", sums[torch.from_numpy(mask)].sum(0))
    return metrics


@torch.no_grad()
def expert_norms(model, parallel):
    """Pre-clip L2 norms. Correct for replicated gradients in hybrid FSDP."""
    groups = {}
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        if "action" in name or "state_" in name:
            group = "action_expert"
        elif any(
            key in name
            for key in (
                "moe_gen",
                "add_q_proj",
                "add_k_proj",
                "add_v_proj",
                "to_add_out",
                "norm_added_",
                "k_norm_und_for_gen",
                "time_embedder",
                "proj_in",
                "proj_out",
            )
        ):
            group = "video_expert"
        else:
            group = "text_reasoner"
        shards = 1
        if isinstance(grad, DTensor):
            for dim, placement in enumerate(grad.placements):
                if placement.is_shard():
                    shards *= grad.device_mesh.size(dim)
            grad = grad.to_local()
        groups.setdefault((group, shards), []).append(grad)
    totals = {}
    for (group, shards), grads in groups.items():
        norms = torch.stack(torch._foreach_norm(grads, 2, dtype=torch.float32))
        totals[group] = totals.get(group, 0) + norms.square().sum() * (shards / parallel.dp_size)
    if not totals:
        return {}
    values = torch.stack(list(totals.values()))
    if parallel.dp_size > 1:
        dist.all_reduce(values, group=parallel.dp_group)
    return {f"grad_norm/{key}": v for key, v in zip(totals, values.sqrt().tolist(), strict=True)}
