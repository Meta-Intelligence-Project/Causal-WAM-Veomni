# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3 dense MoT layers with original safetensors parameter names."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from veomni.ops import VeomniOp
from veomni.ops.config import resolve_op_impl
from veomni.utils import logging

from ..cosmos3_transformer.configuration_cosmos3_transformer import ExpertMode
from .attention import generation_attention, understanding_attention


logger = logging.get_logger(__name__)


class RMSNorm(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = config.rms_norm_eps
        self.scale_in_fp32 = config.norm_scale_in_fp32
        self.op = VeomniOp("rms_norm", "standard", resolve_op_impl("rms_norm_implementation"))

    def forward(self, x):
        # Nemotron scales before casting; Qwen casts before scaling.
        if self.scale_in_fp32 and self.op.impl != "torch_npu":
            return self.op(x.float(), self.weight.float(), eps=self.eps).to(x.dtype)
        return self.op(x, self.weight, eps=self.eps)


class MLP(nn.Module):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__()
        hidden_size = config.hidden_size if hidden_size is None else hidden_size
        intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False) if config.hidden_act == "silu" else None

    def forward(self, x):
        up = self.up_proj(x)
        return self.down_proj(F.relu(up).square() if self.gate_proj is None else F.silu(self.gate_proj(x)) * up)


class TimeEmbedder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear_1 = nn.Linear(256, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, times):
        freqs = torch.exp(-math.log(10000) * torch.arange(128, device=times.device, dtype=torch.float32) / 128)
        phases = times.float()[:, None] * freqs[None, :]
        embedding = torch.cat((phases.cos(), phases.sin()), dim=-1)
        # Match the source's FP32 autocast scope, casting only the MLP output.
        if embedding.device.type in ("cuda", "npu"):
            with torch.autocast(device_type=embedding.device.type, dtype=torch.float32):
                output = self.linear_2(F.silu(self.linear_1(embedding)))
            return output.to(self.linear_1.weight.dtype)
        else:
            # CPU autocast does not support FP32; retain its homogeneous Linear path.
            logger.warning(
                "TimeEmbedder entered the Linear fallback on device=%s with weight dtype=%s.",
                embedding.device,
                self.linear_1.weight.dtype,
            )
            embedding = embedding.to(self.linear_1.weight.dtype)
            return self.linear_2(F.silu(self.linear_1(embedding)))


class DomainLinear(nn.Module):
    """Checkpoint stores input-major matrices flattened into domain embeddings."""

    def __init__(self, input_size, output_size, num_domains):
        super().__init__()
        self.input_size, self.output_size = input_size, output_size
        self.fc = nn.Embedding(num_domains, input_size * output_size)
        self.bias = nn.Embedding(num_domains, output_size)

    def forward(self, x, domains):
        weights = self.fc(domains).view(-1, self.input_size, self.output_size)
        return torch.bmm(x[:, None, :], weights).squeeze(1) + self.bias(domains)


def rotary_tables(position_ids, config, dtype):
    # 提前降精度会合并大偏移下的相邻时间坐标，后续 .float() 无法恢复，必须直接报错。
    if position_ids.dtype in (torch.float16, torch.bfloat16):
        raise ValueError("position_ids must retain float32 precision before RoPE; FP16/BF16 coordinates are invalid")
    # All three variants use interleaved temporal/height/width frequencies.
    inv_freq = 1.0 / config.rope_theta ** (
        torch.arange(0, config.head_dim, 2, device=position_ids.device, dtype=torch.float32) / config.head_dim
    )
    freqs = position_ids.float()[:, :, None] * inv_freq[None, None, :]
    mixed = freqs[0].clone()
    for axis in (1, 2):
        section = slice(axis, config.mrope_section[axis] * 3, 3)
        mixed[..., section] = freqs[axis, ..., section]
    mixed = torch.cat((mixed, mixed), dim=-1)
    return mixed.cos().to(dtype), mixed.sin().to(dtype)


class Cosmos3Attention(nn.Module):
    def __init__(self, config, expert_mode: ExpertMode = ExpertMode.SHARED_ACTION):
        super().__init__()
        h, d = config.hidden_size, config.head_dim
        self.num_heads, self.num_kv_heads, self.head_dim = config.num_attention_heads, config.num_key_value_heads, d
        q, kv = self.num_heads * d, self.num_kv_heads * d
        self.to_q = nn.Linear(h, q, bias=config.attention_bias)
        self.to_k = nn.Linear(h, kv, bias=config.attention_bias)
        self.to_v = nn.Linear(h, kv, bias=config.attention_bias)
        self.to_out = nn.Linear(q, h, bias=config.attention_bias)
        self.add_q_proj = nn.Linear(h, q, bias=config.attention_bias)
        self.add_k_proj = nn.Linear(h, kv, bias=config.attention_bias)
        self.add_v_proj = nn.Linear(h, kv, bias=config.attention_bias)
        self.to_add_out = nn.Linear(q, h, bias=config.attention_bias)
        self.norm_q = RMSNorm(d, config) if config.qk_norm_for_text else nn.Identity()
        self.norm_k = RMSNorm(d, config) if config.qk_norm_for_text else nn.Identity()
        self.norm_added_q, self.norm_added_k = RMSNorm(d, config), RMSNorm(d, config)
        self.k_norm_und_for_gen = RMSNorm(d, config) if config.use_und_k_norm_for_gen else None
        self.expert_mode = expert_mode
        if expert_mode is ExpertMode.JOINT_ACTION:
            action_hidden_size = config.action_hidden_size
            self.action_num_heads = config.action_num_attention_heads
            qa = self.action_num_heads * d
            self.action_q_proj = nn.Linear(action_hidden_size, qa, bias=config.attention_bias)
            self.action_k_proj = nn.Linear(action_hidden_size, kv, bias=config.attention_bias)
            self.action_v_proj = nn.Linear(action_hidden_size, kv, bias=config.attention_bias)
            self.to_action_out = nn.Linear(qa, action_hidden_size, bias=config.attention_bias)
            self.norm_action_q, self.norm_action_k = RMSNorm(d, config), RMSNorm(d, config)
        self.rope = VeomniOp("rope", "partial", resolve_op_impl("rotary_pos_emb_implementation"))

    def apply_rope(self, query, key, cos, sin):
        # The Ascend fused operator consumes [B,T,H,D], including packed inputs.
        query, key = self.rope(
            query.unsqueeze(0), key.unsqueeze(0), cos.unsqueeze(0), sin.unsqueeze(0), unsqueeze_dim=2
        )
        return query.squeeze(0), key.squeeze(0)

    def project_text(self, und, tables):
        """Return UND Q/K/V and the separately normalized text K read by GEN."""
        cu, su = tables
        qu = self.norm_q(self.to_q(und).view(-1, self.num_heads, self.head_dim))
        raw_ku = self.to_k(und).view(-1, self.num_kv_heads, self.head_dim)
        ku = self.norm_k(raw_ku)
        vu = self.to_v(und).view(-1, self.num_kv_heads, self.head_dim)
        qu, ku = self.apply_rope(qu, ku, cu, su)
        cross_ku = ku
        if self.k_norm_und_for_gen is not None:
            cross_ku = self.k_norm_und_for_gen(raw_ku)
            _, cross_ku = self.apply_rope(cross_ku, cross_ku, cu, su)
        return qu, ku, vu, cross_ku

    def project_generation(self, gen, tables):
        """Project current GEN rows with the same norm/RoPE path as full forward."""
        cg, sg = tables
        qg = self.norm_added_q(self.add_q_proj(gen).view(-1, self.num_heads, self.head_dim))
        kg = self.norm_added_k(self.add_k_proj(gen).view(-1, self.num_kv_heads, self.head_dim))
        vg = self.add_v_proj(gen).view(-1, self.num_kv_heads, self.head_dim)
        qg, kg = self.apply_rope(qg, kg, cg, sg)
        return qg, kg, vg

    def project_action(self, act, tables):
        """Action queries may have fewer heads than video, with the same KV geometry."""
        qa = self.norm_action_q(self.action_q_proj(act).view(-1, self.action_num_heads, self.head_dim))
        ka = self.norm_action_k(self.action_k_proj(act).view(-1, self.num_kv_heads, self.head_dim))
        va = self.action_v_proj(act).view(-1, self.num_kv_heads, self.head_dim)
        if len(act):
            qa, ka = self.apply_rope(qa, ka, *tables)
        return qa, ka, va

    def forward(self, und, gen, tables, plan, act=None):
        ui = plan.modality_indexes[0]
        gi = plan.gen_indexes if self.expert_mode is ExpertMode.SHARED_ACTION else plan.modality_indexes[1]
        qu, ku, vu, cross_ku = self.project_text(und, tables[0])
        qg, kg, vg = self.project_generation(gen, tables[1])
        ou = understanding_attention(qu, ku, vu, plan)

        action_out = None
        if self.expert_mode is ExpertMode.JOINT_ACTION:
            qa, ka, va = self.project_action(act, tables[2])

        if plan.domain_order_kv:
            if self.expert_mode is ExpertMode.JOINT_ACTION and len(act):
                k, v = torch.cat((cross_ku, kg, ka)), torch.cat((vu, vg, va))
            else:
                k, v = torch.cat((cross_ku, kg)), torch.cat((vu, vg))
        else:
            # The dense oracle indexes the original packed positions.
            n = len(ui) + len(plan.gen_indexes)
            k = kg.new_zeros(n, self.num_kv_heads, self.head_dim).index_copy(0, ui, cross_ku).index_copy(0, gi, kg)
            v = vg.new_zeros(n, self.num_kv_heads, self.head_dim).index_copy(0, ui, vu).index_copy(0, gi, vg)
            if self.expert_mode is ExpertMode.JOINT_ACTION and len(act):
                k = k.index_copy(0, plan.action_state_indexes, ka)
                v = v.index_copy(0, plan.action_state_indexes, va)

        if self.expert_mode is ExpertMode.JOINT_ACTION:
            og = generation_attention(qg, k, v, plan.gen_plan)
            oa = generation_attention(qa, k, v, plan.action_plan)
            action_out = self.to_action_out(oa.flatten(1))
        elif self.expert_mode is ExpertMode.SKIP_ACTION:
            og = generation_attention(qg, k, v, plan.video_only_plan)
        else:
            og = generation_attention(qg, k, v, plan.gen_plan)
        return self.to_out(ou.flatten(1)), self.to_add_out(og.flatten(1)), action_out


class Cosmos3DecoderLayer(nn.Module):
    def __init__(self, config, expert_mode: ExpertMode = ExpertMode.SHARED_ACTION):
        super().__init__()
        self.expert_mode = expert_mode
        self.self_attn = Cosmos3Attention(config, expert_mode)
        self.mlp, self.mlp_moe_gen = MLP(config), MLP(config)
        self.input_layernorm, self.input_layernorm_moe_gen = (
            RMSNorm(config.hidden_size, config),
            RMSNorm(config.hidden_size, config),
        )
        self.post_attention_layernorm, self.post_attention_layernorm_moe_gen = (
            RMSNorm(config.hidden_size, config),
            RMSNorm(config.hidden_size, config),
        )
        if expert_mode is ExpertMode.JOINT_ACTION:
            action_hidden_size = config.action_hidden_size
            self.mlp_moe_action = MLP(
                config, hidden_size=action_hidden_size, intermediate_size=config.action_intermediate_size
            )
            self.input_layernorm_moe_action = RMSNorm(action_hidden_size, config)
            self.post_attention_layernorm_moe_action = RMSNorm(action_hidden_size, config)

    def forward(self, und, gen, tables, plan, act=None):
        und_norm = self.input_layernorm(und)
        gen_norm = self.input_layernorm_moe_gen(gen)
        act_norm = self.input_layernorm_moe_action(act) if self.expert_mode is ExpertMode.JOINT_ACTION else None
        und_out, gen_out, act_out = self.self_attn(und_norm, gen_norm, tables, plan, act=act_norm)

        und = und + und_out
        gen = gen + gen_out
        und = und + self.mlp(self.post_attention_layernorm(und))
        gen = gen + self.mlp_moe_gen(self.post_attention_layernorm_moe_gen(gen))
        if self.expert_mode is ExpertMode.JOINT_ACTION:
            act = act + act_out
            act = act + self.mlp_moe_action(self.post_attention_layernorm_moe_action(act))
        return und, gen, act
