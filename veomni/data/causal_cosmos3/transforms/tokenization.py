# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""使用原生 Cosmos3 processor 编码训练文本和可选的窗口首帧。"""

from collections.abc import Mapping

import torch


def add_special_tokens(tokenizer):
    """沿用原实现的补词方式，保留已有词表和特殊 token 的定义。"""
    existing = []
    for value in tokenizer.special_tokens_map.values():
        if isinstance(value, str):
            existing.append(value)
        elif isinstance(value, list):
            existing.extend(value)
    missing = [token for token in ("<|vision_start|>", "<|vision_end|>") if token not in existing]
    if missing:
        # 原实现使用 add_tokens；不改变已有 token 的特殊词属性。
        tokenizer.add_tokens(missing)
    return tokenizer, {
        "start_of_generation": tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        "end_of_generation": tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    }


def build_prompt_processor(path):
    """加载 checkpoint 的 processor，并补齐 tokenizer 的生成边界 token。"""
    from veomni.models import build_processor

    processor = build_processor(str(path))
    add_special_tokens(processor.tokenizer)
    return processor


def tokenize_prompt(prompt, *, processor, image=None):
    """返回 token IDs、UND patches、网格和图像占位起点。无图时后三项为 None。"""
    content = [{"type": "text", "text": prompt}]
    if image is not None:
        content.insert(0, {"type": "image", "image": image})
    encoded = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        add_vision_id=False,
        return_tensors="pt",
        return_dict=True,
    )
    tokens = encoded["input_ids"][0].tolist()
    tokenizer = processor.tokenizer
    suffix = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|vision_start|>")]
    pixels = grid = start = None
    if image is not None:
        vision_end_id = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        # 可以截断图像后的文本，但必须保留最后一个图像结束标记。
        if vision_end_id in tokens[4096:]:
            raise ValueError("Window image end exceeds the 4096-token prefix budget")
        ((frames, height, width),) = encoded["image_grid_thw"].tolist()
        merge = processor.image_processor.merge_size
        if frames != 1 or min(height, width) < merge or height % merge or width % merge:
            raise ValueError("Expected a single image grid aligned to the spatial merge size")
        grid = (height // merge, width // merge)
        count = grid[0] * grid[1]
        image_id = processor.image_token_id
        if tokens.count(image_id) != count:
            raise ValueError("Window image placeholder count differs from the projected grid")
        start = tokens.index(image_id)
        if tokens[start : start + count] != [image_id] * count:
            raise ValueError("Window image placeholders must form a contiguous span")
        pixels = encoded["pixel_values"]
    return dict(text_token_ids=tokens[:4096] + suffix, und_pixels=pixels, und_grid=grid, und_image_start=start)


def prepare_prompt_condition(tokenize, prompt, *, image=None):
    """Normalize the processor output for training and inference."""
    encoded = tokenize(prompt, image=image)
    if not isinstance(encoded, Mapping):
        raise ValueError("tokenize must return a mapping with text_token_ids and UND image metadata")
    if image is not None:
        missing = [
            key for key in ("text_token_ids", "und_pixels", "und_grid", "und_image_start") if encoded.get(key) is None
        ]
        if missing:
            raise ValueError(f"Image tokenization is missing non-None UND image metadata fields: {', '.join(missing)}")
    encoded = dict(encoded)
    ids = torch.as_tensor(encoded["text_token_ids"], dtype=torch.long)
    if ids.ndim != 1 or not ids.numel():
        raise ValueError(
            "tokenize must return a 1D sequence of text_token_ids with at least one token, including final special tokens"
        )
    encoded["text_token_ids"] = ids
    return encoded
