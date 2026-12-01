# -*- coding: utf-8 -*-
"""MOSS-Image 逐层模型融合（INT8 / 量化权重走运行时 patch）。

两个同构的 MOSS-Image 模型按层独立调比例：42 层（``layers.0`` … ``layers.41``）
各一个比例，另有 7 个非层组件各一个比例，1.0 = model1、0.0 = model2。合并不落盘、
不重算权重：把 model2 的有效权重（含它自己已应用的 LoRA / hook / backup 覆盖）作为
patch 挂到 clone 出来的 model1 上，强度是 ``(1-ratio, ratio)``。量化模型无法离线
平均权重（每层 scale 不同），所以这条路线只能运行时打 patch。

这个节点只适用于 MOSS-Image：层数写死 42，非层组件的键名也写死为下面
``COMPONENT_KEYS`` 里的 7 个，换成别的模型会直接报错（42 层是 MOSS-Image
transformer 的结构；见 moss-image 包的 model.py）。

本节点原先在 moss-image 包，节点类型 ID ``MOSSImageModelMergePerLayer`` 未变，
旧工作流可以直接加载。显示名按“只有 MOSS 能用”的事实加上了 MOSS 关键词。
合并核心（``_key_patches`` / ``_parse_component_ratio``）与 moss-image 包里仍在的
Simple / Blocks 两个节点同源；两个包各自独立，没法共享，这里保留了一份等价实现。
"""

import logging
import math
import re

import torch

from comfy.model_patcher import get_key_weight
from comfy_api.latest import io

MERGE_PREFIX = "diffusion_model."
BLOCK_RE = re.compile(r"^(?:layers|blocks)\.(\d+)\.")
MOSS_NUM_LAYERS = 42
COMPONENT_KEYS = (
    "text_embedder",
    "time_embedding",
    "shared_block_modulation",
    "video_embedder",
    "video_head_modulation",
    "final_linear_video",
    "final_norm_video",
)


def _identity(value, **kwargs):
    return value


# Quantized layers store these next to the real weight. They are quantization
# metadata or activation parameters, not model weights.
QUANT_AUX_KEYS = frozenset({
    "comfy_quant",
    "weight_scale",
    "weight_scale_2",
    "weight_s_rel",
    "weight_s_channel",
    "weight_codebook",
    "input_scale",
    "pre_quant_scale",
})


def _key_patches(patcher, filter_prefix=None):
    kp = {}
    for key in patcher.model_state_dict(filter_prefix):
        if key.rsplit(".", 1)[-1] in QUANT_AUX_KEYS:
            continue

        weight, _, convert_func = get_key_weight(patcher.model, key)
        if not isinstance(weight, torch.Tensor):
            continue

        backup = patcher.backup.get(key)
        if backup is not None:
            weight = backup.weight
        hook_backup = patcher.hook_backup.get(key)
        if hook_backup is not None:
            weight = hook_backup[0]

        kp[key] = [(weight, convert_func or _identity)] + patcher.patches.get(key, [])
    return kp


def _parse_component_ratio(name, spec):
    text = spec.strip()
    if not text:
        raise ValueError(f"{name} 不能为空")
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{name} 不是数字: {spec!r}") from None
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} 超出 [0, 1]: {spec!r}")
    return value


def _merge_per_layer(model1, model2, layer_ratios, component_ratios):
    merged = model1.clone()
    patches = _key_patches(model2, MERGE_PREFIX)
    block_ids = [int(m.group(1)) for key in patches if (m := BLOCK_RE.match(key[len(MERGE_PREFIX):]))]
    if not block_ids:
        raise ValueError("逐层融合需要 layers.N 或 blocks.N 键")
    num_layers = max(block_ids) + 1
    if num_layers != MOSS_NUM_LAYERS:
        raise ValueError(f"逐层融合需要 {MOSS_NUM_LAYERS} 层，当前模型检测到 {num_layers} 层")

    if len(layer_ratios) != MOSS_NUM_LAYERS:
        raise ValueError(f"layers 需要正好 {MOSS_NUM_LAYERS} 个输入，实际 {len(layer_ratios)} 个")
    missing = [name for name in COMPONENT_KEYS if name not in component_ratios]
    if missing:
        raise ValueError(f"缺少非层组件比例: {missing}")
    ratios = [_parse_component_ratio(f"layers.{index}", spec) for index, spec in enumerate(layer_ratios)]
    components = {name: _parse_component_ratio(name, component_ratios[name]) for name in COMPONENT_KEYS}

    def ratio_for(key):
        match = BLOCK_RE.match(key[len(MERGE_PREFIX):])
        if match is not None:
            return ratios[int(match.group(1))]
        prefix = key[len(MERGE_PREFIX):].split(".", 1)[0]
        if prefix not in components:
            raise ValueError(f"未知非层组件 {prefix}，没有对应的比例输入: {key}")
        return components[prefix]

    by_ratio = {}
    for key, patch in patches.items():
        ratio = ratio_for(key)
        by_ratio.setdefault(ratio, {})[key] = patch
    for ratio, group in by_ratio.items():
        merged.add_patches(group, 1.0 - ratio, ratio)
    logging.info("MOSS-Image merge per-layer: layers=%s, components=%s, ratios=%s", MOSS_NUM_LAYERS, components, ratios)
    return merged


class MOSSImageModelMergePerLayer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MOSSImageModelMergePerLayer",
            display_name="MOSS-Image Model Merge Per Layer (INT8)",
            category="MOSS-Image/merge",
            description="Runtime per-layer merge for the 42 Moss layers. Each layers.N row takes one ratio; each "
                        "component row takes one ratio. MOSS-Image only: the layer count and component names are "
                        "fixed, any other model raises.",
            inputs=[
                io.Model.Input("model1"),
                io.Model.Input("model2"),
            ] + [
                io.String.Input(f"layer_{index}", display_name=f"layers.{index}", default="0.5",
                                tooltip=f"layers.{index} 的比例：1.0=model1，0.0=model2。")
                for index in range(MOSS_NUM_LAYERS)
            ] + [
                io.String.Input(name, default="0.5",
                                tooltip="model1 的比例：1.0=model1，0.0=model2。")
                for name in COMPONENT_KEYS
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model1, model2, **ratios):
        layers = [ratios.pop(f"layer_{index}") for index in range(MOSS_NUM_LAYERS)]
        return io.NodeOutput(_merge_per_layer(model1, model2, layers, ratios))
