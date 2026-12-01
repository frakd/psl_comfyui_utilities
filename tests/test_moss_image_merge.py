# -*- coding: utf-8 -*-
"""验证 moss_image_merge：逐层比例分组、量化辅助键过滤、非层组件校验。

被测模块只依赖 comfy.model_patcher.get_key_weight 与 comfy_api.latest.io；这里在
加载期间桩掉它们（加载完立即还原 sys.modules），用假 patcher 记录 add_patches 的
调用，因此不需要 ComfyUI 服务、不需要模型、也不需要 GPU。

    cd ComfyUI
    ../python/python.exe custom_nodes/psl_comfyui_utilities/tests/test_moss_image_merge.py
"""

import importlib.util
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "nodes" / "moss_image_merge.py"

_STUBBED_NAMES = (
    "comfy",
    "comfy.model_patcher",
    "comfy_api",
    "comfy_api.latest",
    "comfy_api.latest.io",
)
_PREVIOUS_MODULES = {name: sys.modules.get(name) for name in _STUBBED_NAMES}

# key -> (weight, set_func, convert_func)，测试里按需覆盖
_KEY_WEIGHTS = {}


def _fake_get_key_weight(model, key):
    return _KEY_WEIGHTS.get(key, (torch.zeros(1), None, None))


def _make_module(name, path=()):
    module = types.ModuleType(name)
    if path:
        module.__path__ = list(path)
    return module


class _Input:
    def __init__(self, name, **kwargs):
        self.name, self.kwargs = name, kwargs


class _IOType:
    def __init__(self, name):
        self.name = name

    def Input(self, name, **kwargs):
        return _Input(name, **kwargs)

    def Output(self):
        return ("output", self.name)


class _Schema:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.node_id = kwargs.get("node_id")
        self.display_name = kwargs.get("display_name")
        self.category = kwargs.get("category")
        self.description = kwargs.get("description")
        self.inputs = list(kwargs.get("inputs", []))
        self.outputs = list(kwargs.get("outputs", []))
        self.search_aliases = kwargs.get("search_aliases")


class _NodeOutput:
    def __init__(self, *values):
        self.values = values


class _ComfyNode:
    @classmethod
    def GET_SCHEMA(cls):
        return cls.define_schema()


def _install_stubs():
    io_module = _make_module("comfy_api.latest.io")
    io_module.ComfyNode = _ComfyNode
    io_module.Schema = _Schema
    io_module.NodeOutput = _NodeOutput
    io_module.Model = _IOType("model")
    io_module.String = _IOType("string")

    latest = _make_module("comfy_api.latest")
    latest.io = io_module
    comfy_api = _make_module("comfy_api", ("",))

    comfy = _make_module("comfy", ("",))
    model_patcher = _make_module("comfy.model_patcher")
    model_patcher.get_key_weight = _fake_get_key_weight

    sys.modules.update({
        "comfy": comfy,
        "comfy.model_patcher": model_patcher,
        "comfy_api": comfy_api,
        "comfy_api.latest": latest,
        "comfy_api.latest.io": io_module,
    })
    comfy.model_patcher = model_patcher
    comfy_api.latest = latest


def _restore_modules():
    for name, previous in _PREVIOUS_MODULES.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


try:
    _install_stubs()
    _spec = importlib.util.spec_from_file_location("moss_image_merge_ut", MODULE_PATH)
    mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod)
finally:
    _restore_modules()


# ---------------------------------------------------------------------------
# 假 patcher / 假模型
# ---------------------------------------------------------------------------

class _FakeMerged:
    def __init__(self):
        self.calls = []

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        self.calls.append((list(patches), strength_patch, strength_model))
        return list(patches)


class _FakeModel:
    def __init__(self, keys, merged=None):
        self.keys = list(keys)
        self.model = object()
        self.backup = {}
        self.hook_backup = {}
        self.patches = {}
        self.merged = merged if merged is not None else _FakeMerged()

    def model_state_dict(self, filter_prefix=None):
        return {key: None for key in self.keys if filter_prefix is None or key.startswith(filter_prefix)}

    def clone(self):
        return self.merged


def _moss_keys(num_layers=42, prefix="diffusion_model."):
    keys = [f"{prefix}layers.{index}.attn.w" for index in range(num_layers)]
    keys += [f"{prefix}{name}.w" for name in mod.COMPONENT_KEYS]
    return keys


def _component_ratios(value="0.5"):
    return {name: value for name in mod.COMPONENT_KEYS}


def _merge(keys, layer_ratios=None, components=None):
    model2 = _FakeModel(keys)
    layer_ratios = layer_ratios if layer_ratios is not None else ["0.5"] * mod.MOSS_NUM_LAYERS
    components = components if components is not None else _component_ratios()
    merged = mod._merge_per_layer(_FakeModel([]), model2, layer_ratios, components)
    return model2, merged


# ---------------------------------------------------------------------------
# _key_patches：量化元数据、非张量权重、既有 patch 的处理
# ---------------------------------------------------------------------------

def test_key_patches_skips_quantization_aux_keys():
    _KEY_WEIGHTS.clear()
    keys = ["diffusion_model.layers.0.weight", "diffusion_model.layers.0.weight_scale",
            "diffusion_model.layers.0.input_scale"]
    patches = mod._key_patches(_FakeModel(keys), mod.MERGE_PREFIX)
    assert list(patches) == ["diffusion_model.layers.0.weight"], list(patches)


def test_key_patches_skips_non_tensor_weights():
    _KEY_WEIGHTS.clear()
    keys = ["diffusion_model.layers.0.weight", "diffusion_model.layers.1.weight"]
    _KEY_WEIGHTS["diffusion_model.layers.1.weight"] = (object(), None, None)
    try:
        patches = mod._key_patches(_FakeModel(keys), mod.MERGE_PREFIX)
    finally:
        _KEY_WEIGHTS.clear()
    assert list(patches) == ["diffusion_model.layers.0.weight"], list(patches)


def test_key_patches_prefers_backup_hook_and_keeps_existing_patches():
    _KEY_WEIGHTS.clear()
    key = "diffusion_model.layers.0.weight"
    convert = lambda value: value  # noqa: E731 - 只是标记身份
    _KEY_WEIGHTS[key] = (torch.zeros(1), None, convert)
    patcher = _FakeModel([key])
    patcher.backup[key] = types.SimpleNamespace(weight=torch.full((1,), 7.0))
    patcher.patches[key] = [("existing-loRA", torch.full((1,), 3.0))]
    try:
        patches = mod._key_patches(patcher, mod.MERGE_PREFIX)
    finally:
        _KEY_WEIGHTS.clear()
    weight, func = patches[key][0]
    assert torch.equal(weight, torch.full((1,), 7.0)), weight  # backup 覆盖了磁盘权重
    assert func is convert, func
    assert patches[key][1:] == [("existing-loRA", torch.full((1,), 3.0))], patches[key]

    patcher.hook_backup[key] = (torch.full((1,), 9.0),)
    try:
        patches = mod._key_patches(patcher, mod.MERGE_PREFIX)
    finally:
        _KEY_WEIGHTS.clear()
    assert torch.equal(patches[key][0][0], torch.full((1,), 9.0)), patches[key][0]


# ---------------------------------------------------------------------------
# 逐层比例分组
# ---------------------------------------------------------------------------

def test_merge_per_layer_groups_layers_and_components_by_ratio():
    _KEY_WEIGHTS.clear()
    # 比例相同的键会合进同一次 add_patches；这里给非层组件换一个比例，验证两组分开
    model2, merged = _merge(_moss_keys(), components=_component_ratios("0.25"))
    assert len(merged.calls) == 2, merged.calls

    layer_keys, layer_patch, layer_model = merged.calls[0]
    assert len(layer_keys) == mod.MOSS_NUM_LAYERS, len(layer_keys)
    assert (layer_patch, layer_model) == (0.5, 0.5), merged.calls[0][1:]  # 全部 0.5
    assert all(key.startswith("diffusion_model.layers.") for key in layer_keys), layer_keys

    component_keys, component_patch, component_model = merged.calls[1]
    assert {key.split(".")[1] for key in component_keys} == set(mod.COMPONENT_KEYS), component_keys
    assert (component_patch, component_model) == (0.75, 0.25), merged.calls[1][1:]

    # 比例完全相同时合成一组，不按层/组件拆开
    _, same_ratio = _merge(_moss_keys())
    assert len(same_ratio.calls) == 1, same_ratio.calls
    assert len(same_ratio.calls[0][0]) == len(_moss_keys()), len(same_ratio.calls[0][0])


def test_merge_per_layer_respects_layer_order():
    _KEY_WEIGHTS.clear()
    layer_ratios = ["1.0"] * mod.MOSS_NUM_LAYERS
    layer_ratios[3] = "0.0"
    _, merged = _merge(_moss_keys(), layer_ratios=layer_ratios)

    by_strength = {(patch, model): keys for keys, patch, model in merged.calls}
    assert by_strength[(1.0, 0.0)] == ["diffusion_model.layers.3.attn.w"], by_strength[(1.0, 0.0)]
    assert len(by_strength[(0.0, 1.0)]) == mod.MOSS_NUM_LAYERS - 1, len(by_strength[(0.0, 1.0)])
    assert "diffusion_model.layers.3.attn.w" not in by_strength[(0.0, 1.0)]


# ---------------------------------------------------------------------------
# 校验：只接受 42 层的 MOSS-Image 结构
# ---------------------------------------------------------------------------

def test_merge_per_layer_rejects_wrong_layer_count():
    _KEY_WEIGHTS.clear()
    try:
        _merge(_moss_keys(41))
    except ValueError as error:
        assert "需要 42 层" in str(error), error
    else:
        raise AssertionError("41 层的模型必须报错")


def test_merge_per_layer_requires_layer_keys():
    _KEY_WEIGHTS.clear()
    keys = [f"diffusion_model.{name}.w" for name in mod.COMPONENT_KEYS]
    try:
        _merge(keys)
    except ValueError as error:
        assert "layers.N 或 blocks.N" in str(error), error
    else:
        raise AssertionError("没有层键的模型必须报错")


def test_merge_per_layer_rejects_unknown_component():
    _KEY_WEIGHTS.clear()
    try:
        _merge(_moss_keys() + ["diffusion_model.mystery.w"])
    except ValueError as error:
        assert "未知非层组件 mystery" in str(error), error
    else:
        raise AssertionError("未知非层组件必须报错")


def test_merge_per_layer_requires_all_component_ratios():
    _KEY_WEIGHTS.clear()
    components = _component_ratios()
    components.pop("time_embedding")
    try:
        _merge(_moss_keys(), components=components)
    except ValueError as error:
        assert "time_embedding" in str(error), error
    else:
        raise AssertionError("缺少组件比例必须报错")


def test_merge_per_layer_requires_42_ratio_inputs():
    _KEY_WEIGHTS.clear()
    try:
        _merge(_moss_keys(), layer_ratios=["0.5"] * (mod.MOSS_NUM_LAYERS - 1))
    except ValueError as error:
        assert "42 个输入" in str(error), error
    else:
        raise AssertionError("层比例数量不对必须报错")


def test_parse_component_ratio_validation():
    assert mod._parse_component_ratio("layers.0", " 0.25 ") == 0.25
    assert mod._parse_component_ratio("layers.0", "1") == 1.0
    for spec, expected in (("", "不能为空"), ("abc", "不是数字"), ("1.5", "超出 [0, 1]"),
                           ("-0.1", "超出 [0, 1]"), ("nan", "超出 [0, 1]")):
        try:
            mod._parse_component_ratio("layers.0", spec)
        except ValueError as error:
            assert expected in str(error), (spec, error)
        else:
            raise AssertionError(f"非法比例必须报错: {spec!r}")


# ---------------------------------------------------------------------------
# 节点契约
# ---------------------------------------------------------------------------

def test_schema_is_moss_specific_and_declares_all_ratio_inputs():
    schema = mod.MOSSImageModelMergePerLayer.GET_SCHEMA()
    assert schema.node_id == "MOSSImageModelMergePerLayer"
    assert schema.display_name == "MOSS-Image Model Merge Per Layer (INT8)"
    assert "MOSS" in schema.display_name
    assert schema.category == "MOSS-Image/merge"
    names = [item.name for item in schema.inputs]
    assert names[:2] == ["model1", "model2"], names[:2]
    assert names[2:2 + mod.MOSS_NUM_LAYERS] == [f"layer_{index}" for index in range(mod.MOSS_NUM_LAYERS)]
    assert names[2 + mod.MOSS_NUM_LAYERS:] == list(mod.COMPONENT_KEYS)
    assert len(names) == 2 + mod.MOSS_NUM_LAYERS + len(mod.COMPONENT_KEYS), len(names)
    assert schema.outputs == [("output", "model")], schema.outputs


def test_execute_routes_each_layer_input_to_its_own_index():
    _KEY_WEIGHTS.clear()
    model1 = _FakeModel([])
    model2 = _FakeModel(_moss_keys())
    ratios = {f"layer_{index}": "1.0" for index in range(mod.MOSS_NUM_LAYERS)}
    ratios["layer_7"] = "0.0"
    ratios.update(_component_ratios("0.25"))

    output = mod.MOSSImageModelMergePerLayer.execute(model1, model2, **ratios)
    assert output.values == (model1.merged,), output.values
    by_strength = {(patch, model): keys for keys, patch, model in model1.merged.calls}
    assert by_strength[(1.0, 0.0)] == ["diffusion_model.layers.7.attn.w"], by_strength[(1.0, 0.0)]
    assert by_strength[(0.75, 0.25)] and len(by_strength[(0.75, 0.25)]) == len(mod.COMPONENT_KEYS)


def _run_all():
    failures = []
    for name, function in sorted(globals().items()):
        if not name.startswith("test_") or not callable(function):
            continue
        try:
            function()
        except Exception as error:  # noqa: BLE001 - 单测运行器要报告全部失败用例
            failures.append(f"{name}: {type(error).__name__}: {error}")
            print("FAIL  " + failures[-1])
        else:
            print("PASS  " + name)
    if failures:
        raise SystemExit(f"{len(failures)} 个用例失败")
    print("全部通过")


if __name__ == "__main__":
    _run_all()
