"""Unit tests for Preset Pack / Preset Unpack, runnable without a ComfyUI server.

    cd ComfyUI
    python custom_nodes/psl_comfyui_utilities/tests/test_preset_pack.py
"""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

MODULE_PATH = REPO_ROOT / "nodes" / "preset_pack.py"
spec = importlib.util.spec_from_file_location("psl_preset_pack", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

from comfy_api.latest import _io  # noqa: E402

Pack = module.PSLPresetPack
Unpack = module.PSLPresetUnpack
Preset = module.PSLPreset
SLOT_COUNT = module.SLOT_COUNT
MAX_ENTRIES = module.MAX_ENTRIES


class Marker:
    """随便一个对象，用来验证"原样传递"，顺便保证它不可能被 JSON 化。"""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Marker({self.name})"


def pack(slots, node=Pack):
    out = node.execute(inputs=slots)
    return out.result[0]


def unpack(slots, index=0, node=Unpack):
    out = node.execute(presets=slots, index=index)
    return out.result, out.ui


def raises(error_type, fn):
    try:
        fn()
    except error_type as error:
        return str(error)
    raise AssertionError(f"expected {error_type.__name__}, nothing was raised")


def test_pack_schema():
    schema = Pack.GET_SCHEMA()
    assert schema.node_id == "PSLPresetPack"
    assert schema.category == "utils/preset"
    assert [item.id for item in schema.inputs] == ["inputs"]
    assert [output.id for output in schema.outputs] == ["preset"]
    assert schema.outputs[0].io_type == "PSL_PRESET"

    grow = schema.inputs[0]
    assert isinstance(grow, _io.Autogrow.Input)
    assert grow.template.prefix == "input"
    assert (grow.template.min, grow.template.max) == (0, MAX_ENTRIES)
    # 槽位模板必须是 AnyType，否则打包不了异构对象
    assert grow.template.input.io_type == "*"


def test_unpack_schema():
    schema = Unpack.GET_SCHEMA()
    assert schema.node_id == "PSLPresetUnpack"
    assert schema.is_output_node is True
    assert [item.id for item in schema.inputs] == ["presets", "index"]
    assert [output.id for output in schema.outputs] == [f"output_{i}" for i in range(1, 7)]
    assert {output.io_type for output in schema.outputs} == {"*"}

    grow = schema.inputs[0]
    assert isinstance(grow, _io.Autogrow.Input)
    assert grow.template.prefix == "preset"
    assert (grow.template.min, grow.template.max) == (1, MAX_ENTRIES)
    assert grow.template.input.io_type == "PSL_PRESET"

    index = schema.inputs[1]
    assert index.default == 0
    assert (index.min, index.max, index.step) == (0, MAX_ENTRIES - 1, 1)


def test_pack_orders_slots_by_ordinal():
    first, second, third = Marker("0"), Marker("1"), Marker("2")
    # 故意乱序传入：执行顺序由槽序号决定，不能依赖 dict 插入顺序
    preset = pack({"input2": third, "input0": first, "input1": second})
    assert isinstance(preset, Preset)
    assert preset.ordered_items() == [(0, first), (1, second), (2, third)]
    assert len(preset) == 3


def test_pack_accepts_group_prefixed_names():
    # 带组前缀的展开名（inputs.input1）也要能解析；序数只看尾部数字
    value = Marker("x")
    preset = pack({"inputs.input1": value})
    assert preset.entries == {1: value}


def test_pack_empty_inputs_make_empty_preset():
    assert pack({}).entries == {}
    assert len(pack({})) == 0


def test_pack_rejects_unparsable_slot_name():
    message = raises(ValueError, lambda: pack({"input": Marker("x")}))
    assert "尾部数字" in message


def test_unpack_maps_slots_to_output_slots_in_order():
    a, b, c = Marker("a"), Marker("b"), Marker("c")
    preset = pack({"input0": a, "input1": b, "input2": c})
    values, ui = unpack({"preset0": preset})
    assert values == (a, b, c, None, None, None)
    assert ui["psl_preset"][0] == {
        "index": 0,
        "count": 3,
        "slots": ["Marker", "Marker", "Marker", None, None, None],
    }


def test_unpack_selects_preset_by_index():
    first = pack({"input0": Marker("first")})
    second = pack({"input0": Marker("second"), "input1": Marker("second-b")})

    values, ui = unpack({"preset0": first, "preset1": second}, index=1)
    assert [getattr(value, "name", None) for value in values] == [
        "second", "second-b", None, None, None, None,
    ]
    assert ui["psl_preset"][0]["index"] == 1

    values, _ = unpack({"preset0": first, "preset1": second}, index=0)
    assert getattr(values[0], "name") == "first"


def test_unpack_reports_missing_index():
    preset = pack({"input0": Marker("only")})
    message = raises(ValueError, lambda: unpack({"preset0": preset}, index=3))
    assert "3" in message and "0" in message


def test_unpack_reports_wrong_object_type():
    # 只有经由 Any Switch 的 * 输出才可能把别的东西接进预设口
    message = raises(TypeError, lambda: unpack({"preset0": object()}))
    assert "PSL_PRESET" in message and "object" in message


def test_unpack_rejects_more_than_six_objects():
    preset = pack({f"input{i}": Marker(str(i)) for i in range(SLOT_COUNT + 1)})
    message = raises(ValueError, lambda: unpack({"preset0": preset}))
    assert "7" in message and "6 个输出口" in message


def test_unpack_rejects_slot_ordinal_beyond_six():
    # 对象数没超 6，但占到了槽 7 —— 同样没法放进 6 个输出口
    preset = Preset({0: Marker("a"), 7: Marker("b")})
    message = raises(ValueError, lambda: unpack({"preset0": preset}))
    assert "7" in message


def test_unpack_rejects_negative_slot():
    preset = Preset({-1: Marker("a"), 0: Marker("b")})
    message = raises(ValueError, lambda: unpack({"preset0": preset}))
    assert "-1" in message


def test_unpack_allows_exactly_six_objects():
    preset = pack({f"input{i}": Marker(str(i)) for i in range(SLOT_COUNT)})
    values, ui = unpack({"preset0": preset})
    assert all(value is not None for value in values)
    assert ui["psl_preset"][0]["count"] == SLOT_COUNT


def test_unpack_empty_preset_outputs_all_none():
    preset = pack({})
    values, ui = unpack({"preset0": preset})
    assert values == (None,) * SLOT_COUNT
    assert ui["psl_preset"][0]["slots"] == [None] * SLOT_COUNT


def test_unpack_keeps_none_entries_as_none():
    # 打包时某个上游恰好输出 None：位置要保留，不能把后面的对象往前挤
    preset = pack({"input0": Marker("a"), "input1": None, "input2": Marker("c")})
    values, ui = unpack({"preset0": preset})
    assert values[0].name == "a"
    assert values[1] is None
    assert values[2].name == "c"
    assert ui["psl_preset"][0]["slots"][:3] == ["Marker", "NoneType", "Marker"]


def test_ordinal_helper():
    assert module._ordinal("input0") == 0
    assert module._ordinal("inputs.input11") == 11
    assert module._ordinal("preset3") == 3
    assert module._ordinal("presets.preset3") == 3
    assert module._ordinal("input") is None


def test_autogrow_prompt_contract_pack():
    """复刻 ComfyUI 运行时的两条转换：prompt 展开名 → 校验表 → execute 的嵌套 dict。"""
    live_inputs = {"inputs.input0": ["1", 0], "inputs.input1": ["2", 1]}
    valid_inputs, hidden, v3_data = _io.get_finalized_class_inputs(Pack.INPUT_TYPES(), live_inputs)

    assert "inputs.input0" in valid_inputs["optional"]
    assert "inputs.input1" in valid_inputs["optional"]
    # min=0：一个槽都不连也不会有必填输入把 prompt 卡住
    assert "inputs.input0" not in valid_inputs["required"]
    assert set(v3_data["dynamic_paths"]) == {"inputs.input0", "inputs.input1"}

    nested = _io.build_nested_inputs(dict(live_inputs), v3_data)
    assert nested == {"inputs": {"input0": ["1", 0], "input1": ["2", 1]}}


def test_autogrow_prompt_contract_pack_without_connections():
    """一个槽都没连：execute 仍会收到 inputs={}（EMPTY_DICT 默认值），而不是收不到这个 kwarg。"""
    valid_inputs, hidden, v3_data = _io.get_finalized_class_inputs(Pack.INPUT_TYPES(), {})

    assert not valid_inputs["required"]  # min=0，没有任何必填槽
    nested = _io.build_nested_inputs({}, v3_data)
    assert nested == {"inputs": {}}


def test_autogrow_prompt_contract_unpack():
    live_inputs = {"presets.preset0": ["1", 0]}
    valid_inputs, hidden, v3_data = _io.get_finalized_class_inputs(Unpack.INPUT_TYPES(), live_inputs)

    # min=1：第一个预设口是必填的（一个预设都没接时 prompt 校验就该拦下来）
    assert "presets.preset0" in valid_inputs["required"]
    assert "presets.preset1" in valid_inputs["optional"]
    assert set(v3_data["dynamic_paths"]) == {"presets.preset0"}

    nested = _io.build_nested_inputs(dict(live_inputs), v3_data)
    assert nested == {"presets": {"preset0": ["1", 0]}}


def test_object_info_exposes_custom_types():
    """前端拿到的 object_info 里，模板类型必须是 PSL_PRESET / *，否则槽位接不上线。"""
    pack_input = Pack.GET_NODE_INFO_V1()["input"]
    unpack_input = Unpack.GET_NODE_INFO_V1()["input"]

    pack_template = pack_input["optional"]["inputs"][1]["template"]["input"]
    unpack_template = unpack_input["optional"]["presets"][1]["template"]["input"]
    assert pack_template["required"]["input"][0] == "*"
    assert unpack_template["required"]["preset"][0] == "PSL_PRESET"


if __name__ == "__main__":
    test_pack_schema()
    test_unpack_schema()
    test_pack_orders_slots_by_ordinal()
    test_pack_accepts_group_prefixed_names()
    test_pack_empty_inputs_make_empty_preset()
    test_pack_rejects_unparsable_slot_name()
    test_unpack_maps_slots_to_output_slots_in_order()
    test_unpack_selects_preset_by_index()
    test_unpack_reports_missing_index()
    test_unpack_reports_wrong_object_type()
    test_unpack_rejects_more_than_six_objects()
    test_unpack_rejects_slot_ordinal_beyond_six()
    test_unpack_rejects_negative_slot()
    test_unpack_allows_exactly_six_objects()
    test_unpack_empty_preset_outputs_all_none()
    test_unpack_keeps_none_entries_as_none()
    test_ordinal_helper()
    test_autogrow_prompt_contract_pack()
    test_autogrow_prompt_contract_pack_without_connections()
    test_autogrow_prompt_contract_unpack()
    test_object_info_exposes_custom_types()
    print("preset pack tests passed")
