# -*- coding: utf-8 -*-
"""AnySwitch 单元测试，无需 ComfyUI 服务端即可运行。

覆盖「随机数控件（rand_seed）」改造：
- schema：rand_seed 是带默认值的 INT widget（原生 seed 控件，control_after_generate
  为真），且必须声明在 labels_json 之后——前端按位置恢复 widgets_values，
  新 widget 插在中间会把旧工作流存好的值灌错控件。
- 随机模式：完全由随机数驱动（rand_seed % 路数），忽略 selection；
  同一随机数必得同一路（这是「随机数不变 ⇒ 命中缓存」的后端前提）。
- 手动模式：忽略随机数。

    cd ComfyUI
    ../python/python.exe custom_nodes/psl_comfyui_utilities/tests/test_any_switch.py
"""

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

MODULE_PATH = REPO_ROOT / "nodes" / "any_switch.py"
spec = importlib.util.spec_from_file_location("psl_any_switch", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

Node = module.AnySwitch


def _run(**kwargs):
    out = Node.execute(**kwargs)
    # 单输出节点：result 是 1 元组
    return out.result[0], out.ui


def test_schema_rand_seed():
    schema = Node.GET_SCHEMA()
    assert schema.node_id == "AnySwitch"
    ids = [item.id for item in schema.inputs]
    # rand_seed 必须排在所有既有 widget 之后（widgets_values 按位置恢复）
    assert ids == ["inputs", "mode", "selection", "labels_json", "rand_seed"]
    spec_map = {item.id: item.as_dict() for item in schema.inputs}

    rs = spec_map["rand_seed"]
    # 原生 seed 控件：INT widget + 带默认值 + control_after_generate 为真
    # （前端据此加骰子按钮与 randomize/increment/decrement/fixed 下拉，
    #   默认档 randomize；控件下拉本身 serialize=false，不进签名）
    assert rs.get("default") == 0
    assert rs.get("control_after_generate") is True
    assert rs.get("forceInput") is None      # 是 widget，不是纯连线口
    assert rs["optional"] is True            # 手搓 API prompt 漏传也合法

    # widgets_values 按位置恢复旧工作流：rand_seed 是新增 widget 且排最后，
    # 旧数组 [mode, selection, ...] 各分量位置不变、rand_seed 落默认值
    assert ids[-1] == "rand_seed"
    assert ids[-4:-1] == ["mode", "selection", "labels_json"]


def test_random_with_seed_is_deterministic():
    """同一随机数必得同一路——前端签名不变时后端据此命中缓存。"""
    inputs = {"input0": "A", "input1": "B"}
    first, ui1 = _run(inputs=inputs, mode="random", selection="", rand_seed=5)
    second, _ = _run(inputs=inputs, mode="random", selection="", rand_seed=5)
    assert first == second == "B"              # 5 % 2 = 1 -> input1
    assert ui1["psl_pick"] == [1]

    other, ui2 = _run(inputs=inputs, mode="random", selection="", rand_seed=6)
    assert other == "A"                        # 6 % 2 = 0 -> input0
    assert ui2["psl_pick"] == [0]


def test_random_ignores_selection():
    """随机模式只认随机数：selection 是什么都不影响选路（前端保持原值保签名）。"""
    inputs = {"input0": "A", "input1": "B"}
    r, ui = _run(inputs=inputs, mode="random", selection="1", rand_seed=3)
    assert r == "B" and ui["psl_pick"] == [1]          # 3 % 2 = 1
    r2, ui2 = _run(inputs=inputs, mode="random", selection="", rand_seed=3)
    assert r2 == "B" and ui2["psl_pick"] == [1]        # selection 是什么都一样
    r3, _ = _run(inputs=inputs, mode="random", selection="9", rand_seed=3)
    assert r3 == "B"


def test_random_seed_missing_defaults_to_zero():
    """手搓 API prompt 漏传 rand_seed：按 0 处理（确定性，不掷内部随机数）。"""
    inputs = {"input0": "A", "input1": "B"}
    r, ui = _run(inputs=inputs, mode="random", selection="")
    assert r == "A" and ui["psl_pick"] == [0]          # 0 % 2 = 0 -> input0


def test_random_seed_negative():
    """API 直传负数：取模仍落在 [0, n)（控件 min=0 拦不住 API 路径）。"""
    inputs = {"input0": "A", "input1": "B"}
    r, ui = _run(inputs=inputs, mode="random", selection="", rand_seed=-1)
    assert r == "B" and ui["psl_pick"] == [1]          # -1 % 2 = 1


def test_random_with_group_prefix_keys():
    """autogrow 键可能带组前缀（inputs.input0）：序数取尾部数字，选路不受影响。"""
    inputs = {"inputs.input0": "A", "inputs.input1": "B"}
    r, ui = _run(inputs=inputs, mode="random", selection="", rand_seed=1)
    assert r == "B" and ui["psl_pick"] == [1]


def test_random_without_connections_outputs_none():
    """一路都没连：输出 None（下游需容忍），与随机数无关。"""
    r, ui = _run(inputs={}, mode="random", selection="", rand_seed=7)
    assert r is None and ui["psl_pick"] == [None]


def test_manual_mode_ignores_seed():
    """手动模式只认 selection，随机数不参与。"""
    inputs = {"input0": "A", "input1": "B"}
    r, ui = _run(inputs=inputs, mode="manual", selection="1", rand_seed=0)
    assert r == "B" and ui["psl_pick"] == [1]
    r2, _ = _run(inputs=inputs, mode="manual", selection="", rand_seed=99)
    assert r2 is None                                # 手动未勾选 -> None


def test_manual_mode_invalid_selection_outputs_none():
    """手动模式 selection 指向未连接的路：输出 None，不兜底随机。"""
    inputs = {"input0": "A"}
    r, ui = _run(inputs=inputs, mode="manual", selection="1", rand_seed=5)
    assert r is None and ui["psl_pick"] == [None]


if __name__ == "__main__":
    test_schema_rand_seed()
    test_random_with_seed_is_deterministic()
    test_random_ignores_selection()
    test_random_seed_missing_defaults_to_zero()
    test_random_seed_negative()
    test_random_with_group_prefix_keys()
    test_random_without_connections_outputs_none()
    test_manual_mode_ignores_seed()
    test_manual_mode_invalid_selection_outputs_none()
    print("any switch tests passed")