# -*- coding: utf-8 -*-
"""Unit tests for PSLLightingPrompt, runnable without a ComfyUI server.

    cd ComfyUI
    ../python/python.exe custom_nodes/psl_comfyui_utilities/tests/test_lighting_prompt.py
"""

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))

MODULE_PATH = REPO_ROOT / "nodes" / "lighting_prompt.py"
spec = importlib.util.spec_from_file_location("psl_lighting_prompt", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

Node = module.PSLLightingPrompt
ASSETS = REPO_ROOT / "ui" / "assets" / "lighting"


def _state(sel, lang="en", styles=None):
    return json.dumps({"v": 1, "lang": lang, "sel": sel, "styles": styles or []}, ensure_ascii=False)


def test_schema():
    schema = Node.GET_SCHEMA()
    assert schema.node_id == "PSLLightingPrompt"
    assert [item.id for item in schema.inputs] == ["lighting_state"]
    assert [item.id for item in schema.outputs] == ["prompt", "json"]


def test_catalog_integrity():
    catalog = module.load_catalog()
    ids = [item["id"] for item in catalog["items"]]
    assert len(ids) == len(set(ids)), "条目 id 有重复"
    layers = {layer["id"] for layer in catalog["layers"]}
    assert set(catalog["order"]) == layers

    for item in catalog["items"]:
        assert item["layer"] in layers, item["id"]
        for key in ("zh", "en", "pz", "pe", "note", "thumb"):
            assert item.get(key), f"{item['id']} 缺字段 {key}"
        assert item["thumb"].startswith(item["layer"] + "/"), item["id"]

    style_ids = [style["id"] for style in catalog["styles"]]
    assert len(style_ids) == len(set(style_ids)), "风格 id 有重复"

    by_id = {item["id"]: item for item in catalog["items"]}
    for style in catalog["styles"]:
        assert style["items"], style["id"]
        groups = defaultdict(list)
        for item_id in style["items"]:
            assert item_id in by_id, f"{style['id']} 引用了不存在的条目 {item_id}"
            mutex = by_id[item_id].get("mutex")
            if mutex:
                groups[mutex].append(item_id)
        for mutex, members in groups.items():
            assert len(members) == 1, f"{style['id']} 同时套用了互斥组 {mutex} 的多条：{members}"
        assert style["thumb"].startswith("styles/")


def test_diagram_thumbs_exist():
    catalog = module.load_catalog()
    missing = [
        entry["thumb"]
        for entry in list(catalog["items"]) + list(catalog["styles"])
        if entry["thumb"].endswith(".svg") and not (ASSETS / entry["thumb"]).exists()
    ]
    assert not missing, f"缺少示意图文件：{missing[:8]}"


def test_layer_order_and_languages():
    state = _state([
        {"id": "l_bloom", "w": 1},
        {"id": "pos_side", "w": 1},
        {"id": "c_warm", "w": 1},
        {"id": "q_hard", "w": 1},
    ])
    result = module.build(state)
    assert [item["id"] for item in result["items"]] == ["pos_side", "q_hard", "c_warm", "l_bloom"]
    assert result["prompt"] == result["prompt_en"]
    assert result["prompt_en"].startswith("side lighting")
    assert result["prompt_zh"].startswith("侧光")

    zh = module.build(_state([{"id": "pos_side", "w": 1}], lang="zh"))
    assert zh["prompt"] == zh["prompt_zh"]

    both = module.build(_state([{"id": "pos_side", "w": 1}], lang="both"))
    assert both["prompt"] == both["prompt_en"] + ", " + both["prompt_zh"]


def test_weights():
    result = module.build(_state([{"id": "pos_side", "w": 1.2}, {"id": "q_hard", "w": 1}]))
    assert result["prompt_en"].startswith("(side lighting, light at 90 degrees:1.2), hard light")
    # 越界权重退回 1.0，不会拼出奇怪的括号
    weird = module.build(_state([{"id": "pos_side", "w": 99}]))
    assert weird["prompt_en"].startswith("side lighting")


def test_mutex_keeps_last_or_heavier():
    result = module.build(_state([
        {"id": "pos_front", "w": 1},
        {"id": "pos_side", "w": 1},
    ]))
    assert [item["id"] for item in result["items"]] == ["pos_side"]
    assert [entry["id"] for entry in result["dropped"]] == ["pos_front"]

    heavier = module.build(_state([
        {"id": "pos_front", "w": 1.4},
        {"id": "pos_side", "w": 1},
    ]))
    assert [item["id"] for item in heavier["items"]] == ["pos_front"]
    assert heavier["dropped"][0]["id"] == "pos_side"


def test_explicit_conflicts_only_warn():
    result = module.build(_state([
        {"id": "pos_top", "w": 1},
        {"id": "pos_low", "w": 1},
    ]))
    assert len(result["items"]) == 2
    assert result["warnings"], "互斥组之外的显式冲突应该给警告"


def test_style_text_comes_first():
    state = _state(
        [{"id": "pos_front45", "w": 1}],
        styles=[{"id": "n_rembrandt", "zh": "伦勃朗光", "pe": "Rembrandt lighting", "pz": "伦勃朗光"}],
    )
    result = module.build(state)
    assert result["prompt_en"].startswith("Rembrandt lighting, ")
    assert result["prompt_zh"].startswith("伦勃朗光, ")
    assert result["styles"][0]["id"] == "n_rembrandt"


def test_dirty_state_is_tolerated():
    assert module.build("")["prompt"] == ""
    assert module.build("{ not json")["items"] == []
    assert module.build("[]")["items"] == []
    result = module.build(_state([
        {"id": "不存在的条目", "w": 1},
        {"id": "pos_side", "w": "abc"},
        "q_hard",
        {"id": "pos_side", "w": 1.3},          # 重复 id 只留第一条
    ]))
    assert [item["id"] for item in result["items"]] == ["pos_side", "q_hard"]
    assert result["items"][0]["w"] == 1.0
    assert result["dropped"][0]["reason"] == "unknown"


def test_execute_returns_prompt_and_json():
    out = Node.execute(lighting_state=_state([{"id": "pos_side", "w": 1}]))
    prompt, payload = out.result
    data = json.loads(payload)
    assert prompt == data["prompt"]
    assert data["items"][0]["id"] == "pos_side"
    assert data["version"] == 1


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
