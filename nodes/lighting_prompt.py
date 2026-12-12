# -*- coding: utf-8 -*-
"""Lighting Prompt Builder — 光影提示词构建器。

前端面板（ui/lighting_prompt.js）读 ui/lighting_catalog.json 渲染带预览图的分区图库，
用户的选择写进隐藏的 lighting_state widget（随工作流保存），这里只负责把状态解析成
提示词字符串 + 结构化 JSON。纯函数：不依赖 CLIP，状态不变就命中缓存。

状态格式（version 1，前端写入）：
    {
      "v": 1,
      "lang": "en" | "zh" | "both",
      "styles": [{"id": "n_rembrandt", "zh": "伦勃朗光", "pe": "...", "pz": "...", "user": false}],
      "sel": [{"id": "pos_front45", "w": 1.0}, ...]      # 按点选先后排列
    }

styles 带全文而不是只带 id：一键风格可能是用户自定义的（存在 node.properties 里、不进
prompt），后端没有它们的定义，所以由前端把文本一起写进状态。
"""

from __future__ import annotations

import json
import os
import threading

from comfy_api.latest import io

_CATALOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "lighting_catalog.json"
)
_CACHE_LOCK = threading.Lock()
_CACHE: dict = {"mtime": None, "data": None}

_LANGS = ("en", "zh", "both")


def load_catalog() -> dict:
    """读词表；文件改动过就重新读（开发时改词表不用重启）。"""
    with _CACHE_LOCK:
        mtime = os.path.getmtime(_CATALOG_PATH)
        if _CACHE["data"] is None or _CACHE["mtime"] != mtime:
            with open(_CATALOG_PATH, encoding="utf-8") as fh:
                _CACHE["data"] = json.load(fh)
            _CACHE["mtime"] = mtime
        return _CACHE["data"]


def _index(catalog: dict) -> tuple[dict, dict]:
    items = {item["id"]: item for item in catalog.get("items", [])}
    order = {layer_id: index for index, layer_id in enumerate(catalog.get("order", []))}
    return items, order


def _weight(raw) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if not 0.1 <= value <= 2.0:
        return 1.0
    return round(value, 2)


def parse_state(raw) -> dict:
    """把 widget 里的 JSON 解析成规范状态；任何脏数据都退回安全默认值。"""
    if isinstance(raw, dict):
        data = raw
    else:
        try:
            data = json.loads(raw or "{}")
        except (TypeError, ValueError):
            data = {}
    if not isinstance(data, dict):
        data = {}

    lang = data.get("lang")
    if lang not in _LANGS:
        lang = "en"

    styles = []
    for entry in data.get("styles") or []:
        if not isinstance(entry, dict):
            continue
        pe = str(entry.get("pe") or "").strip()
        pz = str(entry.get("pz") or "").strip()
        name = str(entry.get("zh") or "").strip()
        # 自定义风格只是「一组条目」的快照，没有自己的描述文本；留个名字进 JSON 便于排查
        if not (pe or pz or name or entry.get("id")):
            continue
        styles.append({
            "id": str(entry.get("id") or ""),
            "zh": name,
            "pe": pe,
            "pz": pz,
            "user": bool(entry.get("user")),
        })

    selection: list[dict] = []
    seen: set[str] = set()
    for entry in data.get("sel") or []:
        item_id = entry.get("id") if isinstance(entry, dict) else entry
        if not isinstance(item_id, str) or not item_id or item_id in seen:
            continue
        seen.add(item_id)
        selection.append({"id": item_id, "w": _weight(entry.get("w") if isinstance(entry, dict) else 1.0)})

    return {"lang": lang, "styles": styles, "sel": selection}


def resolve(selection: list[dict], items: dict) -> tuple[list[dict], list[dict], list[str]]:
    """处理互斥组与显式冲突。

    互斥组（mutex）里只留权重最高的一条；权重相同留最后选中的那条——用户后点的那个
    才是他现在的意图。被挤掉的条目进 dropped，不进提示词。显式冲突（conflicts）只给
    警告，不替用户做决定。
    """
    dropped: list[dict] = []
    warnings: list[str] = []
    winners: dict[str, tuple[int, dict]] = {}
    kept: list[dict] = []

    for index, entry in enumerate(selection):
        item = items.get(entry["id"])
        if item is None:
            dropped.append({"id": entry["id"], "zh": "", "reason": "unknown"})
            continue
        group = item.get("mutex")
        if not group:
            kept.append(entry)
            continue
        previous = winners.get(group)
        if previous is None:
            winners[group] = (index, entry)
            continue
        previous_index, previous_entry = previous
        if (entry["w"], index) > (previous_entry["w"], previous_index):
            dropped.append({
                "id": previous_entry["id"],
                "zh": items[previous_entry["id"]]["zh"],
                "reason": f"mutex:{group}",
            })
            winners[group] = (index, entry)
        else:
            dropped.append({"id": entry["id"], "zh": item["zh"], "reason": f"mutex:{group}"})

    kept_ids = [entry["id"] for entry in kept] + [entry["id"] for _, entry in winners.values()]
    kept_set = set(kept_ids)
    for entry in selection:
        item = items.get(entry["id"])
        if item is None or entry["id"] not in kept_set:
            continue
        for other in item.get("conflicts") or []:
            if other in kept_set:
                warnings.append(f"{item['zh']} 与 {items[other]['zh']} 互相矛盾")

    resolved = [entry for entry in selection if entry["id"] in kept_set]
    return resolved, dropped, warnings


def _term(text: str, weight: float) -> str:
    if abs(weight - 1.0) < 1e-6:
        return text
    return f"({text}:{weight:g})"


def build(raw) -> dict:
    """状态 → {prompt, prompt_en, prompt_zh, items, styles, dropped, warnings}。"""
    catalog = load_catalog()
    items, order = _index(catalog)
    state = parse_state(raw)
    resolved, dropped, warnings = resolve(state["sel"], items)

    # 层序固定：光位 → 光质 → 层次与光比 → 色温 → 镜头介质后期 → 氛围；层内按点选先后。
    resolved.sort(key=lambda entry: order.get(items[entry["id"]]["layer"], len(order)))

    parts_en: list[str] = []
    parts_zh: list[str] = []
    for style in state["styles"]:
        if style["pe"]:
            parts_en.append(style["pe"])
        if style["pz"]:
            parts_zh.append(style["pz"])
    for entry in resolved:
        item = items[entry["id"]]
        parts_en.append(_term(item["pe"], entry["w"]))
        parts_zh.append(_term(item["pz"], entry["w"]))

    prompt_en = ", ".join(parts_en)
    prompt_zh = ", ".join(parts_zh)
    if state["lang"] == "zh":
        prompt = prompt_zh
    elif state["lang"] == "both":
        prompt = ", ".join(part for part in (prompt_en, prompt_zh) if part)
    else:
        prompt = prompt_en

    return {
        "version": 1,
        "lang": state["lang"],
        "prompt": prompt,
        "prompt_en": prompt_en,
        "prompt_zh": prompt_zh,
        "styles": state["styles"],
        "items": [
            {
                "id": entry["id"],
                "layer": items[entry["id"]]["layer"],
                "zh": items[entry["id"]]["zh"],
                "en": items[entry["id"]]["en"],
                "w": entry["w"],
                "pe": items[entry["id"]]["pe"],
                "pz": items[entry["id"]]["pz"],
            }
            for entry in resolved
        ],
        "dropped": dropped,
        "warnings": warnings,
    }


class PSLLightingPrompt(io.ComfyNode):
    """把面板里选中的光影条目拼成提示词字符串 + 结构化 JSON。"""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="PSLLightingPrompt",
            display_name="Lighting Prompt Builder",
            category="prompt/lighting",
            description=(
                "光影提示词构建器：前端是带预览图的分区图库（光位 / 光质 / 层次与光比 / "
                "色温 / 镜头介质后期 / 氛围），每层可多选、可调权重，顶部有一键风格与常用组合，"
                "并支持把自己的选择存成自定义风格。输出拼好的提示词与结构化 JSON。"
            ),
            inputs=[
                io.String.Input(
                    "lighting_state",
                    display_name="光影选择",
                    default="{}",
                    optional=True,
                    tooltip="由前端面板写入的选择状态（JSON），不要手填",
                ),
            ],
            outputs=[
                io.String.Output(
                    "prompt",
                    display_name="提示词",
                    tooltip="按层序拼好的提示词，语言由面板上的语言开关决定",
                ),
                io.String.Output(
                    "json",
                    display_name="结构化 JSON",
                    tooltip="选中条目、权重、被互斥挤掉的条目、警告，以及中英两版提示词",
                ),
            ],
        )

    @classmethod
    def execute(cls, lighting_state="{}"):
        result = build(lighting_state)
        return io.NodeOutput(result["prompt"], json.dumps(result, ensure_ascii=False))


# 前端实时预览走这条路由：拼词逻辑只有这一份实现，面板和节点输出永远一致。
try:
    from aiohttp import web
    from server import PromptServer
except ImportError:  # 单元测试里没有服务端时照样能导入节点
    PromptServer = None

if getattr(PromptServer, "instance", None) is not None:

    @PromptServer.instance.routes.post("/psl/lighting/preview")
    async def psl_lighting_preview(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        state = body.get("state") if isinstance(body, dict) else None
        if not isinstance(state, (dict, str)):
            state = "{}"
        try:
            return web.json_response(build(state))
        except Exception as error:  # 词表坏了也要让面板看得见原因
            return web.json_response({"error": str(error)}, status=500)
