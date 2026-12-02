"""Preset Pack / Preset Unpack — 把一组异构对象打成一个「预设」，再按序拆回 6 路输出。

用途：把 sigmas、采样器、guider 这类每次换工作流都要重连一遍的参数束定义一次，
在画布上做成若干条预设分支，再用一个序号 widget 切换这一趟用哪一条。

数据形状
--------
`PSLPresetPack` 的动态输入是 io.Autogrow（核心 ComfyAndNode 同款机制，前端渲染器
自动管理槽位：连满自动长出下一个、断开自动回收并重排）。execute 收到的 `inputs`
字典只含**已连接**的槽，键是展开名 `input0`、`input1`…（0 基、无下划线；兼容带组
前缀的 `inputs.input0`，序数一律取尾部数字）。按序数升序打包成 `PSLPreset`，经自定义
类型 `PSL_PRESET` 输出。

`PSLPresetUnpack` 同样用 Autogrow 收集**多条**预设（`preset0`、`preset1`…），`index`
选择 0 基的第几条；选中的预设按「槽序号 = 输出口序号」展开到 6 个输出口：第 i 个槽
的对象从第 i+1 个输出口出去。预设里的对象数超过 6（或占用了序数 ≥6 的槽）就报错，
不足 6 个时多余输出口吐 None。

几条硬约束（在源码里核对过，不是猜的）
------------------------------------
1. 输出口类型是 `io.AnyType`（`*`）。连线校验对 `*` 双向放行
   （comfy_execution/validation.py:217、comfy_api/latest/_io.py:937），所以拆出来的
   对象能直接接进 SIGMAS / SAMPLER / GUIDER 这类具体类型的入参；也正因如此
   **顺序接错前端拦不住**，只会在下游节点内部炸——6 个口颜色一样，接错了只能靠
   运行时报错定位。
2. 预设对象是不透明 Python 对象，只在同一次运行内有效：缓存签名按图的连线算
   （comfy_execution/caching.py:110-127），不会去哈希对象本身，所以"每次运行新建
   一个预设"不会破坏缓存；它也不能 JSON 序列化，别指望存进工作流文件。
3. Autogrow 槽位在前端是连续的：断开中间一口会把后面的连线整体前移
   （dynamicWidgets.ts 的 autogrowInputDisconnected），所以"第几个输入"始终等于
   "连了线的第几个口"。后端仍按槽序号展开，万一将来不再压缩，也不会静默错位。
4. 空槽输出的 None 与"没连线"在下游看来等价（execution.py:176-191 的 mark_missing
   同样把输入置成 (None,)），所以下游必须容忍 None——6 个口里只有 3 个有对象时，
   接在 4~6 口上的下游会收到 None。

调试：分解节点把本次展开结果（每个口是哪个类）经 ui.psl_preset 回传，
ui/preset_unpack.js 拿它把 6 个输出口的标签改成「序号 · 类名」，切换预设后一眼能
看出顺序对不对。标签只是显示，不参与缓存、也不写进工作流文件。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from comfy_api.latest import io

LOG = logging.getLogger("psl.preset_bus")

SLOT_COUNT = 6      # 分解节点固定的输出口数量；超过就报错
MAX_ENTRIES = 12    # 两侧 autogrow 的槽位上限（分解侧 index 的合法范围由它决定）

_ORDINAL_RE = re.compile(r"(\d+)$")

#: 预设的类型标识。Pack 输出 / Unpack 输入都用它，前端也只允许 PSL_PRESET 之间连线，
#: 免得把 MODEL 之类的东西误接到预设口上。
PresetType = io.Custom("PSL_PRESET")


@dataclass(frozen=True, eq=False, repr=False)
class PSLPreset:
    """一次打包的结果：槽序号（0 基）→ 对象。

    ``eq=False`` 是故意的：dataclass 默认的 ``__eq__`` 会拿 entries 里的值逐个 ``==``，
    而 torch.Tensor 的 ``==`` 返回张量、真值判断直接抛异常；预设只按身份比较就够了。
    entries 视为只读，打包后不要再改（下游可能持有同一份引用）。
    """

    entries: dict[int, Any]

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"<PSLPreset {self.describe()}>"

    def ordered_items(self) -> list[tuple[int, Any]]:
        return sorted(self.entries.items())

    def slot_types(self) -> list[str | None]:
        """前 SLOT_COUNT 个槽各自的类名；没有对象的槽为 None（前端拿来做端口标签）。"""
        return [
            type(self.entries[i]).__name__ if i in self.entries else None
            for i in range(SLOT_COUNT)
        ]

    def describe(self) -> str:
        if not self.entries:
            return "空预设"
        return "、".join(f"槽{ordinal}:{type(value).__name__}"
                        for ordinal, value in self.ordered_items())


def _ordinal(key: str) -> int | None:
    """从 autogrow 展开名里取 0 基序数（input3 / presets.preset3 都行）。"""
    match = _ORDINAL_RE.search(key)
    return int(match.group(1)) if match else None


def _collect_slots(values: dict[str, Any] | None, kind: str) -> dict[int, Any]:
    """把 {展开名: 对象} 按尾部序数重新编号成 {序数: 对象}，并校验名字可解析。"""
    slots: dict[int, Any] = {}
    for key, value in (values or {}).items():
        ordinal = _ordinal(key)
        if ordinal is None:
            # 展开名由 ComfyUI 的 autogrow 机制生成，正常永远不会走到这里；
            # 真走到说明输入名约定变了，宁可显式报错也不要静默丢数据。
            raise ValueError(
                f"{kind}里的展开名 {key!r} 没有尾部数字，无法判断它是第几个槽。"
                "这是 autogrow 输入名约定被破坏（应为 input0 / preset0 这种形式）。"
            )
        slots[ordinal] = value
    return slots


class PSLPresetPack(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.Autogrow.TemplatePrefix(
            input=io.AnyType.Input("input"),
            prefix="input",
            min=0,
            max=MAX_ENTRIES,
        )
        return io.Schema(
            node_id="PSLPresetPack",
            search_aliases=["preset", "预设", "pack", "打包", "bundle", "参数组"],
            display_name="Preset Pack",
            category="utils/preset",
            description=(
                "把若干任意类型的对象（sigmas、采样器、guider、model、条件……）按连线顺序"
                "打成一个预设，从「预设」输出口送出去。输入是可增长列表：连满自动长出下一个口，"
                "断开后自动回收；打包顺序就是输入口序号（input0、input1…）从小到大。"
                "预设只能接 Preset Unpack 的预设输入。"
                "注意：预设是一次运行内的不透明对象，不写进工作流文件，也不能 JSON 序列化。"
            ),
            inputs=[
                io.Autogrow.Input(
                    "inputs",
                    template=template,
                    optional=True,
                    tooltip=(
                        "要打包的对象，任意类型。顺序 = 输入口序号（0 基），"
                        "分解节点按同样的序号把它们从 1..6 号输出口吐出来"
                        "（超过 6 个时分解节点会报错）。"
                    ),
                ),
            ],
            outputs=[
                PresetType.Output(
                    "preset",
                    display_name="预设",
                    tooltip="打包好的 PSL_PRESET；接到 Preset Unpack 的预设输入口。",
                ),
            ],
        )

    @classmethod
    def execute(cls, inputs: dict[str, Any] | None = None) -> io.NodeOutput:
        slots = _collect_slots(inputs, "打包节点的输入")
        preset = PSLPreset(slots)
        if slots:
            LOG.debug("打包预设：%s", preset.describe())
        else:
            LOG.debug("打包预设：空预设（一个输入都没连）")
        return io.NodeOutput(preset)


class PSLPresetUnpack(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.Autogrow.TemplatePrefix(
            input=PresetType.Input("preset"),
            prefix="preset",
            min=1,
            max=MAX_ENTRIES,
        )
        outputs = [
            io.AnyType.Output(
                f"output_{i}",
                display_name=f"输出 {i}",
                tooltip=f"预设里槽 {i - 1} 的对象；该槽为空时输出 None。",
            )
            for i in range(1, SLOT_COUNT + 1)
        ]
        return io.Schema(
            node_id="PSLPresetUnpack",
            search_aliases=["preset", "预设", "unpack", "解包", "unbundle", "切换"],
            display_name="Preset Unpack (6 Outputs)",
            category="utils/preset",
            description=(
                "接收一条或多条预设，按「预设序号」取出其中一条并按顺序拆成 6 路输出："
                "预设里槽 0 的对象走输出 1、槽 1 走输出 2，依此类推。"
                "预设里的对象超过 6 个（或占到序数 6 及以上的槽）会直接报错；"
                "不足 6 个时，多出来的输出口输出 None（下游必须容忍 None，否则会在下游报错）。"
                "输出口是 Any 类型，可以接任意具体类型的输入，但也意味着顺序接错不会被前端拦下，"
                "只会在下游运行时报错；运行后端口标签会显示每个口实际装的是哪个类，可用来核对顺序。"
            ),
            # 输出节点：不接下游也能「运行到此节点」单独把预设拆开看标签。
            is_output_node=True,
            inputs=[
                io.Autogrow.Input(
                    "presets",
                    template=template,
                    optional=True,
                    tooltip=(
                        "一条或多条预设，按输入口序号（0 基）编号；预设序号选第几条。"
                        "连第二条会自动长出 preset1，断开后自动回收。"
                    ),
                ),
                io.Int.Input(
                    "index",
                    display_name="预设序号",
                    default=0,
                    min=0,
                    max=MAX_ENTRIES - 1,
                    step=1,
                    tooltip=(
                        "用第几条预设，从 0 开始，对应预设输入口的序号（preset0 就是 0）。"
                        "这个值进 prompt、参与缓存签名：换一条预设会让本节点及其下游重跑。"
                    ),
                ),
            ],
            outputs=outputs,
        )

    @classmethod
    def execute(cls, presets: dict[str, Any] | None = None,
                index: int = 0) -> io.NodeOutput:
        slots = _collect_slots(presets, "分解节点的预设输入")

        try:
            index = int(index)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"预设序号必须是整数，实际是 {index!r}") from exc

        if index not in slots:
            connected = "、".join(str(ordinal) for ordinal in sorted(slots)) or "无"
            raise ValueError(
                f"预设序号 {index} 没有对应的输入：当前连了这些预设输入 —— {connected}。"
                "序号从 0 开始，按输入口从上往下数。"
            )

        preset = slots[index]
        if not isinstance(preset, PSLPreset):
            raise TypeError(
                f"预设输入 #{index} 收到的不是 PSL_PRESET（实际是 {type(preset).__name__}）。"
                "常见原因：这条线是从 Any Switch 之类的 * 输出接过来的，"
                "或者上游节点被静音/绕过后把空值透传了下来；"
                "预设输入只该接 Preset Pack 的「预设」输出。"
            )

        if len(preset) > SLOT_COUNT or any(
            ordinal < 0 or ordinal >= SLOT_COUNT for ordinal in preset.entries
        ):
            raise ValueError(
                f"预设输入 #{index} 不能分解：它含 {len(preset)} 个对象，占用的槽是 "
                f"{sorted(preset.entries)}，而本节点只有 {SLOT_COUNT} 个输出口"
                f"（槽 0..{SLOT_COUNT - 1}）。内容：{preset.describe()}。"
                "请减少打包输入，或把它拆成多条预设分别接到不同输入口、用预设序号切换。"
            )

        values = [preset.entries.get(ordinal) for ordinal in range(SLOT_COUNT)]
        if not preset.entries:
            # 空预设是合法输入（全部输出 None），但几乎总是接错/忘连，给一条明显的警告。
            LOG.warning("预设 #%d 是空的：%d 个输出口全部输出 None", index, SLOT_COUNT)
        else:
            LOG.debug("分解预设 #%d：%s", index, preset.describe())

        payload = {
            "index": index,
            "count": len(preset),
            "slots": preset.slot_types(),
        }
        # ui 里的值必须包一层 list：execution.py 合并多个节点的 ui 时按 key 迭代展开。
        return io.NodeOutput(*values, ui={"psl_preset": [payload]})
