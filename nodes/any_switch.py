"""Any Switch — 可视化多路开关：勾选第几路就输出第几路，或随机选一路。

输入是 Any 类型的可增长列表（io.Autogrow，核心 ComfyAnd/Or 同款机制）：
前端渲染器自动管理槽位（连满自动加、断开自动收），execute 收到的
``inputs`` 字典只包含**已连接**的输入，键是模板序数名（实测展开为
input0、input1…，0 基无下划线；兼容带组前缀的 inputs.input0 与旧式
input_0 两种写法——序数一律取尾部数字）。

选择语义：
- 手动模式：输出 selection 指向的那一路；该路未连接或未选择则输出 None
  （下游收到 None 等价于没连线，需要容忍 None）。
- 随机模式：输出第 ``rand_seed % 已连接路数`` 路（已连接路按序数升序排好
  后取下标）。随机数来自节点自带的「随机数」控件——ComfyUI 原生 seed 控件
  （整数输入框 + 骰子按钮 + randomize/increment/decrement/fixed 下拉，
  KSampler noise_seed 同款），不再掷任何内部随机数：
  * 下拉 fixed（默认）：随机数不变 ⇒ 选路不变，且随机数进 prompt 参与
    缓存签名、其余分量也不变 ⇒ 重复排队**命中节点缓存、不重跑**；
  * 下拉 randomize：每跑结束自动换值 ⇒ 每跑换个随机数、换个路。
  前端排队时不掷骰子、运行后也不把命中路回写 selection（两者都会污染
  签名、破坏上面这条缓存语义）；命中高亮由 UI-only 变量记录。

选中状态、模式与随机数都是普通 widget：进 prompt（参与缓存签名）也随工作流
文件持久化，刷新/换工作流不丢（seed 控件的下拉项本身 serialize=false，
不持久化也不进签名——与核心 seed 控件行为一致）。前端 ui.psl_pick 回传
实际输出的序数，用于把高亮同步到命中的那一路。

条目名（面板里那行「输入 N」）由前端双击改名，存 labels_json 隐藏 widget：
前端把它的 options.serialize 置 false，于是它不进 prompt（改名不该让下游
缓存失效），但 widget 值照旧随工作流文件保存。backend 只是声明了这个输入
以免前端脚本未生效时多传 kwargs 报错，正常收不到、也不消费。
"""

import re

from comfy_api.latest import io

_MAX_INPUTS = 10
_ORDINAL_RE = re.compile(r"(\d+)$")


def _ordinal(key: str):
    """从 autogrow 键（input_3 / inputs.input_3 皆可）解析 0 基序数。"""
    m = _ORDINAL_RE.search(key)
    return int(m.group(1)) if m else None


class AnySwitch(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.Autogrow.TemplatePrefix(
            input=io.AnyType.Input("input"),
            prefix="input",
            min=1,
            max=_MAX_INPUTS,
        )
        return io.Schema(
            node_id="AnySwitch",
            search_aliases=["switch", "any", "切换", "开关", "选择", "随机", "random"],
            display_name="Any Switch",
            category="utils/switch",
            description=(
                "可视化多路开关：面板里勾选第几路就输出第几路（单选），不选则输出"
                " None。输入是 Any 可增长列表——在画布上连满后会自动长出下一个输入"
                "口。模式可切换为随机：按节点自带「随机数」控件的值确定性选路"
                "（rand_seed % 路数）——控件默认 fixed：随机数不变则选路不变、"
                "重复排队命中缓存不重跑；设 randomize 时每跑自动换值、每跑换路。"
                "下游节点需要容忍 None。"
            ),
            is_output_node=True,
            inputs=[
                io.Autogrow.Input(
                    "inputs",
                    template=template,
                    optional=True,
                    tooltip="任意类型的可增长输入列表。面板里勾选哪路就输出哪路。",
                ),
                io.Combo.Input(
                    "mode",
                    options=["manual", "random"],
                    default="manual",
                    tooltip=(
                        "manual：手动勾选，输出勾选的那一路（由前端面板控制）。\n"
                        "random：按「随机数」控件的值确定性选路（rand_seed % 路数）："
                        "fixed（默认）时随机数不变则选路不变、命中缓存不重跑；"
                        "randomize 时每跑自动换值、每跑换路。"
                    ),
                ),
                io.String.Input(
                    "selection",
                    default="",
                    tooltip=(
                        "当前选中的输入序数（0 基，字符串），由前端面板维护；"
                        "空串表示未选择。不要手填。"
                    ),
                ),
                io.String.Input(
                    "labels_json",
                    default="{}",
                    optional=True,
                    tooltip=(
                        "各路输入的条目名（JSON 对象，键是 0 基序数、值是用户双击改的名字），"
                        "由前端维护并随工作流文件持久化；前端会把它标记为不参与 prompt "
                        "序列化，所以后端正常收不到，仅作兼容保留。"
                    ),
                ),
                # 必须排在所有既有 widget 之后：前端按位置恢复 widgets_values，
                # 新 widget 插在中间会把旧工作流存好的值灌错控件。
                io.Int.Input(
                    "rand_seed",
                    display_name="随机数",
                    default=0,
                    min=0,
                    max=0xffffffffffffffff,
                    # 传枚举字符串 = 下拉默认停在该档（前端按 typeof string 取默认，
                    # 核心 PrimitiveInt 同款写法）；默认 fixed：随机数不变则选路不变、
                    # 重复排队命中缓存。想要开箱即随机就改回 True / .randomize。
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    optional=True,
                    tooltip=(
                        "随机数（ComfyUI 原生 seed 控件：骰子按钮 + fixed/randomize/"
                        "increment/decrement 下拉，默认 fixed）。随机模式按它选路——"
                        "第 rand_seed % 已连接路数 路。fixed 时随机数不变则选路不变，"
                        "且重复排队命中缓存、不重跑；randomize 时每跑结束自动换值、"
                        "每跑换路。随机数本身进 prompt 参与缓存签名；下拉项不持久化"
                        "（与核心 seed 控件一致）。"
                    ),
                ),
            ],
            hidden=[io.Hidden.unique_id],
            outputs=[io.AnyType.Output("output", display_name="输出")],
        )

    @classmethod
    def execute(cls, inputs: dict = None, mode="manual", selection="", rand_seed=None, labels_json="{}"):
        del labels_json   # UI-only（条目名）：后端不消费，形参仅防前端脚本未生效时报多余 kwarg
        # rand_seed 正常总是由前端传来（带默认值的普通 widget）；手搓 API prompt
        # 漏传时由这里的 Python 默认值 None 兜住，按 0 处理。
        values = dict(inputs or {})

        pick = None   # 命中的 0 基序数；None 表示无有效选择
        if mode == "random":
            # 随机模式：按「随机数」控件的值确定性选路，不掷任何内部随机数。
            # 同一随机数 => 同一路；缓存签名各分量（含 selection）都不变
            # => 重复排队命中缓存。负数也安全：Python 取模落在 [0, n)。
            seed = int(rand_seed) if rand_seed is not None else 0
            keys = sorted(values.keys(), key=lambda k: (_ordinal(k) is None, _ordinal(k) or 0))
            if keys:
                pick = _ordinal(keys[seed % len(keys)])
        elif selection.strip().lstrip("-").isdigit():
            want = str(int(selection.strip()))
            for k in values:
                if str(_ordinal(k)) == want:
                    pick = int(want)
                    break

        out = None
        if pick is not None:
            for k, v in values.items():
                if _ordinal(k) == pick:
                    out = v
                    break
        # ui 值包一层 list：execution 合并多个 ui 时按 key 把值当可迭代展开
        return io.NodeOutput(out, ui={"psl_pick": [pick]})
