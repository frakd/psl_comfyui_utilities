# -*- coding: utf-8 -*-
"""隔离 sys.modules 桩污染。

部分测试文件（test_h3_prompt_weight / test_h3_av_lora_merge / test_prompt_weight_patch）
为了脱离服务端加载节点模块，会把手工构造的假 comfy / comfy_api / comfy_extras /
folder_paths 模块写进 sys.modules。pytest 默认在单进程内收集全部测试文件，
这些桩若残留会遮蔽真实的 ComfyUI 包，排在后面的测试文件（lora_step_schedule、
rtx_chunked_combine、video_match_v2 等）在收集期导入真实符号时就会报
AttributeError / ImportError。

做法：每个测试文件被收集（导入）之前，一旦发现某个根包里混入了桩模块，就把
该根包整族（comfy / comfy.* 全部）从 sys.modules 清掉，让后续导入重新建立一致
的模块代际。只删桩、保留真实子模块是不行的：comfy 是没有 __init__.py 的命名
空间包，父对象被替换后重新生成的父包不会挂回旧的 comfy.system_memory 等子模块，
属性访问仍会失败。

桩的判定：types.ModuleType 手工构造的模块没有 __spec__；真实模块由 import 机制
加载，必有 __spec__（普通模块有 origin，命名空间包 origin 为 None 但有非空 __path__）。
"""

import sys

import pytest

_POLLUTING_ROOTS = ("comfy", "comfy_api", "comfy_extras", "folder_paths")


def _looks_like_stub(module) -> bool:
    spec = getattr(module, "__spec__", None)
    if spec is None:
        return True
    if getattr(spec, "origin", None) is not None:
        return False
    return not getattr(module, "__path__", None)


def _purge_polluted_roots() -> None:
    polluted = {
        name.split(".")[0]
        for name, module in list(sys.modules.items())
        if name.split(".")[0] in _POLLUTING_ROOTS and _looks_like_stub(module)
    }
    if not polluted:
        return
    for name in list(sys.modules):
        if name.split(".")[0] in polluted:
            sys.modules.pop(name, None)


@pytest.hookimpl(tryfirst=True)
def pytest_collectstart(collector):
    # pytest_collect_file 在目录收集阶段就会对全部文件触发、早于任何导入，
    # 清不到上一个文件导入时注入的桩；collectstart 才是"该节点即将开始收集"，
    # 对 Module 收集器而言发生在模块导入之前。
    if isinstance(collector, pytest.Module):
        _purge_polluted_roots()