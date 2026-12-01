# -*- coding: utf-8 -*-
"""验证 moss_image_speedup 的缓存决策、sigma 空间外推与节点契约。

被测模块只依赖 comfy 的 model_prefetch / patcher_extension / model_management、
comfy.ldm.flux.layers.timestep_embedding 与 comfy_api.latest.io；这里在加载期间
桩掉它们（加载完立即还原 sys.modules），因此不需要 ComfyUI 服务、不需要模型、
也不需要 GPU。torch 是真的，缓存的张量搬运与 lerp 外推都是真实计算。

    cd ComfyUI
    ../python/python.exe custom_nodes/psl_comfyui_utilities/tests/test_moss_image_speedup.py
"""

import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "nodes" / "moss_image_speedup.py"

_STUBBED_NAMES = (
    "comfy",
    "comfy.model_management",
    "comfy.model_prefetch",
    "comfy.patcher_extension",
    "comfy.ldm",
    "comfy.ldm.flux",
    "comfy.ldm.flux.layers",
    "comfy_api",
    "comfy_api.latest",
    "comfy_api.latest.io",
)
_PREVIOUS_MODULES = {name: sys.modules.get(name) for name in _STUBBED_NAMES}


def _make_module(name, path=()):
    module = types.ModuleType(name)
    if path:
        module.__path__ = list(path)
    return module


class _Input:
    def __init__(self, name, **kwargs):
        self.name = name
        self.kwargs = kwargs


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


class _WrappersMP:
    APPLY_MODEL = "apply_model"
    OUTER_SAMPLE = "outer_sample"


def _install_stubs():
    io_module = _make_module("comfy_api.latest.io")
    io_module.ComfyNode = _ComfyNode
    io_module.Schema = _Schema
    io_module.NodeOutput = _NodeOutput
    io_module.Model = _IOType("model")
    io_module.Boolean = _IOType("boolean")
    io_module.Float = _IOType("float")
    io_module.Int = _IOType("int")
    io_module.Combo = _IOType("combo")

    latest = _make_module("comfy_api.latest")
    latest.io = io_module
    comfy_api = _make_module("comfy_api", ("",))

    comfy = _make_module("comfy", ("",))

    model_management = _make_module("comfy.model_management")
    model_management.get_free_memory = lambda device: 8 * 1024 ** 3

    model_prefetch = _make_module("comfy.model_prefetch")

    @contextlib.contextmanager
    def pause_malloc_graph(sync=False):
        yield

    model_prefetch.pause_malloc_graph = pause_malloc_graph

    patcher_extension = _make_module("comfy.patcher_extension")
    patcher_extension.WrappersMP = _WrappersMP

    ldm = _make_module("comfy.ldm", ("",))
    flux = _make_module("comfy.ldm.flux", ("",))
    layers = _make_module("comfy.ldm.flux.layers")

    def timestep_embedding(timestep, dim):
        return timestep.reshape(-1, 1).expand(-1, dim).float()

    layers.timestep_embedding = timestep_embedding

    sys.modules.update({
        "comfy": comfy,
        "comfy.model_management": model_management,
        "comfy.model_prefetch": model_prefetch,
        "comfy.patcher_extension": patcher_extension,
        "comfy.ldm": ldm,
        "comfy.ldm.flux": flux,
        "comfy.ldm.flux.layers": layers,
        "comfy_api": comfy_api,
        "comfy_api.latest": latest,
        "comfy_api.latest.io": io_module,
    })
    comfy.model_management = model_management
    comfy.model_prefetch = model_prefetch
    comfy.patcher_extension = patcher_extension
    comfy.ldm = ldm
    comfy_api.latest = latest


def _restore_modules():
    for name, previous in _PREVIOUS_MODULES.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


try:
    _install_stubs()
    _spec = importlib.util.spec_from_file_location("moss_image_speedup_ut", MODULE_PATH)
    mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod)
finally:
    _restore_modules()


# ---------------------------------------------------------------------------
# 假模型与假 executor
# ---------------------------------------------------------------------------

class _EmbedderLayer:
    in_features = 8
    weight = torch.zeros(8, 8, dtype=torch.float32)


class _TimeEmbedding:
    """可下标访问（[0].in_features）又可调用（返回 embedding 本身）。

    stub 的 timestep_embedding 把 sigma 原样铺成 [1, 8]，因此 indicator 的每个
    分量都等于 sigma，相邻两步的 embedding drift 就是 |s1 - s0| / s0。
    """

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return _EmbedderLayer()

    def __call__(self, embedding):
        return embedding


class _CacheModel:
    def __init__(self, patches_uuid=None):
        self.diffusion_model = types.SimpleNamespace(time_embedding=_TimeEmbedding())
        self.current_patcher = (types.SimpleNamespace(patches_uuid=patches_uuid)
                                if patches_uuid is not None else None)


class _ExactExecutor:
    """完整前向返回 x + sigma（可区分“真跑”和“回放缓存”）。"""

    def __init__(self, model):
        self.class_obj = model
        self.calls = 0

    def __call__(self, x, t, *args, transformer_options=None, **kwargs):
        self.calls += 1
        return x + torch.full_like(x, float(t))


def _run(cache, executor, sigma, schedule):
    x = torch.zeros(2, 2)
    return cache(executor, x, torch.tensor(sigma), transformer_options={"sample_sigmas": schedule})


_SCHEDULE = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]  # 6 步；percent = step / 4


# ---------------------------------------------------------------------------
# 步信息与 sigma 空间外推
# ---------------------------------------------------------------------------

def test_step_info_reads_percent_from_schedule():
    options = {"sample_sigmas": _SCHEDULE}
    sigma, percent = mod._SpeedupCache._step_info(torch.tensor(0.6), options)
    assert abs(sigma - 0.6) < 1e-6, sigma
    assert abs(percent - 0.5) < 1e-9, percent  # step 2 / (6 - 2)

    sigma, percent = mod._SpeedupCache._step_info(torch.tensor(0.9), options)
    assert abs(sigma - 0.9) < 1e-6 and abs(percent - 0.25) < 1e-9, (sigma, percent)  # 最近的 0.8 -> step 1

    assert mod._SpeedupCache._step_info(None, options) is None
    assert mod._SpeedupCache._step_info(torch.tensor(0.6), {}) is None


def test_replay_with_one_delta_is_the_delta_itself():
    cache = mod._SpeedupCache(0.3, 0.0, 1.0, 3, "cpu")
    state = mod._StreamState()
    state.deltas = [(0.5, torch.full((2, 2), 1.0))]
    out = cache._replay(state, torch.zeros(2, 2), 0.5)
    assert torch.equal(out, torch.full((2, 2), 1.0)), out


def test_replay_extrapolates_the_secant_in_sigma_space():
    cache = mod._SpeedupCache(0.3, 0.0, 1.0, 3, "cpu")
    state = mod._StreamState()
    # 最新在前：sigma 0.5 -> delta 1.0；上一条 sigma 0.8 -> delta 2.0
    state.deltas = [(0.5, torch.full((2, 2), 1.0)), (0.8, torch.full((2, 2), 2.0))]

    # sigma 与最新一条相同：不做外推，直接回放
    out = cache._replay(state, torch.zeros(2, 2), 0.5)
    assert torch.allclose(out, torch.full((2, 2), 1.0)), out

    # 反向跑（sigma 变大）也退化为不回放外推
    out = cache._replay(state, torch.zeros(2, 2), 0.6)
    assert torch.allclose(out, torch.full((2, 2), 1.0)), out

    # f = (0.2 - 0.5) / (0.5 - 0.8) = 1.0 -> lerp(prev, latest, 2.0) = 2*latest - prev = 0
    out = cache._replay(state, torch.zeros(2, 2), 0.2)
    assert torch.allclose(out, torch.zeros(2, 2)), out

    # f = 5 被 clamp 到 1.5 -> lerp(prev, latest, 2.5) = -0.5
    out = cache._replay(state, torch.zeros(2, 2), -1.0)
    assert torch.allclose(out, torch.full((2, 2), -0.5)), out


# ---------------------------------------------------------------------------
# 缓存决策
# ---------------------------------------------------------------------------

def test_first_step_runs_full_then_replays_on_zero_drift():
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    executor = _ExactExecutor(_CacheModel())

    out = _run(cache, executor, 0.8, _SCHEDULE)
    assert executor.calls == 1, executor.calls  # 没有缓存，必须真跑
    assert torch.allclose(out, torch.full((2, 2), 0.8)), out

    out = _run(cache, executor, 0.8, _SCHEDULE)
    assert executor.calls == 1, executor.calls  # drift 0 < 阈值 -> 回放
    assert torch.allclose(out, torch.full((2, 2), 0.8)), out

    state = next(iter(cache.streams.values()))
    assert (state.full_steps, state.cache_hits) == (1, 1), (state.full_steps, state.cache_hits)


def test_drift_above_threshold_forces_full_forward():
    low = mod._SpeedupCache(0.05, 0.0, 1.0, 3, "cpu")  # drift 0.25 > 0.05
    executor = _ExactExecutor(_CacheModel())
    _run(low, executor, 0.8, _SCHEDULE)
    out = _run(low, executor, 0.6, _SCHEDULE)
    assert executor.calls == 2, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.6)), out  # 真跑了这一步

    high = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    executor = _ExactExecutor(_CacheModel())
    _run(high, executor, 0.8, _SCHEDULE)
    out = _run(high, executor, 0.6, _SCHEDULE)
    assert executor.calls == 1, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.8)), out  # 回放上一步的 delta


def test_cache_window_gates_skips():
    inside = mod._SpeedupCache(2.0, 0.5, 1.0, 3, "cpu")  # sigma 0.6 -> percent 0.5
    executor = _ExactExecutor(_CacheModel())
    _run(inside, executor, 0.8, _SCHEDULE)
    out = _run(inside, executor, 0.6, _SCHEDULE)
    assert executor.calls == 1, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.8)), out

    outside = mod._SpeedupCache(2.0, 0.0, 0.4, 3, "cpu")  # percent 0.5 超出窗口
    executor = _ExactExecutor(_CacheModel())
    _run(outside, executor, 0.8, _SCHEDULE)
    out = _run(outside, executor, 0.6, _SCHEDULE)
    assert executor.calls == 2, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.6)), out


def test_max_consecutive_skips_forces_a_refresh():
    # 等间距 schedule + delta 正比于 sigma 时，两条历史做 secant 外推的结果正好等于真值，
    # 于是只靠 executor.calls 就能判断哪一步是真跑、哪一步是回放。
    schedule = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.0]  # percent = step / 5
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 1, "cpu")
    executor = _ExactExecutor(_CacheModel())

    values = [round(_run(cache, executor, sigma, schedule)[0, 0].item(), 6)
              for sigma in (0.9, 0.8, 0.7, 0.6)]
    assert executor.calls == 2, executor.calls  # full, cached, full, cached
    assert values == [0.9, 0.9, 0.7, 0.6], values


def test_backwards_sigma_starts_a_new_run():
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    executor = _ExactExecutor(_CacheModel())
    _run(cache, executor, 0.8, _SCHEDULE)
    _run(cache, executor, 0.6, _SCHEDULE)
    assert executor.calls == 1, executor.calls

    out = _run(cache, executor, 0.8, _SCHEDULE)  # sigma 变大 = 新一轮采样
    assert executor.calls == 2, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.8)), out


def test_patch_change_drops_cached_deltas():
    model = _CacheModel(patches_uuid="before")
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    executor = _ExactExecutor(model)
    _run(cache, executor, 0.8, _SCHEDULE)
    _run(cache, executor, 0.6, _SCHEDULE)
    assert executor.calls == 1, executor.calls

    model.current_patcher = types.SimpleNamespace(patches_uuid="after")
    out = _run(cache, executor, 0.4, _SCHEDULE)  # 权重变了，必须真跑
    assert executor.calls == 2, executor.calls
    assert torch.allclose(out, torch.full((2, 2), 0.4)), out
    state = next(iter(cache.streams.values()))
    assert len(state.deltas) == 1, len(state.deltas)


def test_store_delta_keeps_cpu_tensors_on_cpu_and_bounds_history():
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    state = mod._StreamState()
    for sigma in (0.9, 0.6, 0.3):
        delta = torch.full((2, 2), sigma)
        cache._store_delta(state, delta, sigma)
        stored = state.deltas[0][1]
        assert stored.device.type == "cpu", stored.device
        assert stored.data_ptr() != delta.data_ptr()  # 缓存独立于前向的张量
    assert [sigma for sigma, _ in state.deltas] == [0.3, 0.6], state.deltas
    assert torch.allclose(state.deltas[0][1], torch.full((2, 2), 0.3))


def test_sampling_scope_resets_before_and_finishes_after():
    cache = mod._SpeedupCache(2.0, 0.0, 1.0, 3, "cpu")
    cache.streams = {"stale": mod._StreamState()}
    scope = mod._SamplingScope(cache)
    seen = {}

    def executor(*args, **kwargs):
        seen["streams"] = dict(cache.streams)
        return "result"

    assert scope(executor) == "result"
    assert seen["streams"] == {}, seen["streams"]
    assert cache.streams == {}, cache.streams


# ---------------------------------------------------------------------------
# 节点契约
# ---------------------------------------------------------------------------

def test_schema_contract():
    schema = mod.MOSSImageSpeedup.GET_SCHEMA()
    assert schema.node_id == "MOSSImageSpeedup"
    assert schema.display_name == "MOSS-Image Speedup"
    assert schema.category == "MOSS-Image/speedup"
    assert [item.name for item in schema.inputs] == [
        "model", "enable_cache", "cache_threshold", "target_error",
        "cache_start_percent", "cache_end_percent", "max_consecutive_skips",
        "cache_device", "debug_log",
    ], [item.name for item in schema.inputs]
    assert schema.outputs == [("output", "model")], schema.outputs


_MossTransformer = type("MOSSImageTransformer", (), {})


class _NodeModel:
    def __init__(self, diffusion_model):
        self._diffusion_model = diffusion_model
        self.wrappers = {}
        self.clones = 0

    def get_model_object(self, name):
        assert name == "diffusion_model", name
        return self._diffusion_model

    def clone(self):
        self.clones += 1
        duplicate = _NodeModel(self._diffusion_model)
        duplicate.wrappers = dict(self.wrappers)
        return duplicate

    def remove_wrappers_with_key(self, section, key):
        self.wrappers.pop((section, key), None)

    def add_wrapper_with_key(self, section, key, wrapper):
        assert isinstance(wrapper, object)
        self.wrappers[(section, key)] = wrapper


def test_execute_rejects_non_moss_models():
    model = _NodeModel(object())  # 类型名不是 MOSSImageTransformer / MOSSImage
    try:
        mod.MOSSImageSpeedup.execute(model, True, 0.3, 0.05, 0.15, 0.9, 3, "cpu")
    except ValueError as error:
        assert "MOSSImageSpeedup only supports MOSS-Image" in str(error), error
    else:
        raise AssertionError("非 MOSS-Image 模型必须报错")


def test_execute_disabled_passes_the_model_through():
    model = _NodeModel(_MossTransformer())
    output = mod.MOSSImageSpeedup.execute(model, False, 0.3, 0.05, 0.15, 0.9, 3, "cpu")
    assert output.values == (model,), output.values
    assert model.clones == 0, model.clones


def test_execute_registers_apply_model_and_outer_sample_wrappers():
    model = _NodeModel(_MossTransformer())
    output = mod.MOSSImageSpeedup.execute(model, True, 0.7, 0.02, 0.1, 0.8, 2, "cpu", True)
    patched = output.values[0]
    assert model.clones == 1, model.clones

    cache = patched.wrappers[(_WrappersMP.APPLY_MODEL, "moss_image_speedup")]
    assert isinstance(cache, mod._SpeedupCache), cache
    assert (cache.threshold, cache.start_percent, cache.end_percent) == (0.7, 0.1, 0.8), cache.__dict__
    assert (cache.target_error, cache.max_consecutive_skips, cache.cache_device, cache.debug) == (0.02, 2, "cpu", True)

    scope = patched.wrappers[(_WrappersMP.OUTER_SAMPLE, "moss_image_speedup")]
    assert isinstance(scope, mod._SamplingScope) and scope.cache is cache, scope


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
