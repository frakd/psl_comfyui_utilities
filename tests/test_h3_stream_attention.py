# -*- coding: utf-8 -*-
"""验证 H3 attention out_proj 分块写回与官方分段 gate 数学等价。"""
import importlib.util
import sys
import types
from pathlib import Path

NODES_DIR = Path(__file__).resolve().parents[1] / "nodes"
FAIL = []


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + (f"  <- {detail}" if detail and not condition else ""))
    if not condition:
        FAIL.append(name)


try:
    import torch
except ImportError:
    print("SKIP  需要 torch")
    raise SystemExit(0)

_STUB_NAMES = (
    "comfy",
    "comfy.ldm",
    "comfy.ldm.minimax",
    "comfy.ldm.minimax.model",
    "comfy.model_management",
    "comfy.model_prefetch",
    "comfy_extras",
    "comfy_extras.nodes_sparse_attention",
    "comfy_api",
    "comfy_api.latest",
)
_PREVIOUS = {name: sys.modules.get(name) for name in _STUB_NAMES}


def _restore_modules():
    for name, previous in _PREVIOUS.items():
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def _mod_row(vecs, row, dtype):
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


comfy = types.ModuleType("comfy")
comfy.__path__ = []
sys.modules["comfy"] = comfy

ldm = types.ModuleType("comfy.ldm")
ldm.__path__ = []
sys.modules["comfy.ldm"] = ldm
comfy.ldm = ldm

minimax = types.ModuleType("comfy.ldm.minimax")
minimax.__path__ = []
sys.modules["comfy.ldm.minimax"] = minimax
ldm.minimax = minimax

minimax_model = types.ModuleType("comfy.ldm.minimax.model")
minimax_model._mod_row = _mod_row
minimax_model._mod_scale_shift = _mod_scale_shift
minimax_model._mod_gate = _mod_gate
sys.modules["comfy.ldm.minimax.model"] = minimax_model
minimax.model = minimax_model

comfy_api = types.ModuleType("comfy_api")
comfy_api.__path__ = []
sys.modules["comfy_api"] = comfy_api

latest = types.ModuleType("comfy_api.latest")
latest.io = types.SimpleNamespace(ComfyNode=object, Schema=object)
comfy_api.latest = latest
sys.modules["comfy_api.latest"] = latest


class _Pause:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


model_management = types.ModuleType("comfy.model_management")
model_management.cast_to = lambda tensor, device=None: tensor
sys.modules["comfy.model_management"] = model_management
comfy.model_management = model_management

model_prefetch = types.ModuleType("comfy.model_prefetch")
model_prefetch.pause_malloc_graph = lambda: _Pause()
sys.modules["comfy.model_prefetch"] = model_prefetch
comfy.model_prefetch = model_prefetch

comfy_extras = types.ModuleType("comfy_extras")
comfy_extras.__path__ = []
sys.modules["comfy_extras"] = comfy_extras

sparse_attention = types.ModuleType("comfy_extras.nodes_sparse_attention")
sparse_attention.PRODUCER_CHUNK = 2
sparse_attention.h3_eligible = lambda *args, **kwargs: True
sys.modules["comfy_extras.nodes_sparse_attention"] = sparse_attention
comfy_extras.nodes_sparse_attention = sparse_attention

spec = importlib.util.spec_from_file_location(
    "psl_h3_stream_attention", NODES_DIR / "h3_stream_attention.py"
)
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except Exception:
    _restore_modules()
    raise


class FakeAttention(torch.nn.Module):
    def __init__(self, hidden, inner):
        super().__init__()
        self.proj = torch.nn.Linear(hidden, inner, bias=False)
        self.out_proj = FakeOutProj(inner, hidden)

    def forward(self, x, rope_freqs=None, transformer_options=None):
        return self.out_proj(self.proj(x))


class FakeOutProj(torch.nn.Module):
    def __init__(self, inner, hidden):
        super().__init__()
        self.linear = torch.nn.Linear(inner, hidden, bias=False)
        self.calls = []

    def forward(self, x):
        self.calls.append(int(x.shape[0]))
        return self.linear(x)


def _make_block(hidden, inner, mods):
    block = types.SimpleNamespace()
    block.adaln_proj = lambda t_emb: mods
    block.norm1 = torch.nn.Identity()
    block.norm2 = torch.nn.Identity()
    block.attn = FakeAttention(hidden, inner)
    block.mlp = torch.nn.Linear(hidden, hidden, bias=False)
    return block


def _reference_forward(block, x, mod_segments, attention=None):
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(None)
    h = _mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
    attn = block.attn if attention is None else attention
    other = attn(h, rope_freqs=None, transformer_options={})
    x = _mod_gate(x, gate_msa, other, mod_segments)
    h = _mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
    return _mod_gate(x, gate_mlp, block.mlp(h), mod_segments)


def _copy_weights(dst, src):
    dst.attn.proj.load_state_dict(src.attn.proj.state_dict())
    dst.attn.out_proj.linear.load_state_dict(src.attn.out_proj.linear.state_dict())
    dst.mlp.load_state_dict(src.mlp.state_dict())


def _patch_stream(block, chunk_size):
    out_proj = block.attn.out_proj
    out_proj.forward = types.MethodType(
        module._make_out_proj_forward(out_proj.forward, chunk_size), out_proj
    )
    block.forward = types.MethodType(
        module._make_block_forward(_mod_scale_shift, _mod_gate, _mod_row), block
    )
    return block


def _case(segments, chunk_size, label):
    torch.manual_seed(0)
    hidden, inner, n = 4, 8, 9
    gate_msa = torch.randn(2, hidden)
    gate_mlp = torch.randn(2, hidden)
    zero = torch.zeros(2, hidden)
    mods = (zero, zero, gate_msa, zero.clone(), zero.clone(), gate_mlp)
    ref = _make_block(hidden, inner, mods)
    stream = _make_block(hidden, inner, mods)
    _copy_weights(stream, ref)

    x_ref = torch.randn(n, hidden)
    x_stream = x_ref.clone()

    expected = _reference_forward(ref, x_ref, segments)
    _patch_stream(stream, chunk_size)
    actual = stream.forward(x_stream, None, segments, None)

    check(f"{label}: block output matches dense path", torch.allclose(actual, expected, atol=1e-6),
          f"max diff {(actual - expected).abs().max().item():.3g}")
    check(f"{label}: out_proj was chunked", stream.attn.out_proj.calls == [chunk_size] * (n // chunk_size) + ([n % chunk_size] if n % chunk_size else []),
          f"calls={stream.attn.out_proj.calls}")
    check(f"{label}: reference out_proj called once", ref.attn.out_proj.calls == [n],
          f"calls={ref.attn.out_proj.calls}")


# 覆盖 chunk 跨越分段边界、chunk 小于/大于 N、逐 token row 三种情况。
_case([(0, 4, 0), (4, 9, 1)], 2, "plain segments")
_case([(0, 4, torch.tensor([0, 1, 0, 1])), (4, 9, 1)], 3, "tensor rows")
_case([(0, 4, 0), (4, 9, 1)], 128, "single chunk")

# 没有 context 时 out_proj 必须原样透传。
torch.manual_seed(1)
hidden, inner, n = 4, 8, 5
block = _make_block(hidden, inner, (torch.zeros(2, hidden),) * 2 + (torch.ones(2, hidden),) * 4)
_patch_stream(block, 2)
out = torch.randn(n, inner)
full = block.attn.out_proj(out)
ref_out = torch.nn.functional.linear(out, block.attn.out_proj.linear.weight)
check("no context: out_proj passes through", torch.allclose(full, ref_out, atol=1e-6))
check("no context: out_proj not chunked", block.attn.out_proj.calls == [n],
      f"calls={block.attn.out_proj.calls}")

# attention 自己返回完整 other、不调用 out_proj 时，block 必须回退到普通 gate。
torch.manual_seed(2)
hidden, inner, n = 4, 8, 9
gate_msa = torch.randn(2, hidden)
gate_mlp = torch.randn(2, hidden)
zero = torch.zeros(2, hidden)
mods = (zero, zero, gate_msa, zero.clone(), zero.clone(), gate_mlp)
ref = _make_block(hidden, inner, mods)
stream = _make_block(hidden, inner, mods)
_copy_weights(stream, ref)
x_ref = torch.randn(n, hidden)
x_stream = x_ref.clone()
segments = [(0, 4, 0), (4, 9, 1)]


def full_attention(h, rope_freqs=None, transformer_options=None):
    return ref.attn.out_proj(ref.attn.proj(h))


expected = _reference_forward(ref, x_ref, segments, attention=full_attention)
_patch_stream(stream, 2)
actual = stream.forward(x_stream, None, segments, None, attention=full_attention)
check("no out_proj call: block falls back to gate", torch.allclose(actual, expected, atol=1e-6),
      f"max diff {(actual - expected).abs().max().item():.3g}")


class FakePatcher:
    def __init__(self, diffusion_model):
        self.diffusion_model = diffusion_model
        self.patches = {}

    def clone(self):
        clone = FakePatcher(self.diffusion_model)
        clone.patches = dict(self.patches)
        return clone

    def get_model_object(self, name):
        assert name == "diffusion_model"
        return self.diffusion_model

    def add_object_patch(self, name, obj):
        self.patches[name] = obj


torch.manual_seed(3)
hidden, inner, n = 4, 8, 5
mods = (torch.zeros(2, hidden),) * 2 + (torch.ones(2, hidden),) * 4
block = _make_block(hidden, inner, mods)
patcher = FakePatcher(types.SimpleNamespace(blocks=[block]))
patched = module._install_stream(patcher, 2, False)
keys = set(patched.patches)
check("install: block forward patched", "diffusion_model.blocks.0.forward" in keys)
check("install: out_proj forward patched", "diffusion_model.blocks.0.attn.out_proj.forward" in keys)
check("install: exactly two patches", len(keys) == 2, f"keys={sorted(keys)}")

try:
    module._install_stream(FakePatcher(types.SimpleNamespace(blocks=[])), 2, False)
    check("install: rejects non-H3 model", False)
except ValueError:
    check("install: rejects non-H3 model", True)


class FakeQNorm:
    def __init__(self):
        self.weight = torch.ones(2)
        self.eps = 1e-6


class FakeAttnOps:
    heads = 1
    head_dim = 2
    q_norm = FakeQNorm()
    k_norm = FakeQNorm()
    to_gate_compress = None

    def qkv_proj(self, x):
        return x

    def out_proj(self, x):
        return x


class FakeSparsePatch:
    vsa = False

    def __init__(self, h_ref):
        self.h_ref = h_ref
        self.pooled = {}
        self.h_ref_empty_before_out = None

    def sinks(self, transformer_options, n):
        return (0, 0), (0, 0)

    def vsa_plan(self, layout, device):
        raise AssertionError("not used")

    def vsa_rope_freqs(self, rope_freqs, plan):
        raise AssertionError("not used")

    def sol_attn_chunked(self, key, chunks, n, heads, freqs, qk_norm_weights, **kwargs):
        passes = 2 if key not in self.pooled else 1
        for _ in range(passes):
            for chunk in chunks():
                assert chunk.shape[0] > 0
        self.h_ref_empty_before_out = not self.h_ref
        self.pooled[key] = True
        return torch.zeros(1, n, heads, 2)


h_ref = [torch.randn(5, 6)]
patch = FakeSparsePatch(h_ref)
out = module._release_sparse_attention(FakeAttnOps(), h_ref, None, {}, patch, 0, False)
check("release_h: producer owns h release", patch.h_ref_empty_before_out is True)
check("release_h: h_ref cleared after first call", not h_ref)
check("release_h: output shape preserved", tuple(out.shape) == (5, 2), f"shape={tuple(out.shape)}")

h_ref2 = [torch.randn(5, 6)]
patch.h_ref = h_ref2
out2 = module._release_sparse_attention(FakeAttnOps(), h_ref2, None, {}, patch, 0, False)
check("release_h: cached pooled path still releases", patch.h_ref_empty_before_out is True)
check("release_h: second call clears h_ref", not h_ref2)


def _attention_with_freevars(block, patch, block_index):
    def attention(h, rope_freqs=None, transformer_options=None):
        return block, patch, block_index, h
    return attention


block_obj = types.SimpleNamespace(attn=FakeAttnOps())
info = module._sparse_patch_from_attention(_attention_with_freevars(block_obj, patch, 7))
check("closure: sparse patch recovered", info is not None and info[1] is patch and info[2] == 7)
check("closure: plain function rejected", module._sparse_patch_from_attention(lambda h: h) is None)

_restore_modules()

if FAIL:
    print(f"\n{len(FAIL)} check(s) failed")
    raise SystemExit(1)
print("\nall H3 stream attention checks passed")