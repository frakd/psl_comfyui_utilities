# -*- coding: utf-8 -*-
"""数值对比：官方 Sol-Attn 全量输出 vs 私有 prepare + exact_range 分块输出。"""
import sys
from pathlib import Path

PSL_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PSL_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(PSL_ROOT))

try:
    import torch
except ImportError:
    print("SKIP  需要 torch")
    raise SystemExit(0)

if not torch.cuda.is_available():
    print("SKIP  需要 CUDA")
    raise SystemExit(0)

try:
    from nodes.h3_kernel_stream import (
        _run_chunked, _add_gated_chunk, _mod_scale_shift_chunk, _apply_mlp_chunks,
    )
    from nodes.h3_sol_attn import psl_sol_attn  # noqa: F401
    from comfy_kitchen.backends.cuda import sol_attn_chunked, _SOL_HD
    import importlib.metadata as metadata
    if metadata.version("comfy-kitchen") != "0.2.42":
        raise RuntimeError("comfy-kitchen version is not 0.2.42")
except Exception as exc:
    print(f"SKIP  扩展或 comfy_kitchen 未就绪: {exc}")
    raise SystemExit(0)

FAIL = []
dev = torch.device("cuda")


def check(name, condition, detail=""):
    print(("PASS  " if condition else "FAIL  ") + name + (f"  <- {detail}" if detail and not condition else ""))
    if not condition:
        FAIL.append(name)


def case(t, h, sizes, token_aug, sinks, seed):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    d = _SOL_HD
    chunks = [torch.randn(m, 3 * h * d, device=dev, dtype=torch.bfloat16) for m in sizes]
    freqs = torch.randn(t, 1, 16, 2, 2, device=dev, dtype=torch.float32)
    qw = torch.randn(d, device=dev, dtype=torch.bfloat16)
    kw = torch.randn(d, device=dev, dtype=torch.bfloat16)
    tau = 1.5

    full, _, _ = sol_attn_chunked(
        lambda: iter(chunks), t, h, freqs, (qw, kw), kmean=None, vscale=None,
        tau=tau, topk_ratio=0.0, sink_blocks=sinks[0], sink_q=sinks[1],
        rope_eps=1e-6, tail=True, block_len=None, token_aug=token_aug,
    )
    torch.cuda.synchronize()

    kmean_next = vscale_next = None
    for out_chunk in (64, 128, 256):
        got = []
        h_ref = [torch.empty(1, device=dev)]
        kmean_next, vscale_next = _run_chunked(
            lambda: iter(chunks), t, h, freqs, (qw, kw), tau, sinks[0], sinks[1], token_aug,
            h_ref, 2, out_chunk, lambda out, start, n: got.append(out.clone()),
        )
        torch.cuda.synchronize()
        cat = torch.cat(got, dim=0).view(1, t, h, d)
        diff = (cat.float() - full.float()).abs()
        # The reference runs the prebuilt official producer; this build uses the
        # vendored producer with its own compiler flags, so allow one int8/bf16 ULP.
        check(f"t={t} aug={token_aug} chunk={out_chunk}: max diff", diff.max().item() <= 1e-2,
              f"max={diff.max().item():.6g}")
        check(f"t={t} aug={token_aug} chunk={out_chunk}: mean diff", diff.mean().item() <= 2e-5,
              f"mean={diff.mean().item():.6g}")
        check(f"t={t} aug={token_aug} chunk={out_chunk}: h released", not h_ref)

    got = []
    h_ref = [torch.empty(1, device=dev)]
    _run_chunked(
        lambda: iter(chunks), t, h, freqs, (qw, kw), tau, sinks[0], sinks[1], token_aug,
        h_ref, 1, 128, lambda out, start, n: got.append(out.clone()),
        kmean_next, vscale_next,
    )
    torch.cuda.synchronize()
    cat = torch.cat(got, dim=0).view(1, t, h, d)
    diff = (cat.float() - full.float()).abs()
    check(f"t={t} aug={token_aug} cached stats: max diff", diff.max().item() <= 1e-2,
          f"max={diff.max().item():.6g}")
    check(f"t={t} aug={token_aug} cached stats: h released", not h_ref)


case(256, 2, [64, 64, 64, 64], 0, ([0, 0], [0, 0]), 0)
case(200, 2, [64, 64, 64, 8], 64, ([0, 1], [0, 1]), 3)
# Exercises the non-empty token tile path (n_sel > 0) after the vRow removal.
case(512, 2, [64] * 8, 256, ([0, 0], [0, 0]), 5)

torch.manual_seed(9)
x = torch.randn(5, 4, device=dev)
gate = torch.randn(2, 4, device=dev)
out = torch.randn(3, 4, device=dev)
segments = [(0, 3, 0), (3, 5, 1)]
expected = x.clone()
expected[2:3].add_(out[0:1] * gate[0])
expected[3:5].add_(out[1:3] * gate[1])
_add_gated_chunk(x, gate, segments, 2, out, lambda vecs, row, dtype: vecs[row].to(dtype))
check("chunk gate matches per-row gates", torch.allclose(x, expected, atol=1e-6),
      f"max={(x - expected).abs().max().item():.3g}")

# qkv producer 现在按 token 分片做 norm1 + mod；逐行运算必须与整段 h 完全一致。
torch.manual_seed(12)
h0 = torch.randn(7, 4, device=dev, dtype=torch.bfloat16)
shift_mod = torch.randn(3, 4, device=dev, dtype=torch.bfloat16)
scale_mod = torch.randn(3, 4, device=dev, dtype=torch.bfloat16)
rows = [
    torch.tensor([0, 0, 0], device=dev),
    torch.tensor([1, 1], device=dev),
    torch.tensor([0, 2], device=dev),
]
segments = [(0, 3, rows[0]), (3, 5, rows[1]), (5, 7, rows[2])]
mod_row = lambda vecs, row, dtype: vecs[row].to(dtype)
expected = h0.clone()
for a, b, row in segments:
    expected[a:b].mul_(1.0 + mod_row(scale_mod, row, expected.dtype)).add_(
        mod_row(shift_mod, row, expected.dtype)
    )
for chunk in (1, 2, 3, 8):
    got = torch.cat([
        _mod_scale_shift_chunk(
            h0[i:i + chunk].clone(), shift_mod, scale_mod, segments, i, mod_row,
        )
        for i in range(0, h0.shape[0], chunk)
    ])
    check(f"chunked norm/mod chunk={chunk} matches full h",
          torch.equal(got, expected),
          f"max={(got.float() - expected.float()).abs().max().item():.3g}")

# norm2+adaLN+MLP+gate 逐块执行也必须与整段一致。
torch.manual_seed(14)
x0 = torch.randn(7, 4, device=dev, dtype=torch.bfloat16)
gate_mlp = torch.randn(3, 4, device=dev, dtype=torch.bfloat16)
norm2_like = lambda h: h * 0.5 + 0.125
mlp_like = lambda h: h * 1.5 - 0.25
expected = x0.clone()
h_full = norm2_like(x0)
for a, b, row in segments:
    h_full[a:b].mul_(1.0 + mod_row(scale_mod, row, h_full.dtype)).add_(
        mod_row(shift_mod, row, h_full.dtype)
    )
y_full = mlp_like(h_full)
for a, b, row in segments:
    expected[a:b].addcmul_(y_full[a:b], mod_row(gate_mlp, row, expected.dtype))
for chunk in (1, 2, 3, 8):
    got = x0.clone()
    _apply_mlp_chunks(
        got, norm2_like, mlp_like, shift_mod, scale_mod, gate_mlp,
        segments, mod_row, chunk,
    )
    check(f"chunked norm2+mlp chunk={chunk} matches full block",
          torch.equal(got, expected),
          f"max={(got.float() - expected.float()).abs().max().item():.3g}")

if FAIL:
    print(f"\n{len(FAIL)} check(s) failed")
    raise SystemExit(1)
print("\nall H3 kernel range checks passed")