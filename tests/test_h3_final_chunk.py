# -*- coding: utf-8 -*-
"""CPU check: chunked H3 final layer matches the stock forward."""
import sys
from pathlib import Path

PSL_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = PSL_ROOT.parents[1]
sys.path.insert(0, str(COMFY_ROOT))
sys.path.insert(0, str(PSL_ROOT))

import torch

from comfy.ldm.minimax.model import _mod_row, _pdd_head
from nodes.h3_kernel_stream import _make_final_forward


class DummyFinal(torch.nn.Module):
    def __init__(self, hidden, out_dim, steps, rows):
        super().__init__()
        self.norm = torch.nn.RMSNorm(hidden)
        self.video_out = torch.nn.Linear(hidden, out_dim * steps, bias=True)
        self.video_out.weight_function = []
        self.video_out.bias_function = []
        self.audio_out = None
        self.pdd_steps = steps
        self.shift = torch.randn(rows, hidden)
        self.scale = torch.randn(rows, hidden)

    def adaln_proj(self, t_emb):
        return self.shift, self.scale


def stock_forward(layer, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
    shift, scale = layer.adaln_proj(t_emb)
    n = layer.pdd_steps
    start = stop = None
    if n > 1:
        i = int((sample_sigmas - sigma).abs().argmin())
        sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
        start, stop = (
            min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s)))
            for s in (sigma, sigma_next)
        )
        start = min(start, n - 1)
        stop = max(stop, start + 1)
    a, b, row = video_seg
    h = layer.norm(x[a:b])
    h = (h * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)).to(torch.float32)
    return [layer.video_out(h) if n == 1 else _pdd_head(layer.video_out, h, grids[0], start, stop)]


def check(steps, row_mode, chunk):
    torch.manual_seed(123)
    hidden, out_dim, n = 64, 12, 130
    layer = DummyFinal(hidden, out_dim, steps, rows=4)
    x = torch.randn(n + 7, hidden)
    shift, scale = layer.adaln_proj(None)
    if row_mode == "tensor":
        row = torch.randint(0, 4, (n,))
        seg = (7, n + 7, row)
    else:
        seg = (7, n + 7, 1)
    sigma = torch.tensor(0.7)
    if steps == 1:
        sigmas, grids = None, (torch.tensor([0.0, 1.0]),)
    else:
        sigmas = torch.tensor([0.8, 0.5, 0.2])
        grids = (torch.tensor([1.0, 0.6, 0.2]),)
    want = stock_forward(layer, x, None, seg, None, sigma, sigmas, grids)[0]
    got = _make_final_forward(chunk)(layer, x, None, seg, None, sigma, sigmas, grids)[0]
    diff = (got - want).abs().max().item()
    print(f"PASS steps={steps} row={row_mode} chunk={chunk} max={diff:.3g}")
    assert diff < 1e-5, diff


for steps in (1, 2):
    for row_mode in ("scalar", "tensor"):
        check(steps, row_mode, 37)
print("all final chunk checks passed")
