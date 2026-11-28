# -*- coding: utf-8 -*-
"""MiniMax H3 sparse attention with a private ranged-output Sol-Attn kernel.

This is a companion to the official BlockSparseAttention node. It reuses the
official sparse routing/sink selection, but replaces the final core launch with
prepare() + exact_range() from the vendored psl_sol_attn extension, so the full
[tokens, 56, 128] attention output is never allocated. It also applies norm1 and
the adaLN scale/shift per qkv producer chunk, and norm2+adaLN+MLP per token chunk
with an immediate gated residual write, so neither the full normed h nor the full
MLP output ever exists.

There is intentionally no fallback: if auto_build is disabled and the private
extension is missing, auto-build fails, the installed comfy_kitchen doesn't match
the vendored workspace layout, or the official sparse closure is absent, the
node raises.
"""

import logging
import types

import torch

from comfy_api.latest import io

from .h3_sol_attn.auto_build import load_extension
from .h3_stream_attention import (
    _minimax_ops,
    _sparse_patch_from_attention,
)

_NODE = "MiniMaxH3AttentionKernelStream"
_SUPPORTED_CK = "0.2.42"


def _official_ck():
    try:
        import comfy_kitchen.backends.cuda as ck
        import importlib.metadata as metadata
        version = metadata.version("comfy-kitchen")
    except Exception as exc:
        raise RuntimeError(f"{_NODE} requires comfy_kitchen {_SUPPORTED_CK}") from exc
    if version != _SUPPORTED_CK:
        raise RuntimeError(
            f"{_NODE} was built for comfy_kitchen {_SUPPORTED_CK}, found {version}"
        )
    return ck


def _extension(auto_build=True):
    try:
        return load_extension(auto_build=auto_build)
    except RuntimeError as exc:
        raise RuntimeError(f"{_NODE}: {exc}") from exc


def _vscale_of(vamax, ck):
    return (vamax / 127.0 * ck._SOL_VSCALE_MARGIN).clamp_min(1e-8)


def _ksums_of(ws, p, bh, hd):
    scratch, npad, ntb = int(p["scratch"]), int(p["NPAD"]), int(p["NTB"])
    return ws[scratch:scratch + bh * npad * hd * 4].view(torch.float32).view(
        bh, npad, hd,
    )[:, :ntb]


def _run_chunked(
    qkv_chunks, t, h, rope_freqs, qk_norm_weights,
    tau, sink_blocks, sink_q_blocks, token_aug,
    out_chunk, on_chunk,
    kmean=None, vscale=None, kmean_out=None, vscale_out=None,
):
    """Build the official workspace, prepare once, then emit exact-range chunks.

    qkv_chunks() must return qkv projection chunks [M, 3*H*128] bf16 for one
    full producer pass. kmean/vscale are the previous step's statistics; when
    None the producer bootstraps them exactly like the official chunked path.
    """
    ck = _official_ck()
    ext = _extension()
    d = ck._SOL_HD
    rot = rope_freqs.shape[-3] * 2
    if rot % 8 or not 0 < rot <= d:
        raise ValueError(f"{_NODE}: invalid rope rot_dim {rot}")
    fab = ck._packed_rope_fab(rope_freqs, t, rot, True)
    dev = fab.device
    ck._check_sol_args(dev, sink_blocks, sink_q_blocks, 0.0)
    lengths = ck._block_lengths(t, (t + 63) // 64, dev, None)
    qw, kw = (w.to(device=dev, dtype=torch.bfloat16).contiguous() for w in qk_norm_weights)
    p = ext.plan(1, t, h, int(token_aug))
    ws = torch.empty(int(p["total"]), dtype=torch.uint8, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    width = 3 * h * d

    def produce(km, vsc):
        ext.producer_begin(ws.data_ptr(), 1, t, h, int(token_aug), stream)
        t0 = 0
        for chunk in qkv_chunks():
            m = chunk.shape[-2]
            if t0 % 64 and m:
                raise ValueError(f"{_NODE}: qkv chunk starts must be 64-aligned")
            if (chunk.shape[-1] != width or chunk.dtype != torch.bfloat16
                    or chunk.device != dev):
                raise ValueError(
                    f"{_NODE}: qkv chunks must be [M, {width}] bf16 on {dev}, "
                    f"got {tuple(chunk.shape)} {chunk.dtype} on {chunk.device}"
                )
            chunk = chunk.contiguous()
            ext.producer_chunk(
                ws.data_ptr(), chunk.data_ptr(), fab.data_ptr(),
                qw.data_ptr(), kw.data_ptr(), km.data_ptr(), vsc.data_ptr(),
                0, float(1e-6), rot, True, t0, m, 1, t, h,
                int(token_aug), stream,
            )
            t0 += m
        if t0 != t:
            raise ValueError(f"{_NODE}: qkv chunks cover {t0} tokens, expected {t}")

    if kmean is None or vscale is None:
        produce(torch.zeros(h, d, device=dev), torch.ones(h, d, device=dev))
        kmean = _ksums_of(ws, p, h, d).sum(1) / lengths.sum()
        vscale = _vscale_of(
            ws[p["statsV"]:p["statsV"] + h * d * 4].view(torch.float32), ck,
        )
    kmean = kmean.to(device=dev, dtype=torch.float32).contiguous()
    vscale = vscale.to(device=dev, dtype=torch.float32).clamp_min(1e-8).contiguous()
    produce(kmean, vscale)

    sink, sink_q = ck._sink_pair(sink_blocks), ck._sink_pair(sink_q_blocks)
    kmean_next = kmean_out if kmean_out is not None else torch.empty(
        h, d, device=dev, dtype=torch.float32,
    )
    vamax = torch.empty(h, d, device=dev, dtype=torch.float32)
    scale = d ** -0.5
    ext.prepare(
        ws.data_ptr(), vscale.data_ptr(), kmean_next.data_ptr(), vamax.data_ptr(),
        0, True, 1, t, h, float(tau), float(scale), 0,
        sink[0], sink[1], sink_q[0], sink_q[1], int(token_aug), stream,
    )

    full_nq = (t + 63) // 64
    step_blocks = max(1, int(out_chunk) // 64)
    for q_block_start in range(0, full_nq, step_blocks):
        q_blocks = min(step_blocks, full_nq - q_block_start)
        out_T = min(q_blocks * 64, t - q_block_start * 64)
        out = torch.empty((1, out_T, h, d), dtype=torch.bfloat16, device=dev)
        ext.exact_range(
            ws.data_ptr(), out.data_ptr(), 1, t, h,
            q_block_start, q_blocks, out_T, float(scale), int(token_aug), stream,
        )
        on_chunk(out.view(out_T, h * d), q_block_start * 64, out_T)
        del out

    vscale_next = _vscale_of(vamax, ck)
    if vscale_out is not None:
        vscale_out.copy_(vscale_next)
        vscale_next = vscale_out
    return kmean_next, vscale_next


def _add_gated_chunk(x, gate, segments, start, out, mod_row):
    end = start + out.shape[0]
    for a, b, row in segments:
        lo = max(a, start)
        hi = min(b, end)
        if lo >= hi:
            continue
        row_slice = row[lo - a:hi - a] if torch.is_tensor(row) and row.ndim else row
        x[lo:hi].addcmul_(
            out[lo - start:hi - start],
            mod_row(gate, row_slice, x.dtype),
        )


def _mod_scale_shift_chunk(h, shift, scale, segments, start, mod_row):
    """Apply the H3 adaLN scale/shift to h[start:start+h.shape[0]] in place."""
    end = start + h.shape[0]
    for a, b, row in segments:
        lo = max(a, start)
        hi = min(b, end)
        if lo >= hi:
            continue
        row_slice = row[lo - a:hi - a] if torch.is_tensor(row) and row.ndim else row
        h[lo - start:hi - start].mul_(
            1.0 + mod_row(scale, row_slice, h.dtype),
        ).add_(mod_row(shift, row_slice, h.dtype))
    return h


def _apply_mlp_chunks(x, norm, mlp, shift, scale, gate, segments, mod_row, chunk):
    """norm2+adaLN+MLP over token chunks, gating each result into x in place."""
    for start in range(0, x.shape[0], chunk):
        h = norm(x[start:start + chunk])
        _mod_scale_shift_chunk(h, shift, scale, segments, start, mod_row)
        _add_gated_chunk(x, gate, segments, start, mlp(h), mod_row)
    return x


def _log_mem(block_index, phase, device):
    gib = 1024 ** 3
    logging.info(
        "[%s] block %s %s: allocated=%.2f GiB, reserved=%.2f GiB, block_peak=%.2f GiB",
        _NODE,
        block_index,
        phase,
        torch.cuda.memory_allocated(device) / gib,
        torch.cuda.memory_reserved(device) / gib,
        torch.cuda.max_memory_allocated(device) / gib,
    )


def _make_final_forward(final_chunk):
    """Chunk the target-video rows through FinalLayer's fp32 modulation/head.

    The stock forward materializes `norm(x[a:b])` for the whole target video as
    fp32 before the output head. At 3MP that is the largest per-step tail
    allocation. Each token row is independent here, so stream it exactly like
    the MLP chunks.
    """

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        from comfy.ldm.minimax.model import _mod_row, _pdd_head

        shift, scale = self.adaln_proj(t_emb)
        steps = self.pdd_steps
        start = stop = None
        if steps > 1:
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (
                min(range(steps + 1), key=lambda k: abs(grids[0][k] - float(s)))
                for s in (sigma, sigma_next)
            )
            start = min(start, steps - 1)
            stop = max(stop, start + 1)

        def stream(head, seg, grid):
            if head is None:
                return None
            a, b, row = seg
            n = max(0, b - a)
            out = torch.empty(
                (n, head.weight.shape[0] // steps),
                dtype=torch.float32,
                device=x.device,
            )
            for c in range(0, n, final_chunk):
                c2 = min(c + final_chunk, n)
                row_c = row[c:c2] if torch.is_tensor(row) and row.ndim else row
                h = self.norm(x[a + c:a + c2])
                h = (
                    h * (1.0 + _mod_row(scale, row_c, scale.dtype))
                    + _mod_row(shift, row_c, shift.dtype)
                ).to(torch.float32)
                y = head(h) if steps == 1 else _pdd_head(head, h, grid, start, stop)
                out[c:c2].copy_(y)
            return out

        return [
            stream(head, seg, grid)
            for head, seg, grid in zip((self.video_out, self.audio_out), (video_seg, audio_seg), grids)
        ]

    return forward


def _make_block_forward(mod_row, producer_chunk, mlp_chunk, out_chunk, release_cache, verbose, report=None, debug_memory=False):
    def forward(block, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        if attention is None:
            raise RuntimeError(
                f"{_NODE}: the official sparse attention closure is not active. "
                "Use the official Model Sparse Attention node and keep the sequence sparse."
            )
        info = _sparse_patch_from_attention(attention)
        if info is None:
            raise RuntimeError(
                f"{_NODE}: could not recover the official sparse patch from the attention closure"
            )
        _, patch, block_index = info
        if getattr(patch, "vsa", False) or getattr(patch, "topk_ratio", 0.0):
            raise RuntimeError(f"{_NODE}: only sol-attn selection is supported")

        if release_cache:
            import comfy.model_prefetch
            with comfy.model_prefetch.pause_malloc_graph():
                torch.cuda.empty_cache()
        if debug_memory:
            torch.cuda.reset_peak_memory_stats(x.device)
            _log_mem(block_index, "start", x.device)

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
        n = x.shape[0]
        key = (block_index, n, tuple(transformer_options.get("uuids", ())))
        pooled = patch.pooled.get(key)
        first = pooled is None
        if first:
            # These stats are read on the next step. Allocating them inside the
            # malloc graph would leave graph-owned tensors in patch.pooled.
            import comfy.model_prefetch
            with comfy.model_prefetch.pause_malloc_graph():
                pooled = (
                    torch.empty(
                        (block.attn.heads, block.attn.head_dim),
                        dtype=torch.float32,
                        device=x.device,
                    ),
                    torch.empty(
                        (block.attn.heads, block.attn.head_dim),
                        dtype=torch.float32,
                        device=x.device,
                    ),
                )
        sink, sink_q = patch.sinks(transformer_options, n)

        def qkv_chunks():
            for i in range(0, n, producer_chunk):
                h = block.norm1(x[i:i + producer_chunk])
                _mod_scale_shift_chunk(
                    h, shift_msa, scale_msa, mod_segments, i, mod_row,
                )
                yield block.attn.qkv_proj(h)

        def on_chunk(out, start, _out_T):
            y = block.attn.out_proj(out)
            _add_gated_chunk(x, gate_msa, mod_segments, start, y, mod_row)

        kmean_next, vscale_next = _run_chunked(
            qkv_chunks, n, block.attn.heads, rope_freqs,
            (block.attn.q_norm.weight, block.attn.k_norm.weight),
            patch.tau, list(sink), list(sink_q), patch.extra_tokens,
            out_chunk, on_chunk,
            kmean=None if first else pooled[0],
            vscale=None if first else pooled[1],
            kmean_out=pooled[0], vscale_out=pooled[1],
        )
        patch.pooled[key] = (kmean_next, vscale_next)
        if verbose and report is not None and not report["streamed"]:
            report["streamed"] = True
            logging.info(
                "[%s] block %s: ranged exact stream active, chunk=%d",
                _NODE, block_index, out_chunk,
            )
        if debug_memory:
            _log_mem(block_index, "attention", x.device)

        _apply_mlp_chunks(
            x, block.norm2, block.mlp, shift_mlp, scale_mlp, gate_mlp,
            mod_segments, mod_row, mlp_chunk,
        )
        if debug_memory:
            _log_mem(block_index, "mlp", x.device)
        if release_cache:
            import comfy.model_prefetch
            with comfy.model_prefetch.pause_malloc_graph():
                torch.cuda.empty_cache()
        return x

    return forward


def _install_kernel(model, producer_chunk, out_chunk, mlp_chunk, final_chunk, release_cache, unload_models, verbose, debug_memory, auto_build=True):
    _official_ck()
    _extension(auto_build)
    if unload_models:
        import comfy.model_management
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        if verbose:
            logging.info("[%s] unloaded all models before patching", _NODE)
    mod_row, _, _ = _minimax_ops()
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    blocks = getattr(diffusion_model, "blocks", None)
    if not blocks:
        raise ValueError(f"{_NODE} requires a MiniMax H3 diffusion model with blocks")
    if producer_chunk % 64 or producer_chunk < 64:
        raise ValueError(f"{_NODE}: producer_chunk must be a positive multiple of 64")
    if out_chunk % 64:
        raise ValueError(f"{_NODE}: out_chunk must be a multiple of 64")
    if mlp_chunk < 1:
        raise ValueError(f"{_NODE}: mlp_chunk must be positive")
    report = {"streamed": False}
    for index, block in enumerate(blocks):
        if not hasattr(block, "attn") or not hasattr(block.attn, "out_proj"):
            raise ValueError(f"{_NODE}: diffusion_model.blocks[{index}] is not an H3 block")
        patched.add_object_patch(
            f"diffusion_model.blocks.{index}.forward",
            types.MethodType(
                _make_block_forward(
                    mod_row, producer_chunk, mlp_chunk, out_chunk,
                    release_cache, verbose, report, debug_memory,
                ),
                block,
            ),
        )
    if final_chunk > 0:
        final_layer = getattr(diffusion_model, "final_layer", None)
        if final_layer is None:
            raise ValueError(f"{_NODE}: H3 diffusion model has no final_layer to chunk")
        patched.add_object_patch(
            "diffusion_model.final_layer.forward",
            types.MethodType(_make_final_forward(final_chunk), final_layer),
        )
    if verbose:
        logging.info(
            "[%s] patched %d H3 blocks, producer_chunk=%d, mlp_chunk=%d, out_chunk=%d, "
            "final_chunk=%d, unload_models=%s, release_cache=%s, debug_memory=%s, auto_build=%s",
            _NODE, len(blocks), producer_chunk, mlp_chunk, out_chunk, final_chunk,
            bool(unload_models), bool(release_cache), bool(debug_memory), bool(auto_build),
        )
    if release_cache:
        import comfy.model_prefetch
        import comfy.patcher_extension

        def _release_after_forward(executor, *args, **kwargs):
            result = executor(*args, **kwargs)
            with comfy.model_prefetch.pause_malloc_graph():
                torch.cuda.empty_cache()
            return result

        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            f"{_NODE}.cache_release",
            _release_after_forward,
        )
    return patched


class MiniMaxH3AttentionKernelStream(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=_NODE,
            display_name="MiniMax H3 Attention Kernel Stream",
            category="MiniMax-H3/optimization",
            description=(
                "Requires the private psl_sol_attn extension and the official Model Sparse Attention "
                "node. Applies norm1+adaLN per qkv producer chunk, streams the Sol-Attn exact "
                "output by query-block range, and applies norm2+adaLN+MLP per token chunk, so the "
                "full normed h, the full MLP output and the full [tokens, 56, 128] attention output "
                "are never allocated. It replaces KJNodes' MiniMax H3 Chunk FeedForward. The private "
                "kernel auto-builds on first execution unless auto_build is disabled. No fallback: "
                "build failure, version mismatch or a non-sparse call raises."
            ),
            is_experimental=True,
            search_aliases=["kernel stream", "sol attn", "h3 kernel", "minimax"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model after the official sparse attention node."),
                io.Int.Input(
                    "producer_chunk",
                    default=2048,
                    min=64,
                    max=16384,
                    step=64,
                    tooltip="Token rows per qkv projection chunk in the Sol-Attn producer; the same "
                            "slice is used for norm1+adaLN, so the full normed h is never materialized. "
                            "4096 allocates a ~168MB qkv tensor at 2.5MP; 1024 is ~42MB. Must be a "
                            "multiple of 64.",
                ),
                io.Int.Input(
                    "out_chunk",
                    default=8192,
                    min=64,
                    max=131072,
                    step=64,
                    tooltip="Token rows per exact_range output chunk. Must be a multiple of 64.",
                ),
                io.Int.Input(
                    "mlp_chunk",
                    default=4096,
                    min=64,
                    max=131072,
                    step=64,
                    optional=True,
                    tooltip="Token rows per norm2+adaLN+MLP chunk. Each MLP result is gated into "
                            "the residual immediately, so the full normed h and full MLP output are "
                            "not materialized. This replaces KJNodes' MiniMax H3 Chunk FeedForward: "
                            "remove that node, or keep mlp_chunk at or below its seq_threshold to "
                            "avoid double chunking.",
                ),
                io.Int.Input(
                    "final_chunk",
                    default=4096,
                    min=0,
                    max=131072,
                    step=64,
                    optional=True,
                    tooltip="Target-video rows per FinalLayer chunk. The stock final layer turns the "
                            "whole target-video hidden state into fp32 before its output head; at 3MP "
                            "that is the largest per-step tail peak. 0 disables this patch.",
                ),
                io.Boolean.Input(
                    "unload_models",
                    default=True,
                    optional=True,
                    tooltip="Call unload_all_models() when this node executes, freeing the first-pass "
                            "model and unused VAE/text encoder/upscaler before the second sampler "
                            "reloads the current model. ComfyUI does not unload one dynamic model for "
                            "another dynamic model automatically.",
                ),
                io.Boolean.Input(
                    "release_cache",
                    default=True,
                    optional=True,
                    tooltip="Empty PyTorch's allocator cache before each block's qkv projection and "
                            "after the block. The private kernel's workspace/output chunks otherwise "
                            "stay in the torch cache and block aimdo from growing weight cast buffers.",
                ),
                io.Boolean.Input(
                    "verbose",
                    default=False,
                    optional=True,
                    tooltip="Log block patching and release warnings.",
                ),
                io.Boolean.Input(
                    "debug_memory",
                    default=False,
                    optional=True,
                    tooltip="Log allocated/reserved/block-peak at the start, after attention and "
                            "after MLP for every block. Resets torch's block peak each block; use it "
                            "only to locate the peak phase.",
                ),
                io.Boolean.Input(
                    "auto_build",
                    default=True,
                    optional=True,
                    tooltip="Build psl_sol_attn on first execution when the .pyd is missing. The "
                            "cache is isolated by Python/PyTorch/CUDA/GPU arch/source hash. Requires "
                            "CUDA Toolkit and, on Windows, MSVC Build Tools; disable to build manually.",
                ),
            ],
            outputs=[io.Model.Output("model", display_name="model")],
        )

    @classmethod
    def execute(cls, model, producer_chunk=2048, out_chunk=8192, mlp_chunk=4096, final_chunk=4096,
                unload_models=True, release_cache=True, verbose=False, debug_memory=False,
                auto_build=True):
        return io.NodeOutput(
            _install_kernel(
                model, int(producer_chunk), int(out_chunk), int(mlp_chunk), int(final_chunk),
                bool(release_cache), bool(unload_models), bool(verbose), bool(debug_memory),
                bool(auto_build),
            )
        )
