# -*- coding: utf-8 -*-
"""Stream MiniMax H3 attention output projection into the residual stream.

The official H3 sparse path already streams qkv, but it still materializes the
full attention output and the full out_proj result before the block residual
add. This node leaves the official sparse node/attention backend untouched and
patches only the two H3 block seams it needs:

* block.forward sets a contextvar for the current residual stream and gate;
* attn.out_proj.forward sees that context, projects token chunks, and adds each
  chunk straight into the residual with the segment's gate.

The full [tokens, hidden] out_proj result is never allocated. The attention
output itself is still produced in full by the sparse kernel; this only removes
the projection result (and its read/write traffic).
"""

import contextvars
import logging
import types

import torch

from comfy_api.latest import io

_NODE = "MiniMaxH3AttentionOutputStream"

_STREAM = contextvars.ContextVar(f"{_NODE}.stream", default=None)


class _StreamState:
    __slots__ = ("x", "gate", "segments", "mod_row", "applied")

    def __init__(self, x, gate, segments, mod_row):
        self.x = x
        self.gate = gate
        self.segments = segments
        self.mod_row = mod_row
        self.applied = False


def _minimax_ops():
    try:
        from comfy.ldm.minimax.model import _mod_gate, _mod_row, _mod_scale_shift
    except ImportError as exc:
        raise RuntimeError(
            f"{_NODE} requires a ComfyUI build with MiniMax H3 support"
        ) from exc
    return _mod_row, _mod_scale_shift, _mod_gate


def _add_gated_chunks(out_proj_forward, out, state, chunk_size):
    x = state.x
    offset = 0
    chunks = 0
    for chunk in out.split(chunk_size, dim=0):
        y = out_proj_forward(chunk)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        end = offset + chunk.shape[0]
        for a, b, row in state.segments:
            lo = max(a, offset)
            hi = min(b, end)
            if lo >= hi:
                continue
            row_slice = row[lo - a:hi - a] if torch.is_tensor(row) and row.ndim else row
            x[lo:hi].addcmul_(
                y[lo - offset:hi - offset],
                state.mod_row(state.gate, row_slice, x.dtype),
            )
        offset = end
        chunks += 1
    if offset != out.shape[0]:
        raise RuntimeError(
            f"{_NODE}: out_proj covered {offset} rows but attention output has {out.shape[0]}"
        )
    return chunks


def _make_out_proj_forward(original_forward, chunk_size, report=None, block_index=None, verbose=False):
    def forward(module, out, *args, **kwargs):
        state = _STREAM.get()
        if (
            state is None
            or out.ndim != 2
            or args
            or kwargs
            or out.shape[0] != state.x.shape[0]
        ):
            return original_forward(out, *args, **kwargs)
        if state.applied:
            raise RuntimeError(f"{_NODE}: out_proj was called twice inside one H3 block")
        state.applied = True
        chunks = _add_gated_chunks(original_forward, out, state, chunk_size)
        if verbose and report is not None and not report["streamed"]:
            report["streamed"] = True
            logging.info(
                "[%s] block %s streamed out_proj: %d rows in %d chunk(s)",
                _NODE,
                block_index,
                out.shape[0],
                chunks,
            )
        return out.new_empty((0, state.x.shape[1]))

    return forward


def _sparse_patch_from_attention(attention):
    """Recover the official H3 sparse block patch from its attention closure.

    The official block patch hands a plain closure to block.forward. The
    closure's free variables are the only model-local handle on the sparse
    patch state we need for the H3-specific h-release path. Unknown wrappers
    fall back to normal execution instead of guessing.
    """
    code = getattr(attention, "__code__", None)
    closure = getattr(attention, "__closure__", None)
    if code is None or closure is None:
        return None
    values = {}
    for name, cell in zip(code.co_freevars, closure):
        try:
            values[name] = cell.cell_contents
        except ValueError:
            return None
    block = values.get("block")
    patch = values.get("patch")
    block_index = values.get("block_index")
    if block is None or patch is None or block_index is None:
        return None
    if not all(hasattr(patch, name) for name in (
        "sol_attn_chunked", "sinks", "pooled", "vsa", "vsa_plan", "vsa_rope_freqs",
    )):
        return None
    return block, patch, block_index


def _release_chunk_factory(h_ref, target_passes, make_chunk):
    passes = [0]

    def factory():
        def gen():
            try:
                yield from make_chunk()
            finally:
                passes[0] += 1
                if passes[0] >= target_passes:
                    h_ref.clear()

        return gen()

    return factory


def _release_sparse_attention(attn, h_ref, rope_freqs, transformer_options, patch, block_index, verbose=False, report=None):
    """Official H3 sparse attention, but qkv consumes a releaseable h_ref.

    The official sol_attn_chunked wrapper allocates the full attention output
    after its producer finishes. Dropping the last Python reference to the
    normed block input from the qkv producer's final pass frees that tensor
    before that allocation, without touching the kernel.
    """
    import comfy.model_management
    import comfy.model_prefetch
    try:
        from comfy_extras.nodes_sparse_attention import PRODUCER_CHUNK, h3_eligible
    except ImportError as exc:
        raise RuntimeError(f"{_NODE} requires ComfyUI MiniMax H3 sparse attention support") from exc

    x0 = h_ref[0]
    n_tokens = x0.shape[0]
    if not h3_eligible(attn, x0, rope_freqs, transformer_options, patch, block_index):
        return attn(x0, rope_freqs=rope_freqs, transformer_options=transformer_options)

    device = x0.device
    heads = attn.heads
    head_dim = attn.head_dim
    qw = comfy.model_management.cast_to(attn.q_norm.weight, device=device)
    kw = comfy.model_management.cast_to(attn.k_norm.weight, device=device)
    plan = None
    gate = None
    extra = {}
    n = n_tokens
    freqs = rope_freqs
    if patch.vsa:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = patch.vsa_plan(transformer_options["minimax_h3_layout"], device)
            n = plan["n"]
            freqs = patch.vsa_rope_freqs(rope_freqs, plan)
        sink = sink_q = (0, plan["n_prefix"])
        extra = {"tail": False, "block_len": plan["block_len"]}
        gate = attn.to_gate_compress
        if gate is not None:
            extra["coarse_gate"] = x0.new_empty(n, heads * head_dim).view(1, n, heads, head_dim)
    else:
        sink, sink_q = patch.sinks(transformer_options, n_tokens)

    key = (block_index, n, tuple(transformer_options.get("uuids", ())))
    first = patch.pooled.get(key) is None
    target_passes = 2 if first else 1
    x0 = None

    def make_chunk():
        h = None
        xc = None
        try:
            if plan is None:
                for i in range(0, n, PRODUCER_CHUNK):
                    h = h_ref[0]
                    yield attn.qkv_proj(h[i:i + PRODUCER_CHUNK])
            else:
                for i in range(0, n, PRODUCER_CHUNK):
                    h = h_ref[0]
                    idx = plan["src"][i:i + PRODUCER_CHUNK]
                    xc = h[idx.clamp_min(0)] * (idx >= 0).unsqueeze(1).to(h.dtype)
                    if gate is not None:
                        extra["coarse_gate"].view(n, heads * head_dim)[i:i + xc.shape[0]] = gate(xc)
                    yield attn.qkv_proj(xc)
        finally:
            h = None
            xc = None

    out = patch.sol_attn_chunked(
        key, _release_chunk_factory(h_ref, target_passes, make_chunk), n, heads, freqs, (qw, kw),
        sink_blocks=list(sink), sink_q=list(sink_q), rope_eps=attn.q_norm.eps, **extra,
    )
    if h_ref:
        if verbose:
            logging.warning(
                "[%s] block %s: h was not released before out allocation",
                _NODE,
                block_index,
            )
        h_ref.clear()
    elif verbose and report is not None and not report["released"]:
        report["released"] = True
        logging.info(
            "[%s] block %s released h before the sparse output allocation",
            _NODE,
            block_index,
        )
    out = out.view(n, heads * head_dim)
    if plan is not None:
        out = out[plan["inv"]]
    return attn.out_proj(out)


def _make_block_forward(mod_scale_shift, mod_gate, mod_row, report=None, block_index=None, verbose=False, release_h=False):
    def forward(block, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
        h = mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments)
        attn = block.attn if attention is None else attention
        info = _sparse_patch_from_attention(attention) if (release_h and attention is not None) else None
        state = _StreamState(x=x, gate=gate_msa, segments=mod_segments, mod_row=mod_row)
        token = _STREAM.set(state)
        try:
            if info is not None:
                _, patch, sparse_index = info
                h_ref = [h]
                h = None
                try:
                    other = _release_sparse_attention(
                        block.attn, h_ref, rope_freqs, transformer_options, patch, sparse_index,
                        verbose, report,
                    )
                finally:
                    h_ref.clear()
            else:
                other = attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        finally:
            _STREAM.reset(token)
        if not state.applied:
            if verbose and report is not None and not report["fell_back"]:
                report["fell_back"] = True
                logging.warning(
                    "[%s] block %s kept the full attention output; out_proj stream did not run",
                    _NODE,
                    block_index,
                )
            mod_gate(x, gate_msa, other, mod_segments)
        h = mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return mod_gate(x, gate_mlp, block.mlp(h), mod_segments)

    return forward


def _install_stream(model, out_chunk, release_h=False, verbose=False):
    mod_row, mod_scale_shift, mod_gate = _minimax_ops()
    patched = model.clone()
    diffusion_model = patched.get_model_object("diffusion_model")
    blocks = getattr(diffusion_model, "blocks", None)
    if not blocks:
        raise ValueError(f"{_NODE} requires a MiniMax H3 diffusion model with blocks")

    report = {"streamed": False, "fell_back": False, "released": False}
    for index, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        out_proj = getattr(attn, "out_proj", None)
        if (
            out_proj is None
            or not hasattr(out_proj, "forward")
            or not hasattr(block, "adaln_proj")
            or not hasattr(block, "norm1")
            or not hasattr(block, "norm2")
            or not hasattr(block, "mlp")
        ):
            raise ValueError(
                f"{_NODE}: diffusion_model.blocks[{index}] does not look like a MiniMax H3 block"
            )
        patched.add_object_patch(
            f"diffusion_model.blocks.{index}.attn.out_proj.forward",
            types.MethodType(
                _make_out_proj_forward(out_proj.forward, out_chunk, report, index, verbose),
                out_proj,
            ),
        )
        patched.add_object_patch(
            f"diffusion_model.blocks.{index}.forward",
            types.MethodType(
                _make_block_forward(
                    mod_scale_shift, mod_gate, mod_row, report, index, verbose, release_h,
                ),
                block,
            ),
        )

    if verbose:
        logging.info(
            "[%s] patched %d H3 blocks, out_proj chunk=%d rows, release_h=%s",
            _NODE,
            len(blocks),
            out_chunk,
            bool(release_h),
        )
    return patched


class MiniMaxH3AttentionOutputStream(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=_NODE,
            display_name="MiniMax H3 Attention Output Stream",
            category="MiniMax-H3/optimization",
            description=(
                "Projects MiniMax H3 attention output in token chunks and adds each chunk straight into "
                "the residual stream, so the full [tokens, hidden] out_proj result is never allocated. "
                "Works with the official sparse attention and dense fallback; pair it with MiniMax H3 "
                "Chunk FeedForward to lower the MLP peak as well. release_h additionally drops the "
                "normed block input before the sparse kernel allocates its full attention output."
            ),
            is_experimental=True,
            search_aliases=["stream attention", "h3 out proj", "attention output", "minimax"],
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model, after any official LoRA loaders."),
                io.Int.Input(
                    "out_chunk",
                    default=8192,
                    min=64,
                    max=131072,
                    step=64,
                    tooltip="Token rows per out_proj chunk. Larger is faster; smaller lowers peak VRAM.",
                ),
                io.Boolean.Input(
                    "release_h",
                    default=False,
                    optional=True,
                    tooltip="Drop the normed block input before the sparse kernel allocates its full "
                            "attention output. Requires the official sparse attention patch; otherwise "
                            "it falls back to the normal path. Experimental.",
                ),
                io.Boolean.Input(
                    "verbose",
                    default=False,
                    optional=True,
                    tooltip="Log how many H3 blocks were patched and whether the stream/release path ran.",
                ),
            ],
            outputs=[io.Model.Output("model", display_name="model")],
        )

    @classmethod
    def execute(cls, model, out_chunk=8192, release_h=False, verbose=False):
        return io.NodeOutput(
            _install_stream(model, int(out_chunk), bool(release_h), bool(verbose))
        )