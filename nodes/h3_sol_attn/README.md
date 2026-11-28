# psl_sol_attn

Private ranged-output Sol-Attn extension for MiniMax H3.

Source vendored from [`Comfy-Org/comfy-kitchen`](https://github.com/Comfy-Org/comfy-kitchen)
tag `v0.2.42` (commit `6022b48b7e39fdd31f0124de268a8267af46d4e0`), Apache-2.0.
Only the Sol-Attn sources are present. The upstream kernel math is unchanged;
the exact-output stage accepts a query-block range and an output row stride so
the node can build the H3 residual stream chunk by chunk instead of allocating
the full `[tokens, 56, 128]` attention output.

## Auto build

`h3_kernel_stream.py` builds this extension on first execution by default:

- cache key: platform, Python ABI, PyTorch/CUDA version, target GPU
  architectures and a hash of these sources;
- cache root: `%LOCALAPPDATA%\psl_comfyui_utilities\h3_sol_attn` on Windows,
  `$XDG_CACHE_HOME/psl_comfyui_utilities/h3_sol_attn` otherwise; override with
  `PSL_H3_CUDA_CACHE`;
- architecture override: `PSL_H3_CUDA_ARCHS` (for example `8.9` or `8.9;12.0`);
- compiler logs: `PSL_H3_BUILD_VERBOSE=1`;
- requirements: CUDA Toolkit and, on Windows, MSVC Build Tools. Torch's
  `cpp_extension` cache is not used; each environment/source combination gets
  its own build directory.
- set `auto_build=false` on the node to require a manual build instead.

A first build of these eight translation units took about 11 seconds on a
16-core Windows machine with sm_89. Other CPUs/architectures take longer.

## Manual build

The binary is deliberately not committed. Build it against the same Python,
PyTorch and CUDA runtime that ComfyUI uses:

```bash
# from this directory, using ComfyUI's embedded Python
<ComfyUI-Python> setup.py build_ext --inplace
```

`TORCH_CUDA_ARCH_LIST` is honored. `PSL_H3_CUDA_ARCHS` overrides it:

```bash
PSL_H3_CUDA_ARCHS="8.9"        # RTX 4080S / Ada
PSL_H3_CUDA_ARCHS="12.0"       # RTX 50 series / Blackwell
PSL_H3_CUDA_ARCHS="8.9;12.0"   # one binary for both
```

Build with the same Python minor and PyTorch build as the target ComfyUI.
A `.pyd` built for one Python/`torch`/platform combination is not portable to
another. For other machines, rebuild from this source (or ship a matching
wheel); do not copy `build/` or the generated `.pyd` into git.

## Python API

```python
import psl_sol_attn

psl_sol_attn.prepare(
    workspace.data_ptr(), vscale.data_ptr(), kmean_next.data_ptr(), vamax_out.data_ptr(),
    block_len_ptr_or_0, True,
    batch, seq_len, heads, tau, scale, threshold_ptr_or_0,
    sink_start, sink_end, sink_q_start, sink_q_end, token_aug, stream_ptr,
)

psl_sol_attn.exact_range(
    workspace.data_ptr(), out_chunk.data_ptr(),
    batch, seq_len, heads, q_block_start, q_blocks, out_T,
    scale, token_aug, stream_ptr,
)
```

All tensors must remain alive for the duration of the async launches. Read
offsets and the allocation size from `psl_sol_attn.plan(batch, seq_len, heads,
token_aug)`; this private plan omits `vRow`. `prepare` runs finish + route +
token once, and `exact_range` may be called repeatedly for disjoint query-block
ranges.

## Local changes vs v0.2.42

- `src/sol_attn_exact.cu`: the exact kernel accepts a global query-block start,
  the full `NQ` for workspace indexing, and an output row stride (`out_T`), so a
  launch can write one `[1, out_T, H, 128]` slice. Token tiles now gather V from
  the existing column-major `vTi` carrier instead of `vRow`.
- `src/sol_attn.cu`: route/token preparation is split from the exact launch;
  `launch_sol_attn_core_prepare` and `launch_sol_attn_core_exact_range` expose
  the two phases. The existing full-output `launch_sol_attn_core` remains.
  `vRow` is no longer allocated in the workspace plan; this removes the
  row-major V copy while keeping `token_aug` at 256. The routed block list is
  now a `[BH, NQ, ceil(NTB/32)]` uint32 bitmap instead of a dense uint16 list;
  the exact kernel walks set bits in ascending block order. A true CSR list
  needs a dynamic selected-total or a second route pass, so the fixed-size
  bitmap is the compact layout used here.
- `src/sol_attn_producer.cu`, `src/sol_attn_vtranspose.cu`: the dead `vRow`
  writes and parameters are removed.
- `psl_sol_attn.cpp`: private pybind11 bindings for `plan`, `producer_begin` /
  `producer_chunk`, `prepare` and `exact_range`. The node allocates and reads
  the workspace with this private plan, so it does not depend on the official
  plan's vRow layout.
- `setup.py`: focused extension build; only the seven Sol-Attn translation
  units are compiled, no cutlass/flash-attention submodules are needed.

The upstream kernel math is unchanged; the workspace layout differs only by the
removed `vRow` slot. Numerical tests compare the full official output against
the ranged output for complete and partial final blocks, with and without token
routing.
