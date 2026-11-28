// Private bindings for the ranged Sol-Attn output path.
// The official comfy_kitchen extension is untouched; this module only exposes
// prepare() and exact_range() backed by the vendored v0.2.42 sources.

#include <cstdint>

#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

extern "C" void launch_sol_attn_core_prepare(
    void* workspace, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail,
    int batch, int seq_len, int num_heads,
    float tau, float scale, const void* ext_threshold,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int n_tok, cudaStream_t stream);

extern "C" void launch_sol_attn_core_exact_range(
    void* workspace, void* out,
    int batch, int seq_len, int num_heads,
    int q_block_start, int q_blocks, int out_T,
    float scale, int n_tok, cudaStream_t stream);

extern "C" int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads,
                             int n_tok, int64_t* out, int cap);
extern "C" const char* const sol_attn_plan_names[];
extern "C" void sol_producer_begin(void* workspace, int batch, int seq_len,
                                   int num_heads, int n_tok, cudaStream_t stream);
extern "C" void sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, bool split_half, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.attr("API_VERSION") = 3;
    m.def("plan", [](int batch, int seq_len, int num_heads, int token_aug) {
        int64_t values[64];
        const int count = sol_attn_plan(
            batch, seq_len, seq_len, num_heads, token_aug, values, 64);
        py::dict result;
        for (int i = 0; i < count; ++i)
            result[sol_attn_plan_names[i]] = py::int_(values[i]);
        return result;
    }, py::arg("batch"), py::arg("seq_len"), py::arg("num_heads"), py::arg("token_aug") = 0);

    m.def("producer_begin", [](uintptr_t workspace, int batch, int seq_len,
                               int num_heads, int token_aug, uintptr_t stream) {
        sol_producer_begin(reinterpret_cast<void*>(workspace), batch, seq_len, num_heads,
                           token_aug, reinterpret_cast<cudaStream_t>(stream));
    }, py::arg("workspace"), py::arg("batch"), py::arg("seq_len"), py::arg("num_heads"),
       py::arg("token_aug") = 0, py::arg("stream"));

    m.def("producer_chunk", [](uintptr_t workspace, uintptr_t qkv, uintptr_t fab,
                               uintptr_t qw, uintptr_t kw, uintptr_t kmean, uintptr_t vscale,
                               uintptr_t blen, float rope_eps, int rot_dim, bool split_half,
                               int t0, int M, int batch, int seq_len, int num_heads,
                               int token_aug, uintptr_t stream) {
        sol_producer_chunk(
            reinterpret_cast<void*>(workspace), reinterpret_cast<const void*>(qkv),
            reinterpret_cast<const void*>(fab), reinterpret_cast<const void*>(qw),
            reinterpret_cast<const void*>(kw), reinterpret_cast<const void*>(kmean),
            reinterpret_cast<const void*>(vscale), reinterpret_cast<const void*>(blen),
            rope_eps, rot_dim, split_half, t0, M, batch, seq_len, num_heads, token_aug,
            reinterpret_cast<cudaStream_t>(stream));
    }, py::arg("workspace"), py::arg("qkv"), py::arg("fab"), py::arg("qw"), py::arg("kw"),
       py::arg("kmean"), py::arg("vscale"), py::arg("blen") = 0, py::arg("rope_eps") = 1e-6,
       py::arg("rot_dim"), py::arg("split_half") = true, py::arg("t0"), py::arg("M"),
       py::arg("batch"), py::arg("seq_len"), py::arg("num_heads"),
       py::arg("token_aug") = 0, py::arg("stream"));

    m.def("prepare", [](uintptr_t workspace, uintptr_t vscale,
                        uintptr_t kmean_next, uintptr_t vamax_out,
                        uintptr_t blen, bool tail,
                        int batch, int seq_len, int num_heads,
                        float tau, float scale, uintptr_t threshold,
                        int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                        int n_tok, uintptr_t stream) {
        launch_sol_attn_core_prepare(
            reinterpret_cast<void*>(workspace), reinterpret_cast<const void*>(vscale),
            reinterpret_cast<void*>(kmean_next), reinterpret_cast<void*>(vamax_out),
            reinterpret_cast<const void*>(blen), tail ? 1 : 0,
            batch, seq_len, num_heads, tau, scale,
            reinterpret_cast<const void*>(threshold),
            sink_start, sink_end, sink_q_start, sink_q_end,
            n_tok, reinterpret_cast<cudaStream_t>(stream));
    }, py::arg("workspace"), py::arg("vscale"), py::arg("kmean_next"), py::arg("vamax_out"),
       py::arg("blen") = 0, py::arg("tail") = true,
       py::arg("batch"), py::arg("seq_len"), py::arg("num_heads"),
       py::arg("tau"), py::arg("scale"), py::arg("threshold") = 0,
       py::arg("sink_start"), py::arg("sink_end"), py::arg("sink_q_start"), py::arg("sink_q_end"),
       py::arg("n_tok"), py::arg("stream"));

    m.def("exact_range", [](uintptr_t workspace, uintptr_t out,
                            int batch, int seq_len, int num_heads,
                            int q_block_start, int q_blocks, int out_T,
                            float scale, int n_tok, uintptr_t stream) {
        launch_sol_attn_core_exact_range(
            reinterpret_cast<void*>(workspace), reinterpret_cast<void*>(out),
            batch, seq_len, num_heads, q_block_start, q_blocks, out_T,
            scale, n_tok, reinterpret_cast<cudaStream_t>(stream));
    }, py::arg("workspace"), py::arg("out"),
       py::arg("batch"), py::arg("seq_len"), py::arg("num_heads"),
       py::arg("q_block_start"), py::arg("q_blocks"), py::arg("out_T"),
       py::arg("scale"), py::arg("n_tok"), py::arg("stream"));
}