import os
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"

sources = [
    str(SRC / name)
    for name in (
        "sol_attn.cu",
        "sol_attn_preprocess.cu",
        "sol_attn_producer.cu",
        "sol_attn_vtranspose.cu",
        "sol_attn_route.cu",
        "sol_attn_exact.cu",
        "sol_attn_token.cu",
    )
]
sources.append(str(HERE / "psl_sol_attn.cpp"))

archs = os.environ.get("PSL_H3_CUDA_ARCHS")
if archs:
    os.environ["TORCH_CUDA_ARCH_LIST"] = archs

setup(
    name="psl_sol_attn",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "psl_sol_attn",
            sources,
            include_dirs=[str(SRC)],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)