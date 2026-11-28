# -*- coding: utf-8 -*-
"""Build and cache psl_sol_attn for the running ComfyUI environment.

The cache is keyed by platform, Python ABI, torch/CUDA version, target GPU
architectures and the source contents. Builds never write into the plugin
directory; set PSL_H3_CUDA_CACHE to move the cache root.
"""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import re
import sys
import sysconfig
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "src"
_SOURCE_NAMES = (
    "sol_attn.cu",
    "sol_attn_preprocess.cu",
    "sol_attn_producer.cu",
    "sol_attn_vtranspose.cu",
    "sol_attn_route.cu",
    "sol_attn_exact.cu",
    "sol_attn_token.cu",
)
_EXTENSION_NAME = "psl_sol_attn"
_API_VERSION = 3
_BUILD_VERSION = "3"
_EXTENSION = None


def _safe(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def _source_hash():
    digest = hashlib.sha256()
    paths = sorted(
        [*(_SRC / name for name in _SOURCE_NAMES), *(_SRC.glob("*.cuh")), _HERE / "psl_sol_attn.cpp"],
        key=lambda p: p.name,
    )
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _cache_root():
    override = os.environ.get("PSL_H3_CUDA_CACHE")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(base) / "psl_comfyui_utilities" / "h3_sol_attn"


def _architectures():
    override = os.environ.get("PSL_H3_CUDA_ARCHS") or os.environ.get("TORCH_CUDA_ARCH_LIST")
    if override:
        return override.replace(" ", "")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("automatic psl_sol_attn build needs a CUDA-capable GPU")
    caps = sorted({
        torch.cuda.get_device_capability(index)
        for index in range(torch.cuda.device_count())
    })
    return ";".join(f"{major}.{minor}" for major, minor in caps)


def _build_directory(architectures):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME

    key = "_".join(_safe(part) for part in (
        platform.system(),
        sysconfig.get_platform(),
        f"soabi{sysconfig.get_config_var('SOABI') or 'none'}",
        f"py{sys.version_info.major}{sys.version_info.minor}",
        f"torch{torch.__version__}",
        f"cuda{torch.version.cuda or 'none'}",
        f"cudahome{CUDA_HOME or 'none'}",
        f"abi{getattr(torch._C, '_GLIBCXX_USE_CXX11_ABI', 'none')}",
        f"arch{architectures}",
        f"build{_BUILD_VERSION}",
        f"src{_source_hash()}",
    ))
    if len(key) > 96:
        key = key[:96] + "_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return _cache_root() / key


def _verbose():
    return os.environ.get("PSL_H3_BUILD_VERBOSE", "0").strip() not in ("", "0", "false", "False")


def _build_extension():
    import torch  # noqa: F401
    from torch.utils.cpp_extension import load

    architectures = _architectures()
    build_directory = _build_directory(architectures)
    build_directory.mkdir(parents=True, exist_ok=True)
    cached = any(build_directory.glob(f"{_EXTENSION_NAME}*.pyd")) or any(
        build_directory.glob(f"{_EXTENSION_NAME}*.so")
    )
    logging.warning(
        "[psl_sol_attn] %s for %s in %s",
        "loading cached build" if cached else "compiling first-use extension",
        architectures,
        build_directory,
    )
    if cached:
        logging.warning(
            "[psl_sol_attn] first-use compile cache hit; no compiler invocation expected"
        )

    sources = [str(_SRC / name) for name in _SOURCE_NAMES]
    sources.append(str(_HERE / "psl_sol_attn.cpp"))
    previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = architectures
    started = time.monotonic()
    try:
        extension = load(
            name=_EXTENSION_NAME,
            sources=sources,
            extra_include_paths=[str(_SRC)],
            extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=["-O3"],
            build_directory=str(build_directory),
            verbose=_verbose(),
        )
    except Exception as exc:
        raise RuntimeError(
            "automatic psl_sol_attn build failed for {} in {}. "
            "Install a matching CUDA Toolkit and, on Windows, MSVC Build Tools, "
            "or set auto_build=false and run nodes/h3_sol_attn/setup.py manually."
            .format(architectures, build_directory)
        ) from exc
    finally:
        if previous_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch

    logging.warning(
        "[psl_sol_attn] %s in %.1fs; cache: %s",
        "cache load finished" if cached else "build finished",
        time.monotonic() - started,
        build_directory,
    )
    return extension


def load_extension(auto_build=True):
    """Return the built extension, compiling it on first use when allowed."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    try:
        from . import psl_sol_attn as extension
    except (ImportError, OSError) as exc:
        if not auto_build:
            raise RuntimeError(
                "psl_sol_attn is not built. Enable auto_build or run "
                "nodes/h3_sol_attn/setup.py build_ext --inplace with ComfyUI's Python."
            ) from exc
        extension = _build_extension()
    if getattr(extension, "API_VERSION", 0) != _API_VERSION:
        if not auto_build:
            raise RuntimeError(
                "psl_sol_attn is stale (API {} != {}). Rebuild it or enable auto_build."
                .format(getattr(extension, "API_VERSION", 0), _API_VERSION)
            )
        extension = _build_extension()
    _EXTENSION = extension
    return extension
