from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDA_HOME, CppExtension

try:
    from torch.utils.cpp_extension import ROCM_HOME
except ImportError:  # older torch
    ROCM_HOME = None


ROOT = Path(__file__).parent
_TRUE_VALUES = {"1", "true", "yes", "on", "cuda"}
_FALSE_VALUES = {"0", "false", "no", "off", "none", "rocm", "hip", "cpu"}

CUDA_ACCEL_REQUIRES = [
    # slot_cache: the device-side LRU admission kernel behind the MoE expert cache.
    "flashlib==0.3.0",
    "flashinfer-python[cu13]>=0.6,<0.7",
    # renamed from sgl-kernel at 0.4; still imports as `sgl_kernel`, so never co-install both
    "sglang-kernel==0.4.5",
]


def _check_toolchain() -> None:
    path = ROOT / "python" / "freetoken" / "kernel" / "_toolchain.py"
    spec = importlib.util.spec_from_file_location("_freetoken_toolchain", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.check_nvcc_matches_torch()


def _warn(message: str) -> None:
    print(f"[freetoken build] {message}", file=sys.stderr)


def _torch_runtime_kind() -> str:
    import torch

    if getattr(torch.version, "hip", None):
        return "hip"
    if getattr(torch.version, "cuda", None):
        return "cuda"
    return "cpu"


def _cuda_runtime_paths() -> tuple[list[str], list[str], list[str], list[tuple[str, str]]]:
    if CUDA_HOME is None:
        raise RuntimeError(
            "CUDA_HOME is required to build freetoken.kernel._pinned_tensor "
            "because it links against the CUDA runtime API."
        )
    cuda_home = Path(CUDA_HOME)
    library_dirs = [str(cuda_home / "lib64")]
    if (cuda_home / "lib").exists():
        library_dirs.append(str(cuda_home / "lib"))
    return [str(cuda_home / "include")], library_dirs, ["cudart"], [
        ("FREETOKEN_USE_CUDA", "1")
    ]


def _hipconfig_value(*args: str) -> str | None:
    hipconfig = shutil.which("hipconfig")
    if hipconfig is None:
        return None
    try:
        proc = subprocess.run(
            [hipconfig, *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = proc.stdout.strip()
    return value or None


def _rocm_home_candidates() -> list[Path]:
    values = [
        os.getenv("ROCM_HOME"),
        os.getenv("ROCM_PATH"),
        os.getenv("HIP_PATH"),
        str(ROCM_HOME) if ROCM_HOME else None,
        _hipconfig_value("--rocmpath"),
        _hipconfig_value("--path"),
    ]
    hipcc = shutil.which("hipcc")
    if hipcc:
        values.append(str(Path(hipcc).resolve().parents[1]))
    seen: set[Path] = set()
    out: list[Path] = []
    for value in values:
        if not value:
            continue
        path = Path(value).expanduser()
        if path not in seen:
            seen.add(path)
            out.append(path)
    return out


def _rocm_runtime_paths() -> tuple[list[str], list[str], list[str], list[tuple[str, str]]] | None:
    for rocm_home in _rocm_home_candidates():
        include_dir = rocm_home / "include"
        header = include_dir / "hip" / "hip_runtime_api.h"
        library_dirs = [
            str(path) for path in (rocm_home / "lib", rocm_home / "lib64") if path.exists()
        ]
        if header.exists() and library_dirs:
            return [str(include_dir)], library_dirs, ["amdhip64"], [
                ("FREETOKEN_USE_HIP", "1")
            ]
    searched = ", ".join(str(path) for path in _rocm_home_candidates()) or "no ROCm paths"
    _warn(
        "ROCm torch was detected, but HIP development headers/libraries were not found "
        f"({searched}); building without pinned/CPU-MoE native extensions."
    )
    return None


def _gpu_runtime_paths() -> tuple[list[str], list[str], list[str], list[tuple[str, str]]] | None:
    runtime = _torch_runtime_kind()
    if runtime == "cuda":
        _check_toolchain()
        return _cuda_runtime_paths()
    if runtime == "hip":
        return _rocm_runtime_paths()
    _warn(
        "Torch was built without CUDA or ROCm support; building without "
        "pinned/CPU-MoE native extensions."
    )
    return None


def _cuda_accel_extra_enabled() -> bool:
    """Whether the generic `accel` extra should pull CUDA-only packages.

    Source builds can inspect the build environment while generating metadata. That
    lets `uv pip install -e ".[accel]"` work on ROCm machines without installing
    FlashInfer/SGLang CUDA wheels that the runtime must not use there anyway.
    """
    requested = os.getenv("FREETOKEN_ACCEL", "auto").strip().lower()
    if requested in _TRUE_VALUES:
        return True
    if requested in _FALSE_VALUES:
        return False
    return _torch_runtime_kind() == "cuda" or CUDA_HOME is not None or shutil.which("nvcc") is not None


def _extras_require() -> dict[str, list[str]]:
    cuda_accel = list(CUDA_ACCEL_REQUIRES)
    return {
        "dev": ["pytest>=6.0"],
        "slot-cache": ["flashlib==0.3.0"],
        "fi": ["flashinfer-python[cu13]>=0.6,<0.7"],
        "sgl": ["sglang-kernel==0.4.5"],
        "cuda-accel": cuda_accel,
        "accel": cuda_accel if _cuda_accel_extra_enabled() else [],
    }


runtime_paths = _gpu_runtime_paths()
ext_modules = []
cmdclass = {}
if runtime_paths is not None:
    include_dirs, library_dirs, libraries, define_macros = runtime_paths
    extension_kwargs = dict(
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        define_macros=define_macros,
        extra_compile_args=["-O3", "-std=c++17", "-pthread"],
    )
    ext_modules = [
        CppExtension(
            name="freetoken.kernel._pinned_tensor",
            sources=[
                "python/freetoken/kernel/csrc/pinned_tensor.cpp",
            ],
            **extension_kwargs,
        ),
        # CPU-compute MoE executor for --moe-backend cpu. Links cudart for the
        # cudaLaunchHostFunc submit/sync graph nodes; the bf16 GEMV microkernels
        # use per-function target attributes (avx512bf16/avx512f) + a runtime
        # __builtin_cpu_supports dispatch, so the single binary stays portable
        # (scalar fallback) -- no global -march is set.
        CppExtension(
            name="freetoken.kernel._cpu_moe",
            sources=[
                "python/freetoken/kernel/csrc/cpu_moe/cpu_moe_ext.cpp",
            ],
            **extension_kwargs,
        ),
    ]
    cmdclass = {"build_ext": BuildExtension.with_options(use_ninja=True)}


setup(ext_modules=ext_modules, cmdclass=cmdclass, extras_require=_extras_require())
