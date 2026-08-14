"""JIT loader for the CuTe W4A16 legacy-GPTQ dequant GEMM CUDA kernel.

The kernel lives in ``cutlass_w4a16.cu`` (CuTe, no torch headers) and the
torch binding in ``cutlass_w4a16_wrapper.cpp`` (torch, no CuTe headers). They
are compiled as separate translation units through ``torch.utils.cpp_extension``
against the CUTLASS/CuTe header tree. Splitting them keeps each compile unit
small enough to build inside modest cgroup memory limits.

The public ``w4a16_gptq_cutlass`` wrapper validates inputs (mirroring
``triton_w4a16.w4a16_gptq_triton`` so the two kernels share an identical
contract) before forwarding to the compiled C++ op.

Environment knobs:
  CUTLASS_HOME          CUTLASS source tree (default /root/CUTLASS).
  TORCH_CUDA_ARCH_LIST  target arch(s); defaults to "8.0" (A800/A100, sm_80)
                        when unset so GPU-less hosts can still compile. Set
                        this explicitly when building for other GPUs.
  CUTLASS_W4A16_OPT     optimization level for nvcc/g++, default "3". Set to
                        "0" to build in a memory-constrained container
                        (trades kernel runtime speed for compilability).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_DEFAULT_CUTLASS_HOME = "/root/CUTLASS"
_DEFAULT_TORCH_CUDA_ARCH_LIST = "8.0"
_DEFAULT_OPT = "3"

_module = None


def _resolve_cutlass_include() -> str:
    home = os.environ.get("CUTLASS_HOME", _DEFAULT_CUTLASS_HOME)
    include = Path(home) / "include"
    if not include.is_dir():
        raise RuntimeError(
            f"CUTLASS include directory not found at {include}. "
            "Set CUTLASS_HOME to a CUTLASS source tree."
        )
    return str(include)


def _get_module():
    """Lazily compile and load the CuTe kernel extension (cached by torch)."""
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        # On a GPU-less host torch tries to enumerate visible cards for arch
        # detection and crashes; default to sm_80 unless the caller overrides.
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get("CUTLASS_W4A16_OPT", _DEFAULT_OPT)
        _module = load(
            name="cutlass_w4a16",
            sources=[
                str(src_dir / "cutlass_w4a16.cu"),
                str(src_dir / "cutlass_w4a16_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def w4a16_gptq_cutlass(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    """Compute X[M, K] @ dequant(GPTQ(B[K, N])) via the CuTe CUDA kernel.

    Returns an FP32 [M, N] tensor, matching ``w4a16_linear_reference`` and
    ``w4a16_gptq_triton``.
    """
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.dtype != torch.float16:
        raise TypeError(f"x must be float16, got {x.dtype}")
    if qweight.dtype != torch.int32:
        raise TypeError(f"qweight must be int32, got {qweight.dtype}")
    if qzeros.dtype != torch.int32:
        raise TypeError(f"qzeros must be int32, got {qzeros.dtype}")
    if scales.dtype != torch.float16:
        raise TypeError(f"scales must be float16, got {scales.dtype}")
    if g_idx.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"g_idx must be int32 or int64, got {g_idx.dtype}")
    if not (
        x.device == qweight.device == qzeros.device == scales.device == g_idx.device
    ):
        raise ValueError("all inputs must be on the same CUDA device")
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D [M, K], got shape {tuple(x.shape)}")
    if qweight.ndim != 2 or qzeros.ndim != 2 or scales.ndim != 2:
        raise ValueError("qweight, qzeros, and scales must be 2-D")
    if g_idx.ndim != 1:
        raise ValueError(f"g_idx must be 1-D, got shape {tuple(g_idx.shape)}")

    M, K = x.shape
    G, N = scales.shape
    if K != g_idx.numel():
        raise ValueError(f"x K={K} must equal g_idx length={g_idx.numel()}")
    if K % 8 != 0 or N % 8 != 0:
        raise ValueError(f"K and N must be divisible by 8, got K={K}, N={N}")
    if qweight.shape != (K // 8, N):
        raise ValueError(
            f"qweight must have shape {(K // 8, N)}, got {tuple(qweight.shape)}"
        )
    if qzeros.shape != (G, N // 8):
        raise ValueError(
            f"qzeros must have shape {(G, N // 8)}, got {tuple(qzeros.shape)}"
        )
    # The V0 CUDA kernel loads complete BLOCK_N-wide weight tiles without a
    # tail mask. Reject partial tiles here instead of allowing an out-of-bounds
    # qweight/qzeros/scales read in the final CTA.
    if N % 64 != 0:
        raise ValueError(
            f"N must be divisible by the kernel BLOCK_N=64, got N={N}"
        )
    if K % 128 != 0:
        raise ValueError(
            f"K must be divisible by the kernel BLOCK_K=128, got K={K}"
        )

    # The C++ kernel reads g_idx as int32; accept int64 by casting (group ids
    # are small non-negative integers, so this never loses information).
    if g_idx.dtype == torch.int64:
        g_idx = g_idx.to(torch.int32)

    return _get_module().w4a16_gptq_cutlass(x, qweight, qzeros, scales, g_idx)


__all__ = ["w4a16_gptq_cutlass"]
