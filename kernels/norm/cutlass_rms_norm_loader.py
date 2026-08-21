"""JIT loader for Qwen3 FP16 CuTe RMSNorm V0."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from .reference import QWEN3_HEAD_DIM, QWEN3_HIDDEN_SIZE

_DEFAULT_CUTLASS_HOME = "/root/CUTLASS"
_DEFAULT_TORCH_CUDA_ARCH_LIST = "8.0"
_DEFAULT_OPT = "3"
_SUPPORTED_HIDDEN_SIZES = (QWEN3_HEAD_DIM, QWEN3_HIDDEN_SIZE)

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


def _extension_name() -> str:
    torch_tag = "".join(
        character if character.isalnum() else "_"
        for character in torch.__version__
    )
    return f"cutlass_rms_norm_v0_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_RMS_NORM_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_rms_norm.cu"),
                str(src_dir / "cutlass_rms_norm_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _validate_common(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim < 1 or x.numel() == 0:
        raise ValueError("x must be non-empty with at least one dimension")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be 1-D with length x.shape[-1]")
    if x.dtype != torch.float16 or weight.dtype != torch.float16:
        raise TypeError("CuTe RMSNorm V0 requires float16 x and weight")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("x and weight must be contiguous")
    if x.shape[-1] not in _SUPPORTED_HIDDEN_SIZES:
        raise ValueError("CuTe RMSNorm V0 requires H=128 or H=2048")
    if (
        not isinstance(eps, (float, int))
        or isinstance(eps, bool)
        or not math.isfinite(float(eps))
        or eps <= 0
    ):
        raise ValueError("eps must be finite and positive")


def _launch_cutlass_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Launch validated contiguous tensors for kernel-only benchmarking."""
    with torch.cuda.device(x.device):
        return _get_module().cutlass_rms_norm(x, weight, eps)


def _launch_cutlass_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch validated contiguous tensors for kernel-only benchmarking."""
    with torch.cuda.device(x.device):
        output, residual_output = _get_module().cutlass_add_rms_norm(
            x,
            residual,
            weight,
            eps,
        )
    return output, residual_output


def cutlass_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run Qwen3 FP16 RMSNorm via the CuTe CUDA V0 kernel."""
    _validate_common(x, weight, eps)
    return _launch_cutlass_rms_norm(x, weight, float(eps))


def cutlass_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused FP16 residual-add + RMSNorm via CuTe CUDA V0."""
    _validate_common(x, weight, eps)
    if not residual.is_cuda:
        raise ValueError("residual must be a CUDA tensor")
    if residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x")
    if residual.dtype != torch.float16:
        raise TypeError("CuTe RMSNorm V0 requires float16 residual")
    if residual.device != x.device:
        raise ValueError("x and residual must be on the same device")
    if not residual.is_contiguous():
        raise ValueError("residual must be contiguous")
    return _launch_cutlass_add_rms_norm(
        x,
        residual,
        weight,
        float(eps),
    )


__all__ = ["cutlass_add_rms_norm", "cutlass_rms_norm"]
