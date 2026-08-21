import math
from dataclasses import dataclass

import torch


QWEN3_HIDDEN_SIZE = 2048
QWEN3_HEAD_DIM = 128


@dataclass(frozen=True)
class AddRMSNormOutput:
    normalized: torch.Tensor
    residual: torch.Tensor


def _validate_rms_norm_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
) -> None:
    if x.ndim < 1:
        raise ValueError("x must have at least one dimension")
    if x.shape[-1] == 0 or x.numel() == 0:
        raise ValueError("x must be non-empty")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError("weight must be 1-D with length x.shape[-1]")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise TypeError("x and weight must be floating point")
    if x.dtype != weight.dtype:
        raise TypeError("x and weight must have the same dtype")
    if x.device != weight.device:
        raise ValueError("x and weight must be on the same device")
    if not isinstance(eps, (float, int)) or isinstance(eps, bool):
        raise TypeError("eps must be a real number")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be finite and positive")

    if residual is None:
        return
    if residual.shape != x.shape:
        raise ValueError("residual must have the same shape as x")
    if not residual.is_floating_point():
        raise TypeError("residual must be floating point")
    if residual.dtype != x.dtype:
        raise TypeError("x and residual must have the same dtype")
    if residual.device != x.device:
        raise ValueError("x and residual must be on the same device")


def _normalize_fp32(
    x_fp32: torch.Tensor,
    weight: torch.Tensor,
    output_dtype: torch.dtype,
    eps: float,
) -> torch.Tensor:
    variance = x_fp32.square().mean(dim=-1, keepdim=True)
    normalized = x_fp32 * torch.rsqrt(variance + eps)
    return normalized.to(output_dtype) * weight


def rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Qwen3 RMSNorm oracle with FP32 reduction and original-dtype output."""
    _validate_rms_norm_inputs(x, weight, eps)
    return _normalize_fp32(x.float(), weight, x.dtype, eps)


def add_rms_norm_reference(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> AddRMSNormOutput:
    """Fuse residual add semantics with an FP32-accumulating RMSNorm oracle.

    The returned residual is the FP32 sum rounded to the input dtype. The
    normalization uses the unrounded FP32 sum, matching the existing Qwen3
    decoder-layer contract in ``nanovllm.layers.layernorm.RMSNorm``.
    """
    _validate_rms_norm_inputs(x, weight, eps, residual)
    summed_fp32 = x.float() + residual.float()
    residual_out = summed_fp32.to(x.dtype)
    normalized = _normalize_fp32(
        summed_fp32,
        weight,
        x.dtype,
        eps,
    )
    return AddRMSNormOutput(
        normalized=normalized,
        residual=residual_out,
    )
