"""Readable Qwen3 Q/K RMSNorm + rotate-half RoPE reference."""

from __future__ import annotations

import math

import torch


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> None:
    if query.ndim != 3 or key.ndim != 3:
        raise ValueError("query and key must be 3-D [T, H, D]")
    if query.shape[0] != key.shape[0]:
        raise ValueError("query and key must have the same token count")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query and key must have the same head_dim")
    if query.shape[0] == 0 or query.shape[1] == 0 or key.shape[1] == 0:
        raise ValueError("token and head counts must be positive")
    head_dim = query.shape[-1]
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError("head_dim must be positive and even")
    if query.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError("query must use float16, bfloat16, or float32")
    if key.dtype != query.dtype:
        raise TypeError("query and key must have the same dtype")
    if query_weight.shape != (head_dim,):
        raise ValueError("query_weight must be 1-D with length head_dim")
    if key_weight.shape != (head_dim,):
        raise ValueError("key_weight must be 1-D with length head_dim")
    if (
        query_weight.dtype != query.dtype
        or key_weight.dtype != query.dtype
    ):
        raise TypeError("query, key, and norm weights must share dtype")
    if positions.ndim != 1 or positions.shape[0] != query.shape[0]:
        raise ValueError("positions must be 1-D with one entry per token")
    if positions.dtype not in (torch.int32, torch.int64):
        raise TypeError("positions must use int32 or int64")
    if (
        cos_sin_cache.ndim != 3
        or cos_sin_cache.shape[1] != 1
        or cos_sin_cache.shape[2] != head_dim
    ):
        raise ValueError(
            "cos_sin_cache must have shape [max_position, 1, head_dim]"
        )
    if cos_sin_cache.dtype != torch.float32:
        raise TypeError("cos_sin_cache must use float32")
    if not (
        query.device
        == key.device
        == query_weight.device
        == key_weight.device
        == positions.device
        == cos_sin_cache.device
    ):
        raise ValueError("all inputs must be on the same device")
    if positions.numel() > 0:
        min_position = int(positions.min().item())
        max_position = int(positions.max().item())
        if min_position < 0:
            raise ValueError("positions must be non-negative")
        if max_position >= cos_sin_cache.shape[0]:
            raise ValueError("position exceeds cos_sin_cache capacity")
    if (
        not isinstance(eps, (float, int))
        or isinstance(eps, bool)
        or not math.isfinite(float(eps))
        or eps <= 0
    ):
        raise ValueError("eps must be finite and positive")


def _rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    x_fp32 = x.float()
    inverse_rms = torch.rsqrt(
        x_fp32.square().mean(dim=-1, keepdim=True) + eps
    )
    return (x_fp32 * inverse_rms).to(x.dtype) * weight


def _apply_rotate_half(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    first, second = x.float().chunk(2, dim=-1)
    rotated_first = first * cos - second * sin
    rotated_second = second * cos + first * sin
    return torch.cat((rotated_first, rotated_second), dim=-1).to(
        x.dtype
    )


def qk_norm_rope_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Q/K RMSNorm and Qwen3 rotate-half RoPE in model order."""
    _validate_inputs(
        query,
        key,
        query_weight,
        key_weight,
        positions,
        cos_sin_cache,
        eps,
    )
    query_normalized = _rms_norm(query, query_weight, eps)
    key_normalized = _rms_norm(key, key_weight, eps)
    cos_sin = cos_sin_cache[positions]
    cos, sin = cos_sin.chunk(2, dim=-1)
    return (
        _apply_rotate_half(query_normalized, cos, sin),
        _apply_rotate_half(key_normalized, cos, sin),
    )
