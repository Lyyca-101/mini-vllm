"""JIT loader for the CuTe paged GQA decode attention kernel."""

from __future__ import annotations

import math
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


def _extension_name() -> str:
    torch_tag = "".join(
        character if character.isalnum() else "_"
        for character in torch.__version__
    )
    return f"cutlass_paged_decode_attention_{torch_tag}"


def _get_module():
    global _module
    if _module is None:
        src_dir = Path(__file__).resolve().parent
        os.environ.setdefault(
            "TORCH_CUDA_ARCH_LIST", _DEFAULT_TORCH_CUDA_ARCH_LIST
        )
        opt_flag = "-O" + os.environ.get(
            "CUTLASS_PAGED_ATTN_OPT", _DEFAULT_OPT
        )
        _module = load(
            name=_extension_name(),
            sources=[
                str(src_dir / "cutlass_paged_decode.cu"),
                str(src_dir / "cutlass_paged_decode_split.cu"),
                str(src_dir / "cutlass_paged_decode_wrapper.cpp"),
            ],
            extra_include_paths=[_resolve_cutlass_include()],
            extra_cflags=[opt_flag, "-std=c++17"],
            extra_cuda_cflags=[opt_flag, "-std=c++17"],
            verbose=False,
        )
    return _module


def _launch_paged_decode_attention_cutlass(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Launch the kernel after the caller has validated the input contract.

    This deliberately skips Python-side checks and dtype conversions so CUDA
    event timing can cover only the attention launch. Keep it private: normal
    callers should use :func:`paged_decode_attention_cutlass`.
    """
    with torch.cuda.device(query.device):
        return _get_module().paged_decode_attention_cutlass(
            query,
            key_cache,
            value_cache,
            block_tables,
            context_lens,
            softmax_scale,
        )


def paged_decode_attention_cutlass(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Run FP16 single-token paged GQA decode attention via CuTe."""
    if not query.is_cuda:
        raise ValueError("query must be a CUDA tensor")
    if query.ndim != 3:
        raise ValueError(
            f"query must be 3-D [B, Hq, D], got {tuple(query.shape)}"
        )
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError(
            "key_cache and value_cache must be 4-D "
            "[num_blocks, block_size, Hkv, D]"
        )
    if key_cache.shape != value_cache.shape:
        raise ValueError("key_cache and value_cache must have the same shape")
    if block_tables.ndim != 2:
        raise ValueError("block_tables must be 2-D [B, max_blocks]")
    if context_lens.ndim != 1:
        raise ValueError("context_lens must be 1-D [B]")
    if query.dtype != torch.float16:
        raise TypeError(f"query must be float16, got {query.dtype}")
    if key_cache.dtype != torch.float16 or value_cache.dtype != torch.float16:
        raise TypeError("key_cache and value_cache must be float16")
    if block_tables.dtype not in (torch.int32, torch.int64):
        raise TypeError("block_tables must be int32 or int64")
    if context_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("context_lens must be int32 or int64")
    if not (
        query.device
        == key_cache.device
        == value_cache.device
        == block_tables.device
        == context_lens.device
    ):
        raise ValueError("all inputs must be on the same CUDA device")
    if not query.is_contiguous():
        raise ValueError("query must be contiguous")
    if not key_cache.is_contiguous() or not value_cache.is_contiguous():
        raise ValueError("key_cache and value_cache must be contiguous")

    batch, num_q_heads, head_dim = query.shape
    num_blocks, block_size, num_kv_heads, cache_head_dim = key_cache.shape
    if batch == 0 or num_blocks == 0 or block_size == 0:
        raise ValueError("batch, num_blocks, and block_size must be positive")
    if head_dim != 128:
        raise ValueError(f"V0 requires head_dim=128, got D={head_dim}")
    if cache_head_dim != head_dim:
        raise ValueError(
            f"cache head_dim={cache_head_dim} must equal query D={head_dim}"
        )
    if num_q_heads <= 0 or num_kv_heads <= 0:
        raise ValueError(
            "query and KV head counts must be positive"
        )
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"Hq={num_q_heads} must be divisible by Hkv={num_kv_heads}"
        )
    if block_tables.shape[0] != batch:
        raise ValueError("block_tables batch dimension must match query")
    if context_lens.numel() != batch:
        raise ValueError("context_lens length must match query batch")

    max_blocks = block_tables.shape[1]
    if torch.any(context_lens <= 0).item():
        raise ValueError("every context length must be positive")
    if torch.any(context_lens > max_blocks * block_size).item():
        raise ValueError(
            "block_tables does not contain enough entries for context"
        )
    logical_block_counts = torch.div(
        context_lens + block_size - 1,
        block_size,
        rounding_mode="floor",
    )
    logical_indices = torch.arange(
        max_blocks, device=query.device
    ).unsqueeze(0)
    active_mask = logical_indices < logical_block_counts.unsqueeze(1)
    active_blocks = block_tables[active_mask]
    if torch.any(active_blocks < 0).item():
        raise ValueError("active block table entries must be non-negative")
    if torch.any(active_blocks >= num_blocks).item():
        raise ValueError("active block table entry exceeds num_blocks")

    if block_tables.dtype == torch.int64:
        block_tables = block_tables.to(torch.int32)
    if context_lens.dtype == torch.int64:
        context_lens = context_lens.to(torch.int32)
    block_tables = block_tables.contiguous()
    context_lens = context_lens.contiguous()

    scale = (
        float(softmax_scale)
        if softmax_scale is not None
        else 1.0 / math.sqrt(head_dim)
    )
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")

    return _launch_paged_decode_attention_cutlass(
        query,
        key_cache,
        value_cache,
        block_tables,
        context_lens,
        scale,
    )


__all__ = ["paged_decode_attention_cutlass"]
