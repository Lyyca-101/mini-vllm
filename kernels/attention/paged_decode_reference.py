from __future__ import annotations

import math

import torch


def paged_decode_attention_reference(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """FP32 oracle for single-token paged GQA decode attention."""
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
        raise ValueError("block_tables must be 2-D [B, max_num_blocks]")
    if context_lens.ndim != 1:
        raise ValueError("context_lens must be 1-D [B]")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"query must be floating point, got {query.dtype}")
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype:
        raise TypeError("query, key_cache, and value_cache must share dtype")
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
        raise ValueError("all inputs must be on the same device")

    batch, num_q_heads, head_dim = query.shape
    num_blocks, block_size, num_kv_heads, cache_head_dim = key_cache.shape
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
    if batch == 0 or num_blocks == 0 or block_size == 0:
        raise ValueError("batch, num_blocks, and block_size must be positive")

    output = torch.empty(
        (batch, num_q_heads, head_dim),
        dtype=torch.float32,
        device=query.device,
    )
    group_size = num_q_heads // num_kv_heads
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(
        head_dim
    )

    for batch_idx in range(batch):
        context_len = int(context_lens[batch_idx].item())
        if context_len <= 0:
            raise ValueError("every context length must be positive")
        logical_blocks = (context_len + block_size - 1) // block_size
        if logical_blocks > block_tables.shape[1]:
            raise ValueError(
                "block_tables does not contain enough entries for context"
            )
        physical_blocks = block_tables[batch_idx, :logical_blocks].to(
            torch.long
        )
        if torch.any(physical_blocks < 0).item():
            raise ValueError("active block table entries must be non-negative")
        if torch.any(physical_blocks >= num_blocks).item():
            raise ValueError("active block table entry exceeds num_blocks")

        keys = key_cache[physical_blocks].reshape(
            logical_blocks * block_size,
            num_kv_heads,
            head_dim,
        )[:context_len]
        values = value_cache[physical_blocks].reshape(
            logical_blocks * block_size,
            num_kv_heads,
            head_dim,
        )[:context_len]
        keys = keys.transpose(0, 1).repeat_interleave(group_size, dim=0)
        values = values.transpose(0, 1).repeat_interleave(group_size, dim=0)

        query_fp32 = query[batch_idx].to(torch.float32)
        keys_fp32 = keys.to(torch.float32)
        values_fp32 = values.to(torch.float32)
        scores = torch.einsum("hd,hld->hl", query_fp32, keys_fp32)
        probabilities = torch.softmax(scores * scale, dim=-1)
        output[batch_idx] = torch.einsum(
            "hl,hld->hd", probabilities, values_fp32
        )

    return output
