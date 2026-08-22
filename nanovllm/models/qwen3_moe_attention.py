"""Shared attention-core utilities for experimental Qwen3-MoE backends."""

from __future__ import annotations

import torch


def causal_gqa_attention_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Compute causal prefill GQA and return [T, Hq, D]."""
    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query, key, and value must be [T, heads, head_dim]")
    if key.shape != value.shape:
        raise ValueError("key and value must have the same shape")
    if query.shape[0] != key.shape[0] or query.shape[2] != key.shape[2]:
        raise ValueError("query and key token/head_dim dimensions must match")
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must be divisible by key/value heads")
    if not (query.device == key.device == value.device):
        raise ValueError("query, key, and value must share a device")
    if not (query.dtype == key.dtype == value.dtype):
        raise TypeError("query, key, and value must share a dtype")

    tokens = query.shape[0]
    groups = query.shape[1] // key.shape[1]
    expanded_key = key.repeat_interleave(groups, dim=1)
    expanded_value = value.repeat_interleave(groups, dim=1)
    scores = torch.einsum(
        "thd,shd->hts", query.float(), expanded_key.float()
    )
    scores.mul_(query.shape[2] ** -0.5)
    causal_mask = torch.triu(
        torch.ones(
            (tokens, tokens),
            dtype=torch.bool,
            device=query.device,
        ),
        diagonal=1,
    )
    scores.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    return torch.einsum(
        "hts,shd->thd", probabilities, expanded_value.float()
    ).to(query.dtype)


__all__ = ["causal_gqa_attention_reference"]
