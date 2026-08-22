"""Composable Qwen3-MoE decoder-layer types and execution modules."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GPTQLinearWeights:
    qweight: torch.Tensor
    qzeros: torch.Tensor
    scales: torch.Tensor
    g_idx: torch.Tensor

    def as_tuple(self) -> tuple[torch.Tensor, ...]:
        return self.qweight, self.qzeros, self.scales, self.g_idx


@dataclass(frozen=True)
class Qwen3MoeAttentionWeights:
    q_proj: GPTQLinearWeights
    k_proj: GPTQLinearWeights
    v_proj: GPTQLinearWeights
    o_proj: GPTQLinearWeights
    q_norm: torch.Tensor
    k_norm: torch.Tensor


@dataclass(frozen=True)
class Qwen3MoeGroupedExpertWeights:
    gate_proj: GPTQLinearWeights
    up_proj: GPTQLinearWeights
    down_proj: GPTQLinearWeights


@dataclass(frozen=True)
class Qwen3MoeLayerWeights:
    input_layernorm: torch.Tensor
    attention: Qwen3MoeAttentionWeights
    post_attention_layernorm: torch.Tensor
    router: torch.Tensor
    experts: Qwen3MoeGroupedExpertWeights


@dataclass(frozen=True)
class Qwen3MoeModelIOWeights:
    embed_tokens: torch.Tensor
    final_norm: torch.Tensor
    lm_head: torch.Tensor


__all__ = [
    "GPTQLinearWeights",
    "Qwen3MoeAttentionWeights",
    "Qwen3MoeGroupedExpertWeights",
    "Qwen3MoeLayerWeights",
    "Qwen3MoeModelIOWeights",
]
