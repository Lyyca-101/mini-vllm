"""Backend-neutral composition for one experimental Qwen3-MoE layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from nanovllm.models.qwen3_moe import (
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
    Qwen3MoeLayerWeights,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


@dataclass(frozen=True)
class Qwen3MoeAttentionStageOutputs:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    context: torch.Tensor
    output: torch.Tensor


@dataclass(frozen=True)
class Qwen3MoeStageOutputs:
    router_logits: torch.Tensor
    router_weights: torch.Tensor
    expert_ids: torch.Tensor
    expert_offsets: torch.Tensor
    expert_outputs: torch.Tensor
    output: torch.Tensor


@dataclass(frozen=True)
class Qwen3MoeLayerStageOutputs:
    input_normalized: torch.Tensor
    attention: Qwen3MoeAttentionStageOutputs
    attention_residual: torch.Tensor
    post_attention_normalized: torch.Tensor
    moe: Qwen3MoeStageOutputs
    block_output: torch.Tensor


class Qwen3MoeAttentionExecutor(Protocol):
    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor: ...


class Qwen3MoeLayerBackend(Protocol):
    def rms_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor: ...

    def add_rms_norm(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def attention(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        weights: Qwen3MoeAttentionWeights,
        spec: Qwen3MoeCheckpointSpec,
        eps: float,
        attention_executor: Qwen3MoeAttentionExecutor | None = None,
    ) -> Qwen3MoeAttentionStageOutputs: ...

    def moe(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        weights: Qwen3MoeGroupedExpertWeights,
        spec: Qwen3MoeCheckpointSpec,
    ) -> Qwen3MoeStageOutputs: ...


class Qwen3MoeDecoderLayer:
    """Compose norm, attention, routing, experts, and residuals.

    The class owns no checkpoint I/O and no kernel implementation. A backend
    supplies the mathematical stages, allowing reference and CUTLASS paths to
    share exactly the same layer order and observable stage boundaries.
    """

    def __init__(
        self,
        spec: Qwen3MoeCheckpointSpec,
        weights: Qwen3MoeLayerWeights,
        backend: Qwen3MoeLayerBackend,
        eps: float = 1e-6,
        attention_executor: Qwen3MoeAttentionExecutor | None = None,
    ):
        self.spec = spec
        self.weights = weights
        self.backend = backend
        self.eps = eps
        self.attention_executor = attention_executor

    def __call__(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> Qwen3MoeLayerStageOutputs:
        if hidden_states.ndim != 2:
            raise ValueError("hidden_states must be 2-D [tokens, hidden]")
        if hidden_states.shape[1] != self.spec.hidden_size:
            raise ValueError(
                f"hidden size must be {self.spec.hidden_size}, "
                f"got {hidden_states.shape[1]}"
            )
        if positions.shape != (hidden_states.shape[0],):
            raise ValueError("positions must contain one index per token")

        input_normalized = self.backend.rms_norm(
            hidden_states,
            self.weights.input_layernorm,
            self.eps,
        )
        attention_args = (
            input_normalized,
            positions,
            cos_sin_cache,
            self.weights.attention,
            self.spec,
            self.eps,
        )
        if self.attention_executor is None:
            attention = self.backend.attention(*attention_args)
        else:
            attention = self.backend.attention(
                *attention_args,
                attention_executor=self.attention_executor,
            )
        post_attention_normalized, attention_residual = (
            self.backend.add_rms_norm(
                attention.output,
                hidden_states,
                self.weights.post_attention_layernorm,
                self.eps,
            )
        )
        moe = self.backend.moe(
            post_attention_normalized,
            self.weights.router,
            self.weights.experts,
            self.spec,
        )
        block_output = (
            moe.output.float() + attention_residual.float()
        ).to(hidden_states.dtype)
        return Qwen3MoeLayerStageOutputs(
            input_normalized=input_normalized,
            attention=attention,
            attention_residual=attention_residual,
            post_attention_normalized=post_attention_normalized,
            moe=moe,
            block_output=block_output,
        )


__all__ = [
    "Qwen3MoeAttentionExecutor",
    "Qwen3MoeAttentionStageOutputs",
    "Qwen3MoeDecoderLayer",
    "Qwen3MoeLayerBackend",
    "Qwen3MoeLayerStageOutputs",
    "Qwen3MoeStageOutputs",
]
