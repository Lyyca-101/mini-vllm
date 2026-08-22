"""Resident TP=1 module tree for the experimental Qwen3-MoE model."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from nanovllm.layers.attention import Attention
from nanovllm.layers.rotary_embedding import RotaryEmbedding
from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
    Qwen3MoeLayerWeights,
    Qwen3MoeModelIOWeights,
)
from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeDecoderLayer,
    Qwen3MoeLayerBackend,
    Qwen3MoeLayerStageOutputs,
)
from nanovllm.utils.context import get_context
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


class ResidentGPTQLinearWeights(nn.Module):
    def __init__(self, weights: GPTQLinearWeights) -> None:
        super().__init__()
        self.register_buffer("qweight", weights.qweight)
        self.register_buffer("qzeros", weights.qzeros)
        self.register_buffer("scales", weights.scales)
        self.register_buffer("g_idx", weights.g_idx)

    def as_weights(self) -> GPTQLinearWeights:
        return GPTQLinearWeights(
            self.qweight,
            self.qzeros,
            self.scales,
            self.g_idx,
        )


class ResidentAttentionWeights(nn.Module):
    def __init__(self, weights: Qwen3MoeAttentionWeights) -> None:
        super().__init__()
        self.q_proj = ResidentGPTQLinearWeights(weights.q_proj)
        self.k_proj = ResidentGPTQLinearWeights(weights.k_proj)
        self.v_proj = ResidentGPTQLinearWeights(weights.v_proj)
        self.o_proj = ResidentGPTQLinearWeights(weights.o_proj)
        self.register_buffer("q_norm", weights.q_norm)
        self.register_buffer("k_norm", weights.k_norm)

    def as_weights(self) -> Qwen3MoeAttentionWeights:
        return Qwen3MoeAttentionWeights(
            q_proj=self.q_proj.as_weights(),
            k_proj=self.k_proj.as_weights(),
            v_proj=self.v_proj.as_weights(),
            o_proj=self.o_proj.as_weights(),
            q_norm=self.q_norm,
            k_norm=self.k_norm,
        )


class ResidentGroupedExpertWeights(nn.Module):
    def __init__(self, weights: Qwen3MoeGroupedExpertWeights) -> None:
        super().__init__()
        self.gate_proj = ResidentGPTQLinearWeights(weights.gate_proj)
        self.up_proj = ResidentGPTQLinearWeights(weights.up_proj)
        self.down_proj = ResidentGPTQLinearWeights(weights.down_proj)

    def as_weights(self) -> Qwen3MoeGroupedExpertWeights:
        return Qwen3MoeGroupedExpertWeights(
            gate_proj=self.gate_proj.as_weights(),
            up_proj=self.up_proj.as_weights(),
            down_proj=self.down_proj.as_weights(),
        )


class Qwen3MoeResidentDecoderLayer(nn.Module):
    def __init__(
        self,
        spec: Qwen3MoeCheckpointSpec,
        weights: Qwen3MoeLayerWeights,
        backend: Qwen3MoeLayerBackend,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.backend = backend
        self.attn = Attention(
            spec.num_attention_heads,
            spec.head_dim,
            spec.head_dim ** -0.5,
            spec.num_key_value_heads,
        )
        if getattr(backend, "supports_context_attention", False):
            self.attn.decode_attention_backend = "cutlass"
            self.attn.kv_cache_write_backend = "cutlass"
        self.attention = ResidentAttentionWeights(weights.attention)
        self.experts = ResidentGroupedExpertWeights(weights.experts)
        self.register_buffer("input_layernorm", weights.input_layernorm)
        self.register_buffer(
            "post_attention_layernorm",
            weights.post_attention_layernorm,
        )
        self.register_buffer("router", weights.router)

    def as_weights(self) -> Qwen3MoeLayerWeights:
        return Qwen3MoeLayerWeights(
            input_layernorm=self.input_layernorm,
            attention=self.attention.as_weights(),
            post_attention_layernorm=self.post_attention_layernorm,
            router=self.router,
            experts=self.experts.as_weights(),
        )

    def forward_stages(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> Qwen3MoeLayerStageOutputs:
        layer = Qwen3MoeDecoderLayer(
            self.spec,
            self.as_weights(),
            self.backend,
            eps=self.spec.rms_norm_eps,
            attention_executor=(
                self.attn
                if getattr(
                    self.backend,
                    "supports_context_attention",
                    False,
                )
                else None
            ),
        )
        return layer(hidden_states, positions, cos_sin_cache)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_stages(
            hidden_states,
            positions,
            cos_sin_cache,
        ).block_output


class Qwen3MoeResidentForCausalLM(nn.Module):
    """Resident full-model adapter for TP=1 eager execution."""

    def __init__(
        self,
        spec: Qwen3MoeCheckpointSpec,
        model_io: Qwen3MoeModelIOWeights,
        layer_weights: Iterable[Qwen3MoeLayerWeights],
        backend: Qwen3MoeLayerBackend,
    ) -> None:
        super().__init__()
        if dist.is_initialized() and dist.get_world_size() != 1:
            raise ValueError("resident Qwen3-MoE currently requires TP=1")
        self.spec = spec
        self.backend = backend
        self.layers = nn.ModuleList(
            Qwen3MoeResidentDecoderLayer(spec, weights, backend)
            for weights in layer_weights
        )
        if len(self.layers) != spec.num_hidden_layers:
            raise ValueError(
                f"expected {spec.num_hidden_layers} layers, "
                f"got {len(self.layers)}"
            )
        self.register_buffer("embed_tokens", model_io.embed_tokens)
        self.register_buffer("final_norm", model_io.final_norm)
        self.register_buffer("lm_head", model_io.lm_head)
        self.rotary_emb = RotaryEmbedding(
            spec.head_dim,
            spec.head_dim,
            spec.max_position_embeddings,
            spec.rope_theta,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        if input_ids.ndim != 1 or positions.shape != input_ids.shape:
            raise ValueError(
                "input_ids and positions must be 1-D with matching shapes"
            )
        hidden_states = F.embedding(input_ids, self.embed_tokens)
        cos_sin_cache = self.rotary_emb.cos_sin_cache
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                positions,
                cos_sin_cache,
            )
        return self.backend.rms_norm(
            hidden_states,
            self.final_norm,
            self.spec.rms_norm_eps,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        if context.is_prefill and context.cu_seqlens_q is not None:
            last_indices = context.cu_seqlens_q[1:] - 1
            hidden_states = hidden_states[last_indices].contiguous()
        return F.linear(hidden_states, self.lm_head).float()


__all__ = [
    "Qwen3MoeResidentDecoderLayer",
    "Qwen3MoeResidentForCausalLM",
    "ResidentAttentionWeights",
    "ResidentGPTQLinearWeights",
    "ResidentGroupedExpertWeights",
]
