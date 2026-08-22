"""Correctness-first backend for one Qwen3-MoE GPTQ decoder layer."""

from __future__ import annotations

import torch

from kernels.attention.qk_norm_rope_reference import (
    qk_norm_rope_reference,
)
from kernels.moe.grouped_w4a16_reference import (
    grouped_w4a16_expert_reference,
)
from kernels.moe.reference import (
    moe_combine_reference,
    moe_dispatch_reference,
    moe_router_reference,
)
from kernels.norm.reference import (
    add_rms_norm_reference,
    rms_norm_reference,
)
from kernels.quant_gemm.gptq_reference import w4a16_linear_reference
from nanovllm.models.qwen3_moe_attention import (
    causal_gqa_attention_reference,
)
from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
)
from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeAttentionExecutor,
    Qwen3MoeAttentionStageOutputs,
    Qwen3MoeStageOutputs,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


def _linear(
    x: torch.Tensor,
    weights: GPTQLinearWeights,
) -> torch.Tensor:
    return w4a16_linear_reference(x, *weights.as_tuple()).to(x.dtype)


class Qwen3MoeReferenceBackend:
    """Readable reference backend with explicit stage boundaries."""

    def rms_norm(self, x, weight, eps):
        return rms_norm_reference(x, weight, eps)

    def add_rms_norm(self, branch, residual, weight, eps):
        result = add_rms_norm_reference(branch, residual, weight, eps)
        return result.normalized, result.residual

    def attention(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        weights: Qwen3MoeAttentionWeights,
        spec: Qwen3MoeCheckpointSpec,
        eps: float,
        attention_executor: Qwen3MoeAttentionExecutor | None = None,
    ) -> Qwen3MoeAttentionStageOutputs:
        tokens = hidden_states.shape[0]
        query = _linear(hidden_states, weights.q_proj).view(
            tokens, spec.num_attention_heads, spec.head_dim
        )
        key = _linear(hidden_states, weights.k_proj).view(
            tokens, spec.num_key_value_heads, spec.head_dim
        )
        value = _linear(hidden_states, weights.v_proj).view(
            tokens, spec.num_key_value_heads, spec.head_dim
        )
        query, key = qk_norm_rope_reference(
            query,
            key,
            weights.q_norm,
            weights.k_norm,
            positions,
            cos_sin_cache,
            eps,
        )

        context = (
            causal_gqa_attention_reference(query, key, value)
            if attention_executor is None
            else attention_executor(query, key, value)
        )
        output = _linear(context.flatten(1), weights.o_proj)
        return Qwen3MoeAttentionStageOutputs(
            query=query,
            key=key,
            value=value,
            context=context,
            output=output,
        )

    def moe(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        weights: Qwen3MoeGroupedExpertWeights,
        spec: Qwen3MoeCheckpointSpec,
    ) -> Qwen3MoeStageOutputs:
        router = moe_router_reference(
            hidden_states,
            router_weight,
            top_k=spec.num_experts_per_tok,
            normalize_topk=True,
        )
        dispatched = moe_dispatch_reference(
            hidden_states,
            router.expert_ids,
            router.router_weights,
            spec.num_experts,
        )
        expert_outputs = grouped_w4a16_expert_reference(
            dispatched.hidden_states,
            weights.gate_proj.as_tuple(),
            weights.up_proj.as_tuple(),
            weights.down_proj.as_tuple(),
            dispatched.expert_offsets,
        )
        output = moe_combine_reference(
            expert_outputs.to(hidden_states.dtype),
            dispatched.route_positions,
            router.router_weights,
        ).to(hidden_states.dtype)
        return Qwen3MoeStageOutputs(
            router_logits=router.router_logits,
            router_weights=router.router_weights,
            expert_ids=router.expert_ids,
            expert_offsets=dispatched.expert_offsets,
            expert_outputs=expert_outputs,
            output=output,
        )


__all__ = ["Qwen3MoeReferenceBackend"]
