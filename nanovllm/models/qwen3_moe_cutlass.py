"""CUTLASS-backed stages for one experimental Qwen3-MoE decoder layer."""

from __future__ import annotations

import torch

from kernels.attention.cutlass_qk_norm_rope_loader import (
    cutlass_qk_norm_rope,
)
from kernels.moe.cutlass_grouped_w4a16_loader import (
    cutlass_grouped_w4a16_dense,
    cutlass_grouped_w4a16_expert,
)
from kernels.moe.cutlass_moe_combine_loader import cutlass_moe_combine
from kernels.moe.cutlass_moe_dispatch_loader import cutlass_moe_dispatch
from kernels.moe.cutlass_moe_router_loader import cutlass_moe_router
from kernels.norm.cutlass_rms_norm_loader import (
    cutlass_add_rms_norm,
    cutlass_rms_norm,
)
from kernels.quant_gemm.cutlass_loader import w4a16_gptq_cutlass
from kernels.quant_gemm.triton_w4a16 import w4a16_gptq_triton
from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
)
from nanovllm.models.qwen3_moe_attention import (
    causal_gqa_attention_reference,
)
from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeAttentionExecutor,
    Qwen3MoeAttentionStageOutputs,
    Qwen3MoeStageOutputs,
)
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


AUTO_CUTLASS_MIN_M = {
    (2048, 4096): 32,
    (2048, 512): 256,
    (4096, 2048): 64,
}

# Attention projections served by the V7 grouped-kernel dense entry. The
# kernel-level sweep (docs/kernel_notes/dense_w4a16_decode_bandwidth.md)
# shows it ahead of both the Triton and the V0 CUTLASS kernels across the
# whole M curve, so the auto policy routes these shapes to it unconditionally
# and the AUTO_CUTLASS_MIN_M thresholds only survive for other shapes.
GROUPED_DENSE_SHAPES = frozenset(
    ((2048, 4096), (2048, 512), (4096, 2048))
)


def select_auto_quant_gemm_backend(m: int, k: int, n: int) -> str:
    if (k, n) in GROUPED_DENSE_SHAPES:
        return "grouped"
    threshold = AUTO_CUTLASS_MIN_M.get((k, n))
    if threshold is None:
        return "triton"
    return "cutlass" if m >= threshold else "triton"


def _validate_target_spec(spec: Qwen3MoeCheckpointSpec):
    actual = (
        spec.hidden_size,
        spec.num_attention_heads,
        spec.num_key_value_heads,
        spec.head_dim,
        spec.num_experts,
        spec.num_experts_per_tok,
        spec.moe_intermediate_size,
    )
    expected = (2048, 32, 4, 128, 128, 8, 768)
    if actual != expected:
        raise ValueError(
            "Qwen3-MoE CUTLASS backend requires "
            "H=2048, Hq=32, Hkv=4, D=128, E=128, top_k=8, I=768"
        )


class Qwen3MoeCutlassBackend:
    """Compose existing CUTLASS kernels behind the layer backend protocol.

    Standalone execution keeps the shared PyTorch causal-GQA reference.
    Resident execution can inject mini-vLLM Attention, which uses
    FlashAttention for prefill and CUTLASS paged attention for decode. All
    surrounding projections, Q/K normalization and RoPE, norms, routing,
    dispatch, expert compute, and combine use CUDA extensions.
    """

    supports_context_attention = True

    def __init__(self, quant_gemm_backend: str = "cutlass"):
        if quant_gemm_backend not in ("triton", "cutlass", "grouped", "auto"):
            raise ValueError(
                "quant_gemm_backend must be \"triton\", \"cutlass\", "
                "\"grouped\", or \"auto\""
            )
        self.quant_gemm_backend = quant_gemm_backend

    def _linear(
        self,
        x: torch.Tensor,
        weights: GPTQLinearWeights,
    ) -> torch.Tensor:
        backend = self.quant_gemm_backend
        if backend == "auto":
            backend = select_auto_quant_gemm_backend(
                x.shape[0],
                x.shape[1],
                weights.qweight.shape[1],
            )
        if backend == "grouped":
            return cutlass_grouped_w4a16_dense(
                x,
                *weights.as_tuple(),
            ).to(x.dtype)
        kernel = (
            w4a16_gptq_triton
            if backend == "triton"
            else w4a16_gptq_cutlass
        )
        return kernel(x, *weights.as_tuple()).to(x.dtype)

    def rms_norm(self, x, weight, eps):
        return cutlass_rms_norm(x.contiguous(), weight, eps)

    def add_rms_norm(self, branch, residual, weight, eps):
        return cutlass_add_rms_norm(
            branch.contiguous(),
            residual.contiguous(),
            weight,
            eps,
        )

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
        _validate_target_spec(spec)
        tokens = hidden_states.shape[0]
        query = self._linear(hidden_states, weights.q_proj).view(
            tokens, spec.num_attention_heads, spec.head_dim
        )
        key = self._linear(hidden_states, weights.k_proj).view(
            tokens, spec.num_key_value_heads, spec.head_dim
        )
        value = self._linear(hidden_states, weights.v_proj).view(
            tokens, spec.num_key_value_heads, spec.head_dim
        )
        query, key = cutlass_qk_norm_rope(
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
        output = self._linear(context.flatten(1), weights.o_proj)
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
        _validate_target_spec(spec)
        router = cutlass_moe_router(hidden_states, router_weight)
        dispatched = cutlass_moe_dispatch(
            hidden_states,
            router.expert_ids,
            router.router_weights,
            spec.num_experts,
        )
        expert_outputs = cutlass_grouped_w4a16_expert(
            dispatched.hidden_states,
            weights.gate_proj.as_tuple(),
            weights.up_proj.as_tuple(),
            weights.down_proj.as_tuple(),
            dispatched.expert_offsets,
        )
        output = cutlass_moe_combine(
            expert_outputs.to(hidden_states.dtype),
            dispatched.route_positions,
            router.router_weights.float(),
        )
        return Qwen3MoeStageOutputs(
            router_logits=router.router_logits,
            router_weights=router.router_weights,
            expert_ids=router.expert_ids,
            expert_offsets=dispatched.expert_offsets,
            expert_outputs=expert_outputs,
            output=output,
        )


__all__ = [
    "AUTO_CUTLASS_MIN_M",
    "GROUPED_DENSE_SHAPES",
    "Qwen3MoeCutlassBackend",
    "select_auto_quant_gemm_backend",
]
