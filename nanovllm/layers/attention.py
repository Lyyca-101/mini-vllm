import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


DECODE_ATTENTION_BACKENDS = ("flash", "cutlass")


def resolve_decode_attention_backend(
    requested: str,
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
) -> tuple[str, str | None]:
    if requested not in DECODE_ATTENTION_BACKENDS:
        raise ValueError(
            f"decode_attention_backend must be one of "
            f"{DECODE_ATTENTION_BACKENDS}, got {requested!r}"
        )
    if requested == "flash":
        return requested, None

    unsupported = []
    if dtype != torch.float16:
        unsupported.append(f"dtype={dtype}")
    if head_dim != 128:
        unsupported.append(f"head_dim={head_dim}")
    if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        unsupported.append(
            f"invalid GQA heads Hq={num_heads}, Hkv={num_kv_heads}"
        )
    if block_size != 256:
        unsupported.append(f"block_size={block_size}")
    if unsupported:
        return "flash", ", ".join(unsupported)
    return "cutlass", None


def _cutlass_decode_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    from kernels.attention.cutlass_paged_decode_loader import (
        _launch_paged_decode_attention_cutlass,
    )

    return _launch_paged_decode_attention_cutlass(
        query,
        key_cache,
        value_cache,
        block_tables,
        context_lens,
        softmax_scale,
    )


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.decode_attention_backend = "flash"
        self.k_cache = self.v_cache = torch.tensor([])

    def decode(self, q, k_cache, v_cache, context):
        if self.decode_attention_backend == "cutlass":
            return _cutlass_decode_attention(
                q,
                k_cache,
                v_cache,
                context.block_tables,
                context.context_lens,
                self.scale,
            )
        return flash_attn_with_kvcache(
            q.unsqueeze(1),
            k_cache,
            v_cache,
            cache_seqlens=context.context_lens,
            block_table=context.block_tables,
            softmax_scale=self.scale,
            causal=True,
        ).squeeze(1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        elif context.num_prefill_tokens > 0:    # mixed batch
            P = context.num_prefill_tokens
            q_p, k_p, v_p = q[:P], k[:P], v[:P]
            if context.prefill_block_tables is not None:
                k_p, v_p = k_cache, v_cache
            o_p = flash_attn_varlen_func(q_p, k_p, v_p,
                                         max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                         max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                         softmax_scale=self.scale, causal=True, block_table=context.prefill_block_tables)
            q_d = q[P:]
            o_d = self.decode(q_d, k_cache, v_cache, context)
            o = torch.cat([o_p, o_d])
        else:    # decode
            o = self.decode(q, k_cache, v_cache, context)
        return o
