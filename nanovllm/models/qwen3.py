import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


QK_NORM_ROPE_BACKENDS = ("torch", "cutlass")


def resolve_qk_norm_rope_backend(
    requested: str,
    dtype: torch.dtype,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    qkv_bias: bool,
) -> tuple[str, str | None]:
    if requested not in QK_NORM_ROPE_BACKENDS:
        raise ValueError(
            f"qk_norm_rope_backend must be one of "
            f"{QK_NORM_ROPE_BACKENDS}, got {requested!r}"
        )
    if requested == "torch":
        return requested, None

    unsupported = []
    if dtype != torch.float16:
        unsupported.append(f"dtype={dtype}")
    if num_heads != 32:
        unsupported.append(f"local_num_heads={num_heads}")
    if num_kv_heads != 4:
        unsupported.append(f"local_num_kv_heads={num_kv_heads}")
    if head_dim != 128:
        unsupported.append(f"head_dim={head_dim}")
    if qkv_bias:
        unsupported.append("qkv_bias=True")
    if unsupported:
        return "torch", ", ".join(unsupported)
    return "cutlass", None


def _cutlass_qk_norm_rope(
    query: torch.Tensor,
    key: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from kernels.attention.cutlass_qk_norm_rope_loader import (
        _launch_cutlass_qk_norm_rope,
    )

    return _launch_cutlass_qk_norm_rope(
        query,
        key,
        query_weight,
        key_weight,
        positions,
        cos_sin_cache,
        eps,
    )


class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias
        self.qk_norm_rope_backend = "torch"

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def apply_qk_norm_rope(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.qk_norm_rope_backend == "cutlass":
            if self.qkv_bias:
                raise RuntimeError(
                    "CuTe Q/K RMSNorm + RoPE requires qkv_bias=False"
                )
            return _cutlass_qk_norm_rope(
                query,
                key,
                self.q_norm.weight,
                self.k_norm.weight,
                positions,
                self.rotary_emb.cos_sin_cache,
                self.q_norm.eps,
            )
        if self.qk_norm_rope_backend != "torch":
            raise RuntimeError(
                "unknown Q/K RMSNorm + RoPE backend "
                f"{self.qk_norm_rope_backend!r}"
            )
        if not self.qkv_bias:
            query = self.q_norm(query)
            key = self.k_norm(key)
        return self.rotary_emb(positions, query, key)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q, k = self.apply_qk_norm_rope(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output


def configure_qk_norm_rope_backend(
    model: nn.Module,
    requested: str,
    dtype: torch.dtype,
) -> tuple[str, str | None]:
    if requested not in QK_NORM_ROPE_BACKENDS:
        raise ValueError(
            f"qk_norm_rope_backend must be one of "
            f"{QK_NORM_ROPE_BACKENDS}, got {requested!r}"
        )
    attention_modules = [
        module
        for module in model.modules()
        if isinstance(module, Qwen3Attention)
    ]
    if requested == "torch":
        for module in attention_modules:
            module.qk_norm_rope_backend = "torch"
        return "torch", None
    if not attention_modules:
        return "torch", "model has no Qwen3 attention modules"

    reasons = []
    for module in attention_modules:
        _, reason = resolve_qk_norm_rope_backend(
            requested,
            dtype,
            module.num_heads,
            module.num_kv_heads,
            module.head_dim,
            module.qkv_bias,
        )
        if reason is not None and reason not in reasons:
            reasons.append(reason)
    backend = "torch" if reasons else "cutlass"
    for module in attention_modules:
        module.qk_norm_rope_backend = backend
    return backend, "; ".join(reasons) if reasons else None


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        # only support silu for now
        # since qwen3 only uses silu
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        # gate_up shape: [batch_size, seq_len, intermediate_size * 2]
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
