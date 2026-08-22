import unittest

import torch

from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
    Qwen3MoeLayerWeights,
)
from nanovllm.models.qwen3_moe_layer import Qwen3MoeDecoderLayer
from nanovllm.models.qwen3_moe_reference import Qwen3MoeReferenceBackend
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


def tiny_spec():
    return Qwen3MoeCheckpointSpec(
        hidden_size=128,
        vocab_size=16,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=128,
        num_hidden_layers=1,
        max_position_embeddings=16,
        rope_theta=1000000.0,
        rms_norm_eps=1e-6,
        norm_topk_prob=True,
        attention_bias=False,
        group_size=128,
        bits=4,
        desc_act=False,
        torch_dtype="float16",
    )


def projection(experts: int | None = None):
    prefix = () if experts is None else (experts,)
    return GPTQLinearWeights(
        qweight=torch.zeros((*prefix, 16, 128), dtype=torch.int32),
        qzeros=torch.zeros((*prefix, 1, 16), dtype=torch.int32),
        scales=torch.full((*prefix, 1, 128), 0.01, dtype=torch.float16),
        g_idx=torch.zeros((*prefix, 128), dtype=torch.int32),
    )


def tiny_weights():
    norm = torch.ones(128, dtype=torch.float16)
    router = torch.stack(
        (
            torch.linspace(-0.1, 0.1, 128),
            torch.linspace(0.1, -0.1, 128),
        )
    ).to(torch.float16)
    return Qwen3MoeLayerWeights(
        input_layernorm=norm,
        attention=Qwen3MoeAttentionWeights(
            q_proj=projection(),
            k_proj=projection(),
            v_proj=projection(),
            o_proj=projection(),
            q_norm=norm,
            k_norm=norm,
        ),
        post_attention_layernorm=norm,
        router=router,
        experts=Qwen3MoeGroupedExpertWeights(
            gate_proj=projection(2),
            up_proj=projection(2),
            down_proj=projection(2),
        ),
    )


class Qwen3MoeLayerReferenceTest(unittest.TestCase):
    def setUp(self):
        self.spec = tiny_spec()
        self.layer = Qwen3MoeDecoderLayer(
            self.spec,
            tiny_weights(),
            Qwen3MoeReferenceBackend(),
            eps=self.spec.rms_norm_eps,
        )
        self.rope = get_rope(
            self.spec.head_dim,
            self.spec.head_dim,
            self.spec.max_position_embeddings,
            self.spec.rope_theta,
        )

    def test_stage_boundaries_have_expected_shapes_and_dtypes(self):
        hidden_states = torch.randn(
            (3, self.spec.hidden_size),
            generator=torch.Generator().manual_seed(20260918),
        ).to(torch.float16)
        positions = torch.arange(3, dtype=torch.int64)
        outputs = self.layer(
            hidden_states,
            positions,
            self.rope.cos_sin_cache,
        )

        self.assertEqual(outputs.input_normalized.shape, (3, 128))
        self.assertEqual(outputs.attention.query.shape, (3, 1, 128))
        self.assertEqual(outputs.attention.context.shape, (3, 1, 128))
        self.assertEqual(outputs.attention.output.shape, (3, 128))
        self.assertEqual(outputs.moe.router_logits.shape, (3, 2))
        self.assertEqual(outputs.moe.expert_ids.shape, (3, 1))
        self.assertEqual(outputs.moe.expert_offsets.shape, (3,))
        self.assertEqual(outputs.moe.expert_outputs.shape, (3, 128))
        self.assertEqual(outputs.block_output.shape, hidden_states.shape)
        self.assertEqual(outputs.block_output.dtype, torch.float16)
        self.assertTrue(torch.isfinite(outputs.block_output).all().item())
        self.assertEqual(outputs.moe.expert_offsets[-1].item(), 3)

    def test_causal_first_token_is_independent_of_future_tokens(self):
        hidden_states = torch.randn(
            (3, self.spec.hidden_size),
            generator=torch.Generator().manual_seed(20260919),
        ).to(torch.float16)
        positions = torch.arange(3, dtype=torch.int64)
        full = self.layer(
            hidden_states,
            positions,
            self.rope.cos_sin_cache,
        )
        first = self.layer(
            hidden_states[:1],
            positions[:1],
            self.rope.cos_sin_cache,
        )
        torch.testing.assert_close(
            full.block_output[:1],
            first.block_output,
            atol=0,
            rtol=0,
        )


if __name__ == "__main__":
    unittest.main()
