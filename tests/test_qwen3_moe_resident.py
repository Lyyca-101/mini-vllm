import unittest
from unittest.mock import patch

import torch

from nanovllm.models.qwen3_moe import (
    GPTQLinearWeights,
    Qwen3MoeAttentionWeights,
    Qwen3MoeGroupedExpertWeights,
    Qwen3MoeLayerWeights,
    Qwen3MoeModelIOWeights,
)
from nanovllm.models.qwen3_moe_layer import (
    Qwen3MoeAttentionStageOutputs,
    Qwen3MoeStageOutputs,
)
from nanovllm.models.qwen3_moe_resident import (
    Qwen3MoeResidentForCausalLM,
)
from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_resident_model,
)


def tiny_spec():
    return Qwen3MoeCheckpointSpec(
        hidden_size=2,
        vocab_size=3,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=2,
        num_experts=1,
        num_experts_per_tok=1,
        moe_intermediate_size=2,
        num_hidden_layers=1,
        max_position_embeddings=8,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        norm_topk_prob=True,
        attention_bias=False,
        group_size=128,
        bits=4,
        desc_act=False,
        torch_dtype="float16",
    )


def projection(experts=False):
    prefix = (1,) if experts else ()
    return GPTQLinearWeights(
        qweight=torch.zeros((*prefix, 1, 1), dtype=torch.int32),
        qzeros=torch.zeros((*prefix, 1, 1), dtype=torch.int32),
        scales=torch.ones((*prefix, 1, 1), dtype=torch.float16),
        g_idx=torch.zeros((*prefix, 1), dtype=torch.int32),
    )


def layer_weights():
    norm = torch.ones(2, dtype=torch.float16)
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
        router=torch.zeros((1, 2), dtype=torch.float16),
        experts=Qwen3MoeGroupedExpertWeights(
            gate_proj=projection(True),
            up_proj=projection(True),
            down_proj=projection(True),
        ),
    )


def model_io():
    return Qwen3MoeModelIOWeights(
        embed_tokens=torch.tensor(
            [[1, 2], [3, 4], [5, 6]],
            dtype=torch.float16,
        ),
        final_norm=torch.ones(2, dtype=torch.float16),
        lm_head=torch.tensor(
            [[1, 0], [0, 1], [1, 1]],
            dtype=torch.float16,
        ),
    )


class PassthroughBackend:
    def rms_norm(self, x, weight, eps):
        del eps
        return x * weight

    def add_rms_norm(self, branch, residual, weight, eps):
        del eps
        combined = branch + residual
        return combined * weight, combined

    def attention(
        self,
        hidden_states,
        positions,
        cos_sin_cache,
        weights,
        spec,
        eps,
    ):
        del positions, cos_sin_cache, weights, spec, eps
        heads = hidden_states.unsqueeze(1)
        return Qwen3MoeAttentionStageOutputs(
            query=heads,
            key=heads,
            value=heads,
            context=heads,
            output=torch.zeros_like(hidden_states),
        )

    def moe(self, hidden_states, router_weight, weights, spec):
        del router_weight, weights, spec
        tokens = hidden_states.shape[0]
        return Qwen3MoeStageOutputs(
            router_logits=torch.zeros((tokens, 1)),
            router_weights=torch.ones((tokens, 1)),
            expert_ids=torch.zeros((tokens, 1), dtype=torch.int64),
            expert_offsets=torch.tensor([0, tokens]),
            expert_outputs=torch.zeros_like(hidden_states),
            output=torch.zeros_like(hidden_states),
        )


class ContextPassthroughBackend(PassthroughBackend):
    supports_context_attention = True

    def attention(self, *args, attention_executor=None, **kwargs):
        self.attention_executor = attention_executor
        return super().attention(*args, **kwargs)


class Qwen3MoeResidentModelTest(unittest.TestCase):
    def setUp(self):
        self.backend = PassthroughBackend()
        self.model = Qwen3MoeResidentForCausalLM(
            tiny_spec(),
            model_io(),
            [layer_weights()],
            self.backend,
        )

    def tearDown(self):
        reset_context()

    def test_registers_all_checkpoint_tensors_as_buffers(self):
        buffers = dict(self.model.named_buffers())
        self.assertIn("embed_tokens", buffers)
        self.assertIn("layers.0.attention.q_proj.qweight", buffers)
        self.assertIn("layers.0.experts.down_proj.scales", buffers)
        self.assertEqual(list(self.model.parameters()), [])

    def test_forward_and_compute_logits_match_model_runner_contract(self):
        input_ids = torch.tensor([0, 2], dtype=torch.int64)
        hidden_states = self.model(input_ids, torch.arange(2))
        torch.testing.assert_close(hidden_states, model_io().embed_tokens[[0, 2]])
        torch.testing.assert_close(
            self.model.compute_logits(hidden_states),
            torch.tensor([[1, 2, 3], [5, 6, 11]], dtype=torch.float32),
        )

    def test_compute_logits_selects_last_prefill_token_per_sequence(self):
        hidden_states = model_io().embed_tokens
        set_context(
            True,
            cu_seqlens_q=torch.tensor([0, 1, 3], dtype=torch.int32),
        )
        logits = self.model.compute_logits(hidden_states)
        torch.testing.assert_close(
            logits,
            torch.tensor([[1, 2, 3], [5, 6, 11]], dtype=torch.float32),
        )

    def test_rejects_incomplete_layer_iterable(self):
        with self.assertRaisesRegex(ValueError, "expected 1 layers, got 0"):
            Qwen3MoeResidentForCausalLM(
                tiny_spec(),
                model_io(),
                [],
                self.backend,
            )

    def test_context_backend_receives_per_layer_attention_module(self):
        backend = ContextPassthroughBackend()
        model = Qwen3MoeResidentForCausalLM(
            tiny_spec(),
            model_io(),
            [layer_weights()],
            backend,
        )
        model(torch.tensor([0]), torch.tensor([0]))

        self.assertIs(backend.attention_executor, model.layers[0].attn)
        self.assertEqual(
            model.layers[0].attn.decode_attention_backend,
            "cutlass",
        )
        self.assertEqual(
            model.layers[0].attn.kv_cache_write_backend,
            "cutlass",
        )

    @patch("nanovllm.utils.qwen3_moe_loader.load_qwen3_moe_layer_weights")
    @patch("nanovllm.utils.qwen3_moe_loader.load_qwen3_moe_model_io_weights")
    @patch("nanovllm.utils.qwen3_moe_loader.Qwen3MoeCheckpointSpec.from_json")
    def test_resident_loader_assembles_all_layers(
        self,
        from_json,
        load_model_io_weights,
        load_layer_weights,
    ):
        spec = tiny_spec()
        from_json.return_value = spec
        load_model_io_weights.return_value = model_io()
        load_layer_weights.return_value = layer_weights()

        loaded_spec, model = load_qwen3_moe_resident_model(
            "/unused/model",
            self.backend,
        )

        self.assertIs(loaded_spec, spec)
        self.assertEqual(len(model.layers), 1)
        load_layer_weights.assert_called_once()


if __name__ == "__main__":
    unittest.main()
