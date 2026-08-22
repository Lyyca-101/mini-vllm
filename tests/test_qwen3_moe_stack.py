import unittest
from types import SimpleNamespace

import torch

from nanovllm.models.qwen3_moe_stack import Qwen3MoeDecoderStack
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec


def tiny_spec():
    return Qwen3MoeCheckpointSpec(
        hidden_size=4,
        vocab_size=8,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=4,
        num_hidden_layers=4,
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


class AddLayer:
    def __init__(self, increment):
        self.increment = increment

    def __call__(self, hidden_states, positions, cos_sin_cache):
        del positions, cos_sin_cache
        return SimpleNamespace(block_output=hidden_states + self.increment)


class Qwen3MoeDecoderStackTest(unittest.TestCase):
    def test_streams_layers_in_order_and_observes_boundaries(self):
        created = []
        observed = []

        def factory(layer_index):
            created.append(layer_index)
            return AddLayer(layer_index + 1)

        def observer(layer_index, layer_input, outputs):
            observed.append(
                (
                    layer_index,
                    layer_input.clone(),
                    outputs.block_output.clone(),
                )
            )

        stack = Qwen3MoeDecoderStack(tiny_spec(), (0, 1, 2), factory)
        hidden_states = torch.zeros((2, 4), dtype=torch.float16)
        output = stack(
            hidden_states,
            torch.arange(2),
            torch.empty(0),
            observer,
        )

        self.assertEqual(created, [0, 1, 2])
        self.assertEqual([item[0] for item in observed], [0, 1, 2])
        torch.testing.assert_close(observed[0][1], hidden_states)
        torch.testing.assert_close(observed[1][1], observed[0][2])
        torch.testing.assert_close(output, torch.full_like(output, 6))

    def test_rejects_invalid_layer_ranges(self):
        spec = tiny_spec()
        factory = lambda index: AddLayer(index)
        for indices in ((), (0, 0), (2, 1), (-1,), (4,)):
            with self.subTest(indices=indices):
                with self.assertRaises(ValueError):
                    Qwen3MoeDecoderStack(spec, indices, factory)

    def test_validates_input_shape_before_loading(self):
        loaded = []
        stack = Qwen3MoeDecoderStack(
            tiny_spec(),
            (0,),
            lambda index: loaded.append(index),
        )
        with self.assertRaisesRegex(ValueError, "hidden size"):
            stack(torch.empty(2, 3), torch.arange(2), torch.empty(0))
        self.assertEqual(loaded, [])


if __name__ == "__main__":
    unittest.main()
