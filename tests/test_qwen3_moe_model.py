import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from nanovllm.models.qwen3_moe import Qwen3MoeModelIOWeights
from nanovllm.models.qwen3_moe_model import Qwen3MoeForCausalLM
from nanovllm.utils.qwen3_moe_checkpoint import Qwen3MoeCheckpointSpec
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_model_io_weights,
)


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


def model_io_tensors(spec, *, norm_size=None):
    return {
        "model.embed_tokens.weight": torch.arange(
            spec.vocab_size * spec.hidden_size,
            dtype=torch.float16,
        ).view(spec.vocab_size, spec.hidden_size),
        "model.norm.weight": torch.ones(
            norm_size or spec.hidden_size,
            dtype=torch.float16,
        ),
        "lm_head.weight": torch.full(
            (spec.vocab_size, spec.hidden_size),
            0.25,
            dtype=torch.float16,
        ),
    }


class IdentityNormBackend:
    def rms_norm(self, x, weight, eps):
        del eps
        return x * weight


class AddDecoder:
    def __init__(self, increment):
        self.increment = increment
        self.inputs = []

    def __call__(self, hidden_states, positions, cos_sin_cache, observer=None):
        del positions, cos_sin_cache, observer
        self.inputs.append(hidden_states.clone())
        return hidden_states + self.increment


class Qwen3MoeModelIOTest(unittest.TestCase):
    def test_loads_model_io_weights_separately_from_layers(self):
        spec = tiny_spec()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / "model.safetensors"
            save_file(model_io_tensors(spec), model_file)
            weights = load_qwen3_moe_model_io_weights(model_file, spec)

        self.assertEqual(weights.embed_tokens.shape, (16, 128))
        self.assertEqual(weights.final_norm.shape, (128,))
        self.assertEqual(weights.lm_head.shape, (16, 128))
        self.assertTrue(weights.embed_tokens.is_contiguous())

    def test_model_io_manifest_rejects_wrong_shape(self):
        spec = tiny_spec()
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / "model.safetensors"
            save_file(
                model_io_tensors(spec, norm_size=spec.hidden_size + 1),
                model_file,
            )
            with self.assertRaisesRegex(
                ValueError,
                "model.norm.weight expected shape",
            ):
                load_qwen3_moe_model_io_weights(model_file, spec)


class Qwen3MoeModelTest(unittest.TestCase):
    def setUp(self):
        self.spec = SimpleNamespace(
            vocab_size=3,
            rms_norm_eps=1e-6,
        )
        self.decoder = AddDecoder(1)
        self.weights = Qwen3MoeModelIOWeights(
            embed_tokens=torch.tensor(
                [[1, 2], [3, 4], [5, 6]],
                dtype=torch.float16,
            ),
            final_norm=torch.tensor([2, 0.5], dtype=torch.float16),
            lm_head=torch.tensor(
                [[1, 0], [0, 1], [1, 1]],
                dtype=torch.float16,
            ),
        )
        self.model = Qwen3MoeForCausalLM(
            self.spec,
            self.weights,
            self.decoder,
            IdentityNormBackend(),
        )

    def test_composes_embedding_decoder_norm_and_lm_head(self):
        outputs = self.model(
            torch.tensor([0, 2]),
            torch.arange(2),
            torch.empty(0),
        )
        expected_embeddings = torch.tensor(
            [[1, 2], [5, 6]],
            dtype=torch.float16,
        )
        expected_normalized = torch.tensor(
            [[4, 1.5], [12, 3.5]],
            dtype=torch.float16,
        )
        torch.testing.assert_close(outputs.embeddings, expected_embeddings)
        torch.testing.assert_close(outputs.normalized, expected_normalized)
        torch.testing.assert_close(
            outputs.logits,
            torch.tensor([[4, 1.5, 5.5], [12, 3.5, 15.5]]),
        )
        torch.testing.assert_close(
            self.decoder.inputs[0],
            expected_embeddings,
        )

    def test_rejects_invalid_token_ids_before_decoder(self):
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            self.model(
                torch.tensor([3]),
                torch.tensor([0]),
                torch.empty(0),
            )
        self.assertEqual(self.decoder.inputs, [])


if __name__ == "__main__":
    unittest.main()
