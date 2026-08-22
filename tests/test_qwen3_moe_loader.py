import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from nanovllm.utils.qwen3_moe_checkpoint import (
    Qwen3MoeCheckpointSpec,
    expected_layer_tensor_bindings,
)
from nanovllm.utils.qwen3_moe_loader import (
    load_qwen3_moe_layer_weights,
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


def make_tiny_checkpoint(path: Path, *, omit: str | None = None):
    tensors = {}
    for binding in expected_layer_tensor_bindings(tiny_spec(), 0):
        if binding.tensor_name == omit:
            continue
        dtype = torch.int32 if binding.dtype == "I32" else torch.float16
        fill_value = binding.expert_index or 0
        tensors[binding.tensor_name] = torch.full(
            binding.shape,
            fill_value,
            dtype=dtype,
        )
    save_file(tensors, path)


class Qwen3MoeLoaderTest(unittest.TestCase):
    def test_loads_and_groups_one_layer_without_model_execution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / "model.safetensors"
            make_tiny_checkpoint(model_file)
            weights = load_qwen3_moe_layer_weights(
                model_file,
                tiny_spec(),
                0,
            )

        self.assertEqual(weights.input_layernorm.shape, (128,))
        self.assertEqual(weights.router.shape, (2, 128))
        self.assertEqual(weights.attention.q_proj.qweight.shape, (16, 128))
        self.assertEqual(
            weights.experts.gate_proj.qweight.shape,
            (2, 16, 128),
        )
        self.assertEqual(
            weights.experts.down_proj.scales.shape,
            (2, 1, 128),
        )
        self.assertTrue(weights.experts.gate_proj.qweight.is_contiguous())
        self.assertEqual(
            weights.experts.gate_proj.qweight[1, 0, 0].item(),
            1,
        )

    def test_manifest_failure_stops_before_partial_assembly(self):
        missing = "model.layers.0.mlp.experts.1.up_proj.scales"
        with tempfile.TemporaryDirectory() as temp_dir:
            model_file = Path(temp_dir) / "model.safetensors"
            make_tiny_checkpoint(model_file, omit=missing)
            with self.assertRaisesRegex(
                ValueError, "missing=1, unexpected=0, mismatched=0"
            ):
                load_qwen3_moe_layer_weights(
                    model_file,
                    tiny_spec(),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
