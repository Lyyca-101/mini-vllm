import unittest

from nanovllm.utils.qwen3_moe_checkpoint import (
    Qwen3MoeCheckpointSpec,
    TensorMetadata,
    expected_layer_tensor_bindings,
    operator_tensor_counts,
    validate_layer_tensor_metadata,
)


def target_config():
    return {
        "hidden_size": 2048,
        "vocab_size": 151936,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "num_hidden_layers": 48,
        "max_position_embeddings": 40960,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "norm_topk_prob": True,
        "attention_bias": False,
        "torch_dtype": "float16",
        "quantization_config": {
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
        },
    }


class Qwen3MoeCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.spec = Qwen3MoeCheckpointSpec.from_config(target_config())
        self.bindings = expected_layer_tensor_bindings(self.spec, 0)

    def test_layer_zero_manifest_covers_every_operator(self):
        self.assertEqual(len(self.bindings), 1557)
        self.assertEqual(
            len({binding.tensor_name for binding in self.bindings}),
            len(self.bindings),
        )
        self.assertEqual(
            operator_tensor_counts(self.bindings),
            {
                "attention_k_proj": 4,
                "attention_o_proj": 4,
                "attention_q_proj": 4,
                "attention_v_proj": 4,
                "input_rms_norm": 1,
                "moe_expert_down_proj": 512,
                "moe_expert_gate_proj": 512,
                "moe_expert_up_proj": 512,
                "moe_router": 1,
                "post_attention_rms_norm": 1,
                "qk_norm_rope": 2,
            },
        )

    def test_projection_shapes_match_qwen3_checkpoint_layout(self):
        by_name = {binding.tensor_name: binding for binding in self.bindings}
        expected = {
            "model.layers.0.self_attn.q_proj.qweight": (256, 4096),
            "model.layers.0.self_attn.k_proj.qzeros": (16, 64),
            "model.layers.0.self_attn.o_proj.scales": (32, 2048),
            "model.layers.0.mlp.experts.127.gate_proj.qweight": (256, 768),
            "model.layers.0.mlp.experts.127.down_proj.qzeros": (6, 256),
            "model.layers.0.mlp.gate.weight": (128, 2048),
        }
        for name, shape in expected.items():
            with self.subTest(name=name):
                self.assertEqual(by_name[name].shape, shape)

    def test_metadata_validation_reports_each_failure_class(self):
        actual = {
            binding.tensor_name: TensorMetadata(binding.shape, binding.dtype)
            for binding in self.bindings
        }
        valid = validate_layer_tensor_metadata(self.spec, 0, actual)
        self.assertTrue(valid.ok)

        missing_name = "model.layers.0.input_layernorm.weight"
        del actual[missing_name]
        mismatch_name = "model.layers.0.self_attn.q_proj.qweight"
        actual[mismatch_name] = TensorMetadata((1, 1), "I32")
        unexpected_name = "model.layers.0.unexpected.weight"
        actual[unexpected_name] = TensorMetadata((1,), "F16")
        invalid = validate_layer_tensor_metadata(self.spec, 0, actual)

        self.assertFalse(invalid.ok)
        self.assertEqual(invalid.missing, (missing_name,))
        self.assertEqual(invalid.unexpected, (unexpected_name,))
        self.assertEqual(invalid.mismatched[0].tensor_name, mismatch_name)

    def test_unsupported_quantization_is_rejected(self):
        config = target_config()
        config["quantization_config"] = dict(
            config["quantization_config"], desc_act=True
        )
        spec = Qwen3MoeCheckpointSpec.from_config(config)
        with self.assertRaisesRegex(ValueError, "desc_act=true"):
            expected_layer_tensor_bindings(spec, 0)


if __name__ == "__main__":
    unittest.main()
