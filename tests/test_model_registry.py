import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nanovllm.models.registry import (
    DENSE_MODEL_REGISTRY,
    load_runner_model,
    resolve_quant_gemm_backend,
    validate_runner_model_config,
)


def make_config(**overrides):
    values = {
        "model": "/model",
        "hf_config": SimpleNamespace(model_type="qwen3_moe"),
        "tensor_parallel_size": 1,
        "enforce_eager": True,
        "decode_attention_backend": "cutlass",
        "kv_cache_write_backend": "cutlass",
        "rms_norm_backend": "cutlass",
        "qk_norm_rope_backend": "cutlass",
        "quant_gemm_backend": "cutlass",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class RunnerModelConfigTest(unittest.TestCase):
    def test_qwen3_moe_accepts_explicit_cutlass_contract(self):
        validate_runner_model_config(make_config())

    def test_qwen3_moe_accepts_hybrid_attention_and_quant_backends(self):
        validate_runner_model_config(
            make_config(
                enforce_eager=False,
                decode_attention_backend="flash",
                kv_cache_write_backend="triton",
                quant_gemm_backend="triton",
            )
        )

    def test_qwen3_moe_reports_every_unsupported_setting(self):
        config = make_config(
            tensor_parallel_size=2,
            enforce_eager=False,
            decode_attention_backend="flash",
            kv_cache_write_backend="triton",
            rms_norm_backend="torch",
            qk_norm_rope_backend="torch",
        )

        with self.assertRaises(ValueError) as raised:
            validate_runner_model_config(config)

        message = str(raised.exception)
        self.assertIn("tensor_parallel_size=1", message)
        self.assertIn('rms_norm_backend="cutlass"', message)
        self.assertIn('qk_norm_rope_backend="cutlass"', message)

    def test_dense_model_keeps_existing_runtime_options(self):
        config = make_config(
            hf_config=SimpleNamespace(model_type="qwen3"),
            tensor_parallel_size=2,
            enforce_eager=False,
            decode_attention_backend="flash",
        )
        validate_runner_model_config(config)


class QuantGemmDefaultResolutionTest(unittest.TestCase):
    def test_unset_request_resolves_per_family(self):
        self.assertEqual(
            resolve_quant_gemm_backend(None, "qwen3_moe"), "auto"
        )
        self.assertEqual(
            resolve_quant_gemm_backend(None, "qwen3"), "cutlass"
        )
        self.assertEqual(
            resolve_quant_gemm_backend(None, "llama"), "cutlass"
        )

    def test_explicit_request_is_preserved(self):
        for requested in ("triton", "cutlass", "auto"):
            self.assertEqual(
                resolve_quant_gemm_backend(requested, "qwen3_moe"),
                requested,
            )
            self.assertEqual(
                resolve_quant_gemm_backend(requested, "qwen3"),
                requested,
            )

    @patch("nanovllm.models.registry.load_qwen3_moe_resident_model")
    @patch("nanovllm.models.registry.Qwen3MoeCutlassBackend")
    def test_qwen3_moe_unset_backend_loads_auto(
        self,
        backend_class,
        resident_loader,
    ):
        resident_loader.return_value = object(), object()
        config = make_config(quant_gemm_backend=None)

        load_runner_model(config, config.hf_config)

        backend_class.assert_called_once_with("auto")


class RunnerModelLoadingTest(unittest.TestCase):
    @patch("nanovllm.models.registry.load_qwen3_moe_resident_model")
    @patch("nanovllm.models.registry.Qwen3MoeCutlassBackend")
    def test_qwen3_moe_uses_resident_cutlass_loader(
        self,
        backend_class,
        resident_loader,
    ):
        expected = object()
        resident_loader.return_value = object(), expected
        config = make_config()

        actual = load_runner_model(
            config,
            config.hf_config,
            device="cuda:7",
        )

        self.assertIs(actual, expected)
        backend_class.assert_called_once_with("cutlass")
        resident_loader.assert_called_once_with(
            "/model",
            backend_class.return_value,
            "cuda:7",
        )

    @patch("nanovllm.models.registry.load_model")
    def test_dense_model_uses_existing_loader(self, generic_loader):
        expected = object()
        model_class = Mock(return_value=expected)
        hf_config = SimpleNamespace(model_type="qwen3")
        config = make_config(hf_config=hf_config)

        with patch.dict(
            DENSE_MODEL_REGISTRY,
            {"qwen3": model_class},
            clear=False,
        ):
            actual = load_runner_model(config, hf_config)

        self.assertIs(actual, expected)
        model_class.assert_called_once_with(hf_config)
        generic_loader.assert_called_once_with(expected, "/model")

    def test_unknown_model_type_is_rejected(self):
        hf_config = SimpleNamespace(model_type="unknown")
        config = make_config(hf_config=hf_config)

        with self.assertRaisesRegex(ValueError, "Unsupported model_type"):
            load_runner_model(config, hf_config)


if __name__ == "__main__":
    unittest.main()
