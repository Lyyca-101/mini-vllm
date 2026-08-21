import unittest

import torch

from kernels.norm import (
    add_rms_norm_reference,
    cutlass_add_rms_norm,
    cutlass_rms_norm,
    rms_norm_reference,
)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassRMSNormTest(unittest.TestCase):
    def _run_case(self, shape, seed):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        x = torch.randn(
            shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        residual = torch.randn(
            shape,
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        weight = torch.randn(
            (shape[-1],),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        original_x = x.clone()
        original_residual = residual.clone()

        expected_rms = rms_norm_reference(x, weight)
        expected_add = add_rms_norm_reference(x, residual, weight)
        actual_rms = cutlass_rms_norm(x, weight)
        actual_normalized, actual_residual = cutlass_add_rms_norm(
            x,
            residual,
            weight,
        )
        torch.cuda.synchronize()

        rms_error = (actual_rms.float() - expected_rms.float()).abs()
        add_error = (
            actual_normalized.float()
            - expected_add.normalized.float()
        ).abs()
        print(
            f"shape={shape}: rms_max={rms_error.max().item():.6f}, "
            f"add_max={add_error.max().item():.6f}"
        )
        self.assertEqual(actual_rms.shape, x.shape)
        self.assertEqual(actual_normalized.shape, x.shape)
        self.assertEqual(actual_residual.shape, x.shape)
        self.assertEqual(actual_rms.dtype, torch.float16)
        torch.testing.assert_close(
            actual_rms,
            expected_rms,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_normalized,
            expected_add.normalized,
            atol=2e-3,
            rtol=2e-3,
        )
        torch.testing.assert_close(
            actual_residual,
            expected_add.residual,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(x, original_x, atol=0, rtol=0)
        torch.testing.assert_close(
            residual,
            original_residual,
            atol=0,
            rtol=0,
        )

    def test_qk_single_row(self):
        self._run_case((1, 128), 20260904)

    def test_qk_non_power_of_two_rows(self):
        self._run_case((17, 128), 20260905)

    def test_hidden_decode_row(self):
        self._run_case((1, 2048), 20260906)

    def test_hidden_prefill_tail(self):
        self._run_case((129, 2048), 20260907)

    def test_leading_dimensions_are_flattened(self):
        self._run_case((2, 4, 128), 20260908)

    def test_cpu_input_is_rejected(self):
        x = torch.zeros((1, 128), dtype=torch.float16)
        weight = torch.ones(128, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_rms_norm(x, weight)

    def test_unsupported_dtype_and_hidden_size_are_rejected(self):
        x_bf16 = torch.zeros(
            (1, 128),
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight_bf16 = torch.ones(
            128,
            dtype=torch.bfloat16,
            device="cuda",
        )
        with self.assertRaisesRegex(TypeError, "float16"):
            cutlass_rms_norm(x_bf16, weight_bf16)

        x = torch.zeros((1, 64), dtype=torch.float16, device="cuda")
        weight = torch.ones(64, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(ValueError, "H=128 or H=2048"):
            cutlass_rms_norm(x, weight)

    def test_residual_contract_is_validated(self):
        x = torch.zeros((2, 128), dtype=torch.float16, device="cuda")
        weight = torch.ones(128, dtype=torch.float16, device="cuda")
        with self.assertRaisesRegex(ValueError, "same shape"):
            cutlass_add_rms_norm(x, x[:1], weight)


if __name__ == "__main__":
    unittest.main()
