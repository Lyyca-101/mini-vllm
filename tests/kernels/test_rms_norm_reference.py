import unittest

import torch

from kernels.norm import (
    QWEN3_HEAD_DIM,
    QWEN3_HIDDEN_SIZE,
    add_rms_norm_reference,
    rms_norm_reference,
)


class RMSNormReferenceTest(unittest.TestCase):
    def test_matches_independent_fp32_oracle(self):
        x = torch.tensor(
            [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.5, -1.5]],
            dtype=torch.float32,
        )
        weight = torch.tensor([0.5, 1.0, 1.5, 2.0])
        eps = 1e-6

        actual = rms_norm_reference(x, weight, eps)

        sum_squares = (x * x).sum(dim=-1, keepdim=True)
        expected = x / torch.sqrt(sum_squares / x.shape[-1] + eps)
        expected = expected * weight
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_add_rms_norm_preserves_fused_contract(self):
        generator = torch.Generator().manual_seed(20260901)
        x = torch.randn(
            (3, QWEN3_HIDDEN_SIZE),
            generator=generator,
            dtype=torch.float16,
        )
        residual = torch.randn(
            x.shape,
            generator=generator,
            dtype=torch.float16,
        )
        weight = torch.randn(
            (QWEN3_HIDDEN_SIZE,),
            generator=generator,
            dtype=torch.float16,
        )
        original_x = x.clone()
        original_residual = residual.clone()

        actual = add_rms_norm_reference(x, residual, weight)

        summed_fp32 = x.float() + residual.float()
        expected_residual = summed_fp32.to(torch.float16)
        variance = summed_fp32.square().mean(dim=-1, keepdim=True)
        expected_normalized = (
            summed_fp32 * torch.rsqrt(variance + 1e-6)
        ).to(torch.float16) * weight
        torch.testing.assert_close(
            actual.residual,
            expected_residual,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            actual.normalized,
            expected_normalized,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(x, original_x, rtol=0, atol=0)
        torch.testing.assert_close(
            residual,
            original_residual,
            rtol=0,
            atol=0,
        )

    def test_qk_shape_and_bfloat16_dtype_are_preserved(self):
        generator = torch.Generator().manual_seed(20260902)
        x = torch.randn(
            (2, 32, QWEN3_HEAD_DIM),
            generator=generator,
            dtype=torch.bfloat16,
        )
        weight = torch.ones(
            QWEN3_HEAD_DIM,
            dtype=torch.bfloat16,
        )

        output = rms_norm_reference(x, weight)

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all().item())

    def test_zero_input_is_finite(self):
        x = torch.zeros((2, QWEN3_HIDDEN_SIZE), dtype=torch.float16)
        weight = torch.ones(QWEN3_HIDDEN_SIZE, dtype=torch.float16)

        output = rms_norm_reference(x, weight)

        self.assertTrue(torch.equal(output, torch.zeros_like(output)))

    def test_invalid_inputs_fail_clearly(self):
        x = torch.zeros((2, 4), dtype=torch.float32)
        weight = torch.ones(4, dtype=torch.float32)
        for action, error_type, message in (
            (
                lambda: rms_norm_reference(torch.tensor(1.0), weight),
                ValueError,
                "at least one dimension",
            ),
            (
                lambda: rms_norm_reference(x[:, :0], weight[:0]),
                ValueError,
                "non-empty",
            ),
            (
                lambda: rms_norm_reference(x, weight[:3]),
                ValueError,
                "weight",
            ),
            (
                lambda: rms_norm_reference(x, weight.to(torch.float16)),
                TypeError,
                "same dtype",
            ),
            (
                lambda: rms_norm_reference(x, weight, eps=0.0),
                ValueError,
                "finite and positive",
            ),
            (
                lambda: rms_norm_reference(x, weight, eps=float("nan")),
                ValueError,
                "finite and positive",
            ),
            (
                lambda: rms_norm_reference(x, weight, eps=True),
                TypeError,
                "real number",
            ),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(error_type, message):
                    action()

    def test_add_rms_norm_rejects_residual_mismatch(self):
        x = torch.zeros((2, 4), dtype=torch.float16)
        weight = torch.ones(4, dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "same shape"):
            add_rms_norm_reference(x, x[:1], weight)
        with self.assertRaisesRegex(TypeError, "same dtype"):
            add_rms_norm_reference(
                x,
                x.to(torch.bfloat16),
                weight,
            )


if __name__ == "__main__":
    unittest.main()
