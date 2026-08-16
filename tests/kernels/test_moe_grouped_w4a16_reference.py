import unittest

import torch
import torch.nn.functional as F

from kernels.moe import (
    grouped_w4a16_expert_reference,
    grouped_w4a16_reference,
)
from kernels.quant_gemm import w4a16_linear_reference


def _pack_q_codes(q_codes: torch.Tensor) -> torch.Tensor:
    input_size, output_size = q_codes.shape
    packed = torch.zeros((input_size // 8, output_size), dtype=torch.int32)
    for k in range(input_size):
        packed[k // 8] |= (q_codes[k] & 0xF) << (4 * (k % 8))
    return packed


def _pack_raw_zeros(raw_zeros: torch.Tensor) -> torch.Tensor:
    groups, output_size = raw_zeros.shape
    packed = torch.zeros((groups, output_size // 8), dtype=torch.int32)
    for n in range(output_size):
        packed[:, n // 8] |= (raw_zeros[:, n] & 0xF) << (4 * (n % 8))
    return packed


def _make_quantized_experts(
    experts: int,
    input_size: int,
    output_size: int,
    groups: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(20260816)
    q_codes = torch.randint(
        0,
        16,
        (experts, input_size, output_size),
        dtype=torch.int32,
        generator=generator,
    )
    raw_zeros = torch.randint(
        0,
        16,
        (experts, groups, output_size),
        dtype=torch.int32,
        generator=generator,
    )
    scales = torch.rand(
        (experts, groups, output_size),
        dtype=torch.float16,
        generator=generator,
    )
    g_idx = torch.randint(
        0,
        groups,
        (experts, input_size),
        dtype=torch.int32,
        generator=generator,
    )
    qweight = torch.stack([_pack_q_codes(codes) for codes in q_codes])
    qzeros = torch.stack([_pack_raw_zeros(zeros) for zeros in raw_zeros])
    return qweight, qzeros, scales, g_idx


class GroupedW4A16ReferenceTest(unittest.TestCase):
    def test_matches_independent_per_expert_linear_reference(self):
        experts, input_size, output_size, groups = 3, 16, 24, 4
        qweight, qzeros, scales, g_idx = _make_quantized_experts(
            experts,
            input_size,
            output_size,
            groups,
        )
        hidden_states = torch.randn(
            (5, input_size),
            dtype=torch.float16,
            generator=torch.Generator().manual_seed(20260817),
        )
        expert_offsets = torch.tensor([0, 2, 2, 5], dtype=torch.int32)

        actual = grouped_w4a16_reference(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        expected = torch.cat(
            [
                w4a16_linear_reference(
                    hidden_states[start:end],
                    qweight[expert],
                    qzeros[expert],
                    scales[expert],
                    g_idx[expert],
                )
                for expert, (start, end) in enumerate(
                    zip(expert_offsets[:-1], expert_offsets[1:])
                )
            ]
        )

        self.assertEqual(actual.shape, (5, output_size))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_full_expert_matches_independent_per_expert_reference(self):
        experts = 3
        hidden_size = 16
        intermediate_size = 24
        gate_weights = _make_quantized_experts(
            experts,
            hidden_size,
            intermediate_size,
            4,
        )
        up_weights = _make_quantized_experts(
            experts,
            hidden_size,
            intermediate_size,
            4,
        )
        down_weights = _make_quantized_experts(
            experts,
            intermediate_size,
            hidden_size,
            3,
        )
        hidden_states = torch.randn(
            (5, hidden_size),
            dtype=torch.float16,
            generator=torch.Generator().manual_seed(20260828),
        )
        expert_offsets = torch.tensor([0, 2, 2, 5], dtype=torch.int32)

        actual = grouped_w4a16_expert_reference(
            hidden_states,
            gate_weights,
            up_weights,
            down_weights,
            expert_offsets,
        )
        expected_parts = []
        for expert, (start, end) in enumerate(
            zip(expert_offsets[:-1], expert_offsets[1:])
        ):
            gate = w4a16_linear_reference(
                hidden_states[start:end],
                *(weights[expert] for weights in gate_weights),
            )
            up = w4a16_linear_reference(
                hidden_states[start:end],
                *(weights[expert] for weights in up_weights),
            )
            intermediate = (F.silu(gate) * up).to(torch.float16)
            expected_parts.append(
                w4a16_linear_reference(
                    intermediate,
                    *(weights[expert] for weights in down_weights),
                )
            )
        expected = torch.cat(expected_parts)

        self.assertEqual(actual.shape, (5, hidden_size))
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_nonmonotonic_offsets_are_rejected(self):
        qweight, qzeros, scales, g_idx = _make_quantized_experts(3, 8, 8, 2)
        hidden_states = torch.zeros((2, 8), dtype=torch.float16)
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            grouped_w4a16_reference(
                hidden_states,
                qweight,
                qzeros,
                scales,
                g_idx,
                torch.tensor([0, 2, 1, 2]),
            )

    def test_out_of_range_group_is_rejected(self):
        qweight, qzeros, scales, g_idx = _make_quantized_experts(1, 8, 8, 2)
        g_idx[0, -1] = 2
        with self.assertRaisesRegex(ValueError, "out-of-range group"):
            grouped_w4a16_reference(
                torch.zeros((1, 8), dtype=torch.float16),
                qweight,
                qzeros,
                scales,
                g_idx,
                torch.tensor([0, 1]),
            )


if __name__ == "__main__":
    unittest.main()
