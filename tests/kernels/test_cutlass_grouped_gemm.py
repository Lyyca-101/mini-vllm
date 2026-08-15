import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
    cutlass_grouped_gemm,
    expert_grouped_gemm_reference,
    generate_qwen3_moe_workload,
    moe_dispatch_reference,
)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CUTLASS grouped GEMM are required",
)
class CutlassGroupedGemmTest(unittest.TestCase):
    def tearDown(self):
        torch.cuda.empty_cache()

    def test_qwen3_skewed_groups_match_per_expert_reference(self):
        workload = generate_qwen3_moe_workload(
            17,
            routing_distribution="skewed",
            seed=20260825,
            dtype=torch.float16,
            device="cuda",
        )
        dispatched = moe_dispatch_reference(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
            workload.num_experts,
        )
        generator = torch.Generator(device="cuda")
        generator.manual_seed(20260826)
        expert_weights = torch.randn(
            (
                QWEN3_MOE_EXPERTS,
                QWEN3_MOE_HIDDEN_SIZE,
                QWEN3_MOE_INTERMEDIATE_SIZE,
            ),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        expert_weights.mul_(0.02)

        expected = expert_grouped_gemm_reference(
            dispatched.hidden_states,
            expert_weights,
            dispatched.expert_offsets,
        )
        actual = cutlass_grouped_gemm(
            dispatched.hidden_states,
            expert_weights,
            dispatched.expert_offsets,
        )
        torch.cuda.synchronize()
        error = (actual.float() - expected.float()).abs()
        print(
            "grouped_gemm T=17 skewed: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual.float(), expected.float(), rtol=2e-2, atol=2e-2
        )

    def test_cpu_input_is_rejected(self):
        hidden_states = torch.zeros((1, 1), dtype=torch.float16)
        expert_weights = torch.zeros((1, 1, 1), dtype=torch.float16)
        expert_offsets = torch.tensor([0, 1], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_grouped_gemm(
                hidden_states, expert_weights, expert_offsets
            )

    def test_wrong_expert_count_is_rejected(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        expert_weights = torch.zeros(
            (2, QWEN3_MOE_HIDDEN_SIZE, QWEN3_MOE_INTERMEDIATE_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        expert_offsets = torch.tensor([0, 1, 1], device="cuda")
        with self.assertRaisesRegex(ValueError, "requires 128 experts"):
            cutlass_grouped_gemm(
                hidden_states, expert_weights, expert_offsets
            )


if __name__ == "__main__":
    unittest.main()
