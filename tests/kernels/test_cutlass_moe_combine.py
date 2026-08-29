import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_HIDDEN_SIZE,
    cutlass_moe_combine,
    generate_qwen3_moe_workload,
    moe_combine_reference,
    moe_dispatch_reference,
)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassMoeCombineTest(unittest.TestCase):
    def _run_case(self, num_tokens, routing_distribution, seed):
        workload = generate_qwen3_moe_workload(
            num_tokens,
            routing_distribution=routing_distribution,
            seed=seed,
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
        generator.manual_seed(seed + 1)
        expert_outputs = torch.randn(
            (num_tokens * 8, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        expected = moe_combine_reference(
            expert_outputs,
            dispatched.route_positions,
            workload.router_weights,
        )
        actual = cutlass_moe_combine(
            expert_outputs,
            dispatched.route_positions,
            workload.router_weights,
        )
        error = (actual.float() - expected).abs()
        print(
            f"tokens={num_tokens} routing={routing_distribution}: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual.float(), expected, rtol=2e-3, atol=2e-3
        )

    def test_single_token_boundary(self):
        self._run_case(1, "uniform", 20260815)

    def test_non_power_of_two_tokens(self):
        self._run_case(17, "skewed", 20260816)

    def test_qwen3_token_count(self):
        self._run_case(128, "uniform", 20260817)

    def test_cuda_graph_capture_and_replay(self):
        expert_outputs = torch.randn(
            (8, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        route_positions = torch.arange(
            8, dtype=torch.int32, device="cuda"
        ).reshape(1, 8)
        router_weights = torch.full(
            (1, 8), 0.125, dtype=torch.float32, device="cuda"
        )
        expected = cutlass_moe_combine(
            expert_outputs,
            route_positions,
            router_weights,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = cutlass_moe_combine(
                expert_outputs,
                route_positions,
                router_weights,
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            actual, expected, atol=0, rtol=0
        )


    def test_cpu_input_is_rejected(self):
        expert_outputs = torch.zeros(
            (8, QWEN3_MOE_HIDDEN_SIZE), dtype=torch.float16
        )
        route_positions = torch.arange(8, dtype=torch.int32).reshape(1, 8)
        router_weights = torch.full((1, 8), 0.125)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_moe_combine(
                expert_outputs, route_positions, router_weights
            )

    def test_wrong_top_k_is_rejected(self):
        expert_outputs = torch.zeros(
            (7, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        route_positions = torch.arange(
            7, dtype=torch.int32, device="cuda"
        ).reshape(1, 7)
        router_weights = torch.full(
            (1, 7), 1.0 / 7.0, device="cuda"
        )
        with self.assertRaisesRegex(ValueError, "top_k=8"):
            cutlass_moe_combine(
                expert_outputs, route_positions, router_weights
            )

    def test_out_of_range_route_is_rejected(self):
        expert_outputs = torch.zeros(
            (8, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        route_positions = torch.arange(
            8, dtype=torch.int32, device="cuda"
        ).reshape(1, 8)
        route_positions[0, 7] = 8
        router_weights = torch.full((1, 8), 0.125, device="cuda")
        with self.assertRaisesRegex(ValueError, "position >= 8"):
            cutlass_moe_combine(
                expert_outputs, route_positions, router_weights
            )

    def test_duplicate_route_is_rejected(self):
        expert_outputs = torch.zeros(
            (8, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        route_positions = torch.arange(
            8, dtype=torch.int32, device="cuda"
        ).reshape(1, 8)
        route_positions[0, 7] = 6
        router_weights = torch.full((1, 8), 0.125, device="cuda")
        with self.assertRaisesRegex(ValueError, "permutation"):
            cutlass_moe_combine(
                expert_outputs, route_positions, router_weights
            )


if __name__ == "__main__":
    unittest.main()
