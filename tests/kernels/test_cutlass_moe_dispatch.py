import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    cutlass_moe_dispatch,
    expert_token_histogram,
    generate_qwen3_moe_workload,
    moe_dispatch_reference,
)
from kernels.moe.cutlass_moe_dispatch_loader import (
    _launch_cutlass_moe_histogram,
    _launch_cutlass_moe_prefix,
)


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled CuTe kernel are required",
)
class CutlassMoeDispatchTest(unittest.TestCase):
    def _run_case(self, num_tokens, routing_distribution, seed):
        workload = generate_qwen3_moe_workload(
            num_tokens,
            routing_distribution=routing_distribution,
            seed=seed,
            dtype=torch.float16,
            device="cuda",
        )
        expected = moe_dispatch_reference(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
            workload.num_experts,
        )
        actual = cutlass_moe_dispatch(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
            workload.num_experts,
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual.hidden_states, expected.hidden_states
        )
        torch.testing.assert_close(
            actual.expert_ids.to(torch.int64), expected.expert_ids
        )
        torch.testing.assert_close(
            actual.token_indices.to(torch.int64), expected.token_indices
        )
        torch.testing.assert_close(
            actual.route_indices.to(torch.int64), expected.route_indices
        )
        torch.testing.assert_close(
            actual.route_positions.to(torch.int64),
            expected.route_positions,
        )
        torch.testing.assert_close(
            actual.router_weights, expected.router_weights
        )
        torch.testing.assert_close(
            actual.expert_offsets.to(torch.int64),
            expected.expert_offsets,
        )

    def test_single_token_boundary(self):
        self._run_case(1, "uniform", 20260820)

    def test_exact_assignment_block(self):
        self._run_case(32, "uniform", 20260821)

    def test_partial_assignment_block_is_stable(self):
        self._run_case(33, "skewed", 20260822)

    def test_qwen3_token_count(self):
        self._run_case(128, "skewed", 20260823)

    def test_histogram_and_prefix_stages(self):
        workload = generate_qwen3_moe_workload(
            33,
            routing_distribution="skewed",
            seed=20260824,
            dtype=torch.float16,
            device="cuda",
        )
        block_counts = _launch_cutlass_moe_histogram(
            workload.expert_ids
        )
        block_offsets, expert_offsets = _launch_cutlass_moe_prefix(
            block_counts
        )
        expected_counts = expert_token_histogram(
            workload.expert_ids, workload.num_experts
        )
        torch.testing.assert_close(
            block_counts.sum(dim=0).to(torch.int64), expected_counts
        )
        torch.testing.assert_close(
            (expert_offsets[1:] - expert_offsets[:-1]).to(torch.int64),
            expected_counts,
        )
        torch.testing.assert_close(
            block_offsets[0], torch.zeros_like(block_offsets[0])
        )
        torch.testing.assert_close(block_offsets[1], block_counts[0])

    def test_cuda_graph_capture_and_replay(self):
        workload = generate_qwen3_moe_workload(
            1,
            routing_distribution="uniform",
            seed=20260825,
            dtype=torch.float16,
            device="cuda",
        )
        expected = cutlass_moe_dispatch(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = cutlass_moe_dispatch(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(
            actual.hidden_states, expected.hidden_states
        )
        torch.testing.assert_close(
            actual.expert_offsets, expected.expert_offsets
        )

    def test_cpu_input_is_rejected(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE), dtype=torch.float16
        )
        expert_ids = torch.arange(8, dtype=torch.int32).reshape(1, 8)
        router_weights = torch.full((1, 8), 0.125)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_moe_dispatch(
                hidden_states,
                expert_ids,
                router_weights,
                QWEN3_MOE_EXPERTS,
            )

    def test_wrong_hidden_size_is_rejected(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE - 1),
            dtype=torch.float16,
            device="cuda",
        )
        expert_ids = torch.arange(
            8, dtype=torch.int32, device="cuda"
        ).reshape(1, 8)
        router_weights = torch.full((1, 8), 0.125, device="cuda")
        with self.assertRaisesRegex(ValueError, "hidden_size=2048"):
            cutlass_moe_dispatch(
                hidden_states,
                expert_ids,
                router_weights,
                QWEN3_MOE_EXPERTS,
            )

    def test_wrong_expert_count_is_rejected(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        expert_ids = torch.arange(
            8, dtype=torch.int32, device="cuda"
        ).reshape(1, 8)
        router_weights = torch.full((1, 8), 0.125, device="cuda")
        with self.assertRaisesRegex(ValueError, "requires 128 experts"):
            cutlass_moe_dispatch(
                hidden_states,
                expert_ids,
                router_weights,
                QWEN3_MOE_EXPERTS - 1,
            )


if __name__ == "__main__":
    unittest.main()
