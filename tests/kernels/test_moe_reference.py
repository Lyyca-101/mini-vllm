import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_HOT_EXPERTS,
    QWEN3_MOE_TOP_K,
    expert_token_histogram,
    generate_qwen3_moe_workload,
    moe_combine_reference,
    moe_dispatch_reference,
)


class Qwen3MoeWorkloadTest(unittest.TestCase):
    def test_qwen3_shapes_and_normalized_router_weights(self):
        workload = generate_qwen3_moe_workload(
            32,
            routing_distribution="uniform",
            seed=20260815,
        )
        self.assertEqual(
            tuple(workload.hidden_states.shape),
            (32, QWEN3_MOE_HIDDEN_SIZE),
        )
        self.assertEqual(
            tuple(workload.expert_ids.shape),
            (32, QWEN3_MOE_TOP_K),
        )
        self.assertEqual(
            tuple(workload.router_weights.shape),
            (32, QWEN3_MOE_TOP_K),
        )
        self.assertEqual(workload.num_experts, QWEN3_MOE_EXPERTS)
        self.assertEqual(workload.hidden_states.dtype, torch.float16)
        torch.testing.assert_close(
            workload.router_weights.sum(dim=1),
            torch.ones(32),
        )
        sorted_ids = torch.sort(workload.expert_ids, dim=1).values
        self.assertFalse(
            torch.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]).item()
        )

    def test_workload_is_deterministic(self):
        first = generate_qwen3_moe_workload(
            16,
            routing_distribution="skewed",
            seed=20260816,
        )
        second = generate_qwen3_moe_workload(
            16,
            routing_distribution="skewed",
            seed=20260816,
        )
        torch.testing.assert_close(
            first.hidden_states, second.hidden_states
        )
        torch.testing.assert_close(first.expert_ids, second.expert_ids)
        torch.testing.assert_close(
            first.router_weights, second.router_weights
        )

    def test_skewed_distribution_concentrates_hot_experts(self):
        uniform = generate_qwen3_moe_workload(
            512,
            routing_distribution="uniform",
            seed=20260817,
        )
        skewed = generate_qwen3_moe_workload(
            512,
            routing_distribution="skewed",
            seed=20260817,
        )
        uniform_histogram = expert_token_histogram(
            uniform.expert_ids,
            uniform.num_experts,
        )
        skewed_histogram = expert_token_histogram(
            skewed.expert_ids,
            skewed.num_experts,
        )
        uniform_hot_fraction = (
            uniform_histogram[:QWEN3_MOE_HOT_EXPERTS].sum()
            / uniform_histogram.sum()
        )
        skewed_hot_fraction = (
            skewed_histogram[:QWEN3_MOE_HOT_EXPERTS].sum()
            / skewed_histogram.sum()
        )
        self.assertLess(uniform_hot_fraction.item(), 0.2)
        self.assertGreater(skewed_hot_fraction.item(), 0.6)

    def test_invalid_distribution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "routing_distribution"):
            generate_qwen3_moe_workload(
                1,
                routing_distribution="invalid",
            )


class MoeDispatchCombineReferenceTest(unittest.TestCase):
    def test_dispatch_is_stable_and_builds_offsets(self):
        hidden_states = torch.tensor(
            [[10.0, 11.0], [20.0, 21.0]],
            dtype=torch.float16,
        )
        expert_ids = torch.tensor(
            [[2, 0], [1, 2]],
            dtype=torch.int32,
        )
        router_weights = torch.tensor(
            [[0.75, 0.25], [0.4, 0.6]],
            dtype=torch.float32,
        )
        dispatched = moe_dispatch_reference(
            hidden_states,
            expert_ids,
            router_weights,
            num_experts=3,
        )
        torch.testing.assert_close(
            dispatched.expert_ids,
            torch.tensor([0, 1, 2, 2], dtype=torch.int64),
        )
        torch.testing.assert_close(
            dispatched.token_indices,
            torch.tensor([0, 1, 0, 1], dtype=torch.int64),
        )
        torch.testing.assert_close(
            dispatched.route_indices,
            torch.tensor([1, 0, 0, 1], dtype=torch.int64),
        )
        torch.testing.assert_close(
            dispatched.expert_offsets,
            torch.tensor([0, 1, 2, 4], dtype=torch.int64),
        )
        torch.testing.assert_close(
            dispatched.route_positions,
            torch.tensor([[2, 0], [1, 3]], dtype=torch.int64),
        )
        torch.testing.assert_close(
            dispatched.hidden_states,
            hidden_states[dispatched.token_indices],
        )

    def test_identity_experts_round_trip_normalized_routes(self):
        workload = generate_qwen3_moe_workload(
            32,
            routing_distribution="uniform",
            seed=20260818,
        )
        dispatched = moe_dispatch_reference(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
            workload.num_experts,
        )
        actual = moe_combine_reference(
            dispatched.hidden_states,
            dispatched.route_positions,
            workload.router_weights,
        )
        torch.testing.assert_close(
            actual,
            workload.hidden_states.to(torch.float32),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_combine_matches_naive_token_route_loop(self):
        workload = generate_qwen3_moe_workload(
            8,
            routing_distribution="skewed",
            seed=20260819,
        )
        dispatched = moe_dispatch_reference(
            workload.hidden_states,
            workload.expert_ids,
            workload.router_weights,
            workload.num_experts,
        )
        expert_outputs = (
            dispatched.hidden_states.to(torch.float32)
            * (dispatched.expert_ids + 1).to(torch.float32).unsqueeze(1)
        )
        actual = moe_combine_reference(
            expert_outputs,
            dispatched.route_positions,
            workload.router_weights,
        )

        expected = torch.zeros_like(actual)
        for token in range(workload.hidden_states.shape[0]):
            for route in range(QWEN3_MOE_TOP_K):
                expert = int(workload.expert_ids[token, route])
                weight = workload.router_weights[token, route]
                expected[token] += (
                    workload.hidden_states[token].to(torch.float32)
                    * (expert + 1)
                    * weight
                )
        torch.testing.assert_close(actual, expected)

    def test_duplicate_experts_per_token_are_rejected(self):
        hidden_states = torch.zeros((1, 4), dtype=torch.float16)
        expert_ids = torch.tensor([[1, 1]], dtype=torch.int32)
        router_weights = torch.tensor([[0.5, 0.5]])
        with self.assertRaisesRegex(ValueError, "distinct experts"):
            moe_dispatch_reference(
                hidden_states,
                expert_ids,
                router_weights,
                num_experts=2,
            )

    def test_out_of_range_expert_is_rejected(self):
        expert_ids = torch.tensor([[0, 2]], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "expert >= 2"):
            expert_token_histogram(expert_ids, num_experts=2)


if __name__ == "__main__":
    unittest.main()
