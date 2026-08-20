import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_TOP_K,
    moe_router_reference,
    router_topk_match,
)


class MoeRouterReferenceTest(unittest.TestCase):
    def test_qwen3_shape_and_normalized_topk(self):
        generator = torch.Generator().manual_seed(20260830)
        hidden_states = torch.randn(
            (3, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            generator=generator,
        )
        router_weight = torch.randn(
            (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            generator=generator,
        )

        output = moe_router_reference(hidden_states, router_weight)

        self.assertEqual(
            output.router_logits.shape,
            (3, QWEN3_MOE_EXPERTS),
        )
        self.assertEqual(
            output.router_weights.shape,
            (3, QWEN3_MOE_TOP_K),
        )
        self.assertEqual(
            output.expert_ids.shape,
            (3, QWEN3_MOE_TOP_K),
        )
        self.assertEqual(output.router_logits.dtype, torch.float16)
        self.assertEqual(output.router_weights.dtype, torch.float16)
        self.assertEqual(output.expert_ids.dtype, torch.int64)
        torch.testing.assert_close(
            output.router_weights.float().sum(dim=1),
            torch.ones(3),
            rtol=1e-3,
            atol=1e-3,
        )
        sorted_ids = torch.sort(output.expert_ids, dim=1).values
        self.assertFalse(
            torch.any(sorted_ids[:, 1:] == sorted_ids[:, :-1]).item()
        )

    def test_matches_independent_argsort_oracle(self):
        hidden_states = torch.tensor(
            [
                [0.5, -1.0, 2.0, 0.25],
                [-0.75, 1.5, 0.5, -2.0],
            ],
            dtype=torch.float32,
        )
        router_weight = torch.tensor(
            [
                [1.0, 0.0, -0.5, 0.25],
                [-0.25, 0.75, 1.0, -0.5],
                [0.5, -1.0, 0.25, 1.5],
                [1.25, 0.5, -0.75, 0.0],
                [-1.0, 0.25, 0.5, -0.75],
            ],
            dtype=torch.float32,
        )

        actual = moe_router_reference(
            hidden_states,
            router_weight,
            top_k=3,
        )

        logits = hidden_states @ router_weight.transpose(0, 1)
        shifted = logits - logits.max(dim=1, keepdim=True).values
        probabilities = shifted.exp()
        probabilities /= probabilities.sum(dim=1, keepdim=True)
        expected_ids = torch.argsort(
            probabilities,
            dim=1,
            descending=True,
            stable=True,
        )[:, :3]
        expected_weights = probabilities.gather(1, expected_ids)
        expected_weights /= expected_weights.sum(dim=1, keepdim=True)

        torch.testing.assert_close(actual.router_logits, logits)
        torch.testing.assert_close(actual.expert_ids, expected_ids)
        torch.testing.assert_close(
            actual.router_weights,
            expected_weights,
        )

    def test_can_preserve_unnormalized_selected_probabilities(self):
        hidden_states = torch.tensor([[1.0, -0.5]])
        router_weight = torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 0.5],
            ]
        )

        output = moe_router_reference(
            hidden_states,
            router_weight,
            top_k=2,
            normalize_topk=False,
        )
        probabilities = torch.softmax(
            output.router_logits,
            dtype=torch.float32,
            dim=-1,
        )
        expected = probabilities.gather(1, output.expert_ids)

        torch.testing.assert_close(output.router_weights, expected)
        self.assertLess(output.router_weights.sum().item(), 1.0)

    def test_topk_match_distinguishes_set_and_order(self):
        reference_ids = torch.tensor(
            [[1, 3, 5], [2, 0, 4]],
            dtype=torch.int64,
        )
        candidate_ids = torch.tensor(
            [[3, 1, 5], [2, 0, 4]],
            dtype=torch.int32,
        )

        match = router_topk_match(reference_ids, candidate_ids)

        self.assertEqual(match.set_match_rate, 1.0)
        self.assertEqual(match.order_match_rate, 0.5)

    def test_invalid_inputs_fail_clearly(self):
        hidden_states = torch.zeros((2, 4))
        router_weight = torch.zeros((3, 4))
        for action, message in (
            (
                lambda: moe_router_reference(
                    hidden_states.reshape(2, 2, 2),
                    router_weight,
                ),
                "hidden_states",
            ),
            (
                lambda: moe_router_reference(
                    hidden_states,
                    router_weight[:, :3],
                ),
                "hidden H",
            ),
            (
                lambda: moe_router_reference(
                    hidden_states,
                    router_weight,
                    top_k=4,
                ),
                "top_k",
            ),
            (
                lambda: moe_router_reference(
                    hidden_states,
                    router_weight.to(torch.float16),
                ),
                "same dtype",
            ),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(
                    (ValueError, TypeError),
                    message,
                ):
                    action()

    def test_topk_match_rejects_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "same shape"):
            router_topk_match(
                torch.zeros((2, 3), dtype=torch.int64),
                torch.zeros((2, 2), dtype=torch.int64),
            )


if __name__ == "__main__":
    unittest.main()
