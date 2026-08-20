import unittest

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    MoeRouterDispatchOutput,
    cutlass_moe_router_dispatch,
    moe_dispatch_reference,
    moe_router_reference,
    router_topk_match,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CutlassMoeRouterDispatchTest(unittest.TestCase):
    def _run_case(self, num_tokens: int, seed: int):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        hidden_states = torch.randn(
            (num_tokens, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        router_weight = torch.randn(
            (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        router_weight.mul_(0.0625)

        expected_router = moe_router_reference(
            hidden_states,
            router_weight,
        )
        actual = cutlass_moe_router_dispatch(
            hidden_states,
            router_weight,
        )
        expected_dispatch = moe_dispatch_reference(
            hidden_states,
            actual.router.expert_ids,
            actual.router.router_weights,
            QWEN3_MOE_EXPERTS,
        )
        torch.cuda.synchronize()

        self.assertIsInstance(actual, MoeRouterDispatchOutput)
        torch.testing.assert_close(
            actual.router.router_logits,
            expected_router.router_logits,
            atol=1e-2,
            rtol=2e-3,
        )
        match = router_topk_match(
            expected_router.expert_ids,
            actual.router.expert_ids,
        )
        self.assertGreaterEqual(match.set_match_rate, 0.99)
        self.assertEqual(
            actual.dispatched.router_weights.dtype,
            torch.float16,
        )

        for actual_tensor, expected_tensor in (
            (
                actual.dispatched.hidden_states,
                expected_dispatch.hidden_states,
            ),
            (
                actual.dispatched.router_weights,
                expected_dispatch.router_weights,
            ),
        ):
            torch.testing.assert_close(actual_tensor, expected_tensor)
        for actual_tensor, expected_tensor in (
            (
                actual.dispatched.expert_ids,
                expected_dispatch.expert_ids,
            ),
            (
                actual.dispatched.token_indices,
                expected_dispatch.token_indices,
            ),
            (
                actual.dispatched.route_indices,
                expected_dispatch.route_indices,
            ),
            (
                actual.dispatched.route_positions,
                expected_dispatch.route_positions,
            ),
            (
                actual.dispatched.expert_offsets,
                expected_dispatch.expert_offsets,
            ),
        ):
            torch.testing.assert_close(
                actual_tensor.to(torch.int64),
                expected_tensor,
            )

    def test_single_token(self):
        self._run_case(1, 20260902)

    def test_partial_assignment_block(self):
        self._run_case(33, 20260903)

    def test_non_gemm_tile_token_count(self):
        self._run_case(129, 20260904)


if __name__ == "__main__":
    unittest.main()
