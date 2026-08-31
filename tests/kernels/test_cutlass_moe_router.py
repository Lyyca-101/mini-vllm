import os
import unittest
from unittest.mock import patch

import torch

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_TOP_K,
    cutlass_moe_router,
    moe_router_reference,
    router_topk_match,
)
from kernels.moe.cutlass_moe_router_loader import (
    _launch_cutlass_moe_router_topk,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class CutlassMoeRouterTest(unittest.TestCase):
    def _make_inputs(self, num_tokens: int, seed: int):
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
        return hidden_states, router_weight

    def test_matches_reference_across_token_boundaries(self):
        for case_index, num_tokens in enumerate((1, 17, 129, 512)):
            with self.subTest(num_tokens=num_tokens):
                hidden_states, router_weight = self._make_inputs(
                    num_tokens,
                    20260821 + case_index,
                )
                expected = moe_router_reference(
                    hidden_states,
                    router_weight,
                )
                actual = cutlass_moe_router(
                    hidden_states,
                    router_weight,
                )
                torch.cuda.synchronize()

                self.assertEqual(
                    tuple(actual.router_logits.shape),
                    (num_tokens, QWEN3_MOE_EXPERTS),
                )
                self.assertEqual(
                    tuple(actual.router_weights.shape),
                    (num_tokens, QWEN3_MOE_TOP_K),
                )
                self.assertEqual(
                    tuple(actual.expert_ids.shape),
                    (num_tokens, QWEN3_MOE_TOP_K),
                )
                self.assertEqual(actual.router_logits.dtype, torch.float16)
                self.assertEqual(actual.router_weights.dtype, torch.float16)
                self.assertEqual(actual.expert_ids.dtype, torch.int32)
                torch.testing.assert_close(
                    actual.router_logits,
                    expected.router_logits,
                    atol=1e-2,
                    rtol=2e-3,
                )

                probabilities = torch.softmax(
                    actual.router_logits,
                    dtype=torch.float32,
                    dim=-1,
                )
                route_oracle_ids = torch.argsort(
                    probabilities,
                    dim=-1,
                    descending=True,
                    stable=True,
                )[:, :QWEN3_MOE_TOP_K]
                route_oracle_weights = probabilities.gather(
                    1,
                    route_oracle_ids,
                )
                route_oracle_weights /= route_oracle_weights.sum(
                    dim=-1,
                    keepdim=True,
                )
                route_oracle_weights = route_oracle_weights.to(torch.float16)
                self.assertTrue(
                    torch.equal(
                        actual.expert_ids,
                        route_oracle_ids.to(torch.int32),
                    )
                )
                torch.testing.assert_close(
                    actual.router_weights,
                    route_oracle_weights,
                    atol=1e-3,
                    rtol=1e-3,
                )
                torch.testing.assert_close(
                    actual.router_weights.float().sum(dim=1),
                    torch.ones(
                        num_tokens,
                        dtype=torch.float32,
                        device="cuda",
                    ),
                    atol=5e-4,
                    rtol=0,
                )

                end_to_end_match = router_topk_match(
                    expected.expert_ids,
                    actual.expert_ids,
                )
                self.assertGreaterEqual(
                    end_to_end_match.set_match_rate,
                    0.99,
                )

    def test_equal_logits_use_lowest_expert_ids(self):
        logits = torch.zeros(
            (3, QWEN3_MOE_EXPERTS),
            dtype=torch.float16,
            device="cuda",
        )
        weights, expert_ids = _launch_cutlass_moe_router_topk(logits)
        torch.cuda.synchronize()
        expected_ids = torch.arange(
            QWEN3_MOE_TOP_K,
            dtype=torch.int32,
            device="cuda",
        ).expand(3, -1)
        expected_weights = torch.full(
            (3, QWEN3_MOE_TOP_K),
            1.0 / QWEN3_MOE_TOP_K,
            dtype=torch.float16,
            device="cuda",
        )
        self.assertTrue(torch.equal(expert_ids, expected_ids))
        torch.testing.assert_close(weights, expected_weights)

    def test_topk_repeated_launches_are_deterministic(self):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(20260901)
        logits = torch.randn(
            (1024, QWEN3_MOE_EXPERTS),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        expected_weights, expected_ids = (
            _launch_cutlass_moe_router_topk(logits)
        )
        torch.cuda.synchronize()

        for _ in range(10):
            actual_weights, actual_ids = (
                _launch_cutlass_moe_router_topk(logits)
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(actual_ids, expected_ids))
            self.assertTrue(
                torch.equal(actual_weights, expected_weights)
            )

    def test_public_api_rejects_cpu_inputs(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
        )
        router_weight = torch.zeros(
            (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
        )
        with self.assertRaisesRegex(ValueError, "CUDA tensors"):
            cutlass_moe_router(hidden_states, router_weight)

    def test_public_api_rejects_bfloat16(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        )
        router_weight = torch.zeros(
            (QWEN3_MOE_EXPERTS, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
        )
        with self.assertRaisesRegex(TypeError, "float16"):
            cutlass_moe_router(hidden_states, router_weight)

    def test_split_path_matches_cutlass_path(self):
        # Same weights/inputs through the decode split kernel and the CUTLASS
        # device GEMM: logits agree at fp16 rounding and routing is identical.
        hidden_states, router_weight = self._make_inputs(4, 20260930)
        with patch.dict(
            os.environ, {"CUTLASS_MOE_ROUTER_SPLIT_MAX_T": "0"}
        ):
            cutlass_result = cutlass_moe_router(
                hidden_states, router_weight
            )
        split_result = cutlass_moe_router(hidden_states, router_weight)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            split_result.router_logits,
            cutlass_result.router_logits,
            atol=1e-2,
            rtol=2e-3,
        )
        self.assertTrue(
            torch.equal(
                split_result.expert_ids, cutlass_result.expert_ids
            ),
            "split-path routing must match the CUTLASS path",
        )

    def test_split_path_is_deterministic(self):
        hidden_states, router_weight = self._make_inputs(4, 20260931)
        first = cutlass_moe_router(hidden_states, router_weight)
        second = cutlass_moe_router(hidden_states, router_weight)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(first.router_logits, second.router_logits)
        )
        self.assertTrue(
            torch.equal(first.expert_ids, second.expert_ids)
        )


if __name__ == "__main__":
    unittest.main()
