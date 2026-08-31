import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from kernels.moe import (
    QWEN3_MOE_EXPERTS,
    QWEN3_MOE_HIDDEN_SIZE,
    QWEN3_MOE_INTERMEDIATE_SIZE,
    cutlass_grouped_w4a16,
    cutlass_grouped_w4a16_dense,
    cutlass_grouped_w4a16_indexed,
    cutlass_grouped_w4a16_down,
    cutlass_grouped_w4a16_expert,
    cutlass_grouped_w4a16_gate_up_swiglu,
    cutlass_moe_dispatch,
    cutlass_moe_indexed_dispatch,
    cutlass_moe_swiglu,
    generate_qwen3_moe_workload,
    grouped_w4a16_expert_reference,
    grouped_w4a16_reference,
)
from kernels.moe.cutlass_grouped_w4a16_loader import dense_w4a16_split_count
from kernels.quant_gemm import dequantize_gptq_reference


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled grouped CuTe W4A16 kernel are required",
)
class CutlassGroupedW4A16Test(unittest.TestCase):
    def tearDown(self):
        torch.cuda.empty_cache()

    def _make_weights(
        self,
        seed: int,
        input_size: int = QWEN3_MOE_HIDDEN_SIZE,
        output_size: int = QWEN3_MOE_INTERMEDIATE_SIZE,
    ):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        experts = QWEN3_MOE_EXPERTS
        groups = input_size // 128
        qweight = torch.randint(
            0,
            2**31 - 1,
            (experts, input_size // 8, output_size),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        qzeros = torch.randint(
            0,
            2**31 - 1,
            (experts, groups, output_size // 8),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        scales = torch.rand(
            (experts, groups, output_size),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        scales.mul_(0.02)
        group_ids = (
            torch.arange(input_size, dtype=torch.int32, device="cuda") // 128
        )
        g_idx = group_ids.expand(experts, -1).contiguous()
        return qweight, qzeros, scales, g_idx

    def test_large_assignment_batch_uses_64_row_tile(self):
        qweight, qzeros, scales, g_idx = self._make_weights(20260917)
        counts = torch.zeros(QWEN3_MOE_EXPERTS, dtype=torch.int32)
        counts[3] = 65
        counts[7] = 2035
        expert_offsets = torch.zeros(
            QWEN3_MOE_EXPERTS + 1,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[1:] = counts.cumsum(0).cuda()
        # 2100 rows total crosses the decode cutoff (2048 assignments) and
        # therefore exercises the 64-row tile variant of the kernel.
        hidden_states = torch.randn(
            (2100, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(20260918),
        )
        hidden_states.mul_(0.25)

        expected = grouped_w4a16_reference(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        actual = cutlass_grouped_w4a16(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        torch.cuda.synchronize()
        error = (actual - expected).abs()
        print(
            "grouped_w4a16 above-cutoff batch (64-row tile): "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_sparse_experts_and_partial_row_tile_match_reference(self):
        qweight, qzeros, scales, g_idx = self._make_weights(20260818)
        counts = torch.zeros(QWEN3_MOE_EXPERTS, dtype=torch.int32)
        counts[3] = 65
        counts[100] = 3
        expert_offsets = torch.zeros(
            QWEN3_MOE_EXPERTS + 1,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[1:] = counts.cumsum(0).cuda()
        hidden_states = torch.randn(
            (68, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(20260819),
        )

        expected = grouped_w4a16_reference(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        actual = cutlass_grouped_w4a16(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        torch.cuda.synchronize()
        error = (actual - expected).abs()
        print(
            "grouped_w4a16 sparse experts with M_e=65: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

        noncanonical_g_idx = g_idx.clone()
        noncanonical_g_idx[3, 0] = 1
        with self.assertRaisesRegex(ValueError, "desc_act=false"):
            cutlass_grouped_w4a16(
                hidden_states,
                qweight,
                qzeros,
                scales,
                noncanonical_g_idx,
                expert_offsets,
            )

    def test_indexed_dispatch_matches_materialized_gate_projection(self):
        qweight, qzeros, scales, g_idx = self._make_weights(20260906)
        for case_index, num_tokens in enumerate((1, 33, 129)):
            workload = generate_qwen3_moe_workload(
                num_tokens,
                routing_distribution=(
                    "uniform" if case_index != 1 else "skewed"
                ),
                seed=20260907 + case_index,
                dtype=torch.float16,
                device="cuda",
            )
            materialized = cutlass_moe_dispatch(
                workload.hidden_states,
                workload.expert_ids,
                workload.router_weights,
            )
            indexed = cutlass_moe_indexed_dispatch(
                workload.expert_ids,
                workload.router_weights,
            )
            torch.cuda.synchronize()

            for actual, expected in (
                (indexed.expert_ids, materialized.expert_ids),
                (indexed.token_indices, materialized.token_indices),
                (indexed.route_indices, materialized.route_indices),
                (indexed.route_positions, materialized.route_positions),
                (indexed.router_weights, materialized.router_weights),
                (indexed.expert_offsets, materialized.expert_offsets),
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

            materialized_output = cutlass_grouped_w4a16(
                materialized.hidden_states,
                qweight,
                qzeros,
                scales,
                g_idx,
                materialized.expert_offsets,
            )
            indexed_output = cutlass_grouped_w4a16_indexed(
                workload.hidden_states,
                indexed.token_indices,
                qweight,
                qzeros,
                scales,
                g_idx,
                indexed.expert_offsets,
            )
            torch.cuda.synchronize()
            error = (indexed_output - materialized_output).abs()
            print(
                f"indexed grouped W4A16 T={num_tokens}: "
                f"max_error={error.max().item():.6f}, "
                f"mean_error={error.mean().item():.6f}"
            )
            torch.testing.assert_close(
                indexed_output,
                materialized_output,
                atol=0,
                rtol=0,
            )


    def test_cuda_graph_capture_and_replay(self):
        qweight, qzeros, scales, g_idx = self._make_weights(20260820)
        expert_offsets = torch.full(
            (QWEN3_MOE_EXPERTS + 1,),
            8,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[0] = 0
        hidden_states = torch.randn(
            (8, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        expected = cutlass_grouped_w4a16(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = cutlass_grouped_w4a16(
                hidden_states,
                qweight,
                qzeros,
                scales,
                g_idx,
                expert_offsets,
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


    def test_down_projection_matches_reference(self):
        input_size = QWEN3_MOE_INTERMEDIATE_SIZE
        output_size = QWEN3_MOE_HIDDEN_SIZE
        qweight, qzeros, scales, g_idx = self._make_weights(
            20260821,
            input_size=input_size,
            output_size=output_size,
        )
        counts = torch.zeros(QWEN3_MOE_EXPERTS, dtype=torch.int32)
        counts[3] = 65
        counts[100] = 3
        expert_offsets = torch.zeros(
            QWEN3_MOE_EXPERTS + 1,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[1:] = counts.cumsum(0).cuda()
        hidden_states = torch.randn(
            (68, input_size),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(20260822),
        )

        expected = grouped_w4a16_reference(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        actual = cutlass_grouped_w4a16_down(
            hidden_states,
            qweight,
            qzeros,
            scales,
            g_idx,
            expert_offsets,
        )
        torch.cuda.synchronize()
        self.assertEqual(actual.shape, (68, output_size))
        self.assertEqual(actual.dtype, torch.float16)
        actual = actual.float()
        expected = expected.to(torch.float16).float()
        error = (actual - expected).abs()
        print(
            "grouped_w4a16 down sparse experts with M_e=65: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_fused_gate_up_swiglu_matches_unfused_boundary_case(self):
        gate_weights = self._make_weights(20260914)
        up_weights = self._make_weights(20260915)
        counts = torch.zeros(QWEN3_MOE_EXPERTS, dtype=torch.int32)
        counts[3] = 65
        counts[100] = 3
        expert_offsets = torch.zeros(
            QWEN3_MOE_EXPERTS + 1,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[1:] = counts.cumsum(0).cuda()
        hidden_states = torch.randn(
            (68, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(20260916),
        )
        hidden_states.mul_(0.25)

        gate = cutlass_grouped_w4a16(
            hidden_states,
            *gate_weights,
            expert_offsets,
        )
        up = cutlass_grouped_w4a16(
            hidden_states,
            *up_weights,
            expert_offsets,
        )
        expected = cutlass_moe_swiglu(gate, up)
        actual = cutlass_grouped_w4a16_gate_up_swiglu(
            hidden_states,
            gate_weights,
            up_weights,
            expert_offsets,
        )
        torch.cuda.synchronize()
        error = (actual.float() - expected.float()).abs()
        print(
            "fused gate/up SwiGLU sparse experts with M_e=65: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-3,
            atol=2e-3,
        )

    def test_full_expert_compute_matches_reference(self):
        gate_weights = self._make_weights(20260824)
        up_weights = self._make_weights(20260825)
        down_weights = self._make_weights(
            20260826,
            input_size=QWEN3_MOE_INTERMEDIATE_SIZE,
            output_size=QWEN3_MOE_HIDDEN_SIZE,
        )
        counts = torch.zeros(QWEN3_MOE_EXPERTS, dtype=torch.int32)
        counts[3] = 8
        counts[100] = 3
        expert_offsets = torch.zeros(
            QWEN3_MOE_EXPERTS + 1,
            dtype=torch.int32,
            device="cuda",
        )
        expert_offsets[1:] = counts.cumsum(0).cuda()
        hidden_states = torch.randn(
            (11, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(20260827),
        )
        hidden_states.mul_(0.25)

        expected = grouped_w4a16_expert_reference(
            hidden_states,
            gate_weights,
            up_weights,
            down_weights,
            expert_offsets,
        )
        actual = cutlass_grouped_w4a16_expert(
            hidden_states,
            gate_weights,
            up_weights,
            down_weights,
            expert_offsets,
        )
        torch.cuda.synchronize()
        self.assertEqual(
            actual.shape,
            (11, QWEN3_MOE_HIDDEN_SIZE),
        )
        self.assertEqual(actual.dtype, torch.float16)
        actual = actual.float()
        expected = expected.to(torch.float16).float()
        error = (actual - expected).abs()
        print(
            "grouped_w4a16 full expert compute: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-2,
            atol=2e-2,
        )

    def test_swiglu_matches_torch_and_returns_float16(self):
        generator = torch.Generator(device="cuda").manual_seed(20260823)
        gate = torch.randn(
            (65, QWEN3_MOE_INTERMEDIATE_SIZE),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        )
        up = torch.randn(
            gate.shape,
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        )

        expected = (F.silu(gate) * up).to(torch.float16)
        actual = cutlass_moe_swiglu(gate, up)
        torch.cuda.synchronize()
        error = (actual.float() - expected.float()).abs()
        print(
            "moe_swiglu FP32-to-FP16: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        self.assertEqual(actual.shape, gate.shape)
        self.assertEqual(actual.dtype, torch.float16)
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-3,
            atol=2e-3,
        )

        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_moe_swiglu(
                torch.zeros((1, QWEN3_MOE_INTERMEDIATE_SIZE)),
                torch.zeros((1, QWEN3_MOE_INTERMEDIATE_SIZE)),
            )

    def test_cpu_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            cutlass_grouped_w4a16(
                torch.zeros((1, 1), dtype=torch.float16),
                torch.zeros((1, 1, 1), dtype=torch.int32),
                torch.zeros((1, 1, 1), dtype=torch.int32),
                torch.ones((1, 1, 1), dtype=torch.float16),
                torch.zeros((1, 1), dtype=torch.int32),
                torch.tensor([0, 1], dtype=torch.int32),
            )

    def test_wrong_expert_count_is_rejected(self):
        hidden_states = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        qweight = torch.zeros(
            (1, QWEN3_MOE_HIDDEN_SIZE // 8, QWEN3_MOE_INTERMEDIATE_SIZE),
            dtype=torch.int32,
            device="cuda",
        )
        groups = QWEN3_MOE_HIDDEN_SIZE // 128
        qzeros = torch.zeros(
            (1, groups, QWEN3_MOE_INTERMEDIATE_SIZE // 8),
            dtype=torch.int32,
            device="cuda",
        )
        scales = torch.ones(
            (1, groups, QWEN3_MOE_INTERMEDIATE_SIZE),
            dtype=torch.float16,
            device="cuda",
        )
        g_idx = torch.arange(
            QWEN3_MOE_HIDDEN_SIZE, dtype=torch.int32, device="cuda"
        ).div_(128, rounding_mode="floor").unsqueeze(0)
        expert_offsets = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        with self.assertRaisesRegex(ValueError, "requires 128 experts"):
            cutlass_grouped_w4a16(
                hidden_states,
                qweight,
                qzeros,
                scales,
                g_idx,
                expert_offsets,
            )


@unittest.skipUnless(
    torch.cuda.is_available(),
    "CUDA and the compiled grouped CuTe W4A16 kernel are required",
)
class CutlassGroupedW4A16DenseTest(unittest.TestCase):
    """Dense (single-expert) attention projections on the grouped kernel."""

    def tearDown(self):
        torch.cuda.empty_cache()

    def _make_dense_weights(self, seed, input_size, output_size):
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        groups = input_size // 128
        qweight = torch.randint(
            0,
            2**31 - 1,
            (input_size // 8, output_size),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        qzeros = torch.randint(
            0,
            2**31 - 1,
            (groups, output_size // 8),
            dtype=torch.int32,
            device="cuda",
            generator=generator,
        )
        scales = torch.rand(
            (groups, output_size),
            dtype=torch.float16,
            device="cuda",
            generator=generator,
        )
        scales.mul_(0.02)
        g_idx = (
            torch.arange(input_size, dtype=torch.int32, device="cuda")
            // 128
        )
        return qweight, qzeros, scales, g_idx

    def _assert_dense_matches_reference(
        self, seed, input_size, output_size, m
    ):
        qweight, qzeros, scales, g_idx = self._make_dense_weights(
            seed, input_size, output_size
        )
        generator = torch.Generator(device="cuda").manual_seed(seed + 1)
        hidden_states = torch.randn(
            (m, input_size), dtype=torch.float16, device="cuda",
            generator=generator,
        )
        hidden_states.mul_(0.25)

        weight = dequantize_gptq_reference(
            qweight, qzeros, scales, g_idx
        )
        expected = hidden_states.float() @ weight.float()
        actual = cutlass_grouped_w4a16_dense(
            hidden_states, qweight, qzeros, scales, g_idx
        )
        torch.cuda.synchronize()
        self.assertEqual(actual.dtype, torch.float16)
        # Compare against the fp16-rounded expectation: the epilogue stores
        # round-to-nearest halves, exactly like expected.to(float16).
        actual = actual.float()
        expected = expected.to(torch.float16).float()
        error = (actual - expected).abs()
        print(
            f"dense grouped W4A16 K={input_size} N={output_size} M={m}: "
            f"max_error={error.max().item():.6f}, "
            f"mean_error={error.mean().item():.6f}"
        )
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_q_proj_decode_and_prefill(self):
        self._assert_dense_matches_reference(20260920, 2048, 4096, 1)
        self._assert_dense_matches_reference(20260921, 2048, 4096, 4)
        self._assert_dense_matches_reference(20260922, 2048, 4096, 512)

    def test_kv_proj_partial_n_tiles(self):
        self._assert_dense_matches_reference(20260923, 2048, 512, 4)
        self._assert_dense_matches_reference(20260924, 2048, 512, 128)

    def test_o_proj_long_k(self):
        self._assert_dense_matches_reference(20260925, 4096, 2048, 4)
        self._assert_dense_matches_reference(20260926, 4096, 2048, 300)

    def test_above_cutoff_batch_uses_64_row_tile(self):
        # 2049 rows crosses the decode cutoff and exercises the 64-row tile.
        self._assert_dense_matches_reference(20260927, 2048, 4096, 2049)

    def _assert_split_matches_reference(
        self, seed, input_size, output_size, m, splits
    ):
        environment = {"CUTLASS_GROUPED_W4A16_DENSE_SPLITS": str(splits)}
        with patch.dict(os.environ, environment):
            self._assert_dense_matches_reference(
                seed, input_size, output_size, m
            )

    def test_split_k_matches_reference(self):
        for splits in (2, 8):
            self._assert_split_matches_reference(
                20260930 + splits, 2048, 4096, 4, splits
            )
            self._assert_split_matches_reference(
                20260940 + splits, 2048, 512, 4, splits
            )
            self._assert_split_matches_reference(
                20260950 + splits, 4096, 2048, 4, splits
            )

    def test_split_k_is_deterministic(self):
        with patch.dict(
            os.environ, {"CUTLASS_GROUPED_W4A16_DENSE_SPLITS": "8"}
        ):
            qweight, qzeros, scales, g_idx = self._make_dense_weights(
                20260960, 2048, 4096
            )
            hidden_states = torch.randn(
                (4, 2048), dtype=torch.float16, device="cuda"
            )
            first = cutlass_grouped_w4a16_dense(
                hidden_states, qweight, qzeros, scales, g_idx
            )
            second = cutlass_grouped_w4a16_dense(
                hidden_states, qweight, qzeros, scales, g_idx
            )
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(first, second),
                "split-K reduction must be bit-deterministic",
            )

    def test_unsupported_shape_is_rejected(self):
        qweight, qzeros, scales, g_idx = self._make_dense_weights(
            20260928, 2048, 768
        )
        hidden_states = torch.randn(
            (4, 2048), dtype=torch.float16, device="cuda"
        )
        with self.assertRaisesRegex(ValueError, "attention projections"):
            cutlass_grouped_w4a16_dense(
                hidden_states, qweight, qzeros, scales, g_idx
            )

    def test_non_canonical_g_idx_is_rejected(self):
        qweight, qzeros, scales, g_idx = self._make_dense_weights(
            20260929, 2048, 4096
        )
        g_idx = g_idx.clone()
        g_idx[0] = 1
        hidden_states = torch.randn(
            (4, 2048), dtype=torch.float16, device="cuda"
        )
        with self.assertRaisesRegex(ValueError, "canonical g_idx"):
            cutlass_grouped_w4a16_dense(
                hidden_states, qweight, qzeros, scales, g_idx
            )


class DenseW4A16SplitPolicyTest(unittest.TestCase):
    """Host-side split policy; no CUDA required."""
    def test_decode_shapes_split_to_fill_the_sms(self):
        # q: 32 column tiles -> x4; kv: 4 -> x8; o: 16 -> x8.
        self.assertEqual(dense_w4a16_split_count(4, 2048, 4096), 4)
        self.assertEqual(dense_w4a16_split_count(4, 2048, 512), 8)
        self.assertEqual(dense_w4a16_split_count(4, 4096, 2048), 8)

    def test_large_batches_do_not_split(self):
        self.assertEqual(dense_w4a16_split_count(512, 2048, 4096), 1)
        self.assertEqual(dense_w4a16_split_count(512, 4096, 2048), 1)

    def test_environment_override_beats_the_policy(self):
        with patch.dict(
            os.environ, {"CUTLASS_GROUPED_W4A16_DENSE_SPLITS": "2"}
        ):
            self.assertEqual(dense_w4a16_split_count(512, 2048, 4096), 2)
        with patch.dict(
            os.environ, {"CUTLASS_GROUPED_W4A16_DENSE_SPLITS": "1"}
        ):
            self.assertEqual(dense_w4a16_split_count(4, 2048, 512), 1)

    def test_negative_override_is_rejected(self):
        with patch.dict(
            os.environ, {"CUTLASS_GROUPED_W4A16_DENSE_SPLITS": "-1"}
        ):
            with self.assertRaisesRegex(ValueError, "must be >= 0"):
                dense_w4a16_split_count(4, 2048, 512)


if __name__ == "__main__":
    unittest.main()
