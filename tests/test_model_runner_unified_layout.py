import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.model_runner import (
    BatchDescriptor,
    ExecutionPlan,
    ModelRunner,
    build_cudagraph_batch_sizes,
    build_execution_plan,
    build_unified_input_layout,
)
from nanovllm.engine.scheduler_output import ScheduledRequest, SchedulerOutput
from nanovllm.utils.context import (
    AttentionMetadata,
    get_context,
    reset_context,
    set_context,
)


def request(
    request_id,
    computed,
    scheduled,
    token_ids,
    block_table,
    needs_sampling,
    temperature,
):
    return ScheduledRequest(
        request_id=request_id,
        num_prompt_tokens=len(token_ids),
        num_computed_tokens=computed,
        num_scheduled_tokens=scheduled,
        token_ids=tuple(token_ids),
        block_table=tuple(block_table),
        reservation_id=request_id + 100,
        needs_sampling=needs_sampling,
        temperature=temperature,
    )


class TestUnifiedInputLayout(unittest.TestCase):

    def test_reorders_by_execution_shape_and_preserves_sampling_map(self):
        decode = request(1, 4, 1, [10, 11, 12, 13, 14], [3], True, 0.1)
        extend = request(2, 2, 3, [20, 21, 22, 23, 24], [5], True, 0.2)
        chunk = request(3, 0, 2, [30, 31, 32], [7], False, 0.3)
        output = SchedulerOutput(
            step_id=9,
            scheduled_requests=(decode, extend, chunk),
            num_scheduled_tokens={1: 1, 2: 3, 3: 2},
            total_num_scheduled_tokens=6,
        )

        layout = build_unified_input_layout(output, block_size=256)

        self.assertEqual(
            tuple(req.request_id for req in layout.execution_requests),
            (2, 3, 1),
        )
        self.assertEqual(layout.num_extend_requests, 2)
        self.assertEqual(layout.input_ids, (22, 23, 24, 30, 31, 14))
        self.assertEqual(layout.positions, (2, 3, 4, 0, 1, 4))
        self.assertEqual(
            layout.slot_mapping,
            (5 * 256 + 2, 5 * 256 + 3, 5 * 256 + 4,
             7 * 256, 7 * 256 + 1, 3 * 256 + 4),
        )
        self.assertEqual(layout.cu_seqlens_q, (0, 3, 5))
        self.assertEqual(layout.cu_seqlens_k, (0, 5, 7))
        self.assertEqual(layout.single_context_lens, (5,))
        self.assertEqual(layout.extend_block_tables, ((5,), (7,)))
        self.assertEqual(layout.single_block_tables, ((3,),))
        self.assertEqual(layout.logit_token_indices, (2, 4, 5))
        self.assertEqual(layout.sample_row_indices, (0, 2))
        self.assertEqual(layout.sample_request_ids, (2, 1))
        self.assertEqual(layout.temperatures, (0.2, 0.1))

    def test_slot_mapping_crosses_physical_blocks(self):
        cross = request(
            4,
            255,
            2,
            list(range(257)),
            [8, 2],
            True,
            1.0,
        )
        output = SchedulerOutput(
            step_id=1,
            scheduled_requests=(cross,),
            num_scheduled_tokens={4: 2},
            total_num_scheduled_tokens=2,
        )
        layout = build_unified_input_layout(output, block_size=256)
        self.assertEqual(layout.slot_mapping, (8 * 256 + 255, 2 * 256))

    def test_missing_physical_block_is_rejected(self):
        broken = request(5, 256, 1, list(range(257)), [0], True, 1.0)
        output = SchedulerOutput(
            step_id=2,
            scheduled_requests=(broken,),
            num_scheduled_tokens={5: 1},
            total_num_scheduled_tokens=1,
        )
        with self.assertRaises(ValueError):
            build_unified_input_layout(output, block_size=256)


class TestExecutionDispatcher(unittest.TestCase):

    @staticmethod
    def describe(*requests):
        output = SchedulerOutput(
            step_id=1,
            scheduled_requests=tuple(requests),
            num_scheduled_tokens={
                item.request_id: item.num_scheduled_tokens
                for item in requests
            },
            total_num_scheduled_tokens=sum(
                item.num_scheduled_tokens for item in requests
            ),
        )
        return BatchDescriptor.from_layout(
            build_unified_input_layout(output, block_size=256)
        )

    def test_descriptor_derives_single_extend_and_heterogeneous_shapes(self):
        single = request(1, 1, 1, [10, 11], [1], True, 1.0)
        extend = request(2, 0, 3, [20, 21, 22], [2], True, 1.0)

        single_batch = self.describe(single)
        extend_batch = self.describe(extend)
        heterogeneous_batch = self.describe(single, extend)

        self.assertEqual(single_batch.batch_shape, "single")
        self.assertEqual(single_batch.num_single_tokens, 1)
        self.assertEqual(extend_batch.batch_shape, "extend")
        self.assertEqual(extend_batch.num_extend_tokens, 3)
        self.assertEqual(heterogeneous_batch.batch_shape, "heterogeneous")
        self.assertEqual(heterogeneous_batch.total_num_tokens, 4)
        self.assertEqual(heterogeneous_batch.num_extend_tokens, 3)
        self.assertEqual(heterogeneous_batch.num_single_tokens, 1)

    def test_pure_single_uses_smallest_available_decode_graph(self):
        batch = BatchDescriptor(
            "single", 3, 3, 0, 3, 0, 3, 1
        )

        plan = build_execution_plan(batch, False, (1, 2, 4, 8))
        metrics = plan.to_metrics(batch)

        self.assertEqual(plan.execution_mode, "cuda_graph")
        self.assertEqual(plan.decision_reason, ExecutionPlan.DECODE_GRAPH)
        self.assertEqual(plan.graph_batch_size, 4)
        self.assertEqual(metrics.graph_replay_decode_tokens, 3)
        self.assertEqual(metrics.eager_decode_tokens, 0)
        self.assertIsNone(metrics.fallback_reason)

    def test_enforce_eager_overrides_decode_graph(self):
        batch = BatchDescriptor(
            "single", 2, 2, 0, 2, 0, 2, 1
        )

        plan = build_execution_plan(batch, True, (1, 2, 4))
        metrics = plan.to_metrics(batch)

        self.assertEqual(plan.execution_mode, "eager")
        self.assertEqual(plan.decision_reason, ExecutionPlan.EAGER_ENFORCED)
        self.assertEqual(metrics.eager_decode_tokens, 2)
        self.assertEqual(metrics.fallback_reason, "eager_enforced")

    def test_extend_and_heterogeneous_batches_remain_single_eager_forward(self):
        for batch in (
            BatchDescriptor("extend", 1, 8, 1, 0, 8, 0, 8),
            BatchDescriptor("heterogeneous", 3, 10, 1, 2, 8, 2, 8),
        ):
            with self.subTest(batch_shape=batch.batch_shape):
                plan = build_execution_plan(batch, False, (1, 2, 4))
                metrics = plan.to_metrics(batch)
                self.assertEqual(plan.execution_mode, "eager")
                self.assertEqual(
                    plan.decision_reason, ExecutionPlan.EAGER_EXTEND
                )
                self.assertEqual(metrics.model_forward_count, 1)
                self.assertEqual(
                    metrics.eager_decode_tokens, batch.num_single_tokens
                )
                self.assertEqual(
                    metrics.eager_extend_tokens, batch.num_extend_tokens
                )

    def test_opt_in_heterogeneous_split_uses_decode_graph(self):
        batch = BatchDescriptor(
            "heterogeneous", 4, 11, 1, 3, 8, 3, 8
        )

        plan = build_execution_plan(
            batch,
            False,
            (1, 2, 4),
            execution_policy="split_graph_eager",
        )
        metrics = plan.to_metrics(batch)

        self.assertEqual(plan.execution_mode, "split")
        self.assertEqual(
            plan.decision_reason, ExecutionPlan.SPLIT_GRAPH_EAGER
        )
        self.assertEqual(plan.graph_batch_size, 4)
        self.assertEqual(metrics.model_forward_count, 2)
        self.assertEqual(metrics.graph_replay_decode_tokens, 3)
        self.assertEqual(metrics.eager_decode_tokens, 0)
        self.assertEqual(metrics.eager_extend_tokens, 8)
        self.assertIsNone(metrics.fallback_reason)

    def test_split_falls_back_when_decode_graph_is_unavailable(self):
        batch = BatchDescriptor(
            "heterogeneous", 6, 13, 1, 5, 8, 5, 8
        )

        plan = build_execution_plan(
            batch,
            False,
            (1, 2, 4),
            execution_policy="split_graph_eager",
        )
        metrics = plan.to_metrics(batch)

        self.assertEqual(plan.execution_mode, "eager")
        self.assertEqual(
            plan.decision_reason,
            ExecutionPlan.EAGER_GRAPH_UNAVAILABLE,
        )
        self.assertEqual(metrics.model_forward_count, 1)
        self.assertEqual(metrics.graph_replay_decode_tokens, 0)
        self.assertEqual(metrics.eager_decode_tokens, 5)
        self.assertEqual(metrics.eager_extend_tokens, 8)
        self.assertEqual(
            metrics.fallback_reason, "eager_graph_unavailable"
        )

    def test_missing_decode_graph_falls_back_with_explicit_reason(self):
        batch = BatchDescriptor(
            "single", 5, 5, 0, 5, 0, 5, 1
        )

        plan = build_execution_plan(batch, False, (1, 2, 4))
        metrics = plan.to_metrics(batch)

        self.assertEqual(plan.execution_mode, "eager")
        self.assertEqual(
            plan.decision_reason,
            ExecutionPlan.EAGER_GRAPH_UNAVAILABLE,
        )
        self.assertEqual(
            metrics.fallback_reason, "eager_graph_unavailable"
        )
        self.assertEqual(metrics.eager_decode_tokens, 5)

    def test_capture_batch_sizes_do_not_exceed_backing_buffers(self):
        self.assertEqual(build_cudagraph_batch_sizes(1), (1,))
        self.assertEqual(build_cudagraph_batch_sizes(4), (1, 2, 4))
        self.assertEqual(
            build_cudagraph_batch_sizes(20),
            (1, 2, 4, 8, 16),
        )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            build_cudagraph_batch_sizes(0)


class TestSplitModelExecution(unittest.TestCase):
    def tearDown(self):
        reset_context()

    def test_split_uses_disjoint_contexts_and_restores_full_context(self):
        runner = ModelRunner.__new__(ModelRunner)
        calls = []

        def execute(input_ids, positions, plan):
            context = get_context()
            calls.append((
                input_ids.clone(),
                positions.clone(),
                plan,
                context,
            ))
            if plan.execution_mode == "eager":
                return torch.tensor([[1.0, 2.0]])
            return torch.tensor([[3.0, 4.0]])

        runner._execute_model = Mock(side_effect=execute)
        full_context = AttentionMetadata(
            slot_mapping=torch.tensor([10, 11, 12, 20]),
            num_extend_tokens=3,
            extend_cu_seqlens_q=torch.tensor([0, 3]),
            extend_cu_seqlens_k=torch.tensor([0, 3]),
            max_extend_seqlen_q=3,
            max_extend_seqlen_k=3,
            extend_block_tables=torch.tensor([[1]]),
            single_context_lens=torch.tensor([5]),
            single_block_tables=torch.tensor([[2]]),
            logit_indices=torch.tensor([2, 3]),
        )
        set_context(full_context)
        batch = BatchDescriptor(
            "heterogeneous", 2, 4, 1, 1, 3, 1, 3
        )
        plan = ExecutionPlan(
            "split",
            ExecutionPlan.SPLIT_GRAPH_EAGER,
            graph_batch_size=1,
        )

        actual = runner._run_split_model(
            torch.tensor([1, 2, 3, 4]),
            torch.tensor([0, 1, 2, 4]),
            batch,
            plan,
        )

        torch.testing.assert_close(
            actual, torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        )
        self.assertEqual(len(calls), 2)
        extend_ids, _, extend_plan, extend_context = calls[0]
        single_ids, _, single_plan, single_context = calls[1]
        self.assertEqual(extend_ids.tolist(), [1, 2, 3])
        self.assertEqual(extend_plan.execution_mode, "eager")
        self.assertTrue(extend_context.has_extend)
        self.assertFalse(extend_context.has_single)
        self.assertEqual(extend_context.logit_indices.tolist(), [2])
        self.assertEqual(single_ids.tolist(), [4])
        self.assertEqual(single_plan.execution_mode, "cuda_graph")
        self.assertFalse(single_context.has_extend)
        self.assertTrue(single_context.has_single)
        self.assertIsNone(single_context.logit_indices)
        self.assertIs(get_context(), full_context)


class TestModelRunnerWarmup(unittest.TestCase):
    def tearDown(self):
        reset_context()

    @patch("torch.cuda.reset_peak_memory_stats")
    @patch("torch.cuda.empty_cache")
    def test_warmup_uses_extend_metadata_without_sequences(
        self,
        _empty_cache,
        _reset_peak_memory_stats,
    ):
        runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(
            max_num_batched_tokens=8,
            max_model_len=4,
            max_num_seqs=3,
        )
        runner.rank = 0
        captured = {}

        def run_model(input_ids, positions, descriptor):
            context = get_context()
            captured["descriptor"] = descriptor
            captured["input_ids"] = input_ids.clone()
            captured["positions"] = positions.clone()
            captured["cu_seqlens"] = (
                context.extend_cu_seqlens_q.clone()
            )
            captured["slot_mapping"] = context.slot_mapping.clone()
            return torch.zeros((2, 5))

        runner.run_model = Mock(side_effect=run_model)
        runner.sampler = Mock(return_value=torch.tensor([1, 2]))

        runner.warmup_model()

        self.assertEqual(tuple(captured["input_ids"].shape), (8,))
        self.assertEqual(captured["descriptor"].batch_shape, "extend")
        self.assertEqual(captured["positions"].tolist(), [0, 1, 2, 3] * 2)
        self.assertEqual(captured["cu_seqlens"].tolist(), [0, 4, 8])
        self.assertEqual(captured["slot_mapping"].tolist(), [-1] * 8)
        runner.sampler.assert_called_once()
        self.assertFalse(get_context().has_extend)
        self.assertFalse(get_context().has_single)


class TestModelRunnerLogitSelection(unittest.TestCase):
    def tearDown(self):
        reset_context()

    def test_run_model_selects_one_hidden_state_per_request(self):
        runner = ModelRunner.__new__(ModelRunner)
        runner.enforce_eager = True
        runner.execution_policy = "single_forward"
        hidden_states = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        runner.model = Mock()
        runner.model.return_value = hidden_states
        runner.model.compute_logits.side_effect = lambda hidden: hidden
        set_context(
            AttentionMetadata(
                num_extend_tokens=3,
                logit_indices=torch.tensor([2, 4]),
            )
        )

        actual = runner.run_model(
            torch.arange(5),
            torch.arange(5),
            BatchDescriptor(
                batch_shape="extend",
                num_requests=1,
                total_num_tokens=5,
                num_extend_requests=1,
                num_single_requests=0,
                num_extend_tokens=5,
                num_single_tokens=0,
                max_query_len=5,
            ),
        )

        torch.testing.assert_close(actual, hidden_states[[2, 4]])
        self.assertEqual(
            runner.last_execution_metrics.decision_reason,
            ExecutionPlan.EAGER_ENFORCED,
        )


if __name__ == "__main__":
    unittest.main()
