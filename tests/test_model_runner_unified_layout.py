import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.model_runner import (
    ModelRunner,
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

        def run_model(input_ids, positions):
            context = get_context()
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
        )

        torch.testing.assert_close(actual, hidden_states[[2, 4]])


if __name__ == "__main__":
    unittest.main()
