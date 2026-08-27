import unittest
from types import SimpleNamespace

from nanovllm.engine.prefill_first_scheduler import PrefillFirstScheduler
from nanovllm.engine.scheduler_output import ModelRunnerOutput
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def make_scheduler(token_budget=128, num_blocks=16, max_num_seqs=8):
    return PrefillFirstScheduler(SimpleNamespace(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=token_budget,
        eos=0,
        num_kvcache_blocks=num_blocks,
        kvcache_block_size=256,
    ))


def runner_output(output, samples=None):
    return ModelRunnerOutput(
        step_id=output.step_id,
        sampled_token_ids={} if samples is None else samples,
        executed_request_ids=tuple(
            request.request_id for request in output.scheduled_requests
        ),
    )


class TestPrefillFirstScheduler(unittest.TestCase):

    def test_late_prefill_pauses_running_decode_for_one_step(self):
        scheduler = make_scheduler(token_budget=8)
        running = Sequence(
            [1, 2, 3],
            SamplingParams(max_tokens=3, ignore_eos=True),
        )
        scheduler.add(running)
        first = scheduler.schedule()
        scheduler.commit_step(
            first, runner_output(first, {running.seq_id: 10})
        )

        late = Sequence(
            [4, 5, 6, 7, 8],
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        scheduler.add(late)
        prefill_only = scheduler.schedule()

        self.assertEqual(
            prefill_only.num_scheduled_tokens,
            {late.seq_id: 5},
        )
        self.assertNotIn(running.seq_id, prefill_only.num_scheduled_tokens)
        scheduler.commit_step(
            prefill_only,
            runner_output(prefill_only, {late.seq_id: 11}),
        )

        decode_only = scheduler.schedule()
        self.assertEqual(
            decode_only.num_scheduled_tokens,
            {running.seq_id: 1, late.seq_id: 1},
        )

    def test_waiting_prefills_share_only_an_extend_step(self):
        scheduler = make_scheduler(token_budget=16)
        first_seq = Sequence([1, 2, 3])
        second_seq = Sequence([4, 5, 6, 7])
        scheduler.add(first_seq)
        scheduler.add(second_seq)

        output = scheduler.schedule()

        self.assertEqual(
            output.num_scheduled_tokens,
            {first_seq.seq_id: 3, second_seq.seq_id: 4},
        )
        self.assertTrue(all(
            request.num_scheduled_tokens > 1
            for request in output.scheduled_requests
        ))

    def test_prompt_larger_than_budget_is_rejected_without_mutation(self):
        scheduler = make_scheduler(token_budget=4)
        seq = Sequence([1, 2, 3, 4, 5])
        scheduler.add(seq)

        with self.assertRaisesRegex(
            RuntimeError, "does not fit the prefill-first token budget"
        ):
            scheduler.schedule()

        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(list(scheduler.waiting), [seq])
        self.assertEqual(list(scheduler.running), [])

    def test_rollback_restores_admitted_prefill(self):
        scheduler = make_scheduler(token_budget=16)
        seq = Sequence([1, 2, 3, 4])
        scheduler.add(seq)

        output = scheduler.schedule()
        scheduler.rollback_step(output.step_id)

        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(list(scheduler.waiting), [seq])
        self.assertEqual(list(scheduler.running), [])

    def test_prefix_hit_advances_frontier_inside_prefill_policy(self):
        scheduler = make_scheduler(token_budget=512, num_blocks=4)
        params = SamplingParams(max_tokens=1, ignore_eos=True)
        cached = Sequence(list(range(256)), params)
        scheduler.add(cached)
        first = scheduler.schedule()
        scheduler.commit_step(
            first, runner_output(first, {cached.seq_id: 900})
        )
        self.assertTrue(cached.is_finished)

        reused = Sequence(list(range(256)) + list(range(1000, 1010)), params)
        scheduler.add(reused)
        output = scheduler.schedule()
        request = output.scheduled_requests[0]

        self.assertEqual(request.request_id, reused.seq_id)
        self.assertEqual(request.num_computed_tokens, 256)
        self.assertEqual(request.num_scheduled_tokens, 10)
        self.assertTrue(request.needs_sampling)


if __name__ == "__main__":
    unittest.main()
