import unittest
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.scheduler_output import ModelRunnerOutput
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def make_scheduler(token_budget=128, num_blocks=16):
    return Scheduler(SimpleNamespace(
        max_num_seqs=8,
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


class TestUnifiedScheduler(unittest.TestCase):

    def test_long_prompt_progresses_as_computed_to_target_chunks(self):
        scheduler = make_scheduler(token_budget=128)
        seq = Sequence(
            list(range(300)),
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        scheduler.add(seq)

        first = scheduler.schedule()
        self.assertEqual(first.num_scheduled_tokens, {seq.seq_id: 128})
        self.assertFalse(first.scheduled_requests[0].needs_sampling)
        scheduler.commit_step(first, runner_output(first))
        self.assertEqual(seq.num_computed_tokens, 128)

        second = scheduler.schedule()
        self.assertEqual(second.num_scheduled_tokens[seq.seq_id], 128)
        scheduler.commit_step(second, runner_output(second))
        self.assertEqual(seq.num_computed_tokens, 256)

        third = scheduler.schedule()
        self.assertEqual(third.num_scheduled_tokens[seq.seq_id], 44)
        self.assertTrue(third.scheduled_requests[0].needs_sampling)
        scheduler.commit_step(
            third, runner_output(third, {seq.seq_id: 900})
        )
        self.assertEqual(seq.num_computed_tokens, 300)
        self.assertEqual(seq.num_pending_tokens, 1)

        fourth = scheduler.schedule()
        self.assertEqual(fourth.num_scheduled_tokens[seq.seq_id], 1)
        scheduler.commit_step(
            fourth, runner_output(fourth, {seq.seq_id: 901})
        )
        self.assertTrue(seq.is_finished)

    def test_running_and_new_request_share_one_untyped_allocation(self):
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
        heterogeneous = scheduler.schedule()

        self.assertEqual(
            heterogeneous.num_scheduled_tokens,
            {running.seq_id: 1, late.seq_id: 5},
        )
        self.assertEqual(heterogeneous.total_num_scheduled_tokens, 6)
        self.assertEqual(
            tuple(
                request.request_id
                for request in heterogeneous.scheduled_requests
            ),
            (running.seq_id, late.seq_id),
        )
        scheduler.commit_step(
            heterogeneous,
            runner_output(
                heterogeneous, {running.seq_id: 11, late.seq_id: 12}
            ),
        )

    def test_rollback_restores_new_admission_to_waiting(self):
        scheduler = make_scheduler(token_budget=128)
        seq = Sequence(list(range(300)))
        scheduler.add(seq)

        output = scheduler.schedule()
        self.assertEqual(seq.status, SequenceStatus.RUNNING)
        self.assertTrue(seq.block_table)
        scheduler.rollback_step(output.step_id)

        self.assertEqual(scheduler.total_rollbacks, 1)
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.block_table, [])
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(list(scheduler.waiting), [seq])
        self.assertEqual(list(scheduler.running), [])

    def test_kv_pressure_preempts_unprotected_tail_and_resumes_prefix(self):
        scheduler = make_scheduler(token_budget=512, num_blocks=3)
        params = SamplingParams(max_tokens=2, ignore_eos=True)
        first_seq = Sequence(list(range(256)), params)
        victim = Sequence(list(range(1000, 1256)), params)
        scheduler.add(first_seq)
        scheduler.add(victim)

        first = scheduler.schedule()
        scheduler.commit_step(
            first,
            runner_output(
                first,
                {first_seq.seq_id: 900, victim.seq_id: 901},
            ),
        )
        self.assertEqual(first_seq.num_computed_tokens, 256)
        self.assertEqual(victim.num_computed_tokens, 256)

        second = scheduler.schedule()
        self.assertEqual(
            tuple(second.num_scheduled_tokens),
            (first_seq.seq_id,),
        )
        self.assertEqual(victim.status, SequenceStatus.WAITING)
        self.assertEqual(victim.num_computed_tokens, 0)
        self.assertEqual(scheduler.total_preemptions, 1)
        scheduler.commit_step(
            second,
            runner_output(second, {first_seq.seq_id: 902}),
        )
        self.assertTrue(first_seq.is_finished)

        resumed = scheduler.schedule()
        request = resumed.scheduled_requests[0]
        self.assertEqual(request.request_id, victim.seq_id)
        self.assertEqual(request.num_computed_tokens, 256)
        self.assertEqual(request.num_scheduled_tokens, 1)
        scheduler.commit_step(
            resumed,
            runner_output(resumed, {victim.seq_id: 903}),
        )
        self.assertTrue(victim.is_finished)


if __name__ == "__main__":
    unittest.main()
