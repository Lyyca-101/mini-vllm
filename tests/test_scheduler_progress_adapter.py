import unittest
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.sampling_params import SamplingParams


def make_scheduler():
    return Scheduler(SimpleNamespace(
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        eos=0,
        num_kvcache_blocks=16,
        kvcache_block_size=256,
    ))


class TestSchedulerProgressAdapter(unittest.TestCase):

    def test_legacy_prefill_and_decode_advance_frontier(self):
        scheduler = make_scheduler()
        seq = Sequence(
            [1, 2, 3],
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        scheduler.add(seq)

        prefill, decode = scheduler.schedule()
        self.assertEqual(prefill, [seq])
        self.assertEqual(decode, [])
        self.assertEqual(seq.num_computed_tokens, 0)

        scheduler.postprocess([seq], [10])
        self.assertEqual(seq.num_computed_tokens, 3)
        self.assertEqual(seq.num_pending_tokens, 1)

        prefill, decode = scheduler.schedule()
        self.assertEqual(prefill, [])
        self.assertEqual(decode, [seq])
        scheduler.postprocess([seq], [11])
        self.assertEqual(seq.num_computed_tokens, 4)
        self.assertEqual(seq.target_num_tokens, 5)
        self.assertTrue(seq.is_finished)

    def test_preemption_discards_computed_frontier(self):
        scheduler = make_scheduler()
        seq = Sequence(
            [1, 2, 3],
            SamplingParams(max_tokens=4, ignore_eos=True),
        )
        scheduler.add(seq)
        scheduler.schedule()
        scheduler.postprocess([seq], [10])
        self.assertEqual(seq.num_computed_tokens, 3)

        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        self.assertEqual(seq.status, SequenceStatus.WAITING)
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.num_pending_tokens, 4)
        self.assertEqual(seq.block_table, [])


if __name__ == "__main__":
    unittest.main()
