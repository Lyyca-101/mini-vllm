import pickle
import unittest

from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class TestSequenceProgress(unittest.TestCase):

    def test_prompt_to_decode_uses_one_progress_frontier(self):
        seq = Sequence(
            [11, 12, 13],
            SamplingParams(max_tokens=2, ignore_eos=True),
        )
        self.assertEqual(seq.num_computed_tokens, 0)
        self.assertEqual(seq.target_num_tokens, 3)
        self.assertEqual(seq.num_pending_tokens, 3)

        seq.set_num_computed_tokens(3)
        seq.append_token(21)
        self.assertEqual(seq.target_num_tokens, 4)
        self.assertEqual(seq.num_pending_tokens, 1)

        seq.set_num_computed_tokens(4)
        seq.append_token(22)
        self.assertEqual(seq.target_num_tokens, 5)
        self.assertEqual(seq.num_pending_tokens, 1)

    def test_spec_tokens_extend_target(self):
        seq = Sequence([1, 2])
        seq.spec_token_ids.extend([3, 4])
        seq.set_num_computed_tokens(3)
        self.assertEqual(seq.num_tokens_with_spec, 4)
        self.assertEqual(seq.num_pending_tokens, 1)

    def test_invalid_frontier_is_rejected(self):
        seq = Sequence([1, 2])
        with self.assertRaises(ValueError):
            seq.set_num_computed_tokens(-1)
        with self.assertRaises(ValueError):
            seq.set_num_computed_tokens(3)

    def test_prefill_pickle_preserves_progress(self):
        seq = Sequence([1, 2, 3])
        seq.num_cached_tokens = 2
        seq.set_num_computed_tokens(2)
        seq.block_table = [7]
        restored = pickle.loads(pickle.dumps(seq))
        self.assertEqual(restored.token_ids, [1, 2, 3])
        self.assertEqual(restored.num_cached_tokens, 2)
        self.assertEqual(restored.num_computed_tokens, 2)
        self.assertEqual(restored.block_table, [7])

    def test_decode_pickle_preserves_progress(self):
        seq = Sequence([1, 2])
        seq.set_num_computed_tokens(2)
        seq.append_token(9)
        restored = pickle.loads(pickle.dumps(seq))
        self.assertEqual(restored.num_tokens, 3)
        self.assertEqual(restored.num_computed_tokens, 2)
        self.assertEqual(restored.last_token, 9)
        self.assertEqual(restored.num_pending_tokens, 1)


if __name__ == "__main__":
    unittest.main()
