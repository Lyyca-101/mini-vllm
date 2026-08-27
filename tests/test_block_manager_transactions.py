import unittest

from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.sequence import Sequence


class TestBlockManagerTransactions(unittest.TestCase):

    def test_reserved_block_is_not_visible_before_commit(self):
        manager = BlockManager(num_blocks=4, block_size=256)
        tokens = list(range(256))
        seq = Sequence(tokens)

        reservation = manager.reserve_slots(seq, 0, 256)
        self.assertIsNotNone(reservation)
        self.assertEqual(manager.lookup_prefix(tokens).num_computed_tokens, 0)

        published = manager.commit(reservation.reservation_id)
        seq.set_num_computed_tokens(256)
        self.assertEqual(published, (seq.block_table[0],))
        self.assertEqual(manager.lookup_prefix(tokens).num_computed_tokens, 256)

    def test_rollback_releases_new_blocks_without_publishing(self):
        manager = BlockManager(num_blocks=2, block_size=256)
        tokens = list(range(300))
        seq = Sequence(tokens)

        reservation = manager.reserve_slots(seq, 0, 128)
        self.assertEqual(len(manager.free_block_ids), 1)
        manager.rollback(reservation.reservation_id)

        self.assertEqual(seq.block_table, [])
        self.assertEqual(len(manager.free_block_ids), 2)
        self.assertEqual(manager.lookup_prefix(tokens).num_computed_tokens, 0)
        self.assertEqual(seq.num_computed_tokens, 0)

    def test_partial_block_is_reused_and_published_when_full(self):
        manager = BlockManager(num_blocks=2, block_size=256)
        tokens = list(range(300))
        seq = Sequence(tokens)

        first = manager.reserve_slots(seq, 0, 128)
        manager.commit(first.reservation_id)
        seq.set_num_computed_tokens(128)
        block_id = seq.block_table[0]
        self.assertEqual(manager.blocks[block_id].hash, -1)

        second = manager.reserve_slots(seq, 128, 128)
        self.assertEqual(second.newly_allocated_block_ids, ())
        manager.commit(second.reservation_id)
        seq.set_num_computed_tokens(256)

        self.assertNotEqual(manager.blocks[block_id].hash, -1)
        self.assertEqual(manager.lookup_prefix(tokens).block_ids, (block_id,))

    def test_attach_prefix_then_reserve_tail(self):
        manager = BlockManager(num_blocks=3, block_size=256)
        tokens = list(range(300))
        source = Sequence(tokens)
        reservation = manager.reserve_slots(source, 0, 256)
        manager.commit(reservation.reservation_id)
        source.set_num_computed_tokens(256)
        manager.detach_request(source)

        resumed = Sequence(tokens)
        match = manager.lookup_prefix(tokens, max_tokens=299)
        manager.attach_prefix(resumed, match)
        self.assertEqual(resumed.num_computed_tokens, 256)
        self.assertEqual(len(resumed.block_table), 1)

        tail = manager.reserve_slots(resumed, 256, 44)
        self.assertEqual(len(tail.newly_allocated_block_ids), 1)
        manager.rollback(tail.reservation_id)
        self.assertEqual(resumed.num_computed_tokens, 256)
        self.assertEqual(len(resumed.block_table), 1)

    def test_rejects_non_frontier_reservation(self):
        manager = BlockManager(num_blocks=2, block_size=256)
        seq = Sequence(list(range(300)))
        with self.assertRaises(ValueError):
            manager.reserve_slots(seq, 1, 1)

    def test_cannot_detach_active_reservation(self):
        manager = BlockManager(num_blocks=2, block_size=256)
        seq = Sequence(list(range(300)))
        reservation = manager.reserve_slots(seq, 0, 128)
        with self.assertRaises(ValueError):
            manager.detach_request(seq)
        manager.rollback(reservation.reservation_id)


if __name__ == "__main__":
    unittest.main()
