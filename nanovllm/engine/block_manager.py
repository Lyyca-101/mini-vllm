from collections import deque
from dataclasses import dataclass
from itertools import count
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


@dataclass(frozen=True)
class PrefixMatch:
    block_ids: tuple[int, ...]
    num_cached_tokens: int


@dataclass(frozen=True)
class KVReservation:
    reservation_id: int
    request_id: int
    start_token: int
    num_tokens: int
    old_reserved_frontier: int
    new_reserved_frontier: int
    newly_allocated_block_ids: tuple[int, ...]


@dataclass
class _PendingReservation:
    reservation: KVReservation
    seq: Sequence
    old_block_table_len: int


class Block:

    def __init__(self, block_id):
        # pyhsical block ID
        self.block_id = block_id
        # reference count(memory sharing)
        self.ref_count = 0
        # content hash(prefix cache)
        self.hash = -1
        # token IDs storaged in block
        self.token_ids = []

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        # the unit is token
        self.block_size = block_size
        # block table, mapping block ID to block content
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # hash table, mapping block content hash to block ID
        self.hash_to_block_id: dict[int, int] = dict()
        # free block ID queue
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # used block ID set
        self.used_block_ids: set[int] = set()
        self._reservation_ids = count()
        self._pending_reservations: dict[int, _PendingReservation] = {}
        self._request_reservations: dict[int, int] = {}

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    def _deallocate_block(self, block_id: int) -> Block:
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def lookup_prefix(
        self,
        token_ids: list[int],
        max_tokens: int | None = None,
    ) -> PrefixMatch:
        """Return the longest committed full-block prefix."""
        limit = (
            len(token_ids) if max_tokens is None
            else min(len(token_ids), max_tokens)
        )
        block_ids = []
        h = -1
        for start in range(0, limit - self.block_size + 1, self.block_size):
            block_tokens = token_ids[start:start + self.block_size]
            h = self.compute_hash(block_tokens, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1:
                break
            block = self.blocks[block_id]
            if block.hash != h or block.token_ids != block_tokens:
                break
            block_ids.append(block_id)
        return PrefixMatch(tuple(block_ids), len(block_ids) * self.block_size)

    def attach_prefix(self, seq: Sequence, match: PrefixMatch):
        if seq.block_table or seq.num_computed_tokens:
            raise ValueError("prefix can only be attached to an empty request")
        for block_id in match.block_ids:
            block = self.blocks[block_id]
            if block.hash == -1 or len(block.token_ids) != self.block_size:
                raise ValueError(f"block {block_id} is not a committed cache block")
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block_hash = block.hash
                block_tokens = block.token_ids
                block = self._allocate_block(block_id)
                block.update(block_hash, block_tokens)
            seq.block_table.append(block_id)
        seq.num_cached_tokens = match.num_cached_tokens
        seq.set_num_computed_tokens(match.num_cached_tokens)

    def _num_new_blocks_for_range(
        self,
        seq: Sequence,
        start_token: int,
        num_tokens: int,
    ) -> int:
        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive")
        if start_token != seq.num_computed_tokens:
            raise ValueError(
                f"reservation starts at {start_token}, "
                f"but committed frontier is {seq.num_computed_tokens}"
            )
        end_token = start_token + num_tokens
        if end_token > seq.target_num_tokens:
            raise ValueError(
                f"reservation ends at {end_token}, "
                f"but target frontier is {seq.target_num_tokens}"
            )
        required_blocks = (end_token + self.block_size - 1) // self.block_size
        return max(0, required_blocks - len(seq.block_table))

    def can_reserve(
        self,
        seq: Sequence,
        start_token: int,
        num_tokens: int,
    ) -> bool:
        if seq.seq_id in self._request_reservations:
            return False
        return len(self.free_block_ids) >= self._num_new_blocks_for_range(
            seq, start_token, num_tokens
        )

    def reserve_slots(
        self,
        seq: Sequence,
        start_token: int,
        num_tokens: int,
    ) -> KVReservation | None:
        if seq.seq_id in self._request_reservations:
            raise ValueError(f"request {seq.seq_id} already has a reservation")
        num_new_blocks = self._num_new_blocks_for_range(
            seq, start_token, num_tokens
        )
        if len(self.free_block_ids) < num_new_blocks:
            return None

        old_block_table_len = len(seq.block_table)
        new_block_ids = []
        for _ in range(num_new_blocks):
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            seq.block_table.append(block_id)
            new_block_ids.append(block_id)

        reservation_id = next(self._reservation_ids)
        reservation = KVReservation(
            reservation_id=reservation_id,
            request_id=seq.seq_id,
            start_token=start_token,
            num_tokens=num_tokens,
            old_reserved_frontier=start_token,
            new_reserved_frontier=start_token + num_tokens,
            newly_allocated_block_ids=tuple(new_block_ids),
        )
        self._pending_reservations[reservation_id] = _PendingReservation(
            reservation, seq, old_block_table_len
        )
        self._request_reservations[seq.seq_id] = reservation_id
        return reservation

    def commit(self, reservation_id: int) -> tuple[int, ...]:
        pending = self._pending_reservations.pop(reservation_id)
        reservation = pending.reservation
        seq = pending.seq
        self._request_reservations.pop(seq.seq_id)

        published = []
        num_full_blocks = reservation.new_reserved_frontier // self.block_size
        for block_index in range(num_full_blocks):
            block_id = seq.block_table[block_index]
            block = self.blocks[block_id]
            if block.hash != -1:
                continue
            token_ids = seq.block(block_index)
            if len(token_ids) != self.block_size:
                raise AssertionError("cannot publish an incomplete KV block")
            prefix = (
                self.blocks[seq.block_table[block_index - 1]].hash
                if block_index > 0 else -1
            )
            if block_index > 0 and prefix == -1:
                raise AssertionError("cannot publish after an invalid prefix block")
            h = self.compute_hash(token_ids, prefix)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block_id
            published.append(block_id)
        return tuple(published)

    def rollback(self, reservation_id: int):
        pending = self._pending_reservations.pop(reservation_id)
        reservation = pending.reservation
        seq = pending.seq
        self._request_reservations.pop(seq.seq_id)
        del seq.block_table[pending.old_block_table_len:]
        for block_id in reversed(reservation.newly_allocated_block_ids):
            block = self.blocks[block_id]
            block.ref_count -= 1
            self._deallocate_block(block_id)

    def detach_request(self, seq: Sequence):
        self.deallocate(seq)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def allocate(self, seq: Sequence):
        '''
        Allocate blocks for the sequence and update the block table of the sequence.
        The block content will be cached if the block is full and hit in the hash table,
        otherwise it will be allocated without caching.
        '''

        # The block table of the sequence should be empty before allocation
        # otherwise it means the sequence is not deallocated properly.
        assert not seq.block_table
        # initialize the hash value of the previous block to -1
        # which means no prefix cache
        h = -1
        # whether there is a cache miss in the current sequence
        # which means all the following blocks will be allocated without caching
        cache_miss = False
        for i in range(seq.num_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True
            if cache_miss:
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                seq.num_cached_tokens += self.block_size
                if block_id in self.used_block_ids:
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(block_id)
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id
            seq.block_table.append(block_id)

    def deallocate(self, seq: Sequence):
        if seq.seq_id in self._request_reservations:
            raise ValueError(
                f"request {seq.seq_id} has an active KV reservation")
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        if len(seq) % self.block_size == 1:
            assert last_block.hash != -1
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif len(seq) % self.block_size == 0:
            assert last_block.hash == -1
            token_ids = seq.block(seq.num_blocks-1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self.compute_hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
        else:
            assert last_block.hash == -1
