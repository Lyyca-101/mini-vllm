from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.mixed_batch = True

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def abort(self, seq_id: int) -> bool:
        for seq in list(self.waiting):
            if seq.seq_id == seq_id:
                self.waiting.remove(seq)
                seq.status = SequenceStatus.FINISHED
                return True
        for seq in list(self.running):
            if seq.seq_id == seq_id:
                self.running.remove(seq)
                self.block_manager.deallocate(seq)
                seq.status = SequenceStatus.FINISHED
                return True
        return False

    def schedule(self) -> tuple[list[Sequence], list[Sequence]]:
        prefill_seqs = []
        decode_seqs = []
        num_seqs = 0
        num_batched_tokens = 0

        # decode first (skip when disabled and waiting seqs need prefill)
        if self.mixed_batch or not self.waiting:
            scheduled = []
            while self.running and num_seqs < self.max_num_seqs:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq):
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    num_seqs += 1
                    num_batched_tokens += 1
                    self.block_manager.may_append(seq)
                    scheduled.append(seq)
                    decode_seqs.append(seq)
        else:
            scheduled = []

        # prefill with remaining budget
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break
            num_seqs += 1
            self.block_manager.allocate(seq)
            num_batched_tokens += len(seq) - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            self.waiting.popleft()
            scheduled.append(seq)
            prefill_seqs.append(seq)

        # fallback: blocks exhausted, prefill failed — decode to free blocks
        if not scheduled and self.running:
            while self.running and num_seqs < self.max_num_seqs:
                seq = self.running.popleft()
                while not self.block_manager.can_append(seq):
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                else:
                    num_seqs += 1
                    num_batched_tokens += 1
                    self.block_manager.may_append(seq)
                    scheduled.append(seq)
                    decode_seqs.append(seq)

        self.running.extendleft(reversed(scheduled))
        assert prefill_seqs or decode_seqs
        return prefill_seqs, decode_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
