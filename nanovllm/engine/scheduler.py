from collections import deque
from itertools import count

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.scheduler_output import (
    ModelRunnerOutput, ScheduledRequest, SchedulerOutput)


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.mixed_batch = True
        self._step_ids = count()
        self._pending_steps: dict[int, tuple[Sequence, ...]] = {}
        self._pending_admissions: dict[int, tuple[Sequence, ...]] = {}
        self._pending_reservation_ids: dict[int, tuple[int, ...]] = {}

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

    def schedule_unified(self) -> SchedulerOutput:
        """Schedule token ranges without assigning requests a prefill/decode type."""
        if self._pending_steps:
            raise RuntimeError("the previous unified step is still pending")

        step_id = next(self._step_ids)
        token_budget = self.max_num_batched_tokens
        scheduled: list[ScheduledRequest] = []
        scheduled_ids: set[int] = set()
        scheduled_seqs: list[Sequence] = []
        admitted_seqs: list[Sequence] = []

        # Already-admitted requests are considered first. Their range may be a
        # prompt chunk, one decode token, or any other computed->target delta.
        for seq in list(self.running):
            if seq.status != SequenceStatus.RUNNING:
                continue
            if token_budget == 0:
                break
            need = seq.num_pending_tokens
            if need <= 0:
                continue
            num_tokens = min(need, token_budget)
            reservation = self._reserve_running_with_preemption(
                seq, num_tokens, scheduled_ids
            )
            if reservation is None:
                continue
            scheduled.append(self._make_scheduled_request(
                seq, num_tokens, reservation.reservation_id
            ))
            scheduled_seqs.append(seq)
            scheduled_ids.add(seq.seq_id)
            token_budget -= num_tokens

        # Waiting means not admitted/no active KV. Prefix attachment only moves
        # the same computed frontier before the common range calculation.
        while (
            self.waiting
            and token_budget > 0
            and len(self.running) < self.max_num_seqs
        ):
            seq = self.waiting[0]
            prefix_limit = max(0, seq.target_num_tokens - 1)
            match = self.block_manager.lookup_prefix(
                seq.token_ids, max_tokens=prefix_limit
            )
            self.block_manager.attach_prefix(seq, match)
            need = seq.num_pending_tokens
            num_tokens = min(need, token_budget)
            reservation = self.block_manager.reserve_slots(
                seq, seq.num_computed_tokens, num_tokens
            )
            if reservation is None:
                self.block_manager.detach_request(seq)
                seq.set_num_computed_tokens(0)
                break

            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            admitted_seqs.append(seq)
            scheduled.append(self._make_scheduled_request(
                seq, num_tokens, reservation.reservation_id
            ))
            scheduled_seqs.append(seq)
            token_budget -= num_tokens

        if not scheduled:
            raise RuntimeError("no request fits the current token/KV budgets")

        output = SchedulerOutput(
            step_id=step_id,
            scheduled_requests=tuple(scheduled),
            num_scheduled_tokens={
                request.request_id: request.num_scheduled_tokens
                for request in scheduled
            },
            total_num_scheduled_tokens=sum(
                request.num_scheduled_tokens for request in scheduled
            ),
        )
        self._pending_steps[step_id] = tuple(scheduled_seqs)
        self._pending_admissions[step_id] = tuple(admitted_seqs)
        self._pending_reservation_ids[step_id] = tuple(
            request.reservation_id for request in scheduled
        )
        return output

    @staticmethod
    def _make_scheduled_request(
        seq: Sequence,
        num_tokens: int,
        reservation_id: int,
    ) -> ScheduledRequest:
        target_tokens = tuple(seq.token_ids) + tuple(seq.spec_token_ids)
        scheduled_end = seq.num_computed_tokens + num_tokens
        return ScheduledRequest(
            request_id=seq.seq_id,
            num_prompt_tokens=seq.num_prompt_tokens,
            num_computed_tokens=seq.num_computed_tokens,
            num_scheduled_tokens=num_tokens,
            token_ids=target_tokens,
            block_table=tuple(seq.block_table),
            reservation_id=reservation_id,
            needs_sampling=scheduled_end == seq.target_num_tokens,
            temperature=seq.temperature,
        )

    def _reserve_running_with_preemption(
        self,
        seq: Sequence,
        num_tokens: int,
        protected_request_ids: set[int],
    ):
        reservation = self.block_manager.reserve_slots(
            seq, seq.num_computed_tokens, num_tokens
        )
        while reservation is None:
            victim = next(
                (
                    candidate
                    for candidate in reversed(self.running)
                    if candidate is not seq
                    and candidate.seq_id not in protected_request_ids
                ),
                None,
            )
            if victim is None:
                if seq.seq_id not in protected_request_ids:
                    self.running.remove(seq)
                    self.preempt(seq)
                return None
            self.running.remove(victim)
            self.preempt(victim)
            reservation = self.block_manager.reserve_slots(
                seq, seq.num_computed_tokens, num_tokens
            )
        return reservation

    def has_pending_step(self, step_id: int) -> bool:
        return step_id in self._pending_steps

    def get_pending_sequences(self, step_id: int) -> tuple[Sequence, ...]:
        seqs = self._pending_steps.get(step_id)
        if seqs is None:
            raise ValueError(f"unknown pending step {step_id}")
        return seqs

    def commit_step(
        self,
        scheduler_output: SchedulerOutput,
        runner_output: ModelRunnerOutput,
    ):
        if runner_output.step_id != scheduler_output.step_id:
            raise ValueError("runner output step_id does not match scheduler output")
        seqs = self._pending_steps.get(scheduler_output.step_id)
        if seqs is None:
            raise ValueError(f"unknown pending step {scheduler_output.step_id}")

        expected_ids = tuple(
            request.request_id for request in scheduler_output.scheduled_requests
        )
        if runner_output.executed_request_ids != expected_ids:
            raise ValueError("runner did not execute the exact scheduled request order")
        expected_samples = {
            request.request_id
            for request in scheduler_output.scheduled_requests
            if request.needs_sampling
        }
        if set(runner_output.sampled_token_ids) != expected_samples:
            raise ValueError("sampled token IDs do not match needs_sampling requests")

        for request in scheduler_output.scheduled_requests:
            self.block_manager.commit(request.reservation_id)
        for seq, request in zip(seqs, scheduler_output.scheduled_requests):
            seq.set_num_computed_tokens(
                seq.num_computed_tokens + request.num_scheduled_tokens
            )
            if request.needs_sampling:
                token_id = runner_output.sampled_token_ids[seq.seq_id]
                seq.append_token(token_id)
                if (
                    (not seq.ignore_eos and token_id == self.eos)
                    or seq.num_completion_tokens == seq.max_tokens
                ):
                    seq.status = SequenceStatus.FINISHED
                    self.block_manager.detach_request(seq)
                    self.running.remove(seq)
        self._pending_steps.pop(scheduler_output.step_id)
        self._pending_admissions.pop(scheduler_output.step_id)
        self._pending_reservation_ids.pop(scheduler_output.step_id)
        return seqs

    def rollback_step(self, step_id: int):
        seqs = self._pending_steps.pop(step_id, None)
        if seqs is None:
            raise ValueError(f"unknown pending step {step_id}")
        reservation_ids = self._pending_reservation_ids.pop(step_id)
        for reservation_id in reversed(reservation_ids):
            self.block_manager.rollback(reservation_id)
        admitted_seqs = self._pending_admissions.pop(step_id)
        for seq in reversed(admitted_seqs):
            self.block_manager.detach_request(seq)
            seq.set_num_computed_tokens(0)
            seq.status = SequenceStatus.WAITING
            self.running.remove(seq)
            self.waiting.appendleft(seq)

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
            # Prefix-cache hits establish a valid computed frontier. The
            # legacy executor will compute the remaining prompt in one step.
            seq.set_num_computed_tokens(seq.num_cached_tokens)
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
        # Deallocation discards every KV-backed computed token. A resumed
        # request may re-establish this frontier through prefix caching.
        seq.set_num_computed_tokens(0)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            # The just-finished forward covered the target that existed before
            # sampling. Appending the sampled token grows the next target by 1.
            seq.set_num_computed_tokens(len(seq))
            seq.append_token(token_id)
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
