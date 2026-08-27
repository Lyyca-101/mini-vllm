"""Prefill-first disjoint scheduling policy for benchmark comparisons.

This policy reproduces the scheduling decisions made before the Lyyca-101
scheduler work while retaining the current transactional SchedulerOutput and
BlockManager interfaces. It is intentionally not the default engine policy.
"""

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.scheduler_output import SchedulerOutput
from nanovllm.engine.sequence import SequenceStatus


class PrefillFirstScheduler(Scheduler):
    """Schedule whole prefills before decode and never mix both in one step."""

    policy_name = "prefill_first"
    historical_source_commit = "2f214426530e2841e7d24c73ee0dfa914d62df56"

    def schedule(self) -> SchedulerOutput:
        if self._pending_steps:
            raise RuntimeError("the previous scheduler step is still pending")

        step_id = next(self._step_ids)
        scheduled = []
        scheduled_seqs = []
        admitted_seqs = []
        num_seqs = 0
        num_batched_tokens = 0

        # Historical policy: try waiting requests first and account the full
        # prompt against the token budget before looking up a cached prefix.
        # A request is admitted only when its entire remaining range fits.
        while self.waiting and num_seqs < self.max_num_seqs:
            seq = self.waiting[0]
            if (
                num_batched_tokens + len(seq)
                > self.max_num_batched_tokens
            ):
                break

            prefix_limit = max(0, seq.target_num_tokens - 1)
            match = self.block_manager.lookup_prefix(
                seq.token_ids, max_tokens=prefix_limit
            )
            self.block_manager.attach_prefix(seq, match)
            num_tokens = seq.num_pending_tokens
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
            num_seqs += 1
            num_batched_tokens += len(seq)

        # Historical policy: any admitted prefill makes this a prefill-only
        # step. Decode is considered only when no waiting request was admitted.
        if not scheduled:
            decode_seqs = []
            while self.running and num_seqs < self.max_num_seqs:
                seq = self.running.popleft()
                if seq.status != SequenceStatus.RUNNING:
                    continue
                if seq.num_pending_tokens != 1:
                    self.running.appendleft(seq)
                    raise RuntimeError(
                        "prefill-first baseline cannot resume a chunked range"
                    )

                reservation = self.block_manager.reserve_slots(
                    seq, seq.num_computed_tokens, 1
                )
                while reservation is None:
                    if self.running:
                        self.preempt(self.running.pop())
                    else:
                        self.preempt(seq)
                        break
                    reservation = self.block_manager.reserve_slots(
                        seq, seq.num_computed_tokens, 1
                    )
                else:
                    scheduled.append(self._make_scheduled_request(
                        seq, 1, reservation.reservation_id
                    ))
                    scheduled_seqs.append(seq)
                    decode_seqs.append(seq)
                    num_seqs += 1

            self.running.extendleft(reversed(decode_seqs))

        if not scheduled:
            if self.waiting and not self.running:
                seq = self.waiting[0]
                raise RuntimeError(
                    f"request {seq.seq_id} with {len(seq)} tokens does not fit "
                    f"the prefill-first token budget "
                    f"{self.max_num_batched_tokens}"
                )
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
