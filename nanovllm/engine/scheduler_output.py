"""Scheduler-to-executor data contracts for the unified scheduling path."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledRequest:
    """The exact token interval and KV reservation for one scheduled request."""

    request_id: int
    num_prompt_tokens: int
    num_computed_tokens: int
    num_scheduled_tokens: int
    token_ids: tuple[int, ...]
    block_table: tuple[int, ...]
    reservation_id: int
    needs_sampling: bool
    temperature: float

    def __post_init__(self):
        if self.num_computed_tokens < 0:
            raise ValueError("num_computed_tokens must be non-negative")
        if self.num_scheduled_tokens <= 0:
            raise ValueError("num_scheduled_tokens must be positive")
        scheduled_end = self.num_computed_tokens + self.num_scheduled_tokens
        if scheduled_end > len(self.token_ids):
            raise ValueError(
                f"scheduled range ends at {scheduled_end}, "
                f"but the target contains {len(self.token_ids)} tokens"
            )


@dataclass(frozen=True)
class SchedulerOutput:
    """A complete, request-level description of one execution step."""

    step_id: int
    scheduled_requests: tuple[ScheduledRequest, ...]
    num_scheduled_tokens: dict[int, int]
    total_num_scheduled_tokens: int

    def __post_init__(self):
        expected: dict[int, int] = {}
        for request in self.scheduled_requests:
            if request.request_id in expected:
                raise ValueError(f"duplicate request_id: {request.request_id}")
            expected[request.request_id] = request.num_scheduled_tokens
        if self.num_scheduled_tokens != expected:
            raise ValueError(
                "num_scheduled_tokens must exactly match scheduled_requests"
            )
        if self.total_num_scheduled_tokens != sum(expected.values()):
            raise ValueError(
                "total_num_scheduled_tokens must equal the per-request sum"
            )


@dataclass(frozen=True)
class ExecutionMetrics:
    """Observed execution decision and token placement for one model step."""

    batch_shape: str
    execution_mode: str
    decision_reason: str
    model_forward_count: int
    graph_replay_decode_tokens: int
    eager_decode_tokens: int
    eager_extend_tokens: int
    fallback_reason: str | None


@dataclass(frozen=True)
class ModelRunnerOutput:
    """Execution result keyed by request instead of positional batch type."""

    step_id: int
    sampled_token_ids: dict[int, int]
    executed_request_ids: tuple[int, ...]
    execution_metrics: ExecutionMetrics | None = None
