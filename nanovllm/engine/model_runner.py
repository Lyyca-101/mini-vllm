import pickle
import warnings
from dataclasses import dataclass
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.scheduler_output import (
    ExecutionMetrics,
    ModelRunnerOutput,
    ScheduledRequest,
    SchedulerOutput,
)
from nanovllm.models.qwen3 import configure_qk_norm_rope_backend
from nanovllm.models.registry import (
    QWEN3_MOE_MODEL_TYPE,
    load_runner_model,
    resolve_quant_gemm_backend,
)
from nanovllm.layers.sampler import Sampler
from nanovllm.layers.attention import (
    Attention,
    configure_kv_cache_write_backend,
    preload_cutlass_kv_cache_write,
    resolve_decode_attention_backend,
)
from nanovllm.layers.layernorm import configure_rms_norm_backend
from nanovllm.utils.context import (
    AttentionMetadata,
    get_context,
    reset_context,
    set_context,
)


@dataclass(frozen=True)
class UnifiedInputLayout:
    execution_requests: tuple[ScheduledRequest, ...]
    num_extend_requests: int
    input_ids: tuple[int, ...]
    positions: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    cu_seqlens_q: tuple[int, ...]
    cu_seqlens_k: tuple[int, ...]
    max_seqlen_q: int
    max_seqlen_k: int
    single_context_lens: tuple[int, ...]
    extend_block_tables: tuple[tuple[int, ...], ...]
    single_block_tables: tuple[tuple[int, ...], ...]
    logit_token_indices: tuple[int, ...]
    sample_row_indices: tuple[int, ...]
    sample_request_ids: tuple[int, ...]
    temperatures: tuple[float, ...]


@dataclass(frozen=True)
class BatchDescriptor:
    """Execution shape derived from unified per-request token ranges."""

    batch_shape: str
    num_requests: int
    total_num_tokens: int
    num_extend_requests: int
    num_single_requests: int
    num_extend_tokens: int
    num_single_tokens: int
    max_query_len: int

    @classmethod
    def from_layout(cls, layout: UnifiedInputLayout) -> "BatchDescriptor":
        num_requests = len(layout.execution_requests)
        num_extend_requests = layout.num_extend_requests
        num_single_requests = num_requests - num_extend_requests
        num_extend_tokens = sum(
            request.num_scheduled_tokens
            for request in layout.execution_requests[:num_extend_requests]
        )
        num_single_tokens = num_single_requests
        if num_extend_requests and num_single_requests:
            batch_shape = "heterogeneous"
        elif num_extend_requests:
            batch_shape = "extend"
        elif num_single_requests:
            batch_shape = "single"
        else:
            raise ValueError("cannot describe an empty execution batch")
        return cls(
            batch_shape=batch_shape,
            num_requests=num_requests,
            total_num_tokens=len(layout.input_ids),
            num_extend_requests=num_extend_requests,
            num_single_requests=num_single_requests,
            num_extend_tokens=num_extend_tokens,
            num_single_tokens=num_single_tokens,
            max_query_len=max(layout.max_seqlen_q, 1),
        )


@dataclass(frozen=True)
class ExecutionPlan:
    """A dispatcher decision derived from one unified execution batch."""

    execution_mode: str
    decision_reason: str
    graph_batch_size: int | None = None

    DECODE_GRAPH = "decode_graph"
    EAGER_ENFORCED = "eager_enforced"
    EAGER_EXTEND = "eager_extend"
    EAGER_GRAPH_UNAVAILABLE = "eager_graph_unavailable"
    SPLIT_GRAPH_EAGER = "split_graph_eager"

    def to_metrics(self, batch: BatchDescriptor) -> ExecutionMetrics:
        uses_graph = self.decision_reason == self.DECODE_GRAPH
        uses_eager = self.execution_mode == "eager"
        uses_split = self.decision_reason == self.SPLIT_GRAPH_EAGER
        return ExecutionMetrics(
            batch_shape=batch.batch_shape,
            execution_mode=self.execution_mode,
            decision_reason=self.decision_reason,
            model_forward_count=2 if uses_split else 1,
            graph_replay_decode_tokens=(
                batch.num_single_tokens
                if uses_graph or uses_split else 0
            ),
            eager_decode_tokens=(
                batch.num_single_tokens if uses_eager else 0
            ),
            eager_extend_tokens=(
                batch.num_extend_tokens
                if uses_eager or uses_split else 0
            ),
            fallback_reason=(
                None
                if uses_graph or uses_split else self.decision_reason
            ),
        )


def build_execution_plan(
    batch: BatchDescriptor,
    enforce_eager: bool,
    graph_batch_sizes: tuple[int, ...],
    execution_policy: str = "single_forward",
) -> ExecutionPlan:
    """Choose eager, decode graph, or an opt-in heterogeneous split."""
    if execution_policy not in (
        "single_forward",
        "split_graph_eager",
    ):
        raise ValueError(f"unknown execution policy {execution_policy!r}")
    if enforce_eager:
        return ExecutionPlan("eager", ExecutionPlan.EAGER_ENFORCED)
    if batch.num_extend_tokens and not batch.num_single_tokens:
        return ExecutionPlan("eager", ExecutionPlan.EAGER_EXTEND)
    graph_batch_size = next(
        (
            size for size in sorted(graph_batch_sizes)
            if size >= batch.num_single_requests
        ),
        None,
    )
    if batch.num_extend_tokens:
        if (
            execution_policy == "split_graph_eager"
            and graph_batch_size is not None
        ):
            return ExecutionPlan(
                "split",
                ExecutionPlan.SPLIT_GRAPH_EAGER,
                graph_batch_size=graph_batch_size,
            )
        if (
            execution_policy == "split_graph_eager"
            and graph_batch_size is None
        ):
            return ExecutionPlan(
                "eager", ExecutionPlan.EAGER_GRAPH_UNAVAILABLE
            )
        return ExecutionPlan("eager", ExecutionPlan.EAGER_EXTEND)
    if graph_batch_size is None:
        return ExecutionPlan(
            "eager", ExecutionPlan.EAGER_GRAPH_UNAVAILABLE
        )
    return ExecutionPlan(
        "cuda_graph",
        ExecutionPlan.DECODE_GRAPH,
        graph_batch_size=graph_batch_size,
    )


def build_cudagraph_batch_sizes(max_batch_size: int) -> tuple[int, ...]:
    """Return only decode graph shapes backed by the capture buffers."""
    if max_batch_size <= 0:
        raise ValueError("max_batch_size must be positive")
    return tuple(
        batch_size
        for batch_size in (1, 2, 4, 8)
        if batch_size <= max_batch_size
    ) + tuple(range(16, max_batch_size + 1, 16))


def build_unified_input_layout(
    scheduler_output: SchedulerOutput,
    block_size: int,
) -> UnifiedInputLayout:
    """Derive execution groups and ragged metadata from token allocations."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    requests = scheduler_output.scheduled_requests
    extend_requests = tuple(
        request for request in requests if request.num_scheduled_tokens > 1
    )
    single_requests = tuple(
        request for request in requests if request.num_scheduled_tokens == 1
    )
    execution_requests = extend_requests + single_requests

    input_ids = []
    positions = []
    slot_mapping = []
    cu_seqlens_q = [0]
    cu_seqlens_k = [0]
    max_seqlen_q = 0
    max_seqlen_k = 0
    single_context_lens = []
    logit_token_indices = []
    sample_row_indices = []
    sample_request_ids = []
    temperatures = []

    for row, request in enumerate(execution_requests):
        start = request.num_computed_tokens
        end = start + request.num_scheduled_tokens
        request_positions = range(start, end)
        input_ids.extend(request.token_ids[start:end])
        positions.extend(request_positions)
        for position in request_positions:
            logical_block = position // block_size
            if logical_block >= len(request.block_table):
                raise ValueError(
                    f"request {request.request_id} has no KV block for "
                    f"position {position}"
                )
            slot_mapping.append(
                request.block_table[logical_block] * block_size
                + position % block_size
            )
        logit_token_indices.append(len(input_ids) - 1)

        if request.num_scheduled_tokens > 1:
            cu_seqlens_q.append(
                cu_seqlens_q[-1] + request.num_scheduled_tokens
            )
            cu_seqlens_k.append(cu_seqlens_k[-1] + end)
            max_seqlen_q = max(
                max_seqlen_q, request.num_scheduled_tokens
            )
            max_seqlen_k = max(max_seqlen_k, end)
        else:
            single_context_lens.append(end)

        if request.needs_sampling:
            sample_row_indices.append(row)
            sample_request_ids.append(request.request_id)
            temperatures.append(request.temperature)

    return UnifiedInputLayout(
        execution_requests=execution_requests,
        num_extend_requests=len(extend_requests),
        input_ids=tuple(input_ids),
        positions=tuple(positions),
        slot_mapping=tuple(slot_mapping),
        cu_seqlens_q=tuple(cu_seqlens_q),
        cu_seqlens_k=tuple(cu_seqlens_k),
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        single_context_lens=tuple(single_context_lens),
        extend_block_tables=tuple(
            request.block_table for request in extend_requests
        ),
        single_block_tables=tuple(
            request.block_table for request in single_requests
        ),
        logit_token_indices=tuple(logit_token_indices),
        sample_row_indices=tuple(sample_row_indices),
        sample_request_ids=tuple(sample_request_ids),
        temperatures=tuple(temperatures),
    )



class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.execution_policy = config.execution_policy
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.torch_dtype)
        torch.set_default_device("cuda")
        model_type = hf_config.model_type
        head_dim = getattr(
            hf_config,
            "head_dim",
            hf_config.hidden_size // hf_config.num_attention_heads,
        )
        self.decode_attention_backend_requested = (
            config.decode_attention_backend
        )
        self.decode_attention_backend, fallback_reason = (
            resolve_decode_attention_backend(
                config.decode_attention_backend,
                hf_config.torch_dtype,
                hf_config.num_attention_heads,
                hf_config.num_key_value_heads,
                head_dim,
                self.block_size,
            )
        )
        if fallback_reason is not None and rank == 0:
            warnings.warn(
                "CUTLASS decode attention is unsupported for "
                f"{fallback_reason}; falling back to FlashAttention.",
                stacklevel=2,
            )
        self.model = load_runner_model(config, hf_config)
        self.quant_gemm_backend_requested = config.quant_gemm_backend
        self.quant_gemm_backend = resolve_quant_gemm_backend(
            config.quant_gemm_backend, hf_config.model_type
        )
        self.kv_cache_write_backend_requested = (
            config.kv_cache_write_backend
        )
        self.kv_cache_write_backend, fallback_reason = (
            configure_kv_cache_write_backend(
                self.model,
                config.kv_cache_write_backend,
                hf_config.torch_dtype,
            )
        )
        if fallback_reason is not None and rank == 0:
            warnings.warn(
                "CuTe KV cache write is unsupported for "
                f"{fallback_reason}; falling back to Triton.",
                stacklevel=2,
            )
        if self.kv_cache_write_backend == "cutlass":
            preload_cutlass_kv_cache_write()
        self.rms_norm_backend_requested = config.rms_norm_backend
        if model_type == QWEN3_MOE_MODEL_TYPE:
            self.rms_norm_backend, fallback_reason = "cutlass", None
        else:
            self.rms_norm_backend, fallback_reason = (
                configure_rms_norm_backend(
                    self.model,
                    config.rms_norm_backend,
                    hf_config.torch_dtype,
                )
            )
        if fallback_reason is not None and rank == 0:
            warnings.warn(
                "CUTLASS RMSNorm is unsupported for "
                f"{fallback_reason}; falling back to torch.",
                stacklevel=2,
            )
        self.qk_norm_rope_backend_requested = (
            config.qk_norm_rope_backend
        )
        if model_type == QWEN3_MOE_MODEL_TYPE:
            self.qk_norm_rope_backend, fallback_reason = "cutlass", None
        else:
            self.qk_norm_rope_backend, fallback_reason = (
                configure_qk_norm_rope_backend(
                    self.model,
                    config.qk_norm_rope_backend,
                    hf_config.torch_dtype,
                )
            )
        if fallback_reason is not None and rank == 0:
            warnings.warn(
                "CuTe Q/K RMSNorm + RoPE is unsupported for "
                f"{fallback_reason}; falling back to torch.",
                stacklevel=2,
            )
        for module in self.model.modules():
            if isinstance(module, Attention):
                module.decode_attention_backend = (
                    self.decode_attention_backend
                )
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    @torch.inference_mode()
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens = self.config.max_num_batched_tokens
        max_model_len = self.config.max_model_len
        num_seqs = max(
            1,
            min(
                max_num_batched_tokens // max_model_len,
                self.config.max_num_seqs,
            ),
        )
        num_tokens = num_seqs * max_model_len
        input_ids = torch.zeros(num_tokens, dtype=torch.int64)
        positions = torch.arange(
            max_model_len, dtype=torch.int64
        ).repeat(num_seqs)
        cu_seqlens = torch.arange(
            0,
            num_tokens + 1,
            max_model_len,
            dtype=torch.int32,
        )
        set_context(AttentionMetadata(
            slot_mapping=torch.full(
                (num_tokens,), -1, dtype=torch.int32
            ),
            num_extend_tokens=num_tokens,
            extend_cu_seqlens_q=cu_seqlens,
            extend_cu_seqlens_k=cu_seqlens,
            max_extend_seqlen_q=max_model_len,
            max_extend_seqlen_k=max_model_len,
            logit_indices=cu_seqlens[1:] - 1,
        ))
        try:
            descriptor = BatchDescriptor(
                batch_shape="extend",
                num_requests=num_seqs,
                total_num_tokens=num_tokens,
                num_extend_requests=num_seqs,
                num_single_requests=0,
                num_extend_tokens=num_tokens,
                num_single_tokens=0,
                max_query_len=max_model_len,
            )
            logits = self.run_model(input_ids, positions, descriptor)
            if self.rank == 0:
                temperatures = torch.ones(
                    num_seqs, dtype=torch.float32
                )
                self.sampler(logits, temperatures)
        finally:
            reset_context()
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        print(f"weight cost: {used/2**30:.2f} GB")
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.torch_dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_table_rows(
        self,
        rows: tuple[tuple[int, ...], ...],
    ) -> torch.Tensor:
        if not rows:
            raise ValueError("block table rows must be non-empty")
        max_len = max(len(row) for row in rows)
        padded = [
            list(row) + [-1] * (max_len - len(row))
            for row in rows
        ]
        return torch.tensor(
            padded, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
    ) -> tuple[torch.Tensor, torch.Tensor, UnifiedInputLayout]:
        layout = build_unified_input_layout(
            scheduler_output, self.block_size
        )
        input_ids = torch.tensor(
            layout.input_ids, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        positions = torch.tensor(
            layout.positions, dtype=torch.int64, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            layout.slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)

        num_extend = layout.num_extend_requests
        num_requests = len(layout.execution_requests)
        if num_extend:
            cu_seqlens_q = torch.tensor(
                layout.cu_seqlens_q,
                dtype=torch.int32,
                pin_memory=True,
            ).cuda(non_blocking=True)
            cu_seqlens_k = torch.tensor(
                layout.cu_seqlens_k,
                dtype=torch.int32,
                pin_memory=True,
            ).cuda(non_blocking=True)
            extend_block_tables = self.prepare_block_table_rows(
                layout.extend_block_tables
            )
        else:
            cu_seqlens_q = None
            cu_seqlens_k = None
            extend_block_tables = None

        if num_extend < num_requests:
            single_context_lens = torch.tensor(
                layout.single_context_lens,
                dtype=torch.int32,
                pin_memory=True,
            ).cuda(non_blocking=True)
            single_block_tables = self.prepare_block_table_rows(
                layout.single_block_tables
            )
        else:
            single_context_lens = None
            single_block_tables = None

        logit_indices = torch.tensor(
            layout.logit_token_indices,
            dtype=torch.int64,
            pin_memory=True,
        ).cuda(non_blocking=True)
        set_context(AttentionMetadata(
            slot_mapping=slot_mapping,
            num_extend_tokens=(
                layout.cu_seqlens_q[-1] if num_extend else 0
            ),
            extend_cu_seqlens_q=cu_seqlens_q,
            extend_cu_seqlens_k=cu_seqlens_k,
            max_extend_seqlen_q=layout.max_seqlen_q,
            max_extend_seqlen_k=layout.max_seqlen_k,
            extend_block_tables=extend_block_tables,
            single_context_lens=single_context_lens,
            single_block_tables=single_block_tables,
            logit_indices=logit_indices,
        ))
        return input_ids, positions, layout

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: BatchDescriptor,
    ):
        graph_batch_sizes = tuple(getattr(self, "graphs", ()))
        plan = build_execution_plan(
            batch,
            self.enforce_eager,
            graph_batch_sizes,
            self.execution_policy,
        )
        self.last_execution_plan = plan
        self.last_execution_metrics = plan.to_metrics(batch)
        if plan.execution_mode == "split":
            return self._run_split_model(
                input_ids, positions, batch, plan
            )
        return self._execute_model(input_ids, positions, plan)

    def _execute_model(self, input_ids, positions, plan):
        context = get_context()
        if plan.execution_mode == "eager":
            hidden_states = self.model(input_ids, positions)
        elif plan.execution_mode == "cuda_graph":
            bs = input_ids.size(0)
            graph = self.graphs[plan.graph_batch_size]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.single_context_lens
            graph_vars["block_tables"].fill_(-1)
            graph_vars["block_tables"][
                :bs, :context.single_block_tables.size(1)
            ] = context.single_block_tables
            graph.replay()
            hidden_states = graph_vars["outputs"][:bs]
        else:
            raise RuntimeError(
                f"cannot directly execute mode {plan.execution_mode!r}"
            )
        if context.logit_indices is not None:
            hidden_states = hidden_states[context.logit_indices].contiguous()
        return self.model.compute_logits(hidden_states)

    def _run_split_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: BatchDescriptor,
        plan: ExecutionPlan,
    ):
        """Run extend eagerly and single-token requests through a graph."""
        context = get_context()
        if not context.has_extend or not context.has_single:
            raise RuntimeError(
                "split execution requires heterogeneous attention metadata"
            )
        if context.logit_indices is None:
            raise RuntimeError("split execution requires logit indices")

        split_at = batch.num_extend_tokens
        extend_context = AttentionMetadata(
            slot_mapping=context.slot_mapping[:split_at],
            num_extend_tokens=split_at,
            extend_cu_seqlens_q=context.extend_cu_seqlens_q,
            extend_cu_seqlens_k=context.extend_cu_seqlens_k,
            max_extend_seqlen_q=context.max_extend_seqlen_q,
            max_extend_seqlen_k=context.max_extend_seqlen_k,
            extend_block_tables=context.extend_block_tables,
            logit_indices=context.logit_indices[
                :batch.num_extend_requests
            ],
        )
        single_context = AttentionMetadata(
            slot_mapping=context.slot_mapping[split_at:],
            single_context_lens=context.single_context_lens,
            single_block_tables=context.single_block_tables,
        )
        try:
            set_context(extend_context)
            extend_logits = self._execute_model(
                input_ids[:split_at],
                positions[:split_at],
                ExecutionPlan("eager", ExecutionPlan.EAGER_EXTEND),
            )
            set_context(single_context)
            single_logits = self._execute_model(
                input_ids[split_at:],
                positions[split_at:],
                ExecutionPlan(
                    "cuda_graph",
                    ExecutionPlan.DECODE_GRAPH,
                    graph_batch_size=plan.graph_batch_size,
                ),
            )
            return torch.cat((extend_logits, single_logits))
        finally:
            set_context(context)

    def run(
        self,
        scheduler_output: SchedulerOutput,
    ) -> ModelRunnerOutput:
        input_ids, positions, layout = self.prepare_inputs(
            scheduler_output
        )
        try:
            descriptor = BatchDescriptor.from_layout(layout)
            logits = self.run_model(input_ids, positions, descriptor)
            sampled_token_ids = {}
            if self.rank == 0 and layout.sample_row_indices:
                sample_logits = logits[list(layout.sample_row_indices)]
                temperatures = torch.tensor(
                    layout.temperatures,
                    dtype=torch.float32,
                    pin_memory=True,
                ).cuda(non_blocking=True)
                sampled = self.sampler(
                    sample_logits, temperatures
                ).tolist()
                sampled_token_ids = dict(zip(
                    layout.sample_request_ids, sampled
                ))
            return ModelRunnerOutput(
                step_id=scheduler_output.step_id,
                sampled_token_ids=sampled_token_ids,
                executed_request_ids=tuple(
                    request.request_id
                    for request in scheduler_output.scheduled_requests
                ),
                execution_metrics=self.last_execution_metrics,
            )
        finally:
            reset_context()

    def run_with_logits(
        self,
        scheduler_output: SchedulerOutput,
    ) -> tuple[tuple[int, ...], torch.Tensor]:
        """Return execution-ordered CPU FP32 logits for diagnostics."""
        if self.world_size != 1 or self.rank != 0:
            raise RuntimeError(
                "run_with_logits currently requires TP=1"
            )
        input_ids, positions, layout = self.prepare_inputs(
            scheduler_output
        )
        try:
            descriptor = BatchDescriptor.from_layout(layout)
            logits = self.run_model(input_ids, positions, descriptor)
            request_ids = tuple(
                request.request_id
                for request in layout.execution_requests
            )
            return request_ids, logits.detach().float().cpu()
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = build_cudagraph_batch_sizes(max_bs)
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(AttentionMetadata(
                slot_mapping=slot_mapping[:bs],
                single_context_lens=context_lens[:bs],
                single_block_tables=block_tables[:bs],
            ))
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
